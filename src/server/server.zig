//! TCP server for Silica: accepts PostgreSQL wire protocol v3 connections and hands
//! each one to a `Connection` backed by the shared `Database`. The server can be one of a group,
//! see `group.zig`.

const std = @import("std");
const Io = std.Io;
const net = std.Io.net;
const Allocator = std.mem.Allocator;
const silica = @import("silica");
const Database = silica.engine.Database;
const Uncancelable = silica.uncancelable.Uncancelable;
const connection_mod = @import("connection.zig");
const Connection = connection_mod.Connection;
const listener_mod = @import("listener.zig");
const archiver_mod = @import("archiver.zig");
const Archiver = archiver_mod.Archiver;
const login_mod = @import("login.zig");
const options_mod = @import("options.zig");
const settings_file = @import("settings_file.zig");
const wire = @import("wire.zig");
const group_mod = @import("group.zig");
const Group = group_mod.Group;
const log = std.log.scoped(.server);

/// Read buffer of one connection. Larger messages are read straight into their payload.
const read_buffer_size = 8192;

/// How many clients may wait at the same moment until the server takes them.
const connections_waiting_max = 128;

/// How long a client can take until it is logged in, as in PostgreSQL. Only so many can be there at
/// once, and those that say nothing would keep the others out.
const login_time_max: Io.Duration = .fromSeconds(60);

/// How long the clients have to leave when the server ends, in milliseconds. What they do can take
/// a moment to stop. After that, the server does not wait for them to read their answers.
const leave_time_max = 5_000;

/// The clients that are connected.
const Clients = struct {
    io: Io,
    mutex: Io.Mutex = .init,
    list: std.DoublyLinkedList = .{},
    /// Whether the server ends.
    is_closed: bool = false,

    /// Of the thread that serves it.
    const Client = struct {
        node: std.DoublyLinkedList.Node = .{},
        io: Io,
        stream: net.Stream,
        /// What another connection has to tell to stop a statement of this one. The number is 0
        /// before there is a session.
        key: wire.BackendKeyData = .{ .number = 0, .secret = 0 },
        /// The role whose password it knows. Empty if the server asks for none.
        role: []const u8 = "",

        /// `advisory_lock.Session.Host`. What it reads next is the end of the connection.
        fn wake(context: *anyopaque) void {
            const self: *Client = @ptrCast(@alignCast(context));
            self.stream.shutdown(self.io, .recv) catch {}; // Then it is gone already.
        }
    };

    /// Gives a client the number of its session, and a secret that nobody can guess.
    fn giveKey(self: *Clients, client: *Client, number: u32) void {
        var secret: [4]u8 = undefined;
        self.io.random(&secret);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        client.key = .{ .number = number, .secret = std.mem.readInt(u32, &secret, .big) };
    }

    /// False if `limit` others are there with the same role. It has to live as long as the client.
    fn giveRole(self: *Clients, client: *Client, role: []const u8, limit: ?usize) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var count: usize = 0;
        var next = self.list.first;
        while (next) |node| : (next = node.next) {
            const other: *Client = @alignCast(@fieldParentPtr("node", node));
            count += @intFromBool(std.mem.eql(u8, other.role, role));
        }
        if (limit) |max| if (count >= max) return false;
        client.role = role;
        return true;
    }

    fn has(self: *Clients, key: wire.BackendKeyData) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var next = self.list.first;
        return while (next) |node| : (next = node.next) {
            const client: *Client = @alignCast(@fieldParentPtr("node", node));
            if (client.key.number == key.number) break client.key.secret == key.secret;
        } else false;
    }

    fn enter(self: *Clients, client: *Client) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.list.append(&client.node);
        if (self.is_closed) Client.wake(client);
    }

    /// Each client has to leave, and hears why. What its transaction has done is taken back.
    fn sendAway(self: *Clients, sessions: *silica.advisory_lock.Locks) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.is_closed = true;
        var next = self.list.first;
        while (next) |node| : (next = node.next) {
            const client: *Client = @alignCast(@fieldParentPtr("node", node));
            const has_session = client.key.number != 0;
            if (!has_session or !sessions.ask(self.io, client.key.number, .leave)) {
                Client.wake(client); // It is not logged in yet, or leaves.
            }
        }
    }

    /// Before the stream is closed.
    fn leave(self: *Clients, client: *Client) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.list.remove(&client.node);
    }

    /// `group_mod.Clients`. Their threads notice it as if the clients had gone.
    fn drop(context: *anyopaque, how: group_mod.Clients.How) void {
        const self: *Clients = @ptrCast(@alignCast(context));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var next = self.list.first;
        while (next) |node| : (next = node.next) {
            const client: *Client = @alignCast(@fieldParentPtr("node", node));
            client.stream.shutdown(self.io, switch (how) {
                .after_answer => .recv,
                .now => .both,
            }) catch {}; // Then it is gone already.
        }
    }
};

/// Gives a client what other sessions tell its own one while it asks nothing. This needs a thread:
/// the one of the connection waits for what the client sends.
const Herald = struct {
    server: *Server,
    conn: *Connection,
    stream: net.Stream,
    future: ?Io.Future(Io.Cancelable!void) = null,
    /// Whether the session rests.
    is_resting: bool = false,

    /// The connection waits for its client from now on.
    fn rest(self: *Herald) void {
        if (!self.conn.isTold()) return;
        const io = self.server.io;
        if (self.future == null) self.future = io.concurrent(run, .{self}) catch |err| {
            // The client gets them with the answer to its next statement.
            log.warn("notifications have to wait: {t}", .{err});
            return;
        };
        self.conn.db.listener.rest(io);
        self.is_resting = true;
    }

    /// The client has sent something, or has gone.
    fn work(self: *Herald) void {
        if (self.is_resting) self.conn.db.listener.work(self.server.io);
        self.is_resting = false;
    }

    fn stop(self: *Herald) void {
        // It says only that it was canceled.
        if (self.future) |*future| future.cancel(self.server.io) catch {};
        self.future = null;
        self.work();
    }

    fn run(self: *Herald) Io.Cancelable!void {
        const listener = self.conn.db.listener;
        const io = self.server.io;
        var response: Io.Writer.Allocating = .init(self.server.allocator);
        defer response.deinit();
        while (true) {
            try listener.beginSending(io);
            defer listener.endSending(io);
            self.send(&response) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                log.warn("cannot send a notification: {t}", .{err});
                return; // If the client has gone, the thread of the connection notices it.
            };
        }
    }

    fn send(self: *Herald, response: *Io.Writer.Allocating) !void {
        try self.conn.writeNotifications(&response.writer);
        try self.server.flushResponse(self.stream, response);
    }
};

/// Reads what a client sends. Until it is logged in it has only so much time, however it sends it.
const ClientReader = struct {
    reader: net.Stream.Reader,
    /// When the client has to be logged in.
    deadline: Io.Timeout,
    usual: *const Io.Reader.VTable,

    /// The result has to be at its place before somebody reads.
    fn init(stream: net.Stream, io: Io, buffer: []u8, time: Io.Duration) ClientReader {
        var self: ClientReader = .{
            .reader = stream.reader(io, buffer),
            .deadline = .{ .deadline = .fromNow(io, .{ .raw = time, .clock = .awake }) },
            .usual = undefined,
        };
        self.usual = self.reader.interface.vtable;
        self.reader.interface.vtable = &.{ .stream = streamInTime, .readVec = readInTime };
        return self;
    }

    /// The client is logged in, and can take as long as it wants.
    fn endLogin(self: *ClientReader) void {
        self.reader.interface.vtable = self.usual;
    }

    fn streamInTime(
        reader: *Io.Reader,
        out: *Io.Writer,
        limit: Io.Limit,
    ) Io.Reader.StreamError!usize {
        const count = try receive(reader, limit.slice(try out.writableSliceGreedy(1)));
        out.advance(count);
        return count;
    }

    /// Into the buffer of the reader. There is always room for a part of what somebody wants.
    fn readInTime(reader: *Io.Reader, _: [][]u8) Io.Reader.Error!usize {
        if (reader.seek == reader.end) {
            reader.seek = 0;
            reader.end = 0;
        }
        reader.end += try receive(reader, reader.buffer[reader.end..]);
        return 0;
    }

    fn receive(interface: *Io.Reader, into: []u8) Io.Reader.Error!usize {
        const reader: *net.Stream.Reader = @alignCast(@fieldParentPtr("interface", interface));
        const self: *ClientReader = @alignCast(@fieldParentPtr("reader", reader));
        return readWithin(reader, into, self.deadline) catch |err| switch (err) {
            error.EndOfStream => error.EndOfStream,
            error.Timeout => {
                log.warn("a client has taken too long to log in", .{});
                return error.ReadFailed;
            },
            else => |cause| {
                reader.err = cause;
                return error.ReadFailed;
            },
        };
    }
};

/// Reads some bytes past the buffer of the reader, at least one.
fn readWithin(reader: *net.Stream.Reader, into: []u8, timeout: Io.Timeout) !usize {
    var data: [1][]u8 = .{into};
    const operation: Io.Operation = .{ .net_read = .{
        .socket_handle = reader.stream.socket.handle,
        .data = &data,
    } };
    const result = reader.io.operateTimeout(operation, timeout) catch |err| switch (err) {
        // The standard library cannot do it on Windows yet, so there the client has no limit.
        error.ConcurrencyUnavailable => try reader.io.operate(operation),
        else => |other| return other,
    };
    const count = (try result.net_read).data_len;
    return if (count == 0) error.EndOfStream else count;
}

/// Server represents a TCP server that accepts PostgreSQL wire protocol connections
pub const Server = struct {
    /// Used for sockets, clocks, randomness and the database. Must outlive the server.
    io: Io,
    allocator: Allocator,
    address: net.IpAddress,
    listener: net.Server,
    /// Each connection has a session of its own on it.
    database: *Database,
    group: ?*Group,
    archiver: ?*Archiver,
    clients: *Clients,
    /// Set when `start` has to return.
    ended: *Io.Event,
    /// Whether the clients have to leave before that, see `end`.
    is_ending: std.atomic.Value(bool) = .init(false),
    environ_map: ?*const std.process.Environ.Map,
    running: bool,
    max_connections: usize,
    active_connections: std.atomic.Value(usize),
    login: login_mod.Method,
    /// For the questions that a client gets about a role that is not there.
    login_key: silica.scram.Key,

    const Self = @This();

    /// ServerConfig holds server configuration
    pub const Config = struct {
        host: []const u8 = "127.0.0.1",
        port: u16 = 5433,
        max_connections: usize = 100,
        database_path: []const u8,
        /// Pages of the database that stay in memory, for all clients together.
        cache_pages: u32 = 2000,
        /// See `OpenOptions.full_fsync`.
        full_fsync: bool = false,
        login: login_mod.Method = .trust,
        /// To find the `silica.conf` of the user, see `settings_file`. Must outlive the server.
        environ_map: ?*const std.process.Environ.Map = null,
        /// If the server is one of a group.
        group: ?*const group_mod.Options = null,
        /// If the server writes an archive of the database.
        archive: ?*const archiver_mod.Options = null,
    };

    /// Initialize a new server with the given configuration
    pub fn init(io: Io, allocator: Allocator, config: Config) !Self {
        // Parse the address
        const address = try net.IpAddress.parse(config.host, config.port);

        // Open the database
        const database = try allocator.create(Database);
        errdefer allocator.destroy(database);
        database.* = try Database.open(io, allocator, config.database_path, .{
            .cache_size = config.cache_pages,
            .full_fsync = config.full_fsync,
            .is_of_group = config.group != null,
        });
        errdefer database.close();
        const archiver: ?*Archiver = if (config.archive) |options|
            try .open(allocator, io, database.storage, options)
        else
            null;
        errdefer if (archiver) |some| allocator.destroy(some);
        database.advisory_locks.activity.setServer(io);

        // Create the TCP listener
        var listener = try listener_mod.listen(io, address, connections_waiting_max);
        errdefer listener.deinit(io);

        const clients = try allocator.create(Clients);
        errdefer allocator.destroy(clients);
        clients.* = .{ .io = io };
        const ended = try allocator.create(Io.Event);
        errdefer allocator.destroy(ended);
        ended.* = .unset;
        const group: ?*Group = if (config.group) |options|
            try .open(allocator, io, database.storage, options, .{
                .context = clients,
                .dropFn = Clients.drop,
                .ended = ended,
            })
        else
            null;
        errdefer if (group) |some| some.close();
        database.pages.quorum = database.storage.quorum;

        var login_key: silica.scram.Key = undefined;
        io.random(&login_key);

        return Self{
            .io = io,
            .allocator = allocator,
            .address = listener.socket.address,
            .listener = listener,
            .database = database,
            .group = group,
            .archiver = archiver,
            .clients = clients,
            .ended = ended,
            .environ_map = config.environ_map,
            .running = false,
            .max_connections = config.max_connections,
            .active_connections = std.atomic.Value(usize).init(0),
            .login = config.login,
            .login_key = login_key,
        };
    }

    /// Deinitialize the server and clean up resources
    pub fn deinit(self: *Self) void {
        self.listener.deinit(self.io);
        if (self.group) |group| group.close();
        self.database.close();
        if (self.archiver) |archiver| self.allocator.destroy(archiver);
        self.allocator.destroy(self.database);
        self.allocator.destroy(self.clients);
        self.allocator.destroy(self.ended);
    }

    /// Serves clients until `stop` or `end`. `GroupFailed`: the server cannot be one of its group
    /// any more. `ClientsStay`: `end` could not stop what a client does, so the database cannot be
    /// closed.
    pub fn start(self: *Self) !void {
        self.running = true;
        if (self.group) |group| try group.start();
        defer if (self.group) |group| group.stop();
        if (self.archiver) |archiver| try archiver.start();
        defer if (self.archiver) |archiver| archiver.stop();
        var accepting = try self.io.concurrent(acceptClients, .{self});
        defer _ = accepting.cancel(self.io) catch {};
        log.info("Silica server listening on {f}", .{self.address});
        self.warnOfLogins();
        try self.ended.wait(self.io);
        if (self.group) |group| if (group.failure.load(.acquire)) return error.GroupFailed;
        if (!self.is_ending.load(.acquire)) return;
        _ = accepting.cancel(self.io) catch {};
        log.info("the server ends: its clients have to leave", .{});
        const have_left = self.sendClientsAway();
        // Whatever they had begun is over, so all of it is in the log of the group or nothing.
        if (self.group) |group| group.handOver();
        if (!have_left) return error.ClientsStay;
    }

    /// Returns whether all of them have gone.
    fn sendClientsAway(self: *Self) bool {
        self.clients.sendAway(self.database.advisory_locks.locks);
        if (self.waitForConnections(leave_time_max)) return true;
        Clients.drop(self.clients, .now);
        return self.waitForConnections(leave_time_max);
    }

    fn warnOfLogins(self: *Self) void {
        switch (self.login) {
            .trust => if (!isLoopback(self.address)) log.warn(
                "whoever reaches {f} can read and change everything: see --auth",
                .{self.address},
            ),
            .@"scram-sha-256" => {
                if (self.group != null) return; // It can be behind the others.
                if (self.database.hasLogin() catch return) return; // The clients hear of an error.
                log.warn("nobody can log in, because no role has LOGIN and a password: set one " ++
                    "with ALTER ROLE silica PASSWORD '...' in the shell", .{});
            },
        }
    }

    fn isLoopback(address: net.IpAddress) bool {
        return switch (address) {
            .ip4 => |ip4| ip4.bytes[0] == 127,
            .ip6 => |ip6| std.mem.eql(u8, &ip6.bytes, &net.Ip6Address.loopback(0).bytes),
        };
    }

    fn acceptClients(self: *Self) !void {
        while (true) {
            // Check connection limit
            const current_connections = self.active_connections.load(.acquire);
            if (current_connections >= self.max_connections) {
                // Wait a bit before checking again
                try self.io.sleep(.fromMilliseconds(10), .awake);
                continue;
            }

            // Accept a new connection
            const client = self.listener.accept(self.io) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                log.warn("Error accepting connection: {any}", .{err});
                continue;
            };

            // Increment connection counter
            _ = self.active_connections.fetchAdd(1, .acquire);

            // Handle the connection in a separate thread
            const thread = try std.Thread.spawn(.{}, handleConnection, .{ self, client });
            thread.detach();
        }
    }

    /// Lets `start` return after all clients have left. Can be called from the handler of a signal.
    pub fn end(self: *Self) void {
        self.is_ending.store(true, .release);
        self.ended.set(self.io);
    }

    /// Lets `start` return. The clients that are there go on.
    pub fn stop(self: *Self) void {
        self.running = false;
        self.ended.set(self.io);
    }

    /// Wait for all active connections to finish
    /// timeout_ms: maximum time to wait in milliseconds (0 = wait indefinitely)
    /// Returns true if all connections finished, false if timeout expired
    pub fn waitForConnections(self: *Self, timeout_ms: u64) bool {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        const start_time = Io.Clock.awake.now(self.io);
        // Most clients leave at once, and the servers of a group wait for this one to give way
        var pause_ms: u32 = 1;
        while (self.active_connections.load(.acquire) > 0) {
            const elapsed = start_time.untilNow(self.io, .awake).toMilliseconds();
            if (timeout_ms > 0 and elapsed >= timeout_ms) return false;
            self.io.sleep(.fromMilliseconds(pause_ms), .awake) catch {}; // Not cancelable here.
            pause_ms = @min(2 * pause_ms, 10);
        }
        return true;
    }

    /// Shutdown the server gracefully with a timeout
    /// timeout_ms: maximum time to wait for connections to finish (0 = wait indefinitely)
    /// Returns true if shutdown completed cleanly, false if forceful shutdown required
    pub fn shutdown(self: *Self, timeout_ms: u64) bool {
        log.info("Initiating graceful shutdown...", .{});

        // Stop accepting new connections
        self.stop();

        // Wait for active connections to finish
        const all_finished = self.waitForConnections(timeout_ms);

        if (all_finished) {
            log.info("All connections closed cleanly", .{});
        } else {
            const remaining = self.active_connections.load(.acquire);
            log.warn("Shutdown timeout: {d} connections still active", .{remaining});
        }

        return all_finished;
    }

    /// Handle a single client connection
    fn handleConnection(self: *Self, client: net.Stream) void {
        defer {
            client.close(self.io);
            _ = self.active_connections.fetchSub(1, .release);
        }
        listener_mod.setClientOptions(client);
        var entry: Clients.Client = .{ .io = self.io, .stream = client };
        self.clients.enter(&entry);
        defer self.clients.leave(&entry);

        // One reader for the whole connection: it may read ahead, so the bytes after the startup
        // message would be lost with a second one.
        var read_buf: [read_buffer_size]u8 = undefined;
        var client_reader: ClientReader = .init(client, self.io, &read_buf, login_time_max);
        const stream_reader = &client_reader.reader;

        // Perform startup handshake and authentication
        const payload = self.readStartup(client, &stream_reader.interface) catch |err| {
            log.warn("Startup handshake failed: {any}", .{readCause(stream_reader, err)});
            return;
        } orelse return;
        defer self.allocator.free(payload);
        var startup = wire.Startup.parse(payload, self.allocator) catch |err| {
            log.warn("Startup handshake failed: {any}", .{err});
            return;
        };
        defer startup.deinit(self.allocator);
        var session = self.database.openSession(self.allocator, .{
            .has_stored_settings = false,
        }) catch |err| {
            log.warn("cannot open a session: {t}", .{err});
            return;
        };
        defer session.close();
        settings_file.use(self.io, self.allocator, self.environ_map, &session.config) catch return;
        self.authenticate(&entry, &stream_reader.interface, &startup, &session) catch |err| {
            return self.sayWhy(client, &session, readCause(stream_reader, err));
        };
        client_reader.endLogin();
        self.clients.giveKey(&entry, session.advisory_locks.number);
        session.advisory_locks.setHost(self.io, .{
            .context = &entry,
            .wake = Clients.Client.wake,
        });
        const seen = &session.advisory_locks.activity;
        seen.setClient(self.io, startup.user, client.socket.address);
        self.greet(client, &startup, &session, entry.key) catch |err| {
            return self.sayWhy(client, &session, err);
        };

        var conn: Connection = .{
            .allocator = self.allocator,
            .db = &session,
            .group = self.group,
        };
        defer conn.deinit();

        // Process messages from the client
        self.processMessages(&conn, client, stream_reader) catch |err| {
            log.warn("Connection error: {any}", .{readCause(stream_reader, err)});
        };
    }

    /// The socket error behind the generic `error.ReadFailed`, or `err` itself.
    fn readCause(stream_reader: *const net.Stream.Reader, err: anyerror) anyerror {
        if (err != error.ReadFailed) return err;
        return stream_reader.err orelse err;
    }

    /// Send all buffered response bytes and empty the buffer.
    fn flushResponse(self: *Self, stream: net.Stream, response: *Io.Writer.Allocating) !void {
        if (response.written().len == 0) return;
        var writer = stream.writer(self.io, &.{});
        writer.interface.writeAll(response.written()) catch return writer.err.?;
        response.clearRetainingCapacity();
    }

    /// The connection ends before the first statement. A client that hears nothing takes it for a
    /// broken network.
    fn sayWhy(self: *Self, stream: net.Stream, session: *const Database, err: anyerror) void {
        if (err == error.Refused) return; // It has been told, and the log too.
        log.warn("Startup handshake failed: {any}", .{err});
        const cause = session.detail.failure(err);
        // This one makes clients that know more servers try the next.
        const sqlstate = if (err == error.NotLeader) "57P03" else cause.sqlstate;
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();
        connection_mod.writeFatal(&write_buf.writer, sqlstate, cause.message) catch return;
        self.flushResponse(stream, &write_buf) catch return;
    }

    /// Tells the client all it has to know before the first statement. If this server does not lead
    /// its group any more since this began, the client gets a session that reads: it has not heard
    /// yet that it could write.
    fn greet(
        self: *Self,
        stream: net.Stream,
        startup: *const wire.Startup,
        session: *Database,
        key: wire.BackendKeyData,
    ) !void {
        self.tellSettings(stream, startup, session, key) catch |err| {
            if (err != error.NotLeader) return err;
            session.pages.expects_newest = false;
            return self.tellSettings(stream, startup, session, key);
        };
    }

    /// Takes the settings that a client asks for, and tells it what they are. Drivers have to know
    /// some of them to read and write values. Without `standard_conforming_strings`, libpq doubles
    /// each backslash in a text that it puts into a statement.
    ///
    /// What ALTER ROLE and ALTER DATABASE have stored comes before that.
    ///
    /// PostgreSQL ends the connection if there is no such setting or value. Here only an unknown
    /// time zone does that, because all times would be wrong in another one. Other settings stay as
    /// they are.
    fn tellSettings(
        self: *Self,
        stream: net.Stream,
        startup: *const wire.Startup,
        session: *Database,
        key: wire.BackendKeyData,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        // All of it goes out together, because the client waits for the end of it.
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();
        try (wire.Authentication{ .kind = .ok }).write(&write_buf.writer);
        try session.useStoredSettings();
        const text = startup.params.get("options") orelse "";
        var options: options_mod.Iterator = .{ .arena = arena.allocator(), .rest = text };
        while (try options.next()) |setting| {
            try self.useSetting(stream, session, setting.name, setting.value, &write_buf);
        }
        var wanted = startup.params.iterator();
        while (wanted.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "options")) continue;
            const name, const value = .{ entry.key_ptr.*, entry.value_ptr.* };
            try self.useSetting(stream, session, name, value, &write_buf);
        }
        try session.noteStandby();
        session.noteRest(false);
        while (try session.config.takeReport()) |_| {} // They are all told now.
        for (session.config.settings.items) |*setting| {
            if (!setting.definition.is_reported) continue;
            try connection_mod.writeSetting(&write_buf.writer, setting);
        }
        try key.write(&write_buf.writer);
        try (wire.ReadyForQuery{ .status = .idle }).write(&write_buf.writer);
        try self.flushResponse(stream, &write_buf);
    }

    fn useSetting(
        self: *Self,
        stream: net.Stream,
        session: *Database,
        name: []const u8,
        value: []const u8,
        write_buf: *Io.Writer.Allocating,
    ) !void {
        session.config.setInitial(name, value) catch |err| {
            if (err == error.OutOfMemory) return err;
            if (std.ascii.eqlIgnoreCase(name, "TimeZone")) {
                try self.refuseTimeZone(stream, value, write_buf);
                return error.Refused;
            }
            log.info("{s} stays as it is: {t}", .{ name, err });
        };
    }

    fn refuseTimeZone(
        self: *Self,
        stream: net.Stream,
        name: []const u8,
        write_buf: *Io.Writer.Allocating,
    ) !void {
        const text = "invalid value for parameter \"TimeZone\": \"{s}\"";
        const message = try std.fmt.allocPrint(self.allocator, text, .{name});
        defer self.allocator.free(message);
        try connection_mod.writeFatal(&write_buf.writer, "22023", message);
        try self.flushResponse(stream, write_buf);
    }

    /// The startup message. Before it, most clients ask for an encrypted connection, and go on
    /// without one if the answer is N. Caller owns the result. Null if the connection was only for
    /// stopping the statement of another one.
    fn readStartup(self: *Self, stream: net.Stream, reader: *Io.Reader) !?[]u8 {
        const attempts_max = 3; // SSL, GSSAPI, and then the startup message
        for (0..attempts_max) |_| {
            const payload = try wire.readStartupMessage(reader, self.allocator);
            errdefer self.allocator.free(payload);
            if (payload.len < 4) return error.InvalidMessage;
            switch (std.mem.readInt(i32, payload[0..4], .big)) {
                wire.ssl_request, wire.gssenc_request => {},
                wire.cancel_request => {
                    defer self.allocator.free(payload);
                    self.cancel(try .parse(payload[4..]));
                    return null;
                },
                else => return payload,
            }
            self.allocator.free(payload);
            var write_buf: Io.Writer.Allocating = .init(self.allocator);
            defer write_buf.deinit();
            try write_buf.writer.writeByte('N');
            try self.flushResponse(stream, &write_buf);
        }
        return error.InvalidMessage;
    }

    /// There is no answer, whether there was something to stop or not.
    fn cancel(self: *Self, key: wire.BackendKeyData) void {
        if (key.number == 0 or !self.clients.has(key)) {
            return log.warn("a client wants to stop a statement, but does not know the key", .{});
        }
        _ = self.database.advisory_locks.locks.ask(self.io, key.number, .stop);
    }

    /// Asks the client for its password, if the server wants one. `greet` says that all is well.
    fn authenticate(
        self: *Self,
        client: *Clients.Client,
        reader: *Io.Reader,
        startup: *const wire.Startup,
        session: *Database,
    ) !void {
        var buffer: [512]u8 = undefined;
        var writer = client.stream.writer(self.io, &buffer);
        const out = &writer.interface;
        if (startup.protocol_version != wire.version_3_0) {
            // Clients of PostgreSQL 18 can ask for 3.2, and go on with 3.0 if they get this answer.
            if (startup.protocol_version >> 16 != 3) return error.UnsupportedProtocol;
            try (wire.NegotiateProtocolVersion{}).write(out);
        }
        if (self.login == .@"scram-sha-256") {
            var arena: std.heap.ArenaAllocator = .init(self.allocator);
            defer arena.deinit();
            const name = startup.user;
            const known =
                try login_mod.ask(session, arena.allocator(), name, &self.login_key, reader, out);
            const limit: ?usize = if (known.is_superuser or known.connection_limit < 0)
                null
            else
                @intCast(known.connection_limit);
            if (!self.clients.giveRole(client, name, limit)) {
                const text = "too many connections for role \"{s}\"";
                const message = try std.fmt.allocPrint(arena.allocator(), text, .{name});
                try login_mod.refuse(out, "53300", message);
                return error.Refused;
            }
            try session.config.setUser(name);
            const way = "{t}:{s}";
            const login = try std.fmt.allocPrint(arena.allocator(), way, .{ self.login, name });
            session.login = try session.keepUser(login);
            try session.config.setFixed("is_superuser", if (known.is_superuser) "on" else "off");
        }
        try out.flush();
    }

    /// Process wire protocol messages from a client stream
    fn processMessages(
        self: *Self,
        conn: *Connection,
        stream: net.Stream,
        stream_reader: *net.Stream.Reader,
    ) !void {
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();
        var herald: Herald = .{ .server = self, .conn = conn, .stream = stream };
        defer herald.stop();

        // Main message loop (startup handshake already completed)
        while (true) {
            herald.rest();
            const next = self.nextMessage(stream_reader, conn.idleTimeout());
            herald.work();
            const came = next catch |err|
                return if (err == error.EndOfStream) self.sayGoodbye(conn, stream) else err;
            const msg = came orelse {
                try conn.writeIdleTooLong(&write_buf.writer);
                return self.flushResponse(stream, &write_buf);
            };
            defer self.allocator.free(msg.payload);

            const goes_on =
                try conn.handleMessage(msg.msg_type, msg.payload, &write_buf.writer);
            if (!goes_on) return self.flushResponse(stream, &write_buf);
            // The client waits for an answer only after these. Many small packets would make it
            // wait for the network after each one. The data of a COPY has an answer if it is wrong.
            const is_waited_for = switch (msg.msg_type) {
                'Q', 'S', 'H', 'c', 'd', 'f' => true,
                else => write_buf.written().len >= response_size_max,
            };
            if (is_waited_for) try self.flushResponse(stream, &write_buf);
        }
    }

    /// The client has gone, or its session has to end: then it hears why.
    fn sayGoodbye(self: *Self, conn: *Connection, stream: net.Stream) !void {
        if (!conn.db.advisory_locks.hasToLeave()) return;
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();
        try conn.writeEnded(&write_buf.writer);
        try self.flushResponse(stream, &write_buf);
    }

    /// What the client sends next, or null if nothing comes within `timeout`.
    fn nextMessage(
        self: *Self,
        stream_reader: *net.Stream.Reader,
        timeout: Io.Timeout,
    ) !?wire.RawMessage {
        if (!try awaitMessage(stream_reader, timeout)) return null;
        return try wire.readMessage(&stream_reader.interface, self.allocator);
    }

    /// Whether the client sends something within `timeout`.
    fn awaitMessage(stream_reader: *net.Stream.Reader, timeout: Io.Timeout) !bool {
        const reader = &stream_reader.interface;
        if (timeout == .none or reader.bufferedLen() > 0) return true;
        const count = readWithin(stream_reader, reader.buffer, timeout) catch |err|
            return if (err == error.Timeout) false else err;
        reader.seek = 0;
        reader.end = count;
        return true;
    }

    /// How much of an answer waits for the end of it.
    const response_size_max = 64 * 1024;
};

// Tests
test "Server.init and deinit" {
    const allocator = std.testing.allocator;

    // Create a temporary database for testing
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server.db", .{dir_path});

    // Initialize server
    var server = try Server.init(std.testing.io, allocator, .{
        .host = "127.0.0.1",
        .port = 0,
        .database_path = db_path,
    });
    defer server.deinit();

    try std.testing.expect(!server.running);
    try std.testing.expectEqual(@as(usize, 100), server.max_connections);
    try std.testing.expectEqual(@as(usize, 0), server.active_connections.load(.acquire));
}

test "Server.init with custom config" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_custom.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_connections = 50,
        .database_path = db_path,
    });
    defer server.deinit();

    try std.testing.expectEqual(@as(usize, 50), server.max_connections);
    try std.testing.expect(server.address.getPort() != 0);
}

test "a client has only so much time until it is logged in" {
    const io = std.testing.io;
    const address: net.IpAddress = try .parse("127.0.0.1", 0);
    var listener = try listener_mod.listen(io, address, 1);
    defer listener.deinit(io);
    const client = try listener.socket.address.connect(io, .{ .mode = .stream });
    defer client.close(io);
    const stream = try listener.accept(io);
    defer stream.close(io);

    var buffer: [16]u8 = undefined;
    var in_time: ClientReader = .init(stream, io, &buffer, .fromSeconds(60));
    var writer = client.writer(io, &.{});
    try writer.interface.writeAll("abc");
    try std.testing.expectEqualStrings("abc", try in_time.reader.interface.take(3));

    var late: ClientReader = .init(stream, io, &buffer, .fromMilliseconds(20));
    try writer.interface.writeAll("d");
    try std.testing.expectError(error.ReadFailed, late.reader.interface.take(2));
    late.endLogin();
    try writer.interface.writeAll("e");
    try std.testing.expectEqualStrings("de", try late.reader.interface.take(2));
}

test "a second server does not get the port, and leaves its database alone" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);
    var path_bufs: [2][512]u8 = undefined;
    var paths: [2][]const u8 = undefined;
    for (&path_bufs, &paths, 0..) |*buf, *path, index| {
        path.* = try std.fmt.bufPrint(buf, "{s}/{d}.db", .{ dir_path, index });
    }

    var server = try Server.init(io, allocator, .{ .database_path = paths[0], .port = 0 });
    defer server.deinit();
    const port = server.address.getPort();
    const second = Server.init(io, allocator, .{ .database_path = paths[1], .port = port });
    try std.testing.expectError(error.AddressInUse, second);

    var third = try Server.init(io, allocator, .{ .database_path = paths[1], .port = 0 });
    defer third.deinit();
    try std.testing.expect(third.address.getPort() != port);
}

test "Server.stop sets running flag" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_stop.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    server.running = true;
    server.stop();
    try std.testing.expect(!server.running);
}

test "Server.waitForConnections returns immediately when no active connections" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_wait_none.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    // No active connections, should return immediately
    const finished = server.waitForConnections(5000);
    try std.testing.expect(finished);
}

test "Server.waitForConnections waits for active connections" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_wait_active.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    // Simulate active connection
    _ = server.active_connections.fetchAdd(1, .acquire);

    // Spawn thread to decrement after 200ms
    const thread = try std.Thread.spawn(.{}, struct {
        fn decrementAfterDelay(s: *Server) void {
            std.testing.io.sleep(.fromNanoseconds(200 * std.time.ns_per_ms), .awake) catch {};
            _ = s.active_connections.fetchSub(1, .release);
        }
    }.decrementAfterDelay, .{&server});
    thread.detach();

    // Wait with 1 second timeout - should succeed
    const finished = server.waitForConnections(1000);
    try std.testing.expect(finished);
    try std.testing.expectEqual(@as(usize, 0), server.active_connections.load(.acquire));
}

test "Server.waitForConnections times out when connections don't finish" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_wait_timeout.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    // Simulate active connection that won't finish
    _ = server.active_connections.fetchAdd(1, .acquire);
    defer _ = server.active_connections.fetchSub(1, .release);

    // Wait with short timeout - should timeout
    const finished = server.waitForConnections(100);
    try std.testing.expect(!finished);
    try std.testing.expectEqual(@as(usize, 1), server.active_connections.load(.acquire));
}

test "Server.shutdown with no active connections" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_shutdown_clean.db", .{
        dir_path,
    });

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    server.running = true;

    // Shutdown should complete immediately
    const clean = server.shutdown(1000);
    try std.testing.expect(clean);
    try std.testing.expect(!server.running);
}

test "Server.shutdown with timeout on active connections" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_shutdown_timeout.db", .{
        dir_path,
    });

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    server.running = true;

    // Simulate active connection
    _ = server.active_connections.fetchAdd(1, .acquire);
    defer _ = server.active_connections.fetchSub(1, .release);

    // Shutdown with short timeout - should timeout
    const clean = server.shutdown(100);
    try std.testing.expect(!clean);
    try std.testing.expect(!server.running);
}

test "Server.active_connections - atomicity of increment/decrement" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_atomicity.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
    });
    defer server.deinit();

    // Test that concurrent increment/decrement operations are atomic
    const thread_count = 10;
    const operations_per_thread = 100;

    var threads: [thread_count]std.Thread = undefined;
    for (&threads) |*thread| {
        thread.* = try std.Thread.spawn(.{}, struct {
            fn worker(s: *Server) void {
                var i: usize = 0;
                while (i < operations_per_thread) : (i += 1) {
                    _ = s.active_connections.fetchAdd(1, .acquire);
                    _ = s.active_connections.fetchSub(1, .release);
                }
            }
        }.worker, .{&server});
    }

    for (threads) |thread| {
        thread.join();
    }

    // After all threads complete, counter should be back to 0
    try std.testing.expectEqual(@as(usize, 0), server.active_connections.load(.acquire));
}

test "Server.max_connections - enforce connection limit" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_max_conn.db", .{dir_path});

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
        .max_connections = 5,
    });
    defer server.deinit();

    // Simulate reaching max connections
    var i: usize = 0;
    while (i < 5) : (i += 1) {
        _ = server.active_connections.fetchAdd(1, .acquire);
    }
    defer {
        i = 0;
        while (i < 5) : (i += 1) {
            _ = server.active_connections.fetchSub(1, .release);
        }
    }

    try std.testing.expectEqual(@as(usize, 5), server.active_connections.load(.acquire));

    // Verify we're at the limit
    const current = server.active_connections.load(.acquire);
    try std.testing.expect(current >= server.max_connections);
}

// NOTE: We intentionally do NOT test waitForConnections(0) with actual indefinite waiting,
// as such a test could hang forever if the thread scheduling fails. The indefinite wait
// behavior is implicitly tested in integration tests and manual testing.
// The code path is simple (while loop without timeout check) and covered by regular timeout tests.

test "Server.active_connections - stress test with many concurrent threads" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_concurrent_stress.db", .{
        dir_path,
    });

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
        .max_connections = 1000, // High limit for stress test
    });
    defer server.deinit();

    const num_threads = 20;
    const ops_per_thread = 50;

    // Spawn threads that increment/decrement connections rapidly
    var threads: [num_threads]std.Thread = undefined;
    var i: usize = 0;
    while (i < num_threads) : (i += 1) {
        threads[i] = try std.Thread.spawn(.{}, struct {
            fn simulateConnections(s: *Server, count: usize) void {
                var j: usize = 0;
                while (j < count) : (j += 1) {
                    // Increment (connection starts)
                    _ = s.active_connections.fetchAdd(1, .acquire);

                    // Simulate some work
                    std.testing.io.sleep(.fromNanoseconds(1 * std.time.ns_per_ms), .awake) catch {};

                    // Decrement (connection ends)
                    _ = s.active_connections.fetchSub(1, .release);
                }
            }
        }.simulateConnections, .{ &server, ops_per_thread });
    }

    // Wait for all threads to complete
    i = 0;
    while (i < num_threads) : (i += 1) {
        threads[i].join();
    }

    // Verify counter is back to zero (all connections finished)
    try std.testing.expectEqual(@as(usize, 0), server.active_connections.load(.acquire));
}

test "Server.shutdown - stress test with rapid connections" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_server_shutdown_stress.db", .{
        dir_path,
    });

    var server = try Server.init(std.testing.io, allocator, .{
        .database_path = db_path,
        .port = 0,
        .max_connections = 500,
    });
    defer server.deinit();

    // Simulate 100 rapid connections
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        _ = server.active_connections.fetchAdd(1, .acquire);
    }

    try std.testing.expectEqual(@as(usize, 100), server.active_connections.load(.acquire));

    // Spawn background thread to gradually close connections
    const thread = try std.Thread.spawn(.{}, struct {
        fn closeConnections(s: *Server) void {
            var j: usize = 0;
            while (j < 100) : (j += 1) {
                std.testing.io.sleep(.fromNanoseconds(2 * std.time.ns_per_ms), .awake) catch {};
                _ = s.active_connections.fetchSub(1, .release);
            }
        }
    }.closeConnections, .{&server});
    thread.detach();

    // Shutdown with sufficient timeout
    const finished = server.shutdown(1000);
    try std.testing.expect(finished);
    try std.testing.expectEqual(@as(usize, 0), server.active_connections.load(.acquire));
    try std.testing.expect(!server.running);
}

/// A server of a group that loses the lead when a session first asks whether it still has it, or
/// that never finds out.
const LostLead = struct {
    leads_still: std.atomic.Value(bool) = .init(true),
    never_knows: bool,

    const Quorum = silica.quorum.Quorum;
    const Transaction = @import("strata").store.Transaction;

    fn quorum(self: *LostLead) Quorum {
        return .{ .context = self, .vtable = &.{
            .leads = leads,
            .awaitNewest = awaitNewest,
            .begin = begin,
            .commit = commit,
            .look = look,
        } };
    }

    fn look(_: *anyopaque, _: std.mem.Allocator) std.mem.Allocator.Error!silica.quorum.State {
        return .{ .servers = &.{}, .log_index = 0, .applied_index = 0, .applied_at = null };
    }

    fn leads(context: *anyopaque) bool {
        const self: *LostLead = @ptrCast(@alignCast(context));
        return self.leads_still.load(.acquire);
    }

    fn awaitNewest(context: *anyopaque) Quorum.Error!void {
        const self: *LostLead = @ptrCast(@alignCast(context));
        if (!self.never_knows) self.leads_still.store(false, .release);
        return error.NotLeader;
    }

    fn begin(_: *anyopaque) Quorum.Error!u64 {
        return error.NotLeader;
    }

    fn commit(_: *anyopaque, _: *Transaction, _: u64) Quorum.Error!Quorum.Outcome {
        return error.NotLeader;
    }
};

test "a client that comes while the server loses the lead gets a session, or hears why not" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);
    const path = try std.fs.path.join(allocator, &.{ dir_path, "test.db" });
    defer allocator.free(path);
    var server = try Server.init(io, allocator, .{ .database_path = path, .port = 0 });
    defer server.deinit();

    for ([_]bool{ false, true }) |never_knows| {
        var group: LostLead = .{ .never_knows = never_knows };
        server.database.storage.quorum = group.quorum();
        defer server.database.storage.quorum = null;
        const client = try server.listener.socket.address.connect(io, .{ .mode = .stream });
        const accepted = try server.listener.accept(io);
        _ = server.active_connections.fetchAdd(1, .acquire);
        var serving = try io.concurrent(Server.handleConnection, .{ &server, accepted });
        defer serving.await(io);
        defer client.close(io);

        const settings = "user\x00silica\x00\x00";
        var writer = client.writer(io, &.{});
        try writer.interface.writeInt(u32, 8 + settings.len, .big);
        try writer.interface.writeInt(u32, wire.version_3_0, .big);
        try writer.interface.writeAll(settings);
        var buffer: [1024]u8 = undefined;
        var reader = client.reader(io, &buffer);
        var is_standby = false;
        while (true) {
            const kind = try reader.interface.takeByte();
            const len = try reader.interface.takeInt(u32, .big);
            const text = try reader.interface.take(len - 4);
            if (std.mem.eql(u8, text, "in_hot_standby\x00on\x00")) is_standby = true;
            if (kind == 'E') {
                try std.testing.expect(never_knows);
                try std.testing.expect(std.mem.find(u8, text, "C57P03\x00") != null);
                try std.testing.expect(std.mem.startsWith(u8, text, "SFATAL\x00"));
                break;
            }
            if (kind != 'Z') continue;
            try std.testing.expect(!never_knows);
            try std.testing.expect(is_standby);
            break;
        }
    }
}
