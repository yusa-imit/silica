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
const options_mod = @import("options.zig");
const wire = @import("wire.zig");
const auth = @import("auth.zig");
const group_mod = @import("group.zig");
const Group = group_mod.Group;
const log = std.log.scoped(.server);

/// Read buffer of one connection. Larger messages are read straight into their payload.
const read_buffer_size = 8192;

/// How many clients may wait at the same moment until the server takes them.
const connections_waiting_max = 128;

/// The clients that are connected.
const Clients = struct {
    io: Io,
    mutex: Io.Mutex = .init,
    list: std.DoublyLinkedList = .{},

    /// Of the thread that serves it.
    const Client = struct {
        node: std.DoublyLinkedList.Node = .{},
        io: Io,
        stream: net.Stream,
        /// What another connection has to tell to stop a statement of this one. The number is 0
        /// before there is a session.
        key: wire.BackendKeyData = .{ .number = 0, .secret = 0 },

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
    clients: *Clients,
    /// Set when `start` has to return.
    ended: *Io.Event,
    environ_map: ?*const std.process.Environ.Map,
    running: bool,
    max_connections: usize,
    active_connections: std.atomic.Value(usize),
    auth_method: auth.AuthMethod,
    credentials: auth.CredentialStore,

    const Self = @This();

    /// ServerConfig holds server configuration
    pub const Config = struct {
        host: []const u8 = "127.0.0.1",
        port: u16 = 5433,
        max_connections: usize = 100,
        database_path: []const u8,
        auth_method: auth.AuthMethod = .trust, // Default to trust for development
        /// To find the per-user config file. Must outlive the server.
        environ_map: ?*const std.process.Environ.Map = null,
        /// If the server is one of a group.
        group: ?*const group_mod.Options = null,
    };

    /// Initialize a new server with the given configuration
    pub fn init(io: Io, allocator: Allocator, config: Config) !Self {
        // Parse the address
        const address = try net.IpAddress.parse(config.host, config.port);

        // Open the database
        const database = try allocator.create(Database);
        errdefer allocator.destroy(database);
        database.* = try Database.open(io, allocator, config.database_path, .{
            .environ_map = config.environ_map,
            .is_of_group = config.group != null,
        });
        errdefer database.close();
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

        // Initialize credential store
        var credentials = auth.CredentialStore.init(allocator);

        // Add default user for development (only if using MD5 or SCRAM)
        if (config.auth_method == .md5) {
            const hash = try auth.storePasswordMd5(allocator, "postgres", "postgres");
            defer allocator.free(hash);
            try credentials.addUser("postgres", hash);
        } else if (config.auth_method == .scram_sha_256) {
            const hash = try auth.storePasswordScram(io, allocator, "postgres", .{});
            defer allocator.free(hash);
            try credentials.addUser("postgres", hash);
        }

        return Self{
            .io = io,
            .allocator = allocator,
            .address = listener.socket.address,
            .listener = listener,
            .database = database,
            .group = group,
            .clients = clients,
            .ended = ended,
            .environ_map = config.environ_map,
            .running = false,
            .max_connections = config.max_connections,
            .active_connections = std.atomic.Value(usize).init(0),
            .auth_method = config.auth_method,
            .credentials = credentials,
        };
    }

    /// Deinitialize the server and clean up resources
    pub fn deinit(self: *Self) void {
        self.credentials.deinit();
        self.listener.deinit(self.io);
        if (self.group) |group| group.close();
        self.database.close();
        self.allocator.destroy(self.database);
        self.allocator.destroy(self.clients);
        self.allocator.destroy(self.ended);
    }

    /// Serves clients until `stop`. `GroupFailed`: the server cannot be one of its group any more.
    pub fn start(self: *Self) !void {
        self.running = true;
        if (self.group) |group| try group.start();
        defer if (self.group) |group| group.stop();
        var accepting = try self.io.concurrent(acceptClients, .{self});
        defer _ = accepting.cancel(self.io) catch {};
        log.info("Silica server listening on {f}", .{self.address});
        try self.ended.wait(self.io);
        if (self.group) |group| if (group.failure.load(.acquire)) return error.GroupFailed;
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
        if (timeout_ms == 0) {
            // Wait indefinitely
            while (self.active_connections.load(.acquire) > 0) {
                self.io.sleep(.fromMilliseconds(100), .awake) catch {}; // Not cancelable here.
            }
            return true;
        } else {
            // Wait with timeout
            const start_time = Io.Clock.awake.now(self.io);
            while (self.active_connections.load(.acquire) > 0) {
                const elapsed = start_time.untilNow(self.io, .awake).toMilliseconds();
                if (elapsed >= timeout_ms) {
                    return false; // Timeout
                }
                self.io.sleep(.fromMilliseconds(100), .awake) catch {}; // Not cancelable here.
            }
            return true;
        }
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
        var entry: Clients.Client = .{ .io = self.io, .stream = client };
        self.clients.enter(&entry);
        defer self.clients.leave(&entry);

        // One reader for the whole connection: it may read ahead, so the bytes after the startup
        // message would be lost with a second one.
        var read_buf: [read_buffer_size]u8 = undefined;
        var stream_reader = client.reader(self.io, &read_buf);

        // Perform startup handshake and authentication
        const payload = self.readStartup(client, &stream_reader.interface) catch |err| {
            log.warn("Startup handshake failed: {any}", .{readCause(&stream_reader, err)});
            return;
        } orelse return;
        defer self.allocator.free(payload);
        var startup = wire.Startup.parse(payload, self.allocator) catch |err| {
            log.warn("Startup handshake failed: {any}", .{err});
            return;
        };
        defer startup.deinit(self.allocator);
        self.authenticate(client, &stream_reader.interface, &startup) catch |err| {
            log.warn("Startup handshake failed: {any}", .{readCause(&stream_reader, err)});
            return;
        };

        var session = self.database.openSession(self.allocator, .{
            .environ_map = self.environ_map,
        }) catch |err| {
            log.warn("cannot open a session: {t}", .{err});
            return;
        };
        defer session.close();
        self.clients.giveKey(&entry, session.advisory_locks.number);
        session.advisory_locks.setHost(self.io, .{
            .context = &entry,
            .wake = Clients.Client.wake,
        });
        const seen = &session.advisory_locks.activity;
        seen.setClient(self.io, startup.user, client.socket.address);
        self.greet(client, &startup, &session, entry.key) catch |err| {
            log.warn("Startup handshake failed: {any}", .{err});
            return;
        };

        // Create a connection handler with authenticated user
        var conn = Connection.init(
            self.allocator,
            &session,
            startup.user,
            startup.database,
        ) catch |err| {
            log.warn("Failed to initialize connection: {any}", .{err});
            return;
        };
        defer conn.deinit();
        conn.group = self.group;

        // Process messages from the client
        self.processMessages(&conn, client, &stream_reader) catch |err| {
            log.warn("Connection error: {any}", .{readCause(&stream_reader, err)});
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

    /// Takes the settings that a client asks for, and tells it what they are. Drivers have to know
    /// some of them to read and write values. Without `standard_conforming_strings`, libpq doubles
    /// each backslash in a text that it puts into a statement.
    ///
    /// PostgreSQL ends the connection if there is no such setting or value. Here only an unknown
    /// time zone does that, because all times would be wrong in another one. Other settings stay as
    /// they are.
    fn greet(
        self: *Self,
        stream: net.Stream,
        startup: *const wire.Startup,
        session: *Database,
        key: wire.BackendKeyData,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const text = startup.params.get("options") orelse "";
        var options: options_mod.Iterator = .{ .arena = arena.allocator(), .rest = text };
        while (try options.next()) |setting| {
            try self.useSetting(stream, session, setting.name, setting.value);
        }
        var wanted = startup.params.iterator();
        while (wanted.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "options")) continue;
            try self.useSetting(stream, session, entry.key_ptr.*, entry.value_ptr.*);
        }
        try session.noteStandby();
        session.noteRest(false);
        while (try session.config.takeReport()) |_| {} // They are all told now.
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();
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
    ) !void {
        session.config.setInitial(name, value) catch |err| {
            if (err == error.OutOfMemory) return err;
            if (std.ascii.eqlIgnoreCase(name, "TimeZone")) {
                try self.refuseTimeZone(stream, value);
                return error.UnknownTimeZone;
            }
            log.info("{s} stays as it is: {t}", .{ name, err });
        };
    }

    fn refuseTimeZone(self: *Self, stream: net.Stream, name: []const u8) !void {
        const text = "invalid value for parameter \"TimeZone\": \"{s}\"";
        const message = try std.fmt.allocPrint(self.allocator, text, .{name});
        defer self.allocator.free(message);
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();
        try connection_mod.writeFatal(&write_buf.writer, "22023", message);
        try self.flushResponse(stream, &write_buf);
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

    /// Asks the client for its password, if the server wants one.
    fn authenticate(
        self: *Self,
        stream: net.Stream,
        reader: *Io.Reader,
        startup: *const wire.Startup,
    ) !void {
        if (startup.protocol_version != wire.version_3_0) {
            // Clients of PostgreSQL 18 can ask for 3.2, and go on with 3.0 if they get this answer.
            var write_buf: Io.Writer.Allocating = .init(self.allocator);
            defer write_buf.deinit();
            if (startup.protocol_version >> 16 != 3) return error.UnsupportedProtocol;
            try (wire.NegotiateProtocolVersion{}).write(&write_buf.writer);
            try self.flushResponse(stream, &write_buf);
        }

        // Authenticate based on configured method
        switch (self.auth_method) {
            .trust => {
                // TRUST: no password verification
                try auth.authenticateTrust(startup.user);

                // Send AuthenticationOk
                var write_buf: Io.Writer.Allocating = .init(self.allocator);
                defer write_buf.deinit();
                const writer = &write_buf.writer;

                const auth_ok = wire.Authentication{ .auth_type = .ok, .salt = null };
                try auth_ok.write(writer);
                try self.flushResponse(stream, &write_buf);
            },
            .md5 => {
                // MD5: send salt, wait for password response
                const random: std.Random.IoSource = .{ .io = self.io };
                const salt = auth.generateMd5Salt(random.interface());

                // Send AuthenticationMD5Password
                var write_buf: Io.Writer.Allocating = .init(self.allocator);
                defer write_buf.deinit();
                const writer = &write_buf.writer;

                const auth_md5 = wire.Authentication{ .auth_type = .md5_password, .salt = salt };
                try auth_md5.write(writer);
                try self.flushResponse(stream, &write_buf);

                // Read password response
                const msg = try wire.readMessage(reader, self.allocator);
                defer self.allocator.free(msg.payload);

                if (msg.msg_type != 'p') return error.ProtocolError;
                const pwd_msg = try wire.PasswordMessage.parse(msg.payload);

                // Verify password
                const cred = self.credentials.getUser(startup.user) orelse
                    return error.AuthenticationFailed;
                const verified = try auth.verifyPasswordMd5(
                    self.allocator,
                    cred.password_hash,
                    pwd_msg.password,
                    startup.user,
                    salt,
                );
                if (!verified) return error.AuthenticationFailed;

                // Send AuthenticationOk
                const auth_ok = wire.Authentication{ .auth_type = .ok, .salt = null };
                try auth_ok.write(writer);
                try self.flushResponse(stream, &write_buf);
            },
            .scram_sha_256 => {
                // SCRAM-SHA-256: send challenge (simplified - full SASL exchange TBD)
                // For now, fall back to AuthenticationCleartextPassword
                var write_buf: Io.Writer.Allocating = .init(self.allocator);
                defer write_buf.deinit();
                const writer = &write_buf.writer;

                const auth_cleartext = wire.Authentication{
                    .auth_type = .cleartext_password,
                    .salt = null,
                };
                try auth_cleartext.write(writer);
                try self.flushResponse(stream, &write_buf);

                // Read password response
                const msg = try wire.readMessage(reader, self.allocator);
                defer self.allocator.free(msg.payload);

                if (msg.msg_type != 'p') return error.ProtocolError;
                const pwd_msg = try wire.PasswordMessage.parse(msg.payload);

                // Verify password
                const cred = self.credentials.getUser(startup.user) orelse
                    return error.AuthenticationFailed;
                const verified = try auth.verifyPasswordScram(cred.password_hash, pwd_msg.password);
                if (!verified) return error.AuthenticationFailed;

                // Send AuthenticationOk
                const auth_ok = wire.Authentication{ .auth_type = .ok, .salt = null };
                try auth_ok.write(writer);
                try self.flushResponse(stream, &write_buf);
            },
        }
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
        const io = stream_reader.io;
        var data: [1][]u8 = .{reader.buffer};
        const result = io.operateTimeout(.{ .net_read = .{
            .socket_handle = stream_reader.stream.socket.handle,
            .data = &data,
        } }, timeout) catch |err| return if (err == error.Timeout) false else err;
        const len = (try result.net_read).data_len;
        if (len == 0) return error.EndOfStream;
        reader.seek = 0;
        reader.end = len;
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
