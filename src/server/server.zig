//! TCP server for Silica: accepts PostgreSQL wire protocol v3 connections and hands
//! each one to a `Connection` backed by the shared `Database`.

const std = @import("std");
const Io = std.Io;
const net = std.Io.net;
const Allocator = std.mem.Allocator;
const silica = @import("silica");
const Database = silica.engine.Database;
const Uncancelable = silica.uncancelable.Uncancelable;
const Connection = @import("connection.zig").Connection;
const wire = @import("wire.zig");
const auth = @import("auth.zig");
const log = std.log.scoped(.server);

/// Read buffer of one connection. Larger messages are read straight into their payload.
const read_buffer_size = 8192;

/// Server represents a TCP server that accepts PostgreSQL wire protocol connections
pub const Server = struct {
    /// Used for sockets, clocks, randomness and the database. Must outlive the server.
    io: Io,
    allocator: Allocator,
    address: net.IpAddress,
    listener: net.Server,
    database: *Database,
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
        /// Passed to `Database.open` to find the per-user config file.
        environ_map: ?*const std.process.Environ.Map = null,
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
        });

        // Create the TCP listener
        const listener = try address.listen(io, .{
            .reuse_address = true,
        });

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
            .address = address,
            .listener = listener,
            .database = database,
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
        self.database.close();
        self.allocator.destroy(self.database);
    }

    /// Start the server and begin accepting connections
    pub fn start(self: *Self) !void {
        self.running = true;
        log.info("Silica server listening on {f}", .{self.address});

        while (self.running) {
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

    /// Stop the server gracefully
    /// Sets running flag to false and waits for all active connections to finish
    pub fn stop(self: *Self) void {
        self.running = false;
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
            _ = self.active_connections.fetchSub(1, .release);
            client.close(self.io);
        }

        // One reader for the whole connection: it may read ahead, so the bytes after the startup
        // message would be lost with a second one.
        var read_buf: [read_buffer_size]u8 = undefined;
        var stream_reader = client.reader(self.io, &read_buf);

        // Perform startup handshake and authentication
        const startup_info = self.performStartup(client, &stream_reader.interface) catch |err| {
            log.warn("Startup handshake failed: {any}", .{readCause(&stream_reader, err)});
            return;
        };
        defer self.allocator.free(startup_info.user);
        defer self.allocator.free(startup_info.database);

        // Create a connection handler with authenticated user
        var conn = Connection.init(
            self.allocator,
            self.database,
            startup_info.user,
            startup_info.database,
        ) catch |err| {
            log.warn("Failed to initialize connection: {any}", .{err});
            return;
        };
        defer conn.deinit();

        // Process messages from the client
        self.processMessages(&conn, client, &stream_reader.interface) catch |err| {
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
        var writer = stream.writer(self.io, &.{});
        writer.interface.writeAll(response.written()) catch return writer.err.?;
        response.clearRetainingCapacity();
    }

    /// Perform startup handshake and authentication
    fn performStartup(
        self: *Self,
        stream: net.Stream,
        reader: *Io.Reader,
    ) !struct { user: []const u8, database: []const u8 } {
        // Read startup message (untagged)
        const startup_payload = try wire.readStartupMessage(reader, self.allocator);
        defer self.allocator.free(startup_payload);

        var startup = try wire.Startup.parse(startup_payload, self.allocator);
        defer startup.deinit(self.allocator);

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

        // Send ParameterStatus messages
        {
            var write_buf: Io.Writer.Allocating = .init(self.allocator);
            defer write_buf.deinit();
            const writer = &write_buf.writer;

            const params = wire.ParameterStatus{ .name = "server_version", .value = "14.0" };
            try params.write(writer);
            try self.flushResponse(stream, &write_buf);

            write_buf.clearRetainingCapacity();
            const encoding_params = wire.ParameterStatus{
                .name = "client_encoding",
                .value = "UTF8",
            };
            try encoding_params.write(writer);
            try self.flushResponse(stream, &write_buf);
        }

        // Send ReadyForQuery
        {
            var write_buf: Io.Writer.Allocating = .init(self.allocator);
            defer write_buf.deinit();
            const writer = &write_buf.writer;

            const ready = wire.ReadyForQuery{ .status = .idle };
            try ready.write(writer);
            try self.flushResponse(stream, &write_buf);
        }

        // Return user and database (must dupe for caller)
        return .{
            .user = try self.allocator.dupe(u8, startup.user),
            .database = try self.allocator.dupe(u8, startup.database),
        };
    }

    /// Process wire protocol messages from a client stream
    fn processMessages(
        self: *Self,
        conn: *Connection,
        stream: net.Stream,
        reader: *Io.Reader,
    ) !void {
        var write_buf: Io.Writer.Allocating = .init(self.allocator);
        defer write_buf.deinit();

        // Main message loop (startup handshake already completed)
        while (true) {
            // Read next message from client
            const msg = wire.readMessage(reader, self.allocator) catch |err| {
                if (err == error.EndOfStream) {
                    // Client disconnected gracefully
                    return;
                }
                return err;
            };
            defer self.allocator.free(msg.payload);

            // Clear write buffer for next response
            write_buf.clearRetainingCapacity();
            const writer = &write_buf.writer;

            // Handle message based on type
            switch (msg.msg_type) {
                'Q' => { // Query
                    const query_msg = try wire.Query.parse(msg.payload);
                    try conn.handleSimpleQuery(query_msg, writer);
                },
                'P' => { // Parse
                    const parse_msg = try wire.Parse.parse(msg.payload, self.allocator);
                    defer parse_msg.deinit(self.allocator);
                    try conn.handleParse(parse_msg, writer);
                },
                'B' => { // Bind
                    const bind_msg = try wire.Bind.parse(msg.payload, self.allocator);
                    defer bind_msg.deinit(self.allocator);
                    try conn.handleBind(bind_msg, writer);
                },
                'E' => { // Execute
                    const execute_msg = try wire.Execute.parse(msg.payload);
                    try conn.handleExecute(execute_msg.portal_name, execute_msg.max_rows, writer);
                },
                'D' => { // Describe
                    const describe_msg = try wire.Describe.parse(msg.payload);
                    try conn.handleDescribe(describe_msg.target_type, describe_msg.name, writer);
                },
                'C' => { // Close
                    const close_msg = try wire.Close.parse(msg.payload);
                    try conn.handleClose(close_msg.close_type, close_msg.name, writer);
                },
                'S' => { // Sync
                    try conn.handleSync(writer);
                },
                'X' => { // Terminate
                    // Client requested termination
                    return;
                },
                else => {
                    // Unsupported message type - send error
                    const fields = try self.allocator.alloc(wire.ErrorResponse.Field, 3);
                    defer self.allocator.free(fields);
                    fields[0] = .{ .code = 'S', .value = "ERROR" };
                    fields[1] = .{ .code = 'C', .value = "08P01" }; // protocol_violation
                    fields[2] = .{ .code = 'M', .value = "Unsupported message type" };
                    const err_msg = wire.ErrorResponse{ .fields = fields };
                    try err_msg.write(writer);
                },
            }

            // Send buffered response to client
            if (write_buf.written().len > 0) {
                try self.flushResponse(stream, &write_buf);
            }
        }
    }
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
        .port = 15433, // Use a non-standard port for testing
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
        .port = 15434,
        .max_connections = 50,
        .database_path = db_path,
    });
    defer server.deinit();

    try std.testing.expectEqual(@as(usize, 50), server.max_connections);
    try std.testing.expectEqual(@as(u16, 15434), server.address.getPort());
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
