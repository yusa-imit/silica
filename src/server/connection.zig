//! Connection Handler for PostgreSQL Wire Protocol
//!
//! Implements the simple query protocol:
//!   Client sends Query message
//!   Server responds with:
//!     RowDescription (if query returns rows)
//!     DataRow* (zero or more data rows)
//!     CommandComplete
//!     ReadyForQuery
//!
//! Reference: https://www.postgresql.org/docs/current/protocol-flow.html#PROTOCOL-FLOW-SIMPLE-QUERY

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const wire = @import("wire.zig");
const silica = @import("silica");
const Database = silica.engine.Database;
const QueryResult = silica.engine.QueryResult;
const StatementIterator = silica.tokenizer.StatementIterator;
const Tokenizer = silica.tokenizer.Tokenizer;
const PreparedPlan = silica.engine.PreparedStatement;
const Value = silica.executor.Value;

const log = std.log.scoped(.connection);

/// Prepared statement information
const PreparedStatement = struct {
    query: []const u8,
    param_types: []const i32,
    allocator: Allocator,

    pub fn deinit(self: *PreparedStatement) void {
        self.allocator.free(self.query);
        self.allocator.free(self.param_types);
    }
};

/// Portal (bound prepared statement)
const Portal = struct {
    statement_name: []const u8,
    param_values: []const []const u8,
    allocator: Allocator,

    pub fn deinit(self: *Portal) void {
        self.allocator.free(self.statement_name);
        for (self.param_values) |val| {
            self.allocator.free(val);
        }
        self.allocator.free(self.param_values);
    }
};

/// Session state holds per-connection runtime parameters and settings
pub const SessionState = struct {
    /// Current user/role (empty for trust authentication)
    user: []const u8,
    /// Current database name
    database: []const u8,
    /// Schema search path (comma-separated, default "public")
    search_path: []const u8,
    /// Client encoding (default "UTF8")
    client_encoding: []const u8,
    /// Statement timeout in milliseconds (0 = disabled)
    statement_timeout: u32,
    /// Application name (for logging/monitoring)
    application_name: []const u8,
    allocator: Allocator,

    pub fn init(allocator: Allocator, user: []const u8, database: []const u8) !SessionState {
        return .{
            .user = try allocator.dupe(u8, user),
            .database = try allocator.dupe(u8, database),
            .search_path = try allocator.dupe(u8, "public"),
            .client_encoding = try allocator.dupe(u8, "UTF8"),
            .statement_timeout = 0,
            .application_name = try allocator.dupe(u8, "silica"),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SessionState) void {
        self.allocator.free(self.user);
        self.allocator.free(self.database);
        self.allocator.free(self.search_path);
        self.allocator.free(self.client_encoding);
        self.allocator.free(self.application_name);
    }

    /// Set a runtime parameter
    pub fn setParameter(self: *SessionState, name: []const u8, value: []const u8) !void {
        if (std.mem.eql(u8, name, "search_path")) {
            self.allocator.free(self.search_path);
            self.search_path = try self.allocator.dupe(u8, value);
        } else if (std.mem.eql(u8, name, "client_encoding")) {
            self.allocator.free(self.client_encoding);
            self.client_encoding = try self.allocator.dupe(u8, value);
        } else if (std.mem.eql(u8, name, "statement_timeout")) {
            self.statement_timeout = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, name, "application_name")) {
            self.allocator.free(self.application_name);
            self.application_name = try self.allocator.dupe(u8, value);
        }
        // Ignore unknown parameters for now
    }

    /// Get a runtime parameter
    pub fn getParameter(self: *const SessionState, name: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, "search_path")) {
            return self.search_path;
        } else if (std.mem.eql(u8, name, "client_encoding")) {
            return self.client_encoding;
        } else if (std.mem.eql(u8, name, "application_name")) {
            return self.application_name;
        }
        return null;
    }
};

/// Connection state
pub const Connection = struct {
    allocator: Allocator,
    db: *Database,
    /// See `endStatement`. If this is not `idle`, the open transaction of `db` is the one of this
    /// connection.
    transaction_status: wire.TransactionStatus,
    /// How long a statement waits for the transaction of another connection to end.
    transaction_wait_ms: u32 = 5000,
    prepared_statements: std.StringHashMapUnmanaged(PreparedStatement),
    portals: std.StringHashMapUnmanaged(Portal),
    session: SessionState,

    pub fn init(
        allocator: Allocator,
        db: *Database,
        user: []const u8,
        database: []const u8,
    ) !Connection {
        return .{
            .allocator = allocator,
            .db = db,
            .transaction_status = .idle,
            .prepared_statements = .{},
            .portals = .{},
            .session = try SessionState.init(allocator, user, database),
        };
    }

    pub fn deinit(self: *Connection) void {
        self.rollBackOpenTransaction();

        // Clean up prepared statements (keys are owned copies made in handleParse)
        var stmt_iter = self.prepared_statements.iterator();
        while (stmt_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit();
        }
        self.prepared_statements.deinit(self.allocator);

        // Clean up portals (keys are owned copies made in handleBind)
        var portal_iter = self.portals.iterator();
        while (portal_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit();
        }
        self.portals.deinit(self.allocator);

        // Clean up session state
        self.session.deinit();
    }

    /// Take the database for one statement. Its rows are read from the buffer pool that all
    /// connections share, so the caller holds the database until the result is closed.
    ///
    /// The connections also share the only transaction that a `Database` can have. While another
    /// one has it, a statement of this one would become a part of it: it would report success, and
    /// go away if the other client rolls back or disconnects. So it waits.
    fn beginStatement(self: *Connection) !Database.Exclusive {
        const io = self.db.io;
        const start = Io.Clock.awake.now(io);
        while (true) {
            const db = self.db.acquire();
            if (self.transaction_status != .idle or self.db.current_txn == null) return db;
            db.release();
            const waited_ms = start.untilNow(io, .awake).toMilliseconds();
            if (waited_ms >= self.transaction_wait_ms) return error.TransactionInProgress;
            try io.sleep(.fromMilliseconds(1), .awake);
        }
    }

    /// Note whether the statement has begun or ended a transaction. Call it before the client gets
    /// the answer, which tells it too.
    fn endStatement(self: *Connection) void {
        self.transaction_status = if (self.db.current_txn == null)
            .idle
        else if (self.db.isTransactionFailed())
            .failed_transaction
        else
            .in_transaction;
    }

    /// The client is gone, so nobody can commit its transaction any more.
    fn rollBackOpenTransaction(self: *Connection) void {
        if (self.transaction_status == .idle) return;
        const db = self.db.acquire();
        defer db.release();
        var result = db.execSQL("ROLLBACK") catch |err| {
            log.warn("cannot roll back the transaction of a closed connection: {t}", .{err});
            return;
        };
        result.close(self.allocator);
    }

    /// Handle simple query protocol
    /// Reads a Query message, executes its statements, and writes the response
    ///
    /// Several statements in one message are one transaction, as in PostgreSQL: the first one that
    /// fails undoes the others. A message that begins or ends a transaction itself is left alone.
    ///
    /// `writer` must collect the response in memory. The database is held while rows are
    /// written to it, so a socket would make every connection wait for the slowest client.
    pub fn handleSimpleQuery(
        self: *Connection,
        query_msg: wire.Query,
        writer: anytype,
    ) !void {
        const is_block = self.transaction_status == .idle and isTransactionBlock(query_msg.query);
        self.runSimpleQuery(query_msg.query, is_block, writer) catch |err| {
            if (is_block) {
                self.rollBackOpenTransaction();
                self.endStatement();
            }
            return self.sendError(writer, err);
        };

        // Send ReadyForQuery
        const ready = wire.ReadyForQuery{ .status = self.transaction_status };
        try ready.write(writer);
    }

    /// Whether the text has more than one statement and none that begins or ends a transaction.
    fn isTransactionBlock(query: []const u8) bool {
        var statements = StatementIterator.init(query);
        var count: usize = 0;
        while (statements.next() orelse statements.last()) |statement| {
            var tokenizer = Tokenizer.init(statement);
            switch (tokenizer.next().type) {
                .kw_begin, .kw_commit, .kw_rollback, .kw_savepoint, .kw_release => return false,
                else => count += 1,
            }
        }
        return count > 1;
    }

    /// Run the statements of a simple query up to the first one that fails.
    fn runSimpleQuery(
        self: *Connection,
        query: []const u8,
        is_block: bool,
        writer: anytype,
    ) !void {
        if (is_block) try self.runWithoutAnswer("BEGIN");
        var statements = StatementIterator.init(query);
        var count: usize = 0;
        while (statements.next() orelse statements.last()) |statement| {
            try self.runSimpleStatement(statement, writer);
            count += 1;
        }
        if (is_block) try self.runWithoutAnswer("COMMIT");
        if (count == 0) try (wire.EmptyQueryResponse{}).write(writer);
    }

    fn runWithoutAnswer(self: *Connection, statement: []const u8) !void {
        const db = try self.beginStatement();
        defer db.release();
        const outcome = db.execSQL(statement);
        self.endStatement();
        var result = try outcome;
        result.close(self.allocator);
    }

    /// Execute one statement and write its rows and CommandComplete.
    fn runSimpleStatement(self: *Connection, statement: []const u8, writer: anytype) !void {
        const db = try self.beginStatement();
        defer db.release();

        // Execute query
        const outcome = db.execSQL(statement);
        self.endStatement();
        var result = try outcome;
        defer result.close(self.allocator);

        // Determine if query returns rows
        if (result.rows) |rows_iter| {
            // Get first row to determine columns
            if (try rows_iter.next()) |first_row_val| {
                var first_row = first_row_val;
                defer first_row.deinit();

                // Send RowDescription
                try self.sendRowDescription(writer, first_row.columns, first_row.values);

                // Send first DataRow
                try self.sendDataRow(writer, first_row, first_row.columns);

                // Send remaining DataRows
                while (try rows_iter.next()) |row_val| {
                    var row = row_val;
                    defer row.deinit();
                    try self.sendDataRow(writer, row, row.columns);
                }
            }
        }

        // Send CommandComplete
        const tag = try self.getCommandTag(&result);
        const cmd_complete = wire.CommandComplete{ .tag = tag };
        try cmd_complete.write(writer);
    }

    /// Handle Parse message (extended query protocol)
    pub fn handleParse(
        self: *Connection,
        parse_msg: wire.Parse,
        writer: anytype,
    ) !void {
        // Store prepared statement
        const stmt_name = if (parse_msg.statement_name.len == 0)
            "" // Unnamed statement
        else
            parse_msg.statement_name;

        // Check if statement already exists
        if (self.prepared_statements.fetchRemove(stmt_name)) |kv| {
            // Replace existing statement — free both the owned key and the value
            self.allocator.free(kv.key);
            var old = kv.value;
            old.deinit();
        }

        // Create new prepared statement
        const query_copy = try self.allocator.dupe(u8, parse_msg.query);
        errdefer self.allocator.free(query_copy);

        const param_types_copy = try self.allocator.dupe(i32, parse_msg.param_types);
        errdefer self.allocator.free(param_types_copy);

        const stmt = PreparedStatement{
            .query = query_copy,
            .param_types = param_types_copy,
            .allocator = self.allocator,
        };

        const stmt_name_copy = try self.allocator.dupe(u8, stmt_name);
        errdefer self.allocator.free(stmt_name_copy);

        try self.prepared_statements.put(self.allocator, stmt_name_copy, stmt);

        // Send ParseComplete
        try writer.writeByte(@backingInt(wire.BackendMessageType.parse_complete));
        try writer.writeInt(i32, 4, .big); // length (just the length field itself)
    }

    /// Handle Bind message (extended query protocol)
    pub fn handleBind(
        self: *Connection,
        bind_msg: wire.Bind,
        writer: anytype,
    ) !void {
        // Verify statement exists
        const stmt = self.prepared_statements.get(bind_msg.statement_name) orelse {
            try self.sendError(writer, error.StatementNotFound);
            return;
        };

        // Verify parameter count matches
        if (bind_msg.param_values.len != stmt.param_types.len) {
            try self.sendError(writer, error.ParameterCountMismatch);
            return;
        }

        // Create portal
        const portal_name = if (bind_msg.portal_name.len == 0)
            "" // Unnamed portal
        else
            bind_msg.portal_name;

        // Check if portal already exists
        if (self.portals.fetchRemove(portal_name)) |kv| {
            self.allocator.free(kv.key);
            var old = kv.value;
            old.deinit();
        }

        // Copy statement name
        const stmt_name_copy = try self.allocator.dupe(u8, bind_msg.statement_name);
        errdefer self.allocator.free(stmt_name_copy);

        // Copy parameter values
        const param_values_copy = try self.allocator.alloc([]const u8, bind_msg.param_values.len);
        errdefer self.allocator.free(param_values_copy);

        for (bind_msg.param_values, 0..) |val, i| {
            param_values_copy[i] = try self.allocator.dupe(u8, val);
        }

        const portal = Portal{
            .statement_name = stmt_name_copy,
            .param_values = param_values_copy,
            .allocator = self.allocator,
        };

        const portal_name_copy = try self.allocator.dupe(u8, portal_name);
        errdefer self.allocator.free(portal_name_copy);

        try self.portals.put(self.allocator, portal_name_copy, portal);

        // Send BindComplete
        try writer.writeByte(@backingInt(wire.BackendMessageType.bind_complete));
        try writer.writeInt(i32, 4, .big);
    }

    /// Handle Execute message (extended query protocol)
    /// `writer` must collect the response in memory; see `handleSimpleQuery`.
    pub fn handleExecute(
        self: *Connection,
        portal_name: []const u8,
        max_rows: i32,
        writer: anytype,
    ) !void {
        // Get portal
        const portal = self.portals.get(portal_name) orelse {
            try self.sendError(writer, error.PortalNotFound);
            return;
        };

        // Get prepared statement
        const stmt = self.prepared_statements.get(portal.statement_name) orelse {
            try self.sendError(writer, error.StatementNotFound);
            return;
        };

        const db = self.beginStatement() catch |err| return self.sendError(writer, err);
        defer db.release();

        // The plan of the statement has to outlive the result: reading rows evaluates its WHERE.
        var prepared_stmt: ?PreparedPlan = null;
        defer if (prepared_stmt) |*prepared| prepared.close();

        // Execute query with parameter substitution
        const outcome = blk: {
            // If no parameters, use simple execSQL
            if (portal.param_values.len == 0) break :blk db.execSQL(stmt.query);

            // Otherwise, use prepare/bind/execute for parameter substitution
            prepared_stmt = db.prepare(self.allocator, stmt.query) catch |err| {
                try self.sendError(writer, err);
                return;
            };

            // Bind parameters from portal
            for (portal.param_values, 0..) |param_text, i| {
                // Parse parameter value from text format
                // For now, support simple types: integers, strings, null
                const value = if (std.mem.eql(u8, param_text, "null"))
                    Value{ .null_value = {} }
                else if (std.fmt.parseInt(i64, param_text, 10)) |int_val|
                    Value{ .integer = int_val }
                else |_|
                    Value{ .text = param_text };

                prepared_stmt.?.bind(i, value) catch |err| {
                    try self.sendError(writer, err);
                    return;
                };
            }

            // Execute prepared statement
            break :blk db.execute(&prepared_stmt.?);
        };
        self.endStatement();
        var result = outcome catch |err| return self.sendError(writer, err);
        defer result.close(self.allocator);

        // Send results with row limit
        // max_rows = 0 means return all rows
        // max_rows > 0 means return at most max_rows rows
        const limit: usize = if (max_rows <= 0) std.math.maxInt(usize) else @intCast(max_rows);
        var rows_sent: usize = 0;

        if (result.rows) |rows_iter| {
            // Get first row to determine columns
            const maybe_first = try rows_iter.next();
            if (maybe_first) |first_row_val| {
                var first_row = first_row_val;
                defer first_row.deinit();

                // Send RowDescription
                try self.sendRowDescription(writer, first_row.columns, first_row.values);

                // Send first DataRow
                try self.sendDataRow(writer, first_row, first_row.columns);
                rows_sent += 1;

                // Send remaining DataRows up to limit
                while (rows_sent < limit) {
                    var row = (try rows_iter.next()) orelse break;
                    defer row.deinit();
                    try self.sendDataRow(writer, row, row.columns);
                    rows_sent += 1;
                }
            }
        }

        // Send CommandComplete
        const tag = try self.getCommandTag(&result);
        const cmd_complete = wire.CommandComplete{ .tag = tag };
        try cmd_complete.write(writer);
    }

    /// Handle Close message (extended query protocol)
    pub fn handleClose(
        self: *Connection,
        close_type: u8, // 'S' for statement, 'P' for portal
        name: []const u8,
        writer: anytype,
    ) !void {
        if (close_type == 'S') {
            // Close prepared statement
            if (self.prepared_statements.fetchRemove(name)) |kv| {
                self.allocator.free(kv.key);
                var stmt = kv.value;
                stmt.deinit();
            }
        } else if (close_type == 'P') {
            // Close portal
            if (self.portals.fetchRemove(name)) |kv| {
                self.allocator.free(kv.key);
                var portal = kv.value;
                portal.deinit();
            }
        }

        // Send CloseComplete
        try writer.writeByte(@backingInt(wire.BackendMessageType.close_complete));
        try writer.writeInt(i32, 4, .big);
    }

    /// Handle Describe message (extended query protocol)
    pub fn handleDescribe(
        self: *Connection,
        describe_type: u8, // 'S' for statement, 'P' for portal
        name: []const u8,
        writer: anytype,
    ) !void {
        if (describe_type == 'S') {
            // Describe prepared statement
            const stmt = self.prepared_statements.get(name) orelse {
                try self.sendError(writer, error.StatementNotFound);
                return;
            };

            const param_desc = wire.ParameterDescription{ .param_types = stmt.param_types };
            try param_desc.write(writer);

            try self.sendDescribeSchema(writer, stmt.query);
        } else if (describe_type == 'P') {
            // Describe portal
            const portal = self.portals.get(name) orelse {
                try self.sendError(writer, error.PortalNotFound);
                return;
            };
            const stmt = self.prepared_statements.get(portal.statement_name) orelse {
                try self.sendError(writer, error.StatementNotFound);
                return;
            };

            // Portal Describe does NOT send ParameterDescription.
            try self.sendDescribeSchema(writer, stmt.query);
        } else {
            try self.sendError(writer, error.InvalidMessage);
        }
    }

    /// Parse and plan `query`, then send RowDescription (if it yields rows) or NoData.
    /// Parse/plan failures fall back to NoData — Describe must not error out a valid
    /// prepared statement just because static schema derivation couldn't complete.
    fn sendDescribeSchema(self: *Connection, writer: anytype, query: []const u8) !void {
        var arena = silica.ast.AstArena.init(self.allocator);
        defer arena.deinit();

        var p = silica.parser.Parser.init(self.allocator, query, &arena) catch {
            try (wire.NoData{}).write(writer);
            return;
        };
        defer p.deinit();

        const parsed = p.parseStatement() catch null;
        const stmt = parsed orelse {
            try (wire.NoData{}).write(writer);
            return;
        };

        // The planner reads the catalog through the shared buffer pool.
        const db = self.db.acquire();
        defer db.release();

        var planner = silica.planner.Planner.init(&arena, db.schemaProvider());
        const plan = planner.plan(stmt) catch {
            try (wire.NoData{}).write(writer);
            return;
        };

        const output_schema = silica.planner.deriveOutputSchema(
            &plan,
            db.schemaProvider(),
            self.allocator,
        ) catch {
            try (wire.NoData{}).write(writer);
            return;
        };
        defer self.allocator.free(output_schema.fields);

        if (!output_schema.returns_rows) {
            try (wire.NoData{}).write(writer);
            return;
        }

        const fields =
            try self.allocator.alloc(wire.RowDescription.Field, output_schema.fields.len);
        defer self.allocator.free(fields);

        for (output_schema.fields, 0..) |field, i| {
            fields[i] = .{
                .name = field.name,
                .table_oid = 0, // Not implemented yet
                .column_attr_number = @intCast(i + 1),
                .type_oid = field.type_oid,
                .type_size = typeSizeForOid(field.type_oid),
                .type_modifier = -1,
                .format_code = 0, // text format
            };
        }

        const row_desc = wire.RowDescription{ .fields = fields };
        try row_desc.write(writer, self.allocator);
    }

    /// Handle Sync message (extended query protocol)
    pub fn handleSync(self: *Connection, writer: anytype) !void {
        // Send ReadyForQuery
        const ready = wire.ReadyForQuery{ .status = self.transaction_status };
        try ready.write(writer);
    }

    /// Map a runtime Value to its PostgreSQL wire-protocol type OID.
    fn typeOidForValue(self: *Connection, value: Value) i32 {
        _ = self;
        return switch (value) {
            .integer => 20, // INT8
            .real => 701, // FLOAT8
            .text => 25, // TEXT
            .blob => 17, // BYTEA
            .boolean => 16, // BOOL
            .date => 1082, // DATE
            .time => 1083, // TIME
            .timestamp => 1114, // TIMESTAMP
            .interval => 1186, // INTERVAL
            .numeric => 1700, // NUMERIC
            .uuid => 2950, // UUID
            .array => 2277, // ANYARRAY
            .tsvector => 3614, // TSVECTOR
            .tsquery => 3615, // TSQUERY
            .null_value => 25, // default to TEXT for NULL
        };
    }

    /// Map a runtime Value to its PostgreSQL wire-protocol type size (-1 = variable length).
    fn typeSizeForValue(self: *Connection, value: Value) i16 {
        _ = self;
        return switch (value) {
            .integer => 8,
            .real => 8,
            .text => -1,
            .blob => -1,
            .boolean => 1,
            .date => 4,
            .time => 8,
            .timestamp => 8,
            .interval => 16,
            .numeric => -1,
            .uuid => 16,
            .array => -1,
            .tsvector => -1,
            .tsquery => -1,
            .null_value => -1,
        };
    }

    /// Map a PostgreSQL type OID to its wire-protocol type size (-1 = variable length).
    /// Mirrors `typeSizeForValue` but keyed by OID for static (Describe-time) schemas.
    fn typeSizeForOid(oid: i32) i16 {
        return switch (oid) {
            20 => 8, // INT8
            23 => 4, // INT4
            701 => 8, // FLOAT8
            16 => 1, // BOOL
            1082 => 4, // DATE
            1083 => 8, // TIME
            1114 => 8, // TIMESTAMP
            1186 => 16, // INTERVAL
            2950 => 16, // UUID
            else => -1, // TEXT, NUMERIC, BYTEA, arrays, JSON(B), tsvector/tsquery, etc.
        };
    }

    /// Send RowDescription message
    fn sendRowDescription(
        self: *Connection,
        writer: anytype,
        columns: []const []const u8,
        values: []const Value,
    ) !void {
        const fields = try self.allocator.alloc(wire.RowDescription.Field, columns.len);
        defer self.allocator.free(fields);

        for (columns, 0..) |col_name, i| {
            const value = values[i];
            fields[i] = .{
                .name = col_name,
                .table_oid = 0, // Not implemented yet
                .column_attr_number = @intCast(i + 1),
                .type_oid = self.typeOidForValue(value),
                .type_size = self.typeSizeForValue(value),
                .type_modifier = -1,
                .format_code = 0, // text format
            };
        }

        const row_desc = wire.RowDescription{ .fields = fields };
        try row_desc.write(writer, self.allocator);
    }

    /// Send DataRow message
    fn sendDataRow(
        self: *Connection,
        writer: anytype,
        row: silica.executor.Row,
        columns: []const []const u8,
    ) !void {
        const col_values = try self.allocator.alloc([]const u8, columns.len);
        defer {
            for (col_values) |val| {
                self.allocator.free(val);
            }
            self.allocator.free(col_values);
        }

        // Convert each column value to text
        for (row.values, 0..) |value, i| {
            col_values[i] = try self.valueToText(value);
        }

        const data_row = wire.DataRow{ .columns = col_values };
        try data_row.write(writer);
    }

    /// Send ErrorResponse message
    fn sendError(self: *Connection, writer: anytype, err: anyerror) !void {
        const fields = try self.allocator.alloc(wire.ErrorResponse.Field, 3);
        defer self.allocator.free(fields);

        fields[0] = .{ .code = 'S', .value = "ERROR" };
        fields[1] = .{ .code = 'C', .value = try self.getSQLState(err) };
        fields[2] = .{ .code = 'M', .value = try self.getErrorMessage(err) };

        const err_resp = wire.ErrorResponse{ .fields = fields };
        try err_resp.write(writer);

        // Send ReadyForQuery after error
        const ready = wire.ReadyForQuery{ .status = self.transaction_status };
        try ready.write(writer);
    }

    /// Convert Value to text representation
    fn valueToText(self: *Connection, value: Value) ![]const u8 {
        var buf: std.Io.Writer.Allocating = .init(self.allocator);
        errdefer buf.deinit();

        const writer = &buf.writer;

        switch (value) {
            .null_value => return try self.allocator.dupe(u8, "NULL"),
            .integer => |i| try writer.print("{d}", .{i}),
            .real => |r| try writer.print("{d}", .{r}),
            .text => |t| return try self.allocator.dupe(u8, t),
            .blob => |b| {
                // Return hex-encoded blob
                for (b) |byte| {
                    try writer.print("{x:0>2}", .{byte});
                }
            },
            .boolean => |b| try writer.print("{}", .{b}),
            .date => |d| try writer.print("{d}", .{d}),
            .time => |t| try writer.print("{d}", .{t}),
            .timestamp => |ts| try writer.print("{d}", .{ts}),
            .interval => |iv| {
                // Format: "P<months>M<days>DT<seconds>S" or simplified
                try writer.print(
                    "{d} months {d} days {d} micros",
                    .{ iv.months, iv.days, iv.micros },
                );
            },
            .numeric => |n| {
                // Format numeric value
                const scale = n.scale;
                const abs_val = if (n.value < 0) -n.value else n.value;
                const integer_part = @divTrunc(abs_val, std.math.pow(i128, 10, @intCast(scale)));
                const fractional_part = @mod(abs_val, std.math.pow(i128, 10, @intCast(scale)));

                if (n.value < 0) try writer.writeByte('-');
                try writer.print("{d}", .{integer_part});
                if (scale > 0) {
                    try writer.writeByte('.');
                    try writer.print("{d:0>[1]}", .{ fractional_part, scale });
                }
            },
            .uuid => |u| {
                // Format: "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
                try writer.print(
                    "{x:0>2}{x:0>2}{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-" ++
                        "{x:0>2}{x:0>2}-{x:0>2}{x:0>2}{x:0>2}{x:0>2}{x:0>2}{x:0>2}",
                    .{
                        u[0], u[1], u[2],  u[3],  u[4],  u[5],  u[6],  u[7],
                        u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15],
                    },
                );
            },
            .tsvector, .tsquery => |t| return try self.allocator.dupe(u8, t),
            .array => |arr| {
                // Format as PostgreSQL array: {val1,val2,val3}
                try writer.writeByte('{');
                for (arr, 0..) |elem, i| {
                    if (i > 0) try writer.writeByte(',');
                    const elem_text = try self.valueToText(elem);
                    defer self.allocator.free(elem_text);
                    try writer.writeAll(elem_text);
                }
                try writer.writeByte('}');
            },
        }

        return try buf.toOwnedSlice();
    }

    /// Get command tag for CommandComplete message
    fn getCommandTag(self: *Connection, result: *QueryResult) ![]const u8 {
        _ = self;
        if (result.rows_affected > 0) {
            // For INSERT/UPDATE/DELETE, include row count
            // For now, just return a generic tag
            return "SELECT"; // Placeholder
        }
        return "OK";
    }

    /// Map error to SQLSTATE code
    fn getSQLState(self: *Connection, err: anyerror) ![]const u8 {
        _ = self;
        return switch (err) {
            error.ParseError => "42601", // syntax_error
            error.TableNotFound => "42P01", // undefined_table
            error.ColumnNotFound => "42703", // undefined_column
            error.DivisionByZero => "22012", // division_by_zero
            error.OutOfMemory => "53200", // out_of_memory
            error.StatementNotFound => "26000", // invalid_sql_statement_name
            error.PortalNotFound => "34000", // invalid_cursor_name
            error.ParameterCountMismatch => "07001", // wrong_number_of_parameters
            error.DuplicateKey => "23505", // unique_violation
            error.TableAlreadyExists => "42P07", // duplicate_table
            error.SerializationFailure => "40001", // serialization_failure
            error.DeadlockDetected => "40P01", // deadlock_detected
            error.TransactionInProgress => "55P03", // lock_not_available
            else => "XX000", // internal_error
        };
    }

    /// Get human-readable error message
    fn getErrorMessage(self: *Connection, err: anyerror) ![]const u8 {
        _ = self;
        return switch (err) {
            error.ParseError => "syntax error",
            error.TableNotFound => "table does not exist",
            error.ColumnNotFound => "column does not exist",
            error.DivisionByZero => "division by zero",
            error.OutOfMemory => "out of memory",
            error.StatementNotFound => "prepared statement does not exist",
            error.PortalNotFound => "portal does not exist",
            error.ParameterCountMismatch => "wrong number of parameters",
            error.TransactionInProgress => "another connection is in a transaction",
            else => "internal error",
        };
    }
};

// ── Tests ────────────────────────────

test "Connection init/deinit" {
    const allocator = std.testing.allocator;

    // Create temporary database
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_connection.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "testuser", "testdb");
    defer conn.deinit();

    try std.testing.expectEqual(wire.TransactionStatus.idle, conn.transaction_status);
    try std.testing.expectEqualStrings("testuser", conn.session.user);
    try std.testing.expectEqualStrings("testdb", conn.session.database);
    try std.testing.expectEqualStrings("public", conn.session.search_path);
}

test "valueToText - integer" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_int.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value{ .integer = 42 };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("42", text);
}

test "valueToText - text" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_text.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value{ .text = "hello" };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("hello", text);
}

test "valueToText - null" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_null.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value.null_value;
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("NULL", text);
}

test "getSQLState - error mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_sqlstate.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const sqlstate = try conn.getSQLState(error.TableNotFound);
    try std.testing.expectEqualStrings("42P01", sqlstate);
}

test "getCommandTag - OK" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_cmdtag.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    var result = try db.execSQL("CREATE TABLE test (id INTEGER)");
    defer result.close(allocator);

    const tag = try conn.getCommandTag(&result);
    try std.testing.expectEqualStrings("OK", tag);
}

test "handleParse - store prepared statement" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_parse.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create Parse message
    const param_types = [_]i32{23}; // INT4
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT $1",
        .param_types = &param_types,
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleParse(parse_msg, &buf.writer);

    // Verify ParseComplete was sent
    try std.testing.expectEqual(@as(u8, '1'), buf.written()[0]);

    // Verify statement was stored
    const stmt = conn.prepared_statements.get("stmt1").?;
    try std.testing.expectEqualStrings("SELECT $1", stmt.query);
    try std.testing.expectEqual(@as(usize, 1), stmt.param_types.len);
    try std.testing.expectEqual(@as(i32, 23), stmt.param_types[0]);
}

test "handleBind - create portal" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_bind.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // First, create a prepared statement
    const param_types = [_]i32{23};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT 42",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Now bind it
    const param_values = [_][]const u8{"42"};
    const result_formats = [_]i16{0};
    const param_formats = [_]i16{0};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();

    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Verify BindComplete was sent
    try std.testing.expectEqual(@as(u8, '2'), bind_buf.written()[0]);

    // Verify portal was stored
    const portal = conn.portals.get("portal1").?;
    try std.testing.expectEqualStrings("stmt1", portal.statement_name);
    try std.testing.expectEqual(@as(usize, 1), portal.param_values.len);
    try std.testing.expectEqualStrings("42", portal.param_values[0]);
}

test "handleClose - statement" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_close_stmt.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT 1",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Verify statement exists
    try std.testing.expect(conn.prepared_statements.contains("stmt1"));

    // Close the statement
    var close_buf: std.Io.Writer.Allocating = .init(allocator);
    defer close_buf.deinit();
    try conn.handleClose('S', "stmt1", &close_buf.writer);

    // Verify CloseComplete was sent
    try std.testing.expectEqual(@as(u8, '3'), close_buf.written()[0]);

    // Verify statement was removed
    try std.testing.expect(!conn.prepared_statements.contains("stmt1"));
}

test "handleSync - send ReadyForQuery" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_sync.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleSync(&buf.writer);

    // Verify ReadyForQuery was sent
    try std.testing.expectEqual(@as(u8, 'Z'), buf.written()[0]);
}

test "valueToText - real" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_real.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value{ .real = 3.14 };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("3.14", text);
}

test "valueToText - boolean true" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_bool_true.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value{ .boolean = true };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("true", text);
}

test "valueToText - boolean false" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_bool_false.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value{ .boolean = false };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("false", text);
}

test "valueToText - blob hex encoding" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_blob.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const blob_data = [_]u8{ 0xDE, 0xAD, 0xBE, 0xEF };
    const value = Value{ .blob = &blob_data };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("deadbeef", text);
}

test "valueToText - uuid formatting" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_uuid.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const uuid: [16]u8 = .{
        0x12,
        0x34,
        0x56,
        0x78,
        0x9A,
        0xBC,
        0xDE,
        0xF0,
        0x11,
        0x22,
        0x33,
        0x44,
        0x55,
        0x66,
        0x77,
        0x88,
    };
    const value = Value{ .uuid = uuid };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("12345678-9abc-def0-1122-334455667788", text);
}

test "valueToText - json passthrough" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_json.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const value = Value{ .text = "{\"key\":\"value\"}" };
    const text = try conn.valueToText(value);
    defer allocator.free(text);

    try std.testing.expectEqualStrings("{\"key\":\"value\"}", text);
}

test "handleParse - replace existing statement" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_parse_replace.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create first statement
    const param_types1 = [_]i32{23};
    const parse_msg1 = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT $1",
        .param_types = &param_types1,
    };

    var buf1: std.Io.Writer.Allocating = .init(allocator);
    defer buf1.deinit();
    try conn.handleParse(parse_msg1, &buf1.writer);

    // Replace with second statement
    const param_types2 = [_]i32{ 23, 25 };
    const parse_msg2 = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT $1, $2",
        .param_types = &param_types2,
    };

    var buf2: std.Io.Writer.Allocating = .init(allocator);
    defer buf2.deinit();
    try conn.handleParse(parse_msg2, &buf2.writer);

    // Verify new statement replaced old one
    const stmt = conn.prepared_statements.get("stmt1").?;
    try std.testing.expectEqualStrings("SELECT $1, $2", stmt.query);
    try std.testing.expectEqual(@as(usize, 2), stmt.param_types.len);
}

test "handleParse - unnamed statement" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_parse_unnamed.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create unnamed statement (empty name)
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "",
        .query = "SELECT 1",
        .param_types = &param_types,
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();
    try conn.handleParse(parse_msg, &buf.writer);

    // Verify unnamed statement was stored with empty key
    const stmt = conn.prepared_statements.get("").?;
    try std.testing.expectEqualStrings("SELECT 1", stmt.query);
}

test "handleBind - parameter count mismatch" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_bind_mismatch.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement expecting 2 parameters
    const param_types = [_]i32{ 23, 25 };
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT $1, $2",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Try to bind with only 1 parameter
    const param_values = [_][]const u8{"42"};
    const result_formats = [_]i16{0};
    const param_formats = [_]i16{0};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();

    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Verify ErrorResponse was sent (message type 'E')
    try std.testing.expectEqual(@as(u8, 'E'), bind_buf.written()[0]);
}

test "handleBind - statement not found" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_bind_notfound.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Try to bind to non-existent statement
    const param_values = [_][]const u8{};
    const result_formats = [_]i16{};
    const param_formats = [_]i16{};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "nonexistent",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleBind(bind_msg, &buf.writer);

    // Verify ErrorResponse was sent
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
}

test "handleBind - unnamed portal" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_bind_unnamed.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT 1",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Bind with unnamed portal (empty name)
    const param_values = [_][]const u8{};
    const result_formats = [_]i16{};
    const param_formats = [_]i16{};
    const bind_msg = wire.Bind{
        .portal_name = "",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();

    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Verify unnamed portal was created
    const portal = conn.portals.get("").?;
    try std.testing.expectEqualStrings("stmt1", portal.statement_name);
}

test "handleClose - portal" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_close_portal.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement and portal
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT 1",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    const param_values = [_][]const u8{};
    const result_formats = [_]i16{};
    const param_formats = [_]i16{};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();
    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Verify portal exists
    try std.testing.expect(conn.portals.contains("portal1"));

    // Close the portal
    var close_buf: std.Io.Writer.Allocating = .init(allocator);
    defer close_buf.deinit();
    try conn.handleClose('P', "portal1", &close_buf.writer);

    // Verify CloseComplete was sent
    try std.testing.expectEqual(@as(u8, '3'), close_buf.written()[0]);

    // Verify portal was removed
    try std.testing.expect(!conn.portals.contains("portal1"));
}

test "handleClose - nonexistent statement (no error)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_close_noexist.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Close non-existent statement (should succeed silently)
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();
    try conn.handleClose('S', "nonexistent", &buf.writer);

    // Verify CloseComplete was sent
    try std.testing.expectEqual(@as(u8, '3'), buf.written()[0]);
}

test "getSQLState - various errors" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_sqlstate_all.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    try std.testing.expectEqualStrings("42601", try conn.getSQLState(error.ParseError));
    try std.testing.expectEqualStrings("42703", try conn.getSQLState(error.ColumnNotFound));
    try std.testing.expectEqualStrings("22012", try conn.getSQLState(error.DivisionByZero));
    try std.testing.expectEqualStrings("53200", try conn.getSQLState(error.OutOfMemory));
    try std.testing.expectEqualStrings("26000", try conn.getSQLState(error.StatementNotFound));
    try std.testing.expectEqualStrings("34000", try conn.getSQLState(error.PortalNotFound));
    try std.testing.expectEqualStrings("07001", try conn.getSQLState(error.ParameterCountMismatch));
    try std.testing.expectEqualStrings("XX000", try conn.getSQLState(error.UnexpectedError));
}

test "SessionState - init with defaults" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "testuser", "testdb");
    defer session.deinit();

    try std.testing.expectEqualStrings("testuser", session.user);
    try std.testing.expectEqualStrings("testdb", session.database);
    try std.testing.expectEqualStrings("public", session.search_path);
    try std.testing.expectEqualStrings("UTF8", session.client_encoding);
    try std.testing.expectEqual(@as(u32, 0), session.statement_timeout);
    try std.testing.expectEqualStrings("silica", session.application_name);
}

test "SessionState - set search_path parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("search_path", "myschema,public");
    try std.testing.expectEqualStrings("myschema,public", session.search_path);
}

test "SessionState - set client_encoding parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("client_encoding", "LATIN1");
    try std.testing.expectEqualStrings("LATIN1", session.client_encoding);
}

test "SessionState - set statement_timeout parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("statement_timeout", "5000");
    try std.testing.expectEqual(@as(u32, 5000), session.statement_timeout);
}

test "SessionState - set application_name parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("application_name", "myapp");
    try std.testing.expectEqualStrings("myapp", session.application_name);
}

test "SessionState - get parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("search_path", "custom");

    const value = session.getParameter("search_path");
    try std.testing.expect(value != null);
    try std.testing.expectEqualStrings("custom", value.?);
}

test "SessionState - get unknown parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    const value = session.getParameter("unknown_param");
    try std.testing.expect(value == null);
}

test "SessionState - set unknown parameter (ignored)" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // Should not error, just ignore
    try session.setParameter("unknown_param", "value");
}

test "SessionState - invalid statement_timeout value" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // Invalid timeout should return error
    const result = session.setParameter("statement_timeout", "not_a_number");
    try std.testing.expectError(error.InvalidCharacter, result);
}

// ── Comprehensive Edge Case Tests ────────────────────

test "valueToText - very long text (>1MB)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_long.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a 2MB string
    const large_text = try allocator.alloc(u8, 2 * 1024 * 1024);
    defer allocator.free(large_text);
    @memset(large_text, 'A');

    const val = Value{ .text = large_text };
    const result = try conn.valueToText(val);
    defer allocator.free(result);

    try std.testing.expectEqual(large_text.len, result.len);
    try std.testing.expectEqualStrings(large_text, result);
}

test "valueToText - empty text" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_empty.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const val = Value{ .text = "" };
    const result = try conn.valueToText(val);
    defer allocator.free(result);

    try std.testing.expectEqual(@as(usize, 0), result.len);
}

test "valueToText - text with null bytes" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_nullbytes.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const text_with_nulls = "hello\x00world\x00!";
    const val = Value{ .text = text_with_nulls };
    const result = try conn.valueToText(val);
    defer allocator.free(result);

    try std.testing.expectEqualStrings(text_with_nulls, result);
}

test "valueToText - integer min/max values" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_minmax.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Test i64 minimum
    const min_val = Value{ .integer = std.math.minInt(i64) };
    const min_result = try conn.valueToText(min_val);
    defer allocator.free(min_result);
    try std.testing.expectEqualStrings("-9223372036854775808", min_result);

    // Test i64 maximum
    const max_val = Value{ .integer = std.math.maxInt(i64) };
    const max_result = try conn.valueToText(max_val);
    defer allocator.free(max_result);
    try std.testing.expectEqualStrings("9223372036854775807", max_result);
}

test "valueToText - real edge values" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_real_edge.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Test zero
    const zero = Value{ .real = 0.0 };
    const zero_result = try conn.valueToText(zero);
    defer allocator.free(zero_result);
    try std.testing.expect(std.mem.startsWith(u8, zero_result, "0"));

    // Test very small positive number
    const small = Value{ .real = 1e-308 };
    const small_result = try conn.valueToText(small);
    defer allocator.free(small_result);
    try std.testing.expect(small_result.len > 0);

    // Test very large number
    const large = Value{ .real = 1e308 };
    const large_result = try conn.valueToText(large);
    defer allocator.free(large_result);
    try std.testing.expect(large_result.len > 0);
}

test "valueToText - blob empty" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_blob_empty.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const empty: []const u8 = &[_]u8{};
    const val = Value{ .blob = empty };
    const result = try conn.valueToText(val);
    defer allocator.free(result);

    // Empty blob should produce empty hex string or "\\x"
    try std.testing.expect(result.len == 0 or std.mem.eql(u8, result, "\\x"));
}

test "valueToText - blob with all byte values" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_blob_all.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create blob with all possible byte values 0x00-0xFF
    var blob_data: [256]u8 = undefined;
    for (&blob_data, 0..) |*byte, i| {
        byte.* = @intCast(i);
    }

    const val = Value{ .blob = &blob_data };
    const result = try conn.valueToText(val);
    defer allocator.free(result);

    // Should be hex-encoded: \\x + 512 hex chars
    try std.testing.expect(result.len == 2 + 512 or result.len == 512);
}

test "getSQLState - comprehensive error mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_sqlstate_comprehensive.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Test additional error mappings
    try std.testing.expectEqualStrings("23505", try conn.getSQLState(error.DuplicateKey));
    try std.testing.expectEqualStrings("42P07", try conn.getSQLState(error.TableAlreadyExists));
    try std.testing.expectEqualStrings("42P01", try conn.getSQLState(error.TableNotFound));
    try std.testing.expectEqualStrings("40001", try conn.getSQLState(error.SerializationFailure));
    try std.testing.expectEqualStrings("40P01", try conn.getSQLState(error.DeadlockDetected));
}

test "handleParse - very long statement name (255 chars)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_parse_long.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create 255-character statement name
    const long_name = try allocator.alloc(u8, 255);
    defer allocator.free(long_name);
    @memset(long_name, 'S');

    const parse_msg = wire.Parse{
        .statement_name = long_name,
        .query = "SELECT 1",
        .param_types = &[_]i32{},
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleParse(parse_msg, &buf.writer);

    // Verify it was stored
    try std.testing.expect(conn.prepared_statements.contains(long_name));
}

test "handleParse - statement name with special characters" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_parse_special.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const special_name = "stmt!@#$%^&*()_+-=[]{}|;:',.<>?/~`";
    const parse_msg = wire.Parse{
        .statement_name = special_name,
        .query = "SELECT 2",
        .param_types = &[_]i32{},
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleParse(parse_msg, &buf.writer);

    try std.testing.expect(conn.prepared_statements.contains(special_name));
}

test "handleBind - very long portal name" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_bind_long.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // First create a prepared statement
    const param_types = [_]i32{23};
    const parse_msg = wire.Parse{
        .statement_name = "test_stmt",
        .query = "SELECT $1",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Create 255-character portal name
    const long_portal = try allocator.alloc(u8, 255);
    defer allocator.free(long_portal);
    @memset(long_portal, 'P');

    const param_values = [_][]const u8{"42"};
    const param_formats = [_]i16{0};
    const result_formats = [_]i16{0};
    const bind_msg = wire.Bind{
        .portal_name = long_portal,
        .statement_name = "test_stmt",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();
    try conn.handleBind(bind_msg, &bind_buf.writer);

    try std.testing.expect(conn.portals.contains(long_portal));
}

test "handleClose - close same statement twice (idempotent)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_close_twice.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create statement
    const parse_msg = wire.Parse{
        .statement_name = "stmt",
        .query = "SELECT 1",
        .param_types = &[_]i32{},
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Close it twice - should not error
    var close_buf1: std.Io.Writer.Allocating = .init(allocator);
    defer close_buf1.deinit();
    try conn.handleClose('S', "stmt", &close_buf1.writer);

    var close_buf2: std.Io.Writer.Allocating = .init(allocator);
    defer close_buf2.deinit();
    try conn.handleClose('S', "stmt", &close_buf2.writer); // Second close should be no-op

    try std.testing.expect(!conn.prepared_statements.contains("stmt"));
}

test "SessionState - statement_timeout boundary values" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // Zero timeout (disabled)
    try session.setParameter("statement_timeout", "0");
    try std.testing.expectEqual(@as(u32, 0), session.statement_timeout);

    // Maximum valid timeout (u32 max)
    try session.setParameter("statement_timeout", "4294967295");
    try std.testing.expectEqual(@as(u32, 4294967295), session.statement_timeout);

    // Negative should error
    const result = session.setParameter("statement_timeout", "-1");
    try std.testing.expectError(error.Overflow, result);
}

test "SessionState - parameter case sensitivity" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // All parameters should update (parameter names are currently case-sensitive in our
    // implementation)
    try session.setParameter("search_path", "public");
    try std.testing.expectEqualStrings("public", session.search_path);

    try session.setParameter("search_path", "schema1");
    try std.testing.expectEqualStrings("schema1", session.search_path);
}

test "handleParse - many statements stress" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_parse_many.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create many statements rapidly
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        const name = try std.fmt.allocPrint(allocator, "stmt_{d}", .{i});
        defer allocator.free(name);

        const parse_msg = wire.Parse{
            .statement_name = name,
            .query = "SELECT 1",
            .param_types = &[_]i32{},
        };

        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try conn.handleParse(parse_msg, &buf.writer);
    }

    try std.testing.expectEqual(@as(usize, 100), conn.prepared_statements.count());
}

test "valueToText - all Value type variants coverage" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_value_variants.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Integer
    const int_result = try conn.valueToText(Value{ .integer = 123 });
    defer allocator.free(int_result);
    try std.testing.expectEqualStrings("123", int_result);

    // Real
    const real_result = try conn.valueToText(Value{ .real = 3.14 });
    defer allocator.free(real_result);
    try std.testing.expect(std.mem.startsWith(u8, real_result, "3.14"));

    // Text
    const text_result = try conn.valueToText(Value{ .text = "hello" });
    defer allocator.free(text_result);
    try std.testing.expectEqualStrings("hello", text_result);

    // Null
    const null_result = try conn.valueToText(Value.null_value);
    defer allocator.free(null_result);
    try std.testing.expectEqualStrings("NULL", null_result);

    // Boolean true
    const true_result = try conn.valueToText(Value{ .boolean = true });
    defer allocator.free(true_result);
    try std.testing.expectEqualStrings("true", true_result);

    // Boolean false
    const false_result = try conn.valueToText(Value{ .boolean = false });
    defer allocator.free(false_result);
    try std.testing.expectEqualStrings("false", false_result);

    // UUID
    const uuid_bytes = [_]u8{0x12} ++ [_]u8{0x34} ++ [_]u8{0x56} ++ [_]u8{0x78} ++
        [_]u8{0x90} ++ [_]u8{0xab} ++ [_]u8{0xcd} ++ [_]u8{0xef} ++
        [_]u8{0x12} ++ [_]u8{0x34} ++ [_]u8{0x56} ++ [_]u8{0x78} ++
        [_]u8{0x90} ++ [_]u8{0xab} ++ [_]u8{0xcd} ++ [_]u8{0xef};
    const uuid_result = try conn.valueToText(Value{ .uuid = uuid_bytes });
    defer allocator.free(uuid_result);
    try std.testing.expectEqualStrings("12345678-90ab-cdef-1234-567890abcdef", uuid_result);

    // JSON
    const json_result = try conn.valueToText(Value{ .text = "{\"key\":\"value\"}" });
    defer allocator.free(json_result);
    try std.testing.expectEqualStrings("{\"key\":\"value\"}", json_result);
}

test "handleExecute - max_rows limit" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_execute_maxrows.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    // Create test table with multiple rows
    _ = try db.execSQL("CREATE TABLE test_rows (id INTEGER, value TEXT)");
    _ = try db.execSQL("INSERT INTO test_rows VALUES (1, 'row1')");
    _ = try db.execSQL("INSERT INTO test_rows VALUES (2, 'row2')");
    _ = try db.execSQL("INSERT INTO test_rows VALUES (3, 'row3')");
    _ = try db.execSQL("INSERT INTO test_rows VALUES (4, 'row4')");
    _ = try db.execSQL("INSERT INTO test_rows VALUES (5, 'row5')");

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Parse statement
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT * FROM test_rows ORDER BY id",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Bind portal
    const param_values = [_][]const u8{};
    const result_formats = [_]i16{};
    const param_formats = [_]i16{};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();
    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Test 1: Execute with max_rows = 0 (all rows)
    {
        var exec_buf: std.Io.Writer.Allocating = .init(allocator);
        defer exec_buf.deinit();
        try conn.handleExecute("portal1", 0, &exec_buf.writer);

        // Count DataRow messages (message type 'D')
        var row_count: usize = 0;
        for (exec_buf.written()) |byte| {
            if (byte == 'D') row_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 5), row_count);
    }

    // Test 2: Execute with max_rows = 2
    {
        var exec_buf2: std.Io.Writer.Allocating = .init(allocator);
        defer exec_buf2.deinit();
        try conn.handleExecute("portal1", 2, &exec_buf2.writer);

        // Count DataRow messages
        var row_count: usize = 0;
        for (exec_buf2.written()) |byte| {
            if (byte == 'D') row_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), row_count);
    }

    // Test 3: Execute with max_rows = 10 (more than available)
    {
        var exec_buf3: std.Io.Writer.Allocating = .init(allocator);
        defer exec_buf3.deinit();
        try conn.handleExecute("portal1", 10, &exec_buf3.writer);

        // Count DataRow messages - should return all 5 rows
        var row_count: usize = 0;
        for (exec_buf3.written()) |byte| {
            if (byte == 'D') row_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 5), row_count);
    }

    // Test 4: Execute with max_rows = 1
    {
        var exec_buf4: std.Io.Writer.Allocating = .init(allocator);
        defer exec_buf4.deinit();
        try conn.handleExecute("portal1", 1, &exec_buf4.writer);

        // Count DataRow messages
        var row_count: usize = 0;
        for (exec_buf4.written()) |byte| {
            if (byte == 'D') row_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), row_count);
    }
}

test "handleExecute - max_rows with negative value" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_execute_negative.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    // Create test table
    _ = try db.execSQL("CREATE TABLE test_neg (id INTEGER)");
    _ = try db.execSQL("INSERT INTO test_neg VALUES (1)");
    _ = try db.execSQL("INSERT INTO test_neg VALUES (2)");

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Parse and bind
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT * FROM test_neg",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    const param_values = [_][]const u8{};
    const result_formats = [_]i16{};
    const param_formats = [_]i16{};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();
    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Execute with negative max_rows (should return all rows)
    var exec_buf: std.Io.Writer.Allocating = .init(allocator);
    defer exec_buf.deinit();
    try conn.handleExecute("portal1", -1, &exec_buf.writer);

    // Count DataRow messages - should return all 2 rows
    var row_count: usize = 0;
    for (exec_buf.written()) |byte| {
        if (byte == 'D') row_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), row_count);
}

test "handleExecute - with parameter binding" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_execute_params.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    // Create test table
    _ = try db.execSQL("CREATE TABLE test_params (id INTEGER, name TEXT, value INTEGER)");
    _ = try db.execSQL("INSERT INTO test_params VALUES (1, 'alice', 100)");
    _ = try db.execSQL("INSERT INTO test_params VALUES (2, 'bob', 200)");
    _ = try db.execSQL("INSERT INTO test_params VALUES (3, 'charlie', 300)");

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Parse statement with parameter placeholders
    const param_types = [_]i32{ 20, 23 }; // text, integer (PostgreSQL type OIDs)
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT * FROM test_params WHERE name = $1 AND value > $2",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Bind portal with parameter values
    const param_values = [_][]const u8{ "bob", "100" };
    const result_formats = [_]i16{};
    const param_formats = [_]i16{ 0, 0 }; // text format for both parameters
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();
    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Execute with parameters
    var exec_buf: std.Io.Writer.Allocating = .init(allocator);
    defer exec_buf.deinit();
    try conn.handleExecute("portal1", 0, &exec_buf.writer);

    // Should return 1 row (bob with value 200, which is > 100)
    var row_count: usize = 0;
    for (exec_buf.written()) |byte| {
        if (byte == 'D') row_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), row_count);
}

// ── Type OID Mapping Tests ──────────────────────

test "typeOidForValue - integer type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_integer.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const int_value = Value{ .integer = 42 };
    const oid = conn.typeOidForValue(int_value);
    try std.testing.expectEqual(@as(i32, 20), oid); // INT8 OID in PostgreSQL
}

test "typeOidForValue - text type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_text.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const text_value = Value{ .text = "hello" };
    const oid = conn.typeOidForValue(text_value);
    try std.testing.expectEqual(@as(i32, 25), oid); // TEXT OID
}

test "typeOidForValue - boolean type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_boolean.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const bool_value = Value{ .boolean = true };
    const oid = conn.typeOidForValue(bool_value);
    try std.testing.expectEqual(@as(i32, 16), oid); // BOOL OID
}

test "typeOidForValue - real type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_real.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const real_value = Value{ .real = 3.14 };
    const oid = conn.typeOidForValue(real_value);
    try std.testing.expectEqual(@as(i32, 701), oid); // FLOAT8 OID
}

test "typeOidForValue - date type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_date.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const date_value = Value{ .date = 18993 }; // Some date
    const oid = conn.typeOidForValue(date_value);
    try std.testing.expectEqual(@as(i32, 1082), oid); // DATE OID
}

test "typeOidForValue - timestamp type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_timestamp.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const timestamp_value = Value{ .timestamp = 1609459200000000 }; // Some timestamp
    const oid = conn.typeOidForValue(timestamp_value);
    try std.testing.expectEqual(@as(i32, 1114), oid); // TIMESTAMP OID
}

test "typeOidForValue - numeric type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_numeric.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const numeric_value = Value{ .numeric = .{ .value = 12345, .scale = 2 } };
    const oid = conn.typeOidForValue(numeric_value);
    try std.testing.expectEqual(@as(i32, 1700), oid); // NUMERIC OID
}

test "typeOidForValue - uuid type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_uuid.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const uuid_bytes = [_]u8{0x12} ++ [_]u8{0x34} ++ [_]u8{0x56} ++ [_]u8{0x78} ++
        [_]u8{0x90} ++ [_]u8{0xab} ++ [_]u8{0xcd} ++ [_]u8{0xef} ++
        [_]u8{0x12} ++ [_]u8{0x34} ++ [_]u8{0x56} ++ [_]u8{0x78} ++
        [_]u8{0x90} ++ [_]u8{0xab} ++ [_]u8{0xcd} ++ [_]u8{0xef};
    const uuid_value = Value{ .uuid = uuid_bytes };
    const oid = conn.typeOidForValue(uuid_value);
    try std.testing.expectEqual(@as(i32, 2950), oid); // UUID OID
}

test "typeOidForValue - null type mapping" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_oid_null.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const null_value = Value.null_value;
    const oid = conn.typeOidForValue(null_value);
    try std.testing.expectEqual(@as(i32, 25), oid); // TEXT OID (default for NULL)
}

test "typeSizeForValue - integer type size" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_integer.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const int_value = Value{ .integer = 42 };
    const size = conn.typeSizeForValue(int_value);
    try std.testing.expectEqual(@as(i16, 8), size); // INT8 is 8 bytes
}

test "typeSizeForValue - boolean type size" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_boolean.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const bool_value = Value{ .boolean = true };
    const size = conn.typeSizeForValue(bool_value);
    try std.testing.expectEqual(@as(i16, 1), size); // BOOL is 1 byte
}

test "typeSizeForValue - text type size (variable length)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_text.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const text_value = Value{ .text = "hello" };
    const size = conn.typeSizeForValue(text_value);
    try std.testing.expectEqual(@as(i16, -1), size); // TEXT is variable length
}

test "typeSizeForValue - real type size" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_real.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const real_value = Value{ .real = 3.14 };
    const size = conn.typeSizeForValue(real_value);
    try std.testing.expectEqual(@as(i16, 8), size); // FLOAT8 is 8 bytes
}

test "typeSizeForValue - date type size" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_date.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const date_value = Value{ .date = 18993 };
    const size = conn.typeSizeForValue(date_value);
    try std.testing.expectEqual(@as(i16, 4), size); // DATE is 4 bytes
}

test "typeSizeForValue - uuid type size" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_uuid.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const uuid_bytes = [_]u8{0x12} ++ [_]u8{0x34} ++ [_]u8{0x56} ++ [_]u8{0x78} ++
        [_]u8{0x90} ++ [_]u8{0xab} ++ [_]u8{0xcd} ++ [_]u8{0xef} ++
        [_]u8{0x12} ++ [_]u8{0x34} ++ [_]u8{0x56} ++ [_]u8{0x78} ++
        [_]u8{0x90} ++ [_]u8{0xab} ++ [_]u8{0xcd} ++ [_]u8{0xef};
    const uuid_value = Value{ .uuid = uuid_bytes };
    const size = conn.typeSizeForValue(uuid_value);
    try std.testing.expectEqual(@as(i16, 16), size); // UUID is 16 bytes
}

test "typeSizeForValue - null type size" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_type_size_null.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const null_value = Value.null_value;
    const size = conn.typeSizeForValue(null_value);
    try std.testing.expectEqual(@as(i16, -1), size); // NULL defaults to variable length
}

test "sendRowDescription with mixed types produces correct OIDs" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_row_desc_mixed.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a row with mixed types: integer, text, boolean
    const column_names = [_][]const u8{ "id", "name", "active" };
    const values = try allocator.alloc(Value, 3);
    defer allocator.free(values);

    values[0] = Value{ .integer = 1 };
    values[1] = Value{ .text = "test" };
    values[2] = Value{ .boolean = true };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    // Call sendRowDescription with the row values
    try conn.sendRowDescription(&buf.writer, &column_names, values);

    // Verify message type is 'T' (RowDescription)
    try std.testing.expectEqual(@as(u8, 'T'), buf.written()[0]);

    // Parse field count from bytes 5-7 (after length)
    const field_count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 3), field_count);

    // Extract and verify OIDs from the wire format
    // RowDescription wire format (per field):
    //   name (null-terminated string) + table_oid (i32) + column_attr_number (i16)
    //   + type_oid (i32) + type_size (i16) + type_modifier (i32) + format_code (i16)

    // Parse first field (id: integer)
    var offset: usize = 7; // Start after message type (1) + length (4) + field_count (2)

    // Skip field name "id" + null terminator
    offset += "id".len + 1;
    // Skip table_oid (4 bytes)
    offset += 4;
    // Skip column_attr_number (2 bytes)
    offset += 2;
    // Read type_oid for first column (should be 20 for integer)
    const first_oid = std.mem.readInt(i32, buf.written()[offset..][0..4], .big);
    try std.testing.expectEqual(@as(i32, 20), first_oid); // INT8 OID

    offset += 4; // Skip type_oid
    offset += 2; // Skip type_size
    offset += 4; // Skip type_modifier
    offset += 2; // Skip format_code

    // Parse second field (name: text)
    // Skip field name "name" + null terminator
    offset += "name".len + 1;
    // Skip table_oid (4 bytes)
    offset += 4;
    // Skip column_attr_number (2 bytes)
    offset += 2;
    // Read type_oid for second column (should be 25 for text)
    const second_oid = std.mem.readInt(i32, buf.written()[offset..][0..4], .big);
    try std.testing.expectEqual(@as(i32, 25), second_oid); // TEXT OID

    offset += 4; // Skip type_oid
    offset += 2; // Skip type_size
    offset += 4; // Skip type_modifier
    offset += 2; // Skip format_code

    // Parse third field (active: boolean)
    // Skip field name "active" + null terminator
    offset += "active".len + 1;
    // Skip table_oid (4 bytes)
    offset += 4;
    // Skip column_attr_number (2 bytes)
    offset += 2;
    // Read type_oid for third column (should be 16 for boolean)
    const third_oid = std.mem.readInt(i32, buf.written()[offset..][0..4], .big);
    try std.testing.expectEqual(@as(i32, 16), third_oid); // BOOL OID
}

test "sendRowDescription with NULL values defaults to TEXT OID" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_row_desc_null.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a row with all NULL values
    const column_names = [_][]const u8{ "col1", "col2" };
    const values = try allocator.alloc(Value, 2);
    defer allocator.free(values);

    values[0] = Value.null_value;
    values[1] = Value.null_value;

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.sendRowDescription(&buf.writer, &column_names, values);

    // Verify message type
    try std.testing.expectEqual(@as(u8, 'T'), buf.written()[0]);

    // Parse field count
    const field_count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 2), field_count);

    // Parse OID for first column (should default to 25 for NULL)
    var offset: usize = 7;
    offset += "col1".len + 1; // Skip field name
    offset += 4; // Skip table_oid
    offset += 2; // Skip column_attr_number
    const first_oid = std.mem.readInt(i32, buf.written()[offset..][0..4], .big);
    try std.testing.expectEqual(@as(i32, 25), first_oid); // TEXT OID for NULL

    offset += 4; // Skip type_oid
    offset += 2; // Skip type_size
    offset += 4; // Skip type_modifier
    offset += 2; // Skip format_code

    // Parse OID for second column
    offset += "col2".len + 1; // Skip field name
    offset += 4; // Skip table_oid
    offset += 2; // Skip column_attr_number
    const second_oid = std.mem.readInt(i32, buf.written()[offset..][0..4], .big);
    try std.testing.expectEqual(@as(i32, 25), second_oid); // TEXT OID for NULL
}

// ── Describe Message Tests ──────────────────────

test "handleDescribe - unknown statement (returns error)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_unknown_stmt.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Try to describe non-existent statement
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleDescribe('S', "nonexistent", &buf.writer);

    // Should send ErrorResponse (message type 'E')
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
}

test "handleDescribe - unknown portal (returns error)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_unknown_portal.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Try to describe non-existent portal
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleDescribe('P', "nonexistent", &buf.writer);

    // Should send ErrorResponse
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
}

test "handleDescribe - statement with parameters" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_stmt_params.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement with parameters
    const param_types = [_]i32{ 23, 25 }; // INT4, TEXT
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT $1, $2",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Describe the statement
    var describe_buf: std.Io.Writer.Allocating = .init(allocator);
    defer describe_buf.deinit();

    try conn.handleDescribe('S', "stmt1", &describe_buf.writer);

    // Should start with ParameterDescription ('t')
    try std.testing.expectEqual(@as(u8, 't'), describe_buf.written()[0]);

    // Verify parameter count is 2
    const param_len = std.mem.readInt(i32, describe_buf.written()[1..5], .big);
    try std.testing.expect(param_len > 0);
    const param_count = std.mem.readInt(i16, describe_buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 2), param_count);
}

test "handleDescribe - statement with zero parameters" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_stmt_no_params.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement without parameters
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT 1",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Describe the statement
    var describe_buf: std.Io.Writer.Allocating = .init(allocator);
    defer describe_buf.deinit();

    try conn.handleDescribe('S', "stmt1", &describe_buf.writer);

    // Should still send ParameterDescription (with count 0)
    try std.testing.expectEqual(@as(u8, 't'), describe_buf.written()[0]);
    const param_len = std.mem.readInt(i32, describe_buf.written()[1..5], .big);
    try std.testing.expect(param_len >= 6); // At least length + count
    const param_count = std.mem.readInt(i16, describe_buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 0), param_count);
}

test "handleDescribe - portal with bound parameters" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_portal_bound.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement
    const param_types = [_]i32{23};
    const parse_msg = wire.Parse{
        .statement_name = "stmt1",
        .query = "SELECT $1",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Bind to create portal
    const param_values = [_][]const u8{"42"};
    const result_formats = [_]i16{0};
    const param_formats = [_]i16{0};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "stmt1",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var bind_buf: std.Io.Writer.Allocating = .init(allocator);
    defer bind_buf.deinit();
    try conn.handleBind(bind_msg, &bind_buf.writer);

    // Describe the portal
    var describe_buf: std.Io.Writer.Allocating = .init(allocator);
    defer describe_buf.deinit();

    try conn.handleDescribe('P', "portal1", &describe_buf.writer);

    // Portal Describe should NOT send ParameterDescription
    // It should go straight to RowDescription or NoData
    // Check that first message is NOT 't' (ParameterDescription)
    try std.testing.expect(describe_buf.written()[0] != 't');
}

test "handleDescribe - INSERT without RETURNING returns NoData" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_insert_nodata.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement for INSERT
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "insert_stmt",
        .query = "INSERT INTO t VALUES (1)",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Describe the statement
    var describe_buf: std.Io.Writer.Allocating = .init(allocator);
    defer describe_buf.deinit();

    try conn.handleDescribe('S', "insert_stmt", &describe_buf.writer);

    // Should contain ParameterDescription
    try std.testing.expectEqual(@as(u8, 't'), describe_buf.written()[0]);

    // After ParameterDescription, should see NoData ('n')
    // Find NoData in the buffer (it should follow ParameterDescription)
    const param_desc_len_offset = 1;
    const param_desc_len =
        std.mem.readInt(i32, describe_buf.written()[param_desc_len_offset..][0..4], .big);
    // Message layout is [type_byte(1)][length(4 incl. itself)][payload]; the length
    // field already counts itself, so the next message starts right after it.
    const no_data_offset: usize = 1 + @as(usize, @intCast(param_desc_len));

    if (no_data_offset < describe_buf.written().len) {
        try std.testing.expectEqual(@as(u8, 'n'), describe_buf.written()[no_data_offset]);
    }
}

test "handleDescribe - SELECT with columns returns RowDescription" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_select_rowdesc.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement for SELECT
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "select_stmt",
        .query = "SELECT 1 AS id, 'test' AS name",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Describe the statement
    var describe_buf: std.Io.Writer.Allocating = .init(allocator);
    defer describe_buf.deinit();

    try conn.handleDescribe('S', "select_stmt", &describe_buf.writer);

    // Should start with ParameterDescription
    try std.testing.expectEqual(@as(u8, 't'), describe_buf.written()[0]);

    // After ParameterDescription, should find RowDescription ('T')
    // Calculate offset: 1 (type) + 4 (length) + 2 (count) + 0 (no params) = 7
    try std.testing.expect(describe_buf.written().len > 7);
    try std.testing.expectEqual(@as(u8, 'T'), describe_buf.written()[7]);
}

test "handleDescribe - SELECT with zero rows still sends RowDescription" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_empty_select.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    // Create a prepared statement for SELECT with WHERE that matches nothing
    const param_types = [_]i32{};
    const parse_msg = wire.Parse{
        .statement_name = "empty_select",
        .query = "SELECT id FROM nonexistent_table WHERE 1=0",
        .param_types = &param_types,
    };

    var parse_buf: std.Io.Writer.Allocating = .init(allocator);
    defer parse_buf.deinit();
    try conn.handleParse(parse_msg, &parse_buf.writer);

    // Describe the statement
    var describe_buf: std.Io.Writer.Allocating = .init(allocator);
    defer describe_buf.deinit();

    try conn.handleDescribe('S', "empty_select", &describe_buf.writer);

    // CRITICAL: Even though query returns 0 rows, Describe must return RowDescription,
    // NOT NoData. This is because Describe is static (determined from query shape),
    // not dynamic (from actual result).
    try std.testing.expectEqual(@as(u8, 't'), describe_buf.written()[0]);

    // Should have RowDescription, not NoData
    try std.testing.expect(describe_buf.written().len > 7);
    // Look for RowDescription (should be after ParameterDescription)
    var found_row_desc = false;
    for (describe_buf.written()[7..]) |byte| {
        if (byte == 'T') {
            found_row_desc = true;
            break;
        }
    }
    try std.testing.expect(found_row_desc);
}

test "handleBind - error sets awaiting_sync true and does not send ReadyForQuery" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_bind_error_awaiting_sync.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const param_values = [_][]const u8{"42"};
    const result_formats = [_]i16{0};
    const param_formats = [_]i16{0};
    const bind_msg = wire.Bind{
        .portal_name = "portal1",
        .statement_name = "nonexistent_stmt",
        .param_formats = &param_formats,
        .param_values = &param_values,
        .result_formats = &result_formats,
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleBind(bind_msg, &buf.writer);

    try std.testing.expect(conn.awaiting_sync);
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
    try std.testing.expectEqual(@as(?usize, null), std.mem.findScalar(u8, buf.written(), 'Z'));
}

test "handleExecute - error sets awaiting_sync true and does not send ReadyForQuery" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_execute_error_awaiting_sync.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleExecute("nonexistent_portal", 0, &buf.writer);

    try std.testing.expect(conn.awaiting_sync);
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
    try std.testing.expectEqual(@as(?usize, null), std.mem.findScalar(u8, buf.written(), 'Z'));
}

test "handleDescribe - error sets awaiting_sync true and does not send ReadyForQuery" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_describe_error_awaiting_sync.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleDescribe('S', "nonexistent_stmt", &buf.writer);

    try std.testing.expect(conn.awaiting_sync);
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
    try std.testing.expectEqual(@as(?usize, null), std.mem.findScalar(u8, buf.written(), 'Z'));
}

test "handleSync - resets awaiting_sync and sends ReadyForQuery" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path =
        try std.fmt.bufPrint(&path_buf, "{s}/test_sync_reset_awaiting_sync.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    conn.awaiting_sync = true;

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleSync(&buf.writer);

    try std.testing.expect(!conn.awaiting_sync);
    try std.testing.expectEqual(@as(u8, 'Z'), buf.written()[0]);
}

/// The types of the messages in a response, and the text of its last DataRow.
fn simpleQueryAnswer(conn: *Connection, query: []const u8, buf: []u8) ![]const u8 {
    var response: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer response.deinit();
    try conn.handleSimpleQuery(.{ .query = query }, &response.writer);
    var types: std.Io.Writer = .fixed(buf);
    var reader: std.Io.Reader = .fixed(response.written());
    while (reader.takeByte()) |message_type| {
        const payload = try reader.take(@intCast(try reader.takeInt(i32, .big) - 4));
        try types.writeByte(message_type);
        // One column: its count (2 bytes) and its length (4 bytes) come first.
        if (message_type == 'D') try types.writeAll(payload[6..]);
        if (message_type == 'Z') try types.writeAll(payload);
    } else |err| if (err != error.EndOfStream) return err;
    return types.buffered();
}

test "handleSimpleQuery - every statement of the message runs, in one transaction" {
    const allocator = std.testing.allocator;
    var db = try Database.open(std.testing.io, allocator, ":memory:", .{});
    defer db.close();
    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const cases = [_]struct { query: []const u8, answer: []const u8 }{
        .{ .query = "CREATE TABLE t (id INTEGER); INSERT INTO t VALUES (1)", .answer = "CCZI" },
        .{ .query = "INSERT INTO t VALUES (2); SELECT count(*) FROM t;", .answer = "CTD2CZI" },
        .{ .query = "", .answer = "IZI" },
        .{ .query = " ; -- nothing", .answer = "IZI" },
        // The first statement is undone, because the second one fails.
        .{ .query = "INSERT INTO t VALUES (3); SELECT id FROM nope", .answer = "CEZI" },
        .{ .query = "SELECT count(*) FROM t", .answer = "TD2CZI" },
        .{ .query = "INSERT INTO t VALUES (3) junk; DELETE FROM t", .answer = "EZI" },
        // The client opens the transaction itself.
        .{ .query = "BEGIN; INSERT INTO t VALUES (3)", .answer = "CCZT" },
        .{ .query = "INSERT INTO t VALUES (4); INSERT INTO t VALUES (5)", .answer = "CCZT" },
        .{ .query = "ROLLBACK; SELECT count(*) FROM t", .answer = "CTD2CZI" },
    };
    for (cases) |case| {
        var buf: [64]u8 = undefined;
        const answer = try simpleQueryAnswer(&conn, case.query, &buf);
        errdefer std.debug.print("query: {s}\n", .{case.query});
        try std.testing.expectEqualStrings(case.answer, answer);
    }
}

test "handleSimpleQuery - error does not set awaiting_sync and sends ReadyForQuery" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const db_path = try std.fmt.bufPrint(&path_buf, "{s}/test_simple_query_error.db", .{dir_path});

    var db = try Database.open(std.testing.io, allocator, db_path, .{});
    defer db.close();

    var conn = try Connection.init(allocator, &db, "user", "db");
    defer conn.deinit();

    const query_msg = wire.Query{
        .query = "SELECT * FROM nonexistent_table_xyz",
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try conn.handleSimpleQuery(query_msg, &buf.writer);

    try std.testing.expect(!conn.awaiting_sync);
    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
    try std.testing.expect(std.mem.findScalar(u8, buf.written(), 'Z') != null);
}
