//! A client of the server: its statements, its transaction, and the answers to its messages.
//!
//! Reference: https://www.postgresql.org/docs/current/protocol-flow.html
//!
//! In the simple protocol, a message has the text of statements, and the answer has all rows as
//! text. In the extended one, Parse, Bind, Describe and Execute are messages of their own, the
//! client can ask for some rows at a time, and values can be binary. After an error, the messages
//! up to the next Sync have no effect: they were sent for a statement that is not there.

const std = @import("std");
const Io = std.Io;
const Writer = Io.Writer;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const silica = @import("silica");
const AstArena = silica.ast.AstArena;
const Database = silica.engine.Database;
const QueryResult = silica.engine.QueryResult;
const StatementIterator = silica.tokenizer.StatementIterator;
const Target = silica.cast.Target;
const Token = silica.tokenizer.Token;
const Tokenizer = silica.tokenizer.Tokenizer;
const Value = silica.executor.Value;
const Column = silica.typing.Column;
const Group = @import("group.zig").Group;
const SessionState = @import("session.zig").SessionState;
const raft_statement = @import("raft_statement.zig");
const value_format = @import("value.zig");
const Format = value_format.Format;
const copy_stream = @import("copy_stream.zig");
const statement_mod = @import("statement.zig");
const wire = @import("wire.zig");

const Basis = statement_mod.Basis;
const Statement = statement_mod.Statement;
const interrupt = silica.interrupt;

const log = std.log.scoped(.connection);

/// What Bind has made of a statement. It does not need the statement any more.
const Portal = struct {
    /// Owns everything else.
    arena: std.heap.ArenaAllocator,
    query: []const u8 = "",
    is_empty: bool = false,
    parameters: []const Value = &.{},
    parameter_types: []const Target = &.{},
    columns: ?[]const Column = null,
    basis: ?*Basis = null,
    /// The format of each column.
    formats: []const Format = &.{},
    /// Null until the first Execute.
    outcome: ?Outcome = null,

    const Outcome = struct {
        command: Command,
        rows_affected: u64,
        message: []const u8,
        /// The DataRow messages that were not sent yet, one after the other.
        rows: []const u8,
        /// Where each of them ends.
        row_ends: []const usize,
        rows_sent: usize = 0,

        /// Of a statement that needs no answer but its tag.
        fn nothing(command: Command) Outcome {
            return .{
                .command = command,
                .rows_affected = 0,
                .message = "",
                .rows = "",
                .row_ends = &.{},
            };
        }
    };

    /// Whether a plan runs the statement. Others run from their text, and take no parameters.
    fn hasPlan(self: *const Portal) bool {
        if (self.parameters.len > 0) return true;
        return switch (Command.of(self.query)) {
            .select => self.columns != null, // SELECT INTO has none.
            .insert, .update, .delete, .merge => true,
            else => false,
        };
    }

    fn deinit(self: *Portal) void {
        if (self.basis) |basis| basis.release();
        self.arena.deinit();
    }
};

/// What a statement does, as far as the protocol has to know.
/// The statements of a Query message that are still to run.
const SimpleQuery = struct {
    text: []const u8,
    statements: StatementIterator,
    /// Whether there are several. Those up to a COMMIT are one transaction then.
    has_several: bool,
    /// How many have begun.
    count: usize = 0,
};

/// A COPY ... FROM STDIN that waits for its data.
const Copying = struct {
    input: copy_stream.Input,
    /// What to go on with, or null in the extended protocol. Its text belongs to this.
    rest: ?SimpleQuery,
};

const Command = enum {
    select,
    insert,
    update,
    delete,
    merge,
    copy,
    explain,
    show,
    begin,
    /// START TRANSACTION
    start,
    /// Also END
    commit,
    /// Also ABORT
    rollback,
    /// SAVEPOINT and RELEASE, which need a transaction that the client has begun.
    savepoint,
    set,
    /// Runs a statement that has a name. The tag is the one of that statement.
    execute,
    /// FETCH and MOVE. The columns are those of a cursor.
    fetch,
    /// Forgets prepared statements, which the connection has to do as well.
    deallocate,
    /// Forgets them too, and the settings.
    discard,
    /// For the group that the server is one of (`raft_statement.zig`).
    raft,
    other,

    fn beginsOrEnds(self: Command) bool {
        return switch (self) {
            .begin, .start, .commit, .rollback => true,
            else => false,
        };
    }

    fn begins(self: Command) bool {
        return self == .begin or self == .start;
    }

    /// What BEGIN says about the transaction, such as `READ ONLY`.
    fn modesOf(sql: []const u8) []const u8 {
        var tokenizer: Tokenizer = .init(sql);
        _ = tokenizer.next();
        while (true) {
            const token = tokenizer.next();
            switch (token.type) {
                .kw_transaction, .kw_deferred, .kw_immediate, .kw_exclusive => continue,
                .eof, .semicolon => return "",
                else => if (!isWord(sql, token, "WORK")) return sql[token.start..],
            }
        }
    }

    /// The words of a statement that needs a transaction of the client, or null for another one.
    fn ofBlock(self: Command, sql: []const u8) ?[]const u8 {
        if (self.isChained(sql)) {
            return if (self == .commit) "COMMIT AND CHAIN" else "ROLLBACK AND CHAIN";
        }
        var tokenizer: Tokenizer = .init(sql);
        const first = tokenizer.next();
        if (self == .savepoint) {
            return if (first.type == .kw_release) "RELEASE SAVEPOINT" else "SAVEPOINT";
        }
        if (self != .rollback) return null;
        while (true) switch (tokenizer.next().type) {
            .kw_to => return "ROLLBACK TO SAVEPOINT",
            .eof => return null,
            else => {},
        };
    }

    /// Whether it is a COMMIT or ROLLBACK with AND CHAIN, which begins the next transaction.
    fn isChained(self: Command, sql: []const u8) bool {
        if (self != .commit and self != .rollback) return false;
        var tokenizer: Tokenizer = .init(sql);
        while (true) switch (tokenizer.next().type) {
            .kw_and => return isWord(sql, tokenizer.next(), "CHAIN"),
            .eof => return false,
            else => {},
        };
    }

    fn of(sql: []const u8) Command {
        var tokenizer: Tokenizer = .init(sql);
        while (true) {
            const token = tokenizer.next();
            if (token.type == .left_paren) continue;
            if (isWord(sql, token, "EXECUTE")) return .execute;
            if (isWord(sql, token, "DEALLOCATE")) return .deallocate;
            if (isWord(sql, token, "DISCARD")) {
                return if (tokenizer.next().type == .kw_all) .discard else .other;
            }
            if (isWord(sql, token, "FETCH") or isWord(sql, token, "MOVE")) return .fetch;
            if (isWord(sql, token, "RAFT")) return .raft;
            if (isWord(sql, token, "START")) return .start;
            if (isWord(sql, token, "END")) return .commit;
            if (isWord(sql, token, "ABORT")) return .rollback;
            return if (token.type == .kw_with) afterWith(&tokenizer) else ofKeyword(token.type);
        }
    }

    /// The statement behind the queries of WITH, which stand in parentheses.
    fn afterWith(tokenizer: *Tokenizer) Command {
        var depth: usize = 0;
        var before: silica.tokenizer.TokenType = .kw_with;
        while (true) {
            const token = tokenizer.next();
            defer before = token.type;
            switch (token.type) {
                .eof => return .select,
                // `WITH q AS (...) (SELECT ...)`
                .left_paren => if (depth == 0 and before == .right_paren) return .select else {
                    depth += 1;
                },
                .right_paren => depth -|= 1,
                .kw_select, .kw_values, .kw_table => if (depth == 0) return .select,
                .kw_insert, .kw_update, .kw_delete, .kw_merge => {
                    if (depth == 0) return ofKeyword(token.type);
                },
                else => {},
            }
        }
    }

    fn ofKeyword(keyword: silica.tokenizer.TokenType) Command {
        return switch (keyword) {
            .kw_select, .kw_values, .kw_table => .select,
            .kw_insert => .insert,
            .kw_update => .update,
            .kw_delete => .delete,
            .kw_merge => .merge,
            .kw_copy => .copy,
            .kw_explain => .explain,
            .kw_show => .show,
            .kw_begin => .begin,
            .kw_commit => .commit,
            .kw_rollback => .rollback,
            .kw_savepoint, .kw_release => .savepoint,
            .kw_set => .set,
            else => .other,
        };
    }

    /// The tag of CommandComplete, which has the number of rows for most clients.
    fn writeTag(self: Command, writer: *Writer, rows: u64, message: []const u8) !void {
        var buffer: [64]u8 = undefined;
        const tag = switch (self) {
            .select => try std.fmt.bufPrint(&buffer, "SELECT {d}", .{rows}),
            .insert => try std.fmt.bufPrint(&buffer, "INSERT 0 {d}", .{rows}),
            .update => try std.fmt.bufPrint(&buffer, "UPDATE {d}", .{rows}),
            .delete => try std.fmt.bufPrint(&buffer, "DELETE {d}", .{rows}),
            .merge => try std.fmt.bufPrint(&buffer, "MERGE {d}", .{rows}),
            .copy => try std.fmt.bufPrint(&buffer, "COPY {d}", .{rows}),
            .explain => "EXPLAIN",
            .show => "SHOW",
            .begin => "BEGIN",
            .start => "START TRANSACTION",
            .commit => "COMMIT",
            .rollback => "ROLLBACK",
            .set => if (std.mem.find(u8, message, "SET CONSTRAINTS") != null)
                "SET CONSTRAINTS"
            else
                "SET",
            .discard => "DISCARD ALL",
            .raft => "RAFT",
            .execute, .deallocate, .savepoint, .fetch => message,
            // CREATE TABLE AS has the one of its query.
            .other => if (std.mem.eql(u8, message, "SELECT"))
                try std.fmt.bufPrint(&buffer, "SELECT {d}", .{rows})
            else
                message,
        };
        try (wire.CommandComplete{ .tag = tag }).write(writer);
    }
};

pub const Connection = struct {
    allocator: Allocator,
    /// The session of this connection. No other connection uses it.
    db: *Database,
    /// Set if the server is one of a group.
    group: ?*Group = null,
    /// Whether the open transaction ends with the next Sync, because the client did not begin it.
    is_implicit: bool = false,
    /// Whether an error has put all statements out of effect until the client ends its transaction
    /// or goes back to a savepoint.
    is_aborted: bool = false,
    /// Whether an error has put all messages up to the next Sync out of effect.
    awaits_sync: bool = false,
    /// Where the statement that is running begins in the message of a simple query.
    statement_start: usize = 0,
    statements: std.StringHashMapUnmanaged(Statement) = .empty,
    /// Those without a name that another one has replaced.
    recent: statement_mod.Recent = .{},
    portals: std.StringHashMapUnmanaged(Portal) = .empty,
    /// Set from the answer to a COPY ... FROM STDIN up to the end of its data.
    copying: ?*Copying = null,
    /// Whether the client knows that it is its turn.
    is_idle: bool = true,
    /// Whose time `idleTimeout` has said last.
    timeout_of: enum { idleness, transaction } = .idleness,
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
            .session = try .init(allocator, user, database),
        };
    }

    pub fn deinit(self: *Connection) void {
        if (self.closeCopy()) |rest| self.allocator.free(rest.text);
        self.rollBackOpenTransaction();
        self.closeAll(&self.portals);
        self.portals.deinit(self.allocator);
        self.closeAll(&self.statements);
        self.statements.deinit(self.allocator);
        self.recent.deinit(self.allocator);
        self.session.deinit();
    }

    fn closeAll(self: *Connection, map: anytype) void {
        var entries = map.iterator();
        while (entries.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit();
        }
        map.clearRetainingCapacity();
    }

    fn close(self: *Connection, map: anytype, name: []const u8) void {
        var entry = map.fetchRemove(name) orelse return;
        self.allocator.free(entry.key);
        entry.value.deinit();
    }

    // ── Messages ──

    /// Answers a message. Returns false if the client ends the connection with it.
    ///
    /// `writer` must collect the response in memory. A transaction can be open while rows are
    /// written to it, so with a socket the other connections could wait for a slow client.
    pub fn handleMessage(
        self: *Connection,
        message_type: u8,
        payload: []const u8,
        writer: *Writer,
    ) !bool {
        const kind = std.enums.fromInt(wire.FrontendMessageType, message_type) orelse {
            log.warn("a message of the unknown type {x}", .{message_type});
            return error.InvalidMessage;
        };
        if (kind == .terminate) return false;
        self.is_idle = false;
        if (self.answer(kind, payload, writer)) {
            if (!self.db.advisory_locks.hasToLeave()) return true;
        } else |err| if (err != error.SessionEnded) return err;
        try self.writeEnded(writer);
        return false;
    }

    /// `SessionEnded`: the statement had to stop because the session has to end.
    fn answer(
        self: *Connection,
        kind: wire.FrontendMessageType,
        payload: []const u8,
        writer: *Writer,
    ) !void {
        if (self.awaits_sync and kind != .sync) return;
        if (self.copying != null) return self.handleCopyMessage(kind, payload, writer);
        switch (kind) {
            .query => try self.handleSimpleQuery(try .parse(payload), writer),
            .parse => {
                const message: wire.Parse = try .parse(payload, self.allocator);
                defer message.deinit(self.allocator);
                try self.handleParse(message, writer);
            },
            .bind => {
                const message: wire.Bind = try .parse(payload, self.allocator);
                defer message.deinit(self.allocator);
                try self.handleBind(message, writer);
            },
            .describe => {
                const message: wire.Describe = try .parse(payload);
                try self.handleDescribe(message.target_type, message.name, writer);
            },
            .execute => {
                const message: wire.Execute = try .parse(payload);
                try self.handleExecute(message.portal_name, message.max_rows, writer);
            },
            .close => {
                const message: wire.Close = try .parse(payload);
                try self.handleClose(message.close_type, message.name, writer);
            },
            .sync => try self.handleSync(writer),
            // `Server` sends the answers.
            .flush => {},
            // The rest of a COPY that has failed.
            .copy_data, .copy_done, .copy_fail => {},
            .terminate => unreachable,
            .password, .function_call => try self.fail(writer, error.UnsupportedMessage),
        }
    }

    /// Whether the client gets what other sessions tell this one as soon as it comes.
    pub fn isTold(self: *const Connection) bool {
        return self.is_idle and self.db.current_txn == null and self.db.listener.isListening();
    }

    /// How long the client may wait until it sends the next message.
    pub fn idleTimeout(self: *Connection) Io.Timeout {
        if (!self.is_idle or self.db.current_txn == null) return .none;
        const end = interrupt.transactionEnd(self.db);
        self.timeout_of = .transaction;
        const limit_ms = self.db.config.milliseconds("idle_in_transaction_session_timeout");
        if (limit_ms == 0) return if (end) |at| timeoutAt(at) else .none;
        const limit: Io.Duration = .fromMilliseconds(@intCast(limit_ms));
        const own = Io.Clock.awake.now(self.db.io).addDuration(limit);
        if (end) |last| if (last.nanoseconds <= own.nanoseconds) return timeoutAt(last);
        self.timeout_of = .idleness;
        return timeoutAt(own);
    }

    fn timeoutAt(time: Io.Timestamp) Io.Timeout {
        return .{ .deadline = .{ .raw = time, .clock = .awake } };
    }

    pub fn writeIdleTooLong(self: *const Connection, writer: *Writer) !void {
        if (self.timeout_of == .transaction) return writeTransactionOver(writer);
        const text = "terminating connection due to idle-in-transaction timeout";
        try writeFatal(writer, "25P03", text);
    }

    pub fn writeEnded(self: *const Connection, writer: *Writer) !void {
        if (!self.db.advisory_locks.hasToLeave()) return writeTransactionOver(writer);
        const text = "terminating connection due to administrator command";
        try writeFatal(writer, "57P01", text);
    }

    fn writeTransactionOver(writer: *Writer) !void {
        const over = interrupt.transaction_over;
        try writeFatal(writer, over.sqlstate, over.text);
    }

    fn checkEnded(self: *const Connection, err: anyerror) error{SessionEnded}!void {
        if (err != error.Stopped) return;
        const db = self.db;
        if (db.advisory_locks.hasToLeave() or interrupt.isTransactionOver(db)) {
            return error.SessionEnded;
        }
    }

    /// Runs the statements of a Query message.
    ///
    /// Several statements in one message are one transaction, as in PostgreSQL: the first one that
    /// fails undoes the others. COMMIT and ROLLBACK end it, and BEGIN makes it one of the client.
    /// The unnamed statement of the extended protocol is gone after it.
    pub fn handleSimpleQuery(self: *Connection, message: wire.Query, writer: *Writer) !void {
        self.db.noteQuery(message.query);
        self.close(&self.statements, "");
        self.endImplicit() catch |err| try self.writeError(writer, err);
        self.statement_start = 0;
        var query: SimpleQuery = .{
            .text = message.query,
            .statements = .init(message.query),
            .has_several = hasSeveral(message.query),
        };
        try self.runQuery(&query, writer);
    }

    /// Runs the rest of a Query message, up to the next COPY that needs data.
    fn runQuery(self: *Connection, query: *SimpleQuery, writer: *Writer) !void {
        self.runSimpleQuery(query, writer) catch |err|
            return self.failQuery(query, err, writer);
        if (self.copying == null) try self.writeReady(writer);
    }

    /// No other statement of a message runs after one that has failed.
    fn failQuery(
        self: *Connection,
        query: *const SimpleQuery,
        err: anyerror,
        writer: *Writer,
    ) !void {
        try self.checkEnded(err);
        try self.writeNotices(writer);
        const why = self.takeDetail(); // The next statement forgets it.
        self.abortTransaction();
        try writeFailure(writer, why.failure(err), query.text, self.statement_start);
        try self.writeReady(writer);
    }

    pub fn handleParse(self: *Connection, message: wire.Parse, writer: *Writer) !void {
        self.db.noteQuery(message.query);
        self.parse(&message) catch |err| {
            try self.checkEnded(err);
            const why = self.takeDetail();
            self.abortTransaction();
            self.awaits_sync = true;
            return writeFailure(writer, why.failure(err), message.query, 0);
        };
        try writeEmpty(writer, .parse_complete);
    }

    pub fn handleBind(self: *Connection, message: wire.Bind, writer: *Writer) !void {
        self.bind(&message) catch |err| return self.fail(writer, err);
        try writeEmpty(writer, .bind_complete);
    }

    pub fn handleDescribe(
        self: *Connection,
        target_type: u8,
        name: []const u8,
        writer: *Writer,
    ) !void {
        self.describe(target_type, name, writer) catch |err| return self.fail(writer, err);
    }

    /// Runs a portal and sends its rows, or the next ones. `max_rows` is 0 for all of them.
    pub fn handleExecute(
        self: *Connection,
        portal_name: []const u8,
        max_rows: i32,
        writer: *Writer,
    ) !void {
        self.execute(portal_name, max_rows, writer) catch |err| return self.fail(writer, err);
    }

    pub fn handleClose(
        self: *Connection,
        target_type: u8,
        name: []const u8,
        writer: *Writer,
    ) !void {
        switch (target_type) {
            'S' => {
                self.close(&self.statements, name);
                _ = self.db.named.remove(self.db.allocator, name);
            },
            'P' => {
                self.close(&self.portals, name);
                if (self.db.cursors.find(name)) |cursor| self.db.cursors.remove(cursor);
            },
            else => return self.fail(writer, error.InvalidMessage),
        }
        try writeEmpty(writer, .close_complete);
    }

    /// Ends the transaction of the statements since the last Sync, unless the client has begun it.
    pub fn handleSync(self: *Connection, writer: *Writer) !void {
        self.awaits_sync = false;
        self.endImplicit() catch |err| try self.writeError(writer, err);
        try self.writeReady(writer);
    }

    fn writeReady(self: *Connection, writer: *Writer) !void {
        try self.writeNotices(writer);
        try self.db.noteStandby();
        while (try self.db.config.takeReport()) |setting| try writeSetting(writer, setting);
        const status = self.transactionStatus();
        if (status == .idle) {
            self.closeAll(&self.portals); // They end with their transaction.
            try self.writeNotifications(writer);
        }
        try (wire.ReadyForQuery{ .status = status }).write(writer);
        self.db.noteRest(status == .failed_transaction);
        self.is_idle = true;
    }

    /// What functions and triggers have told since the last time.
    fn writeNotices(self: *Connection, writer: *Writer) !void {
        defer self.db.notices.clear();
        for (self.db.notices.items.items) |*notice| try writeNotice(writer, notice);
    }

    /// What other sessions have told this one. It has no transaction.
    pub fn writeNotifications(self: *Connection, writer: *Writer) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        while (try self.db.takeNotification(arena.allocator())) |own| {
            try (wire.NotificationResponse{
                .session = own.session,
                .channel = own.channel,
                .payload = own.payload,
            }).write(writer);
            _ = arena.reset(.retain_capacity);
        }
    }

    /// Tells the client about an error in the extended protocol.
    fn fail(self: *Connection, writer: *Writer, err: anyerror) !void {
        try self.checkEnded(err);
        try self.writeNotices(writer);
        const why = self.takeDetail();
        self.abortTransaction();
        self.awaits_sync = true;
        try writeFailure(writer, why.failure(err), "", 0);
    }

    fn writeError(self: *Connection, writer: *Writer, err: anyerror) !void {
        const why = self.takeDetail();
        try writeFailure(writer, why.failure(err), "", 0);
    }

    /// What the database knows of its last error. An error that does not come from it finds
    /// nothing there afterwards.
    fn takeDetail(self: *Connection) silica.failure.Detail {
        defer self.db.detail = .{};
        return self.db.detail;
    }

    // ── Transactions ──

    fn transactionStatus(self: *const Connection) wire.TransactionStatus {
        if (self.db.current_txn == null) return .idle;
        return if (self.is_aborted) .failed_transaction else .in_transaction;
    }

    /// After an error, nothing of the transaction is committed, as in PostgreSQL. A client that
    /// does not look at the answers would commit one half of its changes otherwise.
    fn abortTransaction(self: *Connection) void {
        const txn = &(self.db.current_txn orelse return);
        if (self.is_implicit) return self.rollBackOpenTransaction();
        self.is_aborted = true;
        // Without a savepoint there is no way back, so nobody else has to wait for the client.
        if (txn.savepoints.items.len == 0) self.db.failTransaction();
    }

    /// Whether `command` is one of those that an aborted transaction takes. The others are errors.
    fn checkAborted(self: *const Connection, command: Command) !void {
        if (!self.is_aborted or command == .commit or command == .rollback) return;
        return error.TransactionAborted;
    }

    /// Note what a statement that succeeded has done to an aborted transaction.
    fn endAborted(self: *Connection, command: Command) void {
        assert(!self.is_aborted or command == .rollback); // It goes back to a savepoint, or ends.
        self.is_aborted = false;
    }

    /// Roll back what nobody can commit any more, such as the transaction of a client that is gone.
    fn rollBackOpenTransaction(self: *Connection) void {
        if (self.db.current_txn == null) return;
        self.runWithoutAnswer("ROLLBACK") catch |err| {
            log.warn("cannot roll back a transaction: {t}", .{err});
        };
        self.is_implicit = false;
        self.is_aborted = false;
    }

    /// Commit the statements since the last Sync, if the client has begun no transaction itself.
    fn endImplicit(self: *Connection) !void {
        if (!self.is_implicit) return;
        self.is_implicit = false;
        try self.db.commitUnasked();
    }

    /// COMMIT of an aborted transaction takes it back.
    fn commitAborted(self: *Connection, sql: []const u8) !void {
        assert(self.is_aborted);
        const command: Command = .commit;
        if (!command.isChained(sql)) return self.rollBackOpenTransaction();
        try self.runWithoutAnswer("ROLLBACK AND CHAIN");
        self.is_aborted = false;
    }

    fn runWithoutAnswer(self: *Connection, sql: []const u8) !void {
        var result = try self.db.execSQL(sql);
        result.close(self.allocator);
    }

    /// What a statement does. EXECUTE does what the statement does that it runs.
    fn commandOf(self: *const Connection, sql: []const u8) Command {
        const own: Command = .of(sql);
        if (own != .execute) return own;
        return .of(silica.named_statement.queryOf(self.db, sql) orelse return own);
    }

    /// Forgets the statements that the session does not know by their name any more.
    fn dropForgotten(self: *Connection) !void {
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(self.allocator);
        var known = self.statements.keyIterator();
        while (known.next()) |name| {
            if (name.len == 0 or self.db.named.get(name.*) != null) continue;
            try names.append(self.allocator, name.*);
        }
        for (names.items) |name| self.close(&self.statements, name);
    }

    /// The statement with a name, which PREPARE can have made.
    fn statementNamed(self: *Connection, name: []const u8) !*const Statement {
        if (self.statements.getPtr(name)) |known| return known;
        const named = self.db.named.get(name) orelse
            return silica.named_statement.isMissing(self.db, name);
        var statement: Statement = .{ .arena = .init(self.allocator) };
        errdefer statement.deinit();
        const arena = statement.arena.allocator();
        statement.query = try arena.dupe(u8, named.query);
        const parameter_oids = try arena.alloc(i32, named.parameters.len);
        for (parameter_oids, named.parameters) |*to, target| to.* = value_format.oidOf(target);
        try self.readStatement(&statement, parameter_oids);
        const own_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(own_name);
        try self.statements.put(self.allocator, own_name, statement);
        return self.statements.getPtr(name).?;
    }

    // ── The simple protocol ──

    fn hasSeveral(query: []const u8) bool {
        var statements: StatementIterator = .init(query);
        for (0..2) |_| _ = statements.next() orelse statements.last() orelse return false;
        return true;
    }

    /// Run the statements of a simple query up to the first one that fails, or that needs data.
    fn runSimpleQuery(self: *Connection, query: *SimpleQuery, writer: *Writer) !void {
        while (query.statements.next() orelse query.statements.last()) |sql| {
            query.count += 1;
            self.statement_start = silica.failure.positionOf(query.text, sql).?;
            if (silica.copy.clientDirection(self.allocator, sql) == .from) {
                try self.checkAborted(.copy);
                if (query.has_several) try self.beginImplicit();
                return self.startCopy(sql, query, writer);
            }
            if (query.has_several and !self.commandOf(sql).beginsOrEnds()) {
                try self.beginImplicit();
            }
            try self.runSimpleStatement(sql, writer);
        }
        try self.endImplicit();
        if (query.count == 0) try (wire.EmptyQueryResponse{}).write(writer);
    }

    fn runSimpleStatement(self: *Connection, sql: []const u8, writer: *Writer) !void {
        const command = self.commandOf(sql);
        try self.checkAborted(command);
        if (command == .commit and self.is_aborted) {
            try self.commitAborted(sql);
            return Command.rollback.writeTag(writer, 0, "");
        }
        try self.checkInBlock(command, sql);
        if (command.begins() and self.is_implicit) {
            try self.adoptImplicit(sql);
            return command.writeTag(writer, 0, "");
        }
        if (command == .raft) return self.runRaft(sql, writer);
        if (silica.copy.clientDirection(self.allocator, sql) == .to) {
            const count = try copy_stream.writeRows(self.db, sql, writer);
            return command.writeTag(writer, count, "");
        }
        var arena: AstArena = .init(self.allocator);
        defer arena.deinit();
        var described: Database.DescribedRows = .{ .arena = &arena };
        var result = try self.db.execDescribed(sql, &described);
        defer result.close(self.allocator);
        try checkMessage(command, result.message, writer);
        self.endAborted(command);
        try self.noteImplicitEnd();
        if (command == .deallocate or command == .discard) try self.dropForgotten();
        if (command == .discard) self.recent.clear();

        var row_count: u64 = 0;
        try self.writeNotices(writer); // The description of the rows would forget them.
        if (result.rows != null) {
            const columns = described.columns orelse
                (try self.db.describeResult(&arena, sql, &result)).columns orelse
                return error.UnexpectedRows;
            const gpa = arena.allocator();
            if (result.is_binary) {
                try writeBinaryRows(gpa, columns, result.rows.?, writer);
            } else row_count = try self.writeTextRows(gpa, columns, &result, writer);
        }
        const has_rows = command == .select and result.rows != null;
        const count = if (has_rows) row_count else result.rows_affected;
        try self.writeNotices(writer);
        try command.writeTag(writer, count, result.message);
    }

    fn runRaft(self: *Connection, sql: []const u8, writer: *Writer) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const statement: raft_statement.Statement = try .parse(sql);
        const rows = try self.raftRows(gpa, &statement);
        const columns = statement.columnsOf() orelse return Command.raft.writeTag(writer, 0, "");
        try writeRowDescription(gpa, writer, columns, &.{});
        const formats = try gpa.alloc(Format, columns.len);
        @memset(formats, .text);
        for (rows) |row| try writeRow(gpa, writer, row, columns, formats);
        try Command.raft.writeTag(writer, rows.len, "");
    }

    fn raftRows(
        self: *Connection,
        arena: Allocator,
        statement: *const raft_statement.Statement,
    ) ![]const []const Value {
        const group = self.group orelse return error.NotInGroup;
        // A change is a transaction of its own.
        if (statement.* != .status and self.db.current_txn != null) {
            return error.TransactionInProgress;
        }
        if (statement.* != .status) try self.db.checkSuperuser("change the group");
        return raft_statement.run(arena, group, statement);
    }

    fn writeRow(
        arena: Allocator,
        writer: *Writer,
        values: []const Value,
        columns: []const Column,
        formats: []const Format,
    ) !void {
        const fields = try arena.alloc(?[]const u8, columns.len);
        for (fields, values, columns, formats) |*field, value, column, format| {
            field.* = try value_format.encode(arena, value, column.type, format);
        }
        try (wire.DataRow{ .columns = fields }).write(writer);
    }

    /// As `writeTextRows`, for a BINARY cursor.
    fn writeBinaryRows(
        arena: Allocator,
        columns: []const Column,
        rows: silica.executor.RowIterator,
        writer: *Writer,
    ) !void {
        const formats = try arena.alloc(Format, columns.len);
        @memset(formats, .binary);
        try writeRowDescription(arena, writer, columns, formats);
        while (try rows.lend()) |next_row| {
            var row = next_row;
            defer row.deinit();
            try writeRow(arena, writer, row.values, columns, formats);
        }
    }

    /// Writes the description of the rows and the rows. A column whose type nobody knows before has
    /// the one of its values.
    fn writeTextRows(
        self: *Connection,
        arena: Allocator,
        columns: []const Column,
        result: *QueryResult,
        writer: *Writer,
    ) !u64 {
        var messages: Writer.Allocating = .init(self.allocator);
        defer messages.deinit();
        const seen = try arena.alloc(SeenType, columns.len);
        for (seen, columns) |*to, column| to.* = .{ .column = column.type };

        var row_arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer row_arena.deinit();
        var row_count: u64 = 0;
        const rows = result.rows.?;
        while (try rows.lend()) |next_row| : (row_count += 1) {
            var row = next_row;
            defer row.deinit();
            if (row.values.len != columns.len) return error.UnexpectedRows;
            _ = row_arena.reset(.retain_capacity);
            const fields = try row_arena.allocator().alloc(?[]const u8, columns.len);
            for (fields, row.values, seen) |*field, value, *column| {
                field.* = try column.text(row_arena.allocator(), value);
            }
            try (wire.DataRow{ .columns = fields }).write(&messages.writer);
        }

        const described = try arena.dupe(Column, columns);
        for (described, seen) |*column, own| column.type = own.type();
        try writeRowDescription(arena, writer, described, &.{});
        try writer.writeAll(messages.written());
        return row_count;
    }

    // ── COPY ... FROM STDIN ──

    /// `rest` is what comes after the COPY in its message.
    fn startCopy(
        self: *Connection,
        sql: []const u8,
        rest: ?*const SimpleQuery,
        writer: *Writer,
    ) !void {
        assert(self.copying == null);
        const copying = try self.allocator.create(Copying);
        errdefer self.allocator.destroy(copying);
        copying.rest = null;
        if (rest) |query| {
            // The message is gone when the data comes.
            copying.rest = query.*;
            const text = try self.allocator.dupe(u8, query.text);
            copying.rest.?.text = text;
            copying.rest.?.statements.tokenizer.source = text;
        }
        errdefer if (copying.rest) |query| self.allocator.free(query.text);
        try copying.input.open(self.db, sql);
        self.copying = copying;
        try copying.input.writeResponse(writer);
    }

    /// Returns what comes after it in a simple query. The caller frees the text of that.
    fn closeCopy(self: *Connection) ?SimpleQuery {
        const copying = self.copying orelse return null;
        self.copying = null;
        copying.input.close();
        defer self.allocator.destroy(copying);
        return copying.rest;
    }

    fn handleCopyMessage(
        self: *Connection,
        kind: wire.FrontendMessageType,
        payload: []const u8,
        writer: *Writer,
    ) !void {
        const input = &self.copying.?.input;
        const count = switch (kind) {
            .copy_data => return input.give(payload) catch |err| self.failCopy(err, writer),
            // Some clients send a Sync together with the statement, and one after the data.
            .flush, .sync => return,
            .copy_done => input.finish(),
            .copy_fail => failed: {
                const reason = std.mem.trimEnd(u8, payload, "\x00");
                const text = "COPY from stdin failed: {s}";
                break :failed self.db.failAs("57014", error.ExecutionError, "", text, .{reason});
            },
            else => failed: {
                const text = "the message {t} came instead of the data of COPY";
                break :failed self.db.failAs("08P01", error.ExecutionError, "", text, .{kind});
            },
        } catch |err| return self.failCopy(err, writer);
        const rest = self.closeCopy();
        try Command.copy.writeTag(writer, count, "");
        var query = rest orelse return;
        defer self.allocator.free(query.text);
        try self.runQuery(&query, writer);
    }

    fn failCopy(self: *Connection, err: anyerror, writer: *Writer) !void {
        const rest = self.closeCopy() orelse return self.fail(writer, err);
        defer self.allocator.free(rest.text);
        try self.failQuery(&rest, err, writer);
    }

    // ── The extended protocol ──

    fn parse(self: *Connection, message: *const wire.Parse) !void {
        const name = message.statement_name;
        if (self.db.named.get(name) != null) return silica.named_statement.exists(self.db, name);
        if (name.len > 0) self.close(&self.statements, name) else self.replaceUnnamed();
        var statement = try self.statementOf(message);
        errdefer statement.deinit();
        const own_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(own_name);
        if (name.len > 0) try self.shareName(name, &statement);
        errdefer _ = self.db.named.remove(self.db.allocator, name);
        try self.statements.put(self.allocator, own_name, statement);
    }

    fn replaceUnnamed(self: *Connection) void {
        const unnamed = self.statements.fetchRemove("") orelse return;
        self.allocator.free(unnamed.key);
        self.recent.keep(self.allocator, unnamed.value);
    }

    fn statementOf(self: *Connection, message: *const wire.Parse) !Statement {
        if (message.statement_name.len == 0 and !self.is_aborted) {
            if (try self.takeRecent(message)) |statement| return statement;
        }
        const query = message.query;
        var statements: StatementIterator = .init(query);
        const is_empty = (statements.next() orelse statements.last()) == null;
        const command: Command = .of(query);
        if (!is_empty) try self.checkAborted(command);
        var statement: Statement = .{ .arena = .init(self.allocator), .is_empty = is_empty };
        errdefer statement.deinit();
        statement.query = try statement.arena.allocator().dupe(u8, query);
        if (command == .raft) {
            statement.columns = (try raft_statement.Statement.parse(statement.query)).columnsOf();
        } else if (!is_empty) {
            try self.readStatement(&statement, message.param_types);
        }
        return statement;
    }

    /// What an earlier message has made of the same text, if it is still true.
    fn takeRecent(self: *Connection, message: *const wire.Parse) !?Statement {
        var statement = self.recent.take(message.query, message.param_types) orelse return null;
        errdefer statement.deinit();
        const footprint = &statement.basis.?.footprint; // `Recent` keeps none without a plan.
        if (try self.db.isUnchanged(statement.query, footprint)) return statement;
        statement.deinit();
        return null;
    }

    /// Lets EXECUTE and DEALLOCATE find the statement.
    fn shareName(self: *Connection, name: []const u8, statement: *const Statement) !void {
        const parameters = try self.allocator.alloc(Target, statement.parameter_oids.len);
        defer self.allocator.free(parameters);
        for (parameters, statement.parameter_oids) |*to, type_oid| {
            to.* = value_format.typeOf(type_oid);
        }
        try self.db.named.add(self.db.allocator, &.{
            .name = name,
            .text = statement.query,
            .query = statement.query,
            .is_sql = false,
            .parameters = parameters,
            .columns = statement.columns,
            .prepared_at = std.Io.Clock.real.now(self.db.io).toMicroseconds(),
        });
    }

    /// Finds the types of the parameters and the columns. `given_oids` has the types that the
    /// client knows, and 0 for the others.
    fn readStatement(self: *Connection, statement: *Statement, given_oids: []const i32) !void {
        const arena = statement.arena.allocator();
        statement.given_oids = try arena.dupe(i32, given_oids);
        const given = try arena.alloc(Target, given_oids.len);
        for (given, given_oids) |*target, given_oid| target.* = value_format.typeOf(given_oid);

        assert(statement.basis == null);
        const basis: *Basis = try .create(self.allocator);
        statement.basis = basis; // It goes with the statement.
        const query = statement.query;
        const footprint = &basis.footprint;
        const description = try self.db.describeNoting(&statement.arena, query, given, footprint);
        const parameter_oids = try arena.alloc(i32, description.parameters.len);
        for (parameter_oids, description.parameters, 0..) |*to, target, i| {
            const is_given = i < given_oids.len and given_oids[i] != 0;
            to.* = if (is_given) given_oids[i] else value_format.oidOf(target);
        }
        statement.parameter_oids = parameter_oids;
        statement.columns = description.columns;
    }

    fn readParameters(
        self: *Connection,
        arena: Allocator,
        parameter_oids: []const i32,
        message: *const wire.Bind,
    ) ![]const Value {
        const count = parameter_oids.len;
        if (message.param_values.len != count) return error.ParameterCountMismatch;
        // A value that its type does not take tells the session why.
        const outer = silica.interrupt.begin(self.db);
        defer silica.interrupt.end(outer);
        const values = try arena.alloc(Value, count);
        for (values, message.param_values, parameter_oids, 0..) |*value, bytes, type_oid, i| {
            const format = try formatOf(message.param_formats, count, i);
            // The message is gone when the portal runs.
            const own_bytes = try arena.dupe(u8, bytes orelse {
                value.* = .null_value;
                continue;
            });
            value.* = value_format.decode(arena, own_bytes, type_oid, format) catch |err|
                return self.failParameter(message.portal_name, i + 1, format, err);
        }
        return values;
    }

    /// Returns `err`, and the message of it says which parameter it was.
    fn failParameter(
        self: *Connection,
        portal: []const u8,
        number: usize,
        format: Format,
        err: value_format.Error,
    ) value_format.Error {
        if (err == error.OutOfMemory) return err;
        const detail = &self.db.detail;
        if (!detail.isAbout(err)) {
            const plain = silica.failure.describe(err);
            detail.set(err, plain.sqlstate, null, "{s}", .{plain.message});
        }
        const value = if (format == .text) " = '...'" else "";
        if (portal.len == 0) {
            detail.place("unnamed portal parameter ${d}{s}", .{ number, value });
        } else {
            detail.place("portal \"{s}\" parameter ${d}{s}", .{ portal, number, value });
        }
        return err;
    }

    fn bind(self: *Connection, message: *const wire.Bind) !void {
        const name = message.portal_name;
        const is_cursor = self.db.cursors.find(name) != null;
        if (is_cursor or (name.len > 0 and self.portals.contains(name))) {
            return silica.cursor.exists(self.db, name);
        }
        self.close(&self.portals, name);
        const statement = try self.statementNamed(message.statement_name);
        if (!statement.is_empty) try self.checkAborted(.of(statement.query));

        var portal: Portal = .{ .arena = .init(self.allocator), .is_empty = statement.is_empty };
        errdefer portal.deinit();
        const arena = portal.arena.allocator();
        portal.query = try arena.dupe(u8, statement.query);
        self.db.useTimeZone();
        portal.parameters = try self.readParameters(arena, statement.parameter_oids, message);
        const types = try arena.alloc(Target, statement.parameter_oids.len);
        for (types, statement.parameter_oids) |*to, type_oid| to.* = value_format.typeOf(type_oid);
        portal.parameter_types = types;
        const is_fetch = Command.of(statement.query) == .fetch;
        const fetched = if (is_fetch) try self.fetchedColumns(arena, portal.query) else null;
        if (fetched orelse statement.columns) |columns| {
            const own_columns = try arena.dupe(Column, columns);
            for (own_columns) |*column| column.name = try arena.dupe(u8, column.name);
            portal.columns = own_columns;
            const formats = try arena.alloc(Format, columns.len);
            for (formats, 0..) |*format, i| {
                format.* = try formatOf(message.result_formats, columns.len, i);
            }
            portal.formats = formats;
        }

        if (statement.basis) |basis| if (!is_fetch) {
            portal.basis = basis.share();
        };

        const own_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(own_name);
        try self.portals.put(self.allocator, own_name, portal);
    }

    /// The columns of a FETCH. The cursor can be another one than when the client has prepared it.
    fn fetchedColumns(self: *Connection, arena: Allocator, query: []const u8) !?[]const Column {
        var own: AstArena = .init(self.allocator);
        defer own.deinit();
        const description = try self.db.describe(&own, query, &.{});
        const columns = try arena.dupe(Column, description.columns orelse return null);
        for (columns) |*column| column.name = try arena.dupe(u8, column.name);
        return columns;
    }

    fn describe(
        self: *Connection,
        target_type: u8,
        name: []const u8,
        writer: *Writer,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const columns, const formats = switch (target_type) {
            'S' => blk: {
                const statement = try self.statementNamed(name);
                const parameters = statement.parameter_oids;
                try (wire.ParameterDescription{ .param_types = parameters }).write(writer);
                break :blk .{ statement.columns, @as([]const Format, &.{}) };
            },
            'P' => blk: {
                if (self.portals.getPtr(name)) |portal| {
                    break :blk .{ portal.columns, portal.formats };
                }
                const cursor = self.db.cursors.find(name) orelse return error.PortalNotFound;
                const formats = try arena.allocator().alloc(Format, cursor.columns.len);
                @memset(formats, if (cursor.is_binary) .binary else .text);
                const shown = try cursor.columnsFor(arena.allocator());
                break :blk .{ @as(?[]const Column, shown), @as([]const Format, formats) };
            },
            else => return error.InvalidMessage,
        };
        if (columns) |described| {
            try writeRowDescription(arena.allocator(), writer, described, formats);
        } else {
            try (wire.NoData{}).write(writer);
        }
    }

    fn execute(
        self: *Connection,
        portal_name: []const u8,
        max_rows: i32,
        writer: *Writer,
    ) !void {
        const portal = self.portals.getPtr(portal_name) orelse return error.PortalNotFound;
        self.db.noteQuery(portal.query);
        if (portal.is_empty) return (wire.EmptyQueryResponse{}).write(writer);
        const has_rows = portal.columns != null;
        if (portal.outcome != null and !has_rows) return error.PortalDone;
        const direction = silica.copy.clientDirection(self.allocator, portal.query);
        if (direction) |known| return self.copyPortal(portal, known, writer);
        if (portal.outcome == null) {
            const outcome = try self.runPortal(portal);
            try self.writeNotices(writer);
            try checkMessage(outcome.command, outcome.message, writer);
            self.endAborted(outcome.command);
            portal.outcome = outcome;
        }

        const outcome = &portal.outcome.?;
        const first = outcome.rows_sent;
        const rest = outcome.row_ends.len - first;
        const limit = if (max_rows > 0) @as(usize, @intCast(max_rows)) else std.math.maxInt(usize);
        const count = @min(rest, limit);
        if (count > 0) {
            const start = if (first == 0) 0 else outcome.row_ends[first - 1];
            try writer.writeAll(outcome.rows[start..outcome.row_ends[first + count - 1]]);
            outcome.rows_sent += count;
        }
        // As PostgreSQL, which does not look for a row after the last one that it was asked for.
        if (count == limit) return writeEmpty(writer, .portal_suspended);
        const tag_count = if (has_rows) count else outcome.rows_affected;
        try outcome.command.writeTag(writer, tag_count, outcome.message);
    }

    /// Runs a COPY with STDIN or STDOUT.
    fn copyPortal(
        self: *Connection,
        portal: *Portal,
        direction: silica.ast.CopyDirection,
        writer: *Writer,
    ) !void {
        try self.checkAborted(.copy);
        portal.outcome = .nothing(.copy);
        try self.beginImplicit();
        if (direction == .from) return self.startCopy(portal.query, null, writer);
        const count = try copy_stream.writeRows(self.db, portal.query, writer);
        try Command.copy.writeTag(writer, count, "");
    }

    /// The statements up to the next Sync, or of one Query message, are one transaction.
    fn beginImplicit(self: *Connection) !void {
        if (self.db.current_txn != null) return;
        try self.db.beginUnasked();
        self.is_implicit = true;
    }

    /// BEGIN behind other statements. Their transaction is the one of the client from now on.
    fn adoptImplicit(self: *Connection, sql: []const u8) !void {
        const modes = Command.modesOf(sql);
        if (modes.len > 0) {
            const text = try std.mem.concat(self.allocator, u8, &.{ "SET TRANSACTION ", modes });
            defer self.allocator.free(text);
            try self.runWithoutAnswer(text);
        }
        self.db.current_txn.?.is_open_ended = false;
        self.is_implicit = false;
    }

    /// COMMIT and ROLLBACK end the transaction of the statements before them too.
    fn noteImplicitEnd(self: *Connection) !void {
        if (!self.is_implicit or self.db.current_txn != null) return;
        self.is_implicit = false;
        try silica.notice.warn(self.db, "25P01", "there is no transaction in progress", .{});
    }

    /// Whether the client has begun the transaction that is open.
    fn isInBlock(self: *const Connection) bool {
        return self.db.current_txn != null and !self.is_implicit;
    }

    fn checkInBlock(self: *Connection, command: Command, sql: []const u8) !void {
        if (self.isInBlock()) return;
        const words = command.ofBlock(sql) orelse return;
        const text = "{s} can only be used in transaction blocks";
        return self.db.refuse("25P01", "", text, .{words});
    }

    fn runPortal(self: *Connection, portal: *Portal) !Portal.Outcome {
        const arena = portal.arena.allocator();
        const given = self.commandOf(portal.query);
        try self.checkAborted(given);
        const is_commit_of_nothing = given == .commit and self.is_aborted;
        const command: Command = if (is_commit_of_nothing) .rollback else given;
        const nothing: Portal.Outcome = .nothing(command);
        if (is_commit_of_nothing) {
            try self.commitAborted(portal.query);
            return nothing;
        }
        try self.checkInBlock(command, portal.query);
        if (command.begins() and self.is_implicit) {
            try self.adoptImplicit(portal.query);
            return nothing;
        }
        const is_in_block = self.isInBlock();
        if (command == .discard) {
            if (is_in_block) return error.TransactionInProgress;
            try self.endImplicit();
        }
        if (command == .raft) {
            if (!is_in_block) try self.endImplicit();
            return self.runRaftPortal(portal);
        }
        const is_alone = command.beginsOrEnds() or command == .discard;
        // COMMIT in a procedure would end what the statements before it have done too.
        const is_first = self.db.current_txn == null;
        if (!is_alone) {
            try self.beginImplicit();
            if (self.is_implicit) self.db.current_txn.?.is_open_ended = is_first;
        }

        const outcome = self.runBound(portal);
        try self.noteImplicitEnd();
        var result = try outcome;
        defer result.close(self.allocator);
        if (command == .deallocate or command == .discard) try self.dropForgotten();

        var rows: Writer.Allocating = .init(arena);
        var row_ends: std.ArrayList(usize) = .empty;
        if (result.rows != null) {
            try self.encodeRows(portal, &result, &rows, &row_ends);
        }
        return .{
            .command = command,
            .rows_affected = result.rows_affected,
            .message = try arena.dupe(u8, result.message),
            .rows = rows.written(),
            .row_ends = row_ends.items,
        };
    }

    fn runRaftPortal(self: *Connection, portal: *Portal) !Portal.Outcome {
        const arena = portal.arena.allocator();
        const statement: raft_statement.Statement = try .parse(portal.query);
        const values = try self.raftRows(arena, &statement);
        var rows: Writer.Allocating = .init(arena);
        const row_ends = try arena.alloc(usize, values.len);
        for (values, row_ends) |row, *end| {
            try writeRow(arena, &rows.writer, row, portal.columns.?, portal.formats);
            end.* = rows.written().len;
        }
        return .{
            .command = .raft,
            .rows_affected = 0,
            .message = "",
            .rows = rows.written(),
            .row_ends = row_ends,
        };
    }

    fn runBound(self: *Connection, portal: *const Portal) !QueryResult {
        const query = portal.query;
        const has_columns = portal.basis != null and portal.columns != null;
        if (!has_columns and !portal.hasPlan()) return self.db.execSQL(query);
        if (portal.basis) |basis| if (basis.prepared) |*prepared| {
            defer prepared.unbind();
            try bindAll(prepared, portal.parameters);
            if (try prepared.executeIfCurrent()) |result| return result;
        };
        const held = try self.db.hold();
        defer held.letGo();
        if (has_columns) try self.checkColumns(portal, portal.basis.?);
        if (!portal.hasPlan()) return self.db.execSQL(query);
        var prepared = try self.db.prepareFor(self.allocator, query, portal.parameter_types);
        var is_kept = false;
        defer if (!is_kept) prepared.close();
        try bindAll(&prepared, portal.parameters);
        const result = try prepared.execute();
        const basis = portal.basis orelse return result;
        prepared.unbind();
        // The next portal of the statement finds it there.
        if (basis.prepared) |*old| old.close();
        basis.prepared = prepared;
        is_kept = true;
        return result;
    }

    fn bindAll(prepared: *silica.engine.PreparedStatement, values: []const Value) !void {
        for (0..prepared.shared.param_count) |i| try prepared.bind(i, values[i]);
    }

    /// The client knows the columns since Parse, and a table can have changed since. A driver that
    /// hears of it prepares the statement again.
    fn checkColumns(self: *Connection, portal: *const Portal, basis: *Basis) !void {
        if (try self.db.isUnchanged(portal.query, &basis.footprint)) return;
        var arena: AstArena = .init(self.allocator);
        defer arena.deinit();
        _ = basis.arena.reset(.retain_capacity);
        basis.footprint = .{ .arena = basis.arena.allocator() };
        const types = portal.parameter_types;
        const description =
            try self.db.describeNoting(&arena, portal.query, types, &basis.footprint);
        const known = portal.columns.?;
        const columns = description.columns orelse &.{};
        const is_same = columns.len == known.len and for (columns, known) |*column, *before| {
            if (value_format.oidOf(column.type) != value_format.oidOf(before.type)) break false;
            if (!std.mem.eql(u8, column.name, before.name)) break false;
        } else true;
        if (is_same) return;
        // The footprint is that of the other columns now.
        basis.footprint.path_key +%= 1;
        basis.footprint.version = .unknown;
        return silica.named_statement.hasChanged(self.db);
    }

    fn encodeRows(
        self: *Connection,
        portal: *const Portal,
        result: *QueryResult,
        messages: *Writer.Allocating,
        row_ends: *std.ArrayList(usize),
    ) !void {
        const columns = portal.columns orelse return error.UnexpectedRows;
        assert(portal.formats.len == columns.len);
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const rows = result.rows.?;
        while (try rows.lend()) |next_row| {
            var row = next_row;
            defer row.deinit();
            // The table can have changed since the client was told about the columns.
            if (row.values.len != columns.len) return error.UnexpectedRows;
            _ = arena.reset(.retain_capacity);
            try writeRow(arena.allocator(), &messages.writer, row.values, columns, portal.formats);
            try row_ends.append(messages.allocator, messages.written().len);
        }
    }
};

fn isWord(sql: []const u8, token: Token, word: []const u8) bool {
    return std.ascii.eqlIgnoreCase(token.lexeme(sql), word);
}

/// The type of a column of the simple protocol, whose rows are read before it is described.
const SeenType = struct {
    column: Target,
    seen: ?Target = null,
    /// Whether the values have no common type, so that they are just text for the client.
    is_mixed: bool = false,

    fn text(self: *SeenType, arena: Allocator, value: Value) !?[]const u8 {
        if (value == .null_value) return null;
        if (self.column.column_type != .untyped) {
            return value_format.encode(arena, value, self.column, .text) catch |err| switch (err) {
                error.OutOfMemory => err,
                else => {
                    self.is_mixed = true;
                    return try value_format.textOf(arena, value);
                },
            };
        }
        const own: Target = .ofValue(value);
        if (self.seen) |seen| {
            if (!std.meta.eql(seen, own)) self.is_mixed = true;
        } else {
            self.seen = own;
        }
        return try value_format.textOf(arena, value);
    }

    fn @"type"(self: *const SeenType) Target {
        if (self.is_mixed) return .{ .column_type = .text };
        return self.seen orelse self.column;
    }
};

/// The format code of the place `index`. A client can send one code for all places, or none, which
/// stands for text.
fn formatOf(codes: []const i16, places: usize, index: usize) !Format {
    if (codes.len > 1 and codes.len != places) return error.InvalidMessage;
    const code = switch (codes.len) {
        0 => return .text,
        1 => codes[0],
        else => codes[index],
    };
    return std.enums.fromInt(Format, code) orelse error.InvalidMessage;
}

/// Some statements for transactions tell in their message that they did nothing. The client gets
/// an error or a notice, as from PostgreSQL.
fn checkMessage(command: Command, message: []const u8, writer: *Writer) !void {
    const warning = "WARNING: ";
    const failure = "ERROR: ";
    if (std.mem.startsWith(u8, message, warning)) {
        return writeWarning(writer, "25P01", message[warning.len..]);
    }
    if (!std.mem.startsWith(u8, message, failure) or command == .explain) return;
    if (command == .begin or command == .start) {
        return writeWarning(writer, "25001", message[failure.len..]);
    }
    const is_savepoint = std.mem.endsWith(u8, message, "savepoint not found");
    return if (is_savepoint) error.SavepointNotFound else error.NoActiveTransaction;
}

/// ParameterStatus: what a setting is now.
pub fn writeSetting(writer: *Writer, setting: *const silica.config_manager.Setting) !void {
    const name = setting.definition.name;
    try (wire.ParameterStatus{ .name = name, .value = setting.value() }).write(writer);
}

fn writeWarning(writer: *Writer, sqlstate: *const [5:0]u8, message: []const u8) !void {
    try writeNotice(writer, &.{ .level = .warning, .sqlstate = sqlstate.*, .message = message });
}

fn writeNotice(writer: *Writer, notice: *const silica.notice.Notice) !void {
    const level = notice.level.name();
    const all = [_]wire.ErrorResponse.Field{
        .{ .code = 'S', .value = level },
        .{ .code = 'V', .value = level },
        .{ .code = 'C', .value = &notice.sqlstate },
        .{ .code = 'M', .value = notice.message },
        .{ .code = 'D', .value = notice.detail },
        .{ .code = 'H', .value = notice.hint },
    };
    // Only those that say something.
    var fields: [all.len]wire.ErrorResponse.Field = undefined;
    var count: usize = 0;
    for (all) |field| if (field.value.len > 0) {
        fields[count] = field;
        count += 1;
    };
    try (wire.ErrorResponse{
        .message_type = .notice_response,
        .fields = fields[0..count],
    }).write(writer);
}

/// `query` is the text of the client, whose byte `start` is the first one of the statement that has
/// failed. Empty if the place in it is of no use to the client.
fn writeFailure(
    writer: *Writer,
    failure: silica.failure.Failure,
    query: []const u8,
    start: usize,
) !void {
    var buffer: [20]u8 = undefined;
    var place: []const u8 = "";
    if (failure.position != null and query.len > 0) {
        // The protocol counts characters, and the first one is 1.
        const before = query[0..@min(query.len, start + failure.position.?)];
        const count = std.unicode.utf8CountCodepoints(before) catch before.len;
        place = try std.fmt.bufPrint(&buffer, "{d}", .{count + 1});
    }
    const object = &failure.object;
    const table = silica.schema.split(object.table);
    // Drivers know by this function of PostgreSQL that they have to prepare a statement again.
    const is_changed = std.mem.eql(u8, failure.message, silica.named_statement.changed_text);
    const all = [_]wire.ErrorResponse.Field{
        .{ .code = 'S', .value = "ERROR" },
        .{ .code = 'V', .value = "ERROR" },
        .{ .code = 'C', .value = failure.sqlstate },
        .{ .code = 'M', .value = failure.message },
        .{ .code = 'D', .value = failure.detail },
        .{ .code = 'H', .value = failure.hint },
        .{ .code = 'P', .value = place },
        .{ .code = 'W', .value = failure.context },
        .{ .code = 's', .value = if (object.table.len > 0) table.schema else "" },
        .{ .code = 't', .value = table.own },
        .{ .code = 'c', .value = object.column },
        .{ .code = 'n', .value = object.constraint },
        .{ .code = 'R', .value = if (is_changed) "RevalidateCachedQuery" else "" },
    };
    // Only those that say something.
    var fields: [all.len]wire.ErrorResponse.Field = undefined;
    var field_count: usize = 0;
    for (all) |field| {
        if (field.value.len == 0) continue;
        fields[field_count] = field;
        field_count += 1;
    }
    try (wire.ErrorResponse{ .fields = fields[0..field_count] }).write(writer);
}

/// Tells the client why the connection ends.
pub fn writeFatal(writer: *Writer, sqlstate: *const [5:0]u8, message: []const u8) !void {
    try (wire.ErrorResponse{ .fields = &.{
        .{ .code = 'S', .value = "FATAL" },
        .{ .code = 'V', .value = "FATAL" },
        .{ .code = 'C', .value = sqlstate },
        .{ .code = 'M', .value = message },
    } }).write(writer);
}

/// Writes a message that has nothing but its type.
fn writeEmpty(writer: *Writer, message_type: wire.BackendMessageType) !void {
    try writer.writeByte(@backingInt(message_type));
    try writer.writeInt(i32, 4, .big);
}

/// `formats` can be empty, for text.
fn writeRowDescription(
    arena: Allocator,
    writer: *Writer,
    columns: []const Column,
    formats: []const Format,
) !void {
    const fields = try arena.alloc(wire.RowDescription.Field, columns.len);
    for (fields, columns, 0..) |*field, column, i| {
        const type_oid = value_format.oidOf(column.type);
        const format: Format = if (formats.len > 0) formats[i] else .text;
        field.* = .{
            .name = column.name,
            .table_oid = 0,
            .column_attr_number = 0,
            .type_oid = type_oid,
            .type_size = value_format.sizeOf(type_oid),
            .type_modifier = value_format.modifierOf(column.type),
            .format_code = @backingInt(format),
        };
    }
    try (wire.RowDescription{ .fields = fields }).write(writer);
}
