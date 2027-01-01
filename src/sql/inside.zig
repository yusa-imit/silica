//! What functions and triggers do to the statement that they run in.
//!
//! Their SQL is a part of that statement: it has the same transaction, and what it writes goes
//! with the statement if that fails. The statement itself goes on with the tables as they were
//! when it began (`freeze`), as in PostgreSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const deferred = @import("deferred.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const explain_statement = @import("explain_statement.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const Listener = @import("../tx/notification.zig").Listener;
const Pages = @import("../storage/pages.zig").Pages;
const parser_mod = @import("parser.zig");
const Parser = parser_mod.Parser;
const typing = @import("typing.zig");
const Value = executor.Value;

pub const Rows = struct {
    /// Only if the caller wants them.
    columns: []const typing.Column = &.{},
    rows: []const []const Value = &.{},
    /// How many rows were changed, or read.
    count: u64 = 0,
};

pub const Wanted = struct {
    /// A query stops there. Null for all rows.
    rows_max: ?usize = null,
    has_columns: bool = false,
    shown: typing.Shown = .none,
};

/// Runs a query or a statement that changes rows as a part of the statement that is running.
/// `gpa` owns the result.
pub fn read(
    db: *Database,
    gpa: Allocator,
    stmt: ast.Stmt,
    wanted: Wanted,
) EngineError!Rows {
    // EXPLAIN tells nothing of what functions and triggers do.
    const scope = db.explainPart(null);
    defer db.leavePart(&scope);
    if (stmt == .explain or stmt == .show) return readAnswer(db, gpa, stmt, wanted);
    if (stmt != .select) try checkCanChange(db);

    const arena = try db.allocator.create(ast.AstArena);
    arena.* = .init(db.allocator);
    var rows: Rows = .{};
    const plan = plan: {
        errdefer {
            arena.deinit();
            db.allocator.destroy(arena);
        }
        const plan = try db.planOf(arena, stmt, &.{}, wanted.shown);
        if (wanted.has_columns) rows.columns = try columnsOf(db, gpa, arena, stmt, wanted.shown);
        break :plan plan;
    };
    // Cursors have the rows as they were.
    if (stmt != .select or plan.needsWriting()) db.keepOpenRows() catch |err| {
        arena.deinit();
        db.allocator.destroy(arena);
        return err;
    };
    var result = try db.executePlan(arena, plan);
    defer result.close(db.allocator);
    // What comes next sees what this has done.
    if (stmt != .select) try db.advanceStatement();
    rows.count = result.rows_affected;
    const iterator = result.rows orelse return rows;
    rows.rows = try takeRows(gpa, iterator, wanted.rows_max);
    if (stmt == .select) rows.count = rows.rows.len;
    return rows;
}

/// The rows of EXPLAIN or SHOW, which have no plan.
fn readAnswer(db: *Database, gpa: Allocator, stmt: ast.Stmt, wanted: Wanted) EngineError!Rows {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    var rows: Rows = .{};
    if (wanted.has_columns) rows.columns = try columnsOf(db, gpa, &arena, stmt, wanted.shown);
    var result = switch (stmt) {
        .explain => |*own| explained: {
            const changes = own.options.analyze and own.stmt.* != .select;
            if (changes) try checkCanChange(db);
            const answer = try explain_statement.execute(db, &arena, own);
            if (changes) try db.advanceStatement();
            break :explained answer;
        },
        .show => |own| try db.showSettings(own.parameter),
        else => unreachable, // SAFETY: the caller has looked.
    };
    defer result.close(db.allocator);
    rows.rows = try takeRows(gpa, result.rows.?, wanted.rows_max);
    rows.count = rows.rows.len;
    return rows;
}

fn takeRows(
    gpa: Allocator,
    iterator: executor.RowIterator,
    limit: ?usize,
) EngineError![]const []const Value {
    var list: std.ArrayList([]const Value) = .empty;
    const rows_max = limit orelse std.math.maxInt(usize);
    while (list.items.len < rows_max) {
        const next = iterator.next() catch |err| return engine.rowError(err);
        var row = next orelse break;
        defer row.deinit();
        const values = try gpa.alloc(Value, row.values.len);
        for (values, row.values) |*to, from| to.* = try from.dupe(gpa);
        try list.append(gpa, values);
    }
    return list.items;
}

pub fn checkCanChange(db: *Database) EngineError!void {
    if (!db.pages.is_writing) {
        const text = "a function cannot change rows where it is called here";
        return db.refuse("0A000", "", text, .{});
    }
    // SET TRANSACTION READ ONLY can stand before it.
    try db.checkNotReadOnly();
}

fn columnsOf(
    db: *Database,
    gpa: Allocator,
    arena: *ast.AstArena,
    stmt: ast.Stmt,
    shown: typing.Shown,
) EngineError![]const typing.Column {
    const known = try db.describeStatement(arena, stmt, &.{}, shown);
    const own = known.columns orelse return &.{};
    const columns = try gpa.alloc(typing.Column, own.len);
    for (columns, own) |*to, *column| {
        const name = try gpa.dupe(u8, column.name);
        to.* = .{ .name = name, .type = column.type };
    }
    return columns;
}

/// As `read`, for a statement whose rows nobody wants.
pub fn run(db: *Database, stmt: ast.Stmt) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    _ = try read(db, arena.allocator(), stmt, .{});
}

/// The statement of a text that a function has made. `arena` owns it.
pub fn parse(
    db: *Database,
    arena: *ast.AstArena,
    sql: []const u8,
    /// Of the trigger that the function belongs to.
    transition: ast.TransitionNames,
) EngineError!ast.Stmt {
    const gpa = arena.allocator();
    var parser = Parser.init(gpa, sql, arena) catch return EngineError.OutOfMemory;
    try db.restoreNames(&parser);
    parser.transition = transition;
    const stmt = parser.parseOnlyStatement() catch |err| {
        if (err == error.OutOfMemory) return EngineError.OutOfMemory;
        const why = try parser.failure(gpa);
        // The user has not written this text, so a place in it says nothing to them.
        db.detail.set(EngineError.ParseError, why.sqlstate, null, "{s}", .{why.message});
        return EngineError.ParseError;
    };
    return stmt orelse db.fail(EngineError.ParseError, "", "there is no statement", .{});
}

/// Runs a statement such as CREATE TABLE. Returns how many rows it has changed.
pub fn runText(
    db: *Database,
    sql: []const u8,
    effect: enum {
        changes_schema,
        /// Only the rows of a materialized view, which no statement around this one can change.
        fills_view,
    },
) EngineError!u64 {
    if (db.change_depth > 0 and effect == .changes_schema) {
        const text = "a function cannot change the schema while the statement that calls it " ++
            "changes rows";
        return db.refuse("55006", "", text, .{});
    }
    // The rows of a SELECT are read after its scope has ended. Without this, the text would be the
    // statement of the user, which forgets the function that is running.
    const outer_statement = db.statement;
    if (outer_statement == null) db.statement = "";
    defer db.statement = outer_statement;
    var result = try db.execSQLUnlocked(sql);
    defer result.close(db.allocator);
    return result.rows_affected;
}

// ── A statement and what runs in it ──

/// The tables as they were when a statement began.
pub const Frozen = struct { savepoint: u32, outer: Pages.Source };

/// From now on, the statement reads the tables as they are now, whatever its functions change.
pub fn freeze(db: *Database) EngineError!Frozen {
    assert(db.pages.is_writing);
    const savepoint = try db.newSavepoint();
    defer db.pages.source = .{ .past = .{
        .transaction = db.pages.transaction_count,
        .savepoint = savepoint,
    } };
    return .{ .savepoint = savepoint, .outer = db.pages.source };
}

pub fn thaw(db: *Database, frozen: *const Frozen) void {
    db.pages.source = frozen.outer;
    if (db.pages.is_writing) db.endSavepoint(frozen.savepoint);
}

/// Lets a function see what the statement and other functions have done. Returns what was read
/// before.
pub fn enterNow(db: *Database) EngineError!Pages.Source {
    try db.advanceStatement();
    return readNow(db);
}

/// From now on, the pages are read as they are now. Returns what was read before.
pub fn readNow(db: *Database) Pages.Source {
    const outer = db.pages.source;
    if (db.pages.is_writing) {
        db.pages.source = .{ .transaction = db.pages.transaction_count };
    }
    return outer;
}

/// Where a block with EXCEPTION begins.
pub const Guard = struct {
    /// Null if nothing can be changed.
    savepoint: ?u32,
    settings: usize,
    advisory_locks: usize,
    notifications: Listener.Mark,
    cursors: u64,
    waiting: ?deferred.Deferred.Mark,
    usage: usize,

    pub fn begin(db: *Database) EngineError!Guard {
        return .{
            .savepoint = if (db.pages.is_writing) try db.newSavepoint() else null,
            .settings = db.config.mark(),
            .advisory_locks = db.advisory_locks.mark(),
            .notifications = db.listener.mark(),
            .cursors = db.cursors.mark(),
            .waiting = if (db.current_txn) |*txn| txn.deferred.mark() else null,
            .usage = db.usage.mark(),
        };
    }

    /// Takes back what the block has done.
    pub fn takeBack(self: *const Guard, db: *Database) EngineError!void {
        db.cursors.closeSince(self.cursors);
        if (self.savepoint) |number| {
            if (!db.pages.is_writing) return EngineError.TransactionError;
            try db.takeBackTo(number);
        }
        db.config.rollbackTo(self.settings);
        db.useTimeZone();
        db.advisory_locks.giveBackTo(db.io, self.advisory_locks);
        db.listener.rollbackTo(self.notifications);
        if (self.waiting) |place| db.current_txn.?.deferred.rollbackTo(place);
        db.usage.rollbackTo(self.usage);
    }

    /// The changes that are left stay.
    pub fn end(self: *const Guard, db: *Database) void {
        const number = self.savepoint orelse return;
        if (db.pages.is_writing) db.endSavepoint(number);
    }
};
