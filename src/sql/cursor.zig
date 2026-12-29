//! Cursors: DECLARE, FETCH, MOVE and CLOSE. A program reads the rows of a query a few at a time
//! with one, and can go back to those that it has seen.
//!
//! The query begins to run with DECLARE, and its rows are read when FETCH asks for them, from the
//! tables as they were at DECLARE. So reading a large table takes little memory. Rows that the
//! program can go back to stay in memory: all with SCROLL, none with NO SCROLL, and without
//! either as long as they are few.
//!
//! A cursor ends with its transaction. One WITH HOLD goes on after the commit: if the transaction
//! has changed something, the rest of its rows is read then, because nobody else sees its pages.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const QueryResult = engine.QueryResult;
const executor = @import("executor.zig");
const Parser = @import("parser.zig").Parser;
const select_plan = @import("select_plan.zig");
const system_function = @import("system_function.zig");
const typing = @import("typing.zig");
const Column = typing.Column;
const Value = executor.Value;
const Token = @import("tokenizer.zig").Token;
const with_query = @import("with_query.zig");

/// How much the rows can have that a cursor keeps if its statement says nothing about SCROLL.
pub const kept_size_max = 1 << 20;

pub const Cursor = struct {
    /// Owns the texts and the columns.
    arena: std.heap.ArenaAllocator,
    gpa: Allocator,
    name: []const u8,
    /// The whole DECLARE.
    statement: []const u8,
    columns: []const Column = &.{},
    is_scroll: ?bool,
    is_held: bool,
    is_binary: bool,
    /// Whether the query has FOR UPDATE or the like.
    locks_rows: bool,
    /// In microseconds since 1970.
    declared_at: i64,
    /// A later one has a higher number.
    number: u64,
    /// Whether the transaction that has declared it is committed.
    is_kept: bool = false,

    /// Where new rows come from, up to the last one.
    source: ?QueryResult = null,
    has_failed: bool = false,
    /// The rows that have been read, if it can go back to them.
    seen: std.ArrayList([]Value) = .empty,
    seen_size: usize = 0,
    keeps_rows: bool,
    /// The number of the row that it is on, from 1 on. 0 before the first row.
    place: u64 = 0,
    /// It is behind the last row, which `place` has the number of.
    is_after: bool = false,

    /// The tables whose rows WHERE CURRENT OF can change. Their places stand behind the values of
    /// each row.
    tables: []const []const u8 = &.{},
    /// The places in the last row that it has read, for a cursor that does not keep its rows.
    current: []Value = &.{},

    fn destroy(self: *Cursor) void {
        self.closeSource();
        self.forgetRows();
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    fn closeSource(self: *Cursor) void {
        if (self.source) |*source| source.close(self.gpa);
        self.source = null;
    }

    fn forgetRows(self: *Cursor) void {
        for (self.seen.items) |values| engine.freeValues(self.gpa, values);
        self.seen.clearAndFree(self.gpa);
        self.seen_size = 0;
        self.keeps_rows = false;
    }

    /// Whether FETCH PRIOR can go to a row.
    pub fn canGoBack(self: *const Cursor) bool {
        return self.keeps_rows;
    }

    // ── Reading ──

    const Given = struct {
        values: []Value,
        /// Whether they belong to whoever gets them, and not to `seen`.
        is_own: bool,
    };

    /// Goes to the next row. Null if there is none.
    fn step(self: *Cursor, db: *Database) EngineError!?Given {
        if (self.is_after) return null;
        if (self.place < self.seen.items.len) {
            self.place += 1;
            return .{ .values = self.seen.items[@intCast(self.place - 1)], .is_own = false };
        }
        const values = try self.readNew(db) orelse {
            self.is_after = true;
            return null;
        };
        @memcpy(self.current, values[self.columns.len..]);
        self.place += 1;
        if (!self.keeps_rows) return .{ .values = values, .is_own = true };
        errdefer engine.freeValues(self.gpa, values);
        const size = executor.sizeOfRow(values);
        if (self.is_scroll == null and self.seen_size + size > kept_size_max) {
            self.forgetRows();
            return .{ .values = values, .is_own = true };
        }
        try self.seen.append(self.gpa, values);
        self.seen_size += size;
        assert(self.seen.items.len == self.place);
        return .{ .values = values, .is_own = false };
    }

    /// The caller owns the result.
    fn readNew(self: *Cursor, db: *Database) EngineError!?[]Value {
        const source = &(self.source orelse return null);
        // The time of the DECLARE is over.
        if (source._ops.?.open_rows) |rows| rows.deadline = db.deadline;
        const next = source.rows.?.next() catch |err| {
            self.has_failed = true;
            self.closeSource();
            return engine.rowError(err);
        };
        var row = next orelse {
            self.closeSource();
            return null;
        };
        const is_own = !row.is_lent and std.meta.eql(row.allocator, self.gpa);
        if (is_own) {
            row.freeNames();
            return row.values;
        }
        defer row.deinit();
        return try with_query.dupeValues(self.gpa, row.values);
    }

    // ── WHERE CURRENT OF ──

    /// Adds the places of the rows to the query, where each of its rows has one of a table.
    pub fn addPlaces(
        self: *Cursor,
        db: *Database,
        arena: *ast.AstArena,
        query: *ast.SelectStmt,
    ) EngineError!void {
        if (!hasRowsOfTables(query)) return;
        const locks = query.locking_clauses;
        if (locks.len == 0 and query.joins.len > 0) return;
        var tables: Tables = .{ .db = db, .query = query, .arena = arena.allocator() };
        if (query.from) |from| try tables.add(from);
        for (query.joins) |*join| try tables.add(join.table);
        const count = tables.names.items.len;
        if (count == 0) return;

        const own = self.arena.allocator();
        const names = try own.alloc([]const u8, count);
        for (names, tables.names.items) |*to, from| to.* = try own.dupe(u8, from);
        self.current = try own.alloc(Value, count);
        @memset(self.current, .null_value);
        self.tables = names;
        const parts = [_][]const ast.ResultColumn{ query.columns, tables.columns.items };
        query.columns = try std.mem.concat(arena.allocator(), ast.ResultColumn, &parts);
    }

    /// The place of the row of `table` that it is on.
    fn placeOf(self: *const Cursor, db: *Database, table: []const u8) EngineError!Value {
        var found: ?usize = null;
        for (self.tables, 0..) |name, i| if (std.mem.eql(u8, name, table)) {
            if (found == null) {
                found = i;
                continue;
            }
            const text = "cursor \"{s}\" has multiple FOR UPDATE/SHARE references to table \"{s}\"";
            return db.failAs("24000", EngineError.AnalysisError, "", text, .{ self.name, table });
        };
        const number = found orelse return self.hasNoPlace(db, table);
        if (self.place == 0 or self.is_after) {
            const text = "cursor \"{s}\" is not positioned on a row";
            return db.failAs("24000", EngineError.AnalysisError, "", text, .{self.name});
        }
        if (self.place > self.seen.items.len) return self.current[number];
        return self.seen.items[@intCast(self.place - 1)][self.columns.len + number];
    }

    fn hasNoPlace(self: *const Cursor, db: *Database, table: []const u8) EngineError {
        const err = EngineError.AnalysisError;
        if (self.locks_rows) {
            const text = "cursor \"{s}\" does not have a FOR UPDATE/SHARE reference " ++
                "to table \"{s}\"";
            return db.failAs("24000", err, "", text, .{ self.name, table });
        }
        const text = "cursor \"{s}\" is not a simply updatable scan of table \"{s}\"";
        return db.failAs("24000", err, "", text, .{ self.name, table });
    }

    // ── Moving ──

    /// Goes forward by `count` rows, or up to the end. Gives them to `out`, and says how many.
    fn goForward(self: *Cursor, db: *Database, count: ?u64, out: ?*Rows) EngineError!u64 {
        var given: u64 = 0;
        while (count == null or given < count.?) : (given += 1) {
            const row = try self.step(db) orelse break;
            if (out) |rows| {
                try rows.take(self, row);
            } else if (row.is_own) {
                engine.freeValues(self.gpa, row.values);
            }
        }
        return given;
    }

    fn goBack(self: *Cursor, db: *Database, count: ?u64, out: ?*Rows) EngineError!u64 {
        try self.checkGoesBack(db);
        var given: u64 = 0;
        while (count == null or given < count.?) : (given += 1) {
            if (!self.is_after) self.place -|= 1;
            self.is_after = false;
            if (self.place == 0) break;
            const values = self.seen.items[@intCast(self.place - 1)];
            if (out) |rows| try rows.take(self, .{ .values = values, .is_own = false });
        }
        return given;
    }

    fn checkGoesBack(self: *const Cursor, db: *Database) EngineError!void {
        if (self.keeps_rows) return;
        const text = "cursor can only scan forward";
        const err = db.failAs("55000", EngineError.AnalysisError, "", text, .{});
        db.detail.suggest("Declare it with SCROLL option to enable backward scan.", .{});
        return err;
    }

    /// The row that it is on, once more.
    fn stay(self: *Cursor, db: *Database, out: ?*Rows) EngineError!u64 {
        if (self.place == 0 or self.is_after) return 0;
        const rows = out orelse return 1;
        try self.checkGoesBack(db);
        const values = self.seen.items[@intCast(self.place - 1)];
        try rows.take(self, .{ .values = values, .is_own = false });
        return 1;
    }

    fn goTo(self: *Cursor, db: *Database, wanted: i64, out: ?*Rows) EngineError!u64 {
        if (wanted < 0) {
            try self.checkGoesBack(db);
            _ = try self.goForward(db, null, null);
            const distance = @abs(wanted);
            _ = try self.goBack(db, distance - 1, null);
            return self.goBack(db, 1, out);
        }
        const place: u64 = @intCast(wanted);
        if (place > self.place) {
            _ = try self.goForward(db, place - self.place - 1, null);
            return self.goForward(db, 1, out);
        }
        if (place == 0 and self.place == 0 and !self.is_after) return 0;
        try self.checkGoesBack(db);
        self.is_after = false;
        self.place = place;
        return self.stay(db, out);
    }

    fn move(self: *Cursor, db: *Database, step_: ast.CursorStep, out: ?*Rows) EngineError!u64 {
        switch (step_) {
            .to_end => return self.goForward(db, null, out),
            .to_start => return self.goBack(db, null, out),
            .to => |place| return self.goTo(db, place, out),
            .by => |count| {
                if (count == 0) return self.stay(db, out);
                if (count > 0) return self.goForward(db, @intCast(count), out);
                return self.goBack(db, @abs(count), out);
            },
            .past => |count| {
                if (count == 0) return self.stay(db, out);
                if (count > 0) {
                    _ = try self.goForward(db, @intCast(count - 1), null);
                    return self.goForward(db, 1, out);
                }
                _ = try self.goBack(db, @abs(count) - 1, null);
                return self.goBack(db, 1, out);
            },
        }
    }
};

/// Whether each row of the query stands for one of each table.
fn hasRowsOfTables(query: *const ast.SelectStmt) bool {
    if (query.distinct or query.distinct_on.len > 0 or query.set_operation != null) return false;
    if (query.group_by.len > 0 or query.group_by_spec != null or query.having != null) return false;
    for (query.columns) |*column| if (column.* == .expr) {
        for ([_]select_plan.Call{ .aggregate, .window }) |call| {
            if (select_plan.contains(call, column.expr.value)) return false;
        }
    };
    return true;
}

/// The tables of a query that have rows with a place.
const Tables = struct {
    db: *Database,
    query: *const ast.SelectStmt,
    arena: Allocator,
    names: std.ArrayList([]const u8) = .empty,
    /// The column with the place, for each of them.
    columns: std.ArrayList(ast.ResultColumn) = .empty,

    fn add(self: *Tables, ref: *const ast.TableRef) EngineError!void {
        switch (ref.*) {
            .joined => |*joined| {
                if (self.query.locking_clauses.len == 0) return;
                try self.add(joined.first);
                for (joined.joins) |*join| try self.add(join.table);
            },
            .table_name => |*table| {
                const alias = table.alias orelse table.name;
                if (!self.isWanted(alias)) return;
                if (!table.is_in_schema and self.isWithQuery(table.name)) return;
                if (!(self.db.catalog.tableExists(table.name) catch false)) return;
                const place = try self.arena.create(ast.Expr);
                place.* = .{ .column_ref = .{ .name = "ctid", .prefix = alias } };
                // As a `tid` it would be a text here, as for a client.
                const number = try self.arena.create(ast.Expr);
                number.* = .{ .cast = .{ .expr = place, .target_type = .type_bigint } };
                try self.names.append(self.arena, table.name);
                const column: ast.ResultColumn = .{ .expr = .{ .value = number, .alias = hidden } };
                try self.columns.append(self.arena, column);
            },
            else => {},
        }
    }

    /// A name that no statement has.
    const hidden = "\x01place";

    /// Whether FOR UPDATE names the table, if there is one that names some.
    fn isWanted(self: *const Tables, alias: []const u8) bool {
        const locks = self.query.locking_clauses;
        for (locks) |*lock| {
            if (lock.tables.len == 0) return true;
            for (lock.tables) |name| if (std.mem.eql(u8, name, alias)) return true;
        }
        return locks.len == 0;
    }

    fn isWithQuery(self: *const Tables, name: []const u8) bool {
        for (self.query.with.queries) |*own| if (std.mem.eql(u8, own.name, name)) return true;
        return false;
    }
};

/// What stands for `WHERE CURRENT OF name`: `ctid = place_function('name', 'table')`. A statement
/// cannot call the function itself.
pub const place_function = "\x00current_of";

/// Behind CURRENT OF, in a change of `table`, which the statement calls `alias`.
pub fn conditionOf(
    parser: *Parser,
    table: []const u8,
    alias: ?[]const u8,
) Parser.Error!*const ast.Expr {
    const gpa = parser.arena.allocator();
    const name = try parser.expectIdentifier();
    const place = try parser.arena.create(ast.Expr, .{
        .column_ref = .{ .name = "ctid", .prefix = alias orelse table },
    });
    const arguments = try gpa.alloc(*const ast.Expr, 2);
    arguments[0] = try parser.arena.create(ast.Expr, .{ .string_literal = name });
    arguments[1] = try parser.arena.create(ast.Expr, .{ .string_literal = table });
    const call = try parser.arena.create(ast.Expr, .{
        .function_call = .{ .name = place_function, .args = arguments },
    });
    return parser.arena.create(ast.Expr, .{
        .binary_op = .{ .op = .equal, .left = place, .right = call },
    });
}

/// The name of the cursor, if the expression is a call that `conditionOf` has made.
pub fn nameIn(expr: *const ast.Expr) ?[]const u8 {
    if (expr.* != .function_call) return null;
    const call = &expr.function_call;
    if (!std.mem.eql(u8, call.name, place_function)) return null;
    const name = call.args[0];
    return if (name.* == .string_literal) name.string_literal else null;
}

/// The function with the name `place_function`.
pub fn currentPlace(
    db: *Database,
    _: Allocator,
    values: []const Value,
) executor.EvalError!Value {
    return placeNamed(db, values[0].text, values[1].text) catch |err|
        system_function.evalError(db, err);
}

fn placeNamed(db: *Database, name: []const u8, table: []const u8) EngineError!Value {
    const cursor = try existing(db, name);
    return cursor.placeOf(db, table);
}

/// The place that a condition of `conditionOf` names, or null for another condition. A row that
/// an outer join has no table for has the place 0, which no row has.
pub fn placeIn(db: *Database, condition: *const ast.Expr) EngineError!?i64 {
    if (condition.* != .binary_op or condition.binary_op.op != .equal) return null;
    const call = condition.binary_op.right;
    const name = nameIn(call) orelse return null;
    const place = try placeNamed(db, name, call.function_call.args[1].string_literal);
    return if (place == .null_value) 0 else place.integer;
}

/// The rows of a FETCH.
const Rows = struct {
    table: Database.OwnedTable,

    fn take(self: *Rows, cursor: *const Cursor, row: Cursor.Given) Allocator.Error!void {
        const count = cursor.columns.len;
        if (!row.is_own) return self.table.appendValues(row.values[0..count]);
        const gpa = self.table.gpa;
        var values = row.values;
        errdefer engine.freeValues(gpa, values);
        // A place has no memory of its own.
        if (values.len > count) values = try gpa.realloc(values, count);
        try self.table.rows.append(gpa, values);
    }
};

/// The cursors of a session.
pub const Store = struct {
    list: std.ArrayList(*Cursor) = .empty,
    last_number: u64 = 0,
    /// The message of the last FETCH or MOVE.
    message: [32]u8 = undefined,

    pub fn deinit(self: *Store, gpa: Allocator) void {
        self.closeAll();
        self.list.clearAndFree(gpa);
    }

    pub fn find(self: *const Store, name: []const u8) ?*Cursor {
        for (self.list.items) |cursor| {
            if (std.mem.eql(u8, cursor.name, name)) return cursor;
        }
        return null;
    }

    /// Returns whether there was one.
    pub fn close(self: *Store, name: []const u8) bool {
        for (self.list.items, 0..) |cursor, place| {
            if (!std.mem.eql(u8, cursor.name, name)) continue;
            self.list.orderedRemove(place).destroy();
            return true;
        }
        return false;
    }

    pub fn closeAll(self: *Store) void {
        for (self.list.items) |cursor| cursor.destroy();
        self.list.clearRetainingCapacity();
    }

    /// Stands for the cursors that are there now, in `closeSince`.
    pub fn mark(self: *const Store) u64 {
        return self.last_number;
    }

    /// Ends the cursors that the transaction has declared since a mark.
    pub fn closeSince(self: *Store, place: u64) void {
        self.closeThose(place, false);
    }

    fn closeThose(self: *Store, place: u64, keeps_held: bool) void {
        var left: usize = 0;
        for (self.list.items) |cursor| {
            const stays = cursor.is_kept or cursor.number <= place;
            if (stays or (keeps_held and cursor.is_held)) {
                self.list.items[left] = cursor;
                left += 1;
            } else cursor.destroy();
        }
        self.list.shrinkRetainingCapacity(left);
    }

    /// The transaction is about to be committed. Its pages are gone after that, and its cursors
    /// too, but for those WITH HOLD.
    pub fn prepareCommit(self: *Store) EngineError!void {
        for (self.list.items) |cursor| {
            if (cursor.is_kept or !cursor.is_held) continue;
            const source = &(cursor.source orelse continue);
            if (source._ops.?.open_rows) |rows| try rows.settle();
        }
        self.closeThose(0, true);
    }

    /// The transaction, or a statement outside of one, has ended.
    pub fn endTransaction(self: *Store, is_committed: bool) void {
        self.closeThose(0, is_committed);
        for (self.list.items) |cursor| cursor.is_kept = true;
    }
};

// ── Statements ──

/// A cursor that ends with its transaction is of no use to a statement that is one of its own.
fn checkInTransaction(db: *Database) EngineError!void {
    const is_inside = db.scope_count > 1;
    const is_open = if (db.current_txn) |*txn| !txn.is_implicit and !txn.is_open_ended else false;
    if (is_inside or is_open) return;
    const text = "DECLARE CURSOR can only be used in transaction blocks";
    return db.refuse("25P01", "", text, .{});
}

/// The error for a name that is taken.
pub fn exists(db: *Database, name: []const u8) EngineError {
    const text = "cursor \"{s}\" already exists";
    return db.failAs("42P03", EngineError.AnalysisError, "", text, .{name});
}

fn checkQuery(db: *Database, stmt: *const ast.DeclareStmt) EngineError!void {
    for (stmt.query.with.queries) |*own| if (own.body == .change) {
        const text = "DECLARE CURSOR must not contain data-modifying statements in WITH";
        return db.refuse("0A000", "", text, .{});
    };
    if (stmt.query.locking_clauses.len == 0) return;
    if (stmt.is_held) {
        const text = "DECLARE CURSOR WITH HOLD ... FOR UPDATE is not supported";
        const err = db.refuse("0A000", "", text, .{});
        db.detail.explain("Holdable cursors must be READ ONLY.", .{});
        return err;
    }
    if (stmt.is_scroll == true) {
        const text = "DECLARE SCROLL CURSOR ... FOR UPDATE is not supported";
        const err = db.refuse("0A000", "", text, .{});
        db.detail.explain("Scrollable cursors must be READ ONLY.", .{});
        return err;
    }
    if (stmt.is_insensitive) {
        const text = "DECLARE INSENSITIVE CURSOR ... FOR UPDATE is not valid";
        const err = db.refuse("42P11", "", text, .{});
        db.detail.explain("Insensitive cursors must be READ ONLY.", .{});
        return err;
    }
}

/// `sql` has the statement.
pub fn declare(
    db: *Database,
    scope: *Database.Scope,
    stmt: *const ast.DeclareStmt,
    sql: []const u8,
    parameters: []const ?Value,
) EngineError!QueryResult {
    try checkQuery(db, stmt);
    if (!stmt.is_held) try checkInTransaction(db);
    if (db.cursors.find(stmt.name) != null) return exists(db, stmt.name);
    try db.cursors.list.ensureUnusedCapacity(db.allocator, 1);
    const cursor = try create(db, stmt, sql);
    errdefer cursor.destroy();
    open(db, scope, cursor, cursor.statement[stmt.query_start..], parameters) catch |err| {
        // The place of an error is one in the query.
        db.detail.moveBy(stmt.query_start);
        return err;
    };
    db.cursors.last_number = cursor.number;
    db.cursors.list.appendAssumeCapacity(cursor);
    return .{ .message = "DECLARE CURSOR" };
}

fn create(db: *Database, stmt: *const ast.DeclareStmt, sql: []const u8) EngineError!*Cursor {
    const gpa = db.allocator;
    const cursor = try gpa.create(Cursor);
    errdefer gpa.destroy(cursor);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const name = try arena.allocator().dupe(u8, stmt.name);
    const statement = try arena.allocator().dupe(u8, sql);
    cursor.* = .{
        .arena = arena,
        .gpa = gpa,
        .name = name,
        .statement = statement,
        .is_scroll = stmt.is_scroll,
        .is_held = stmt.is_held,
        .is_binary = stmt.is_binary,
        .locks_rows = stmt.query.locking_clauses.len > 0,
        .declared_at = std.Io.Clock.real.now(db.io).toMicroseconds(),
        .number = db.cursors.last_number + 1,
        .keeps_rows = stmt.is_scroll orelse (stmt.query.locking_clauses.len == 0),
    };
    return cursor;
}

/// Begins to run the query. The cursor owns its text, which the plan has parts of.
fn open(
    db: *Database,
    scope: *Database.Scope,
    cursor: *Cursor,
    query: []const u8,
    parameters: []const ?Value,
) EngineError!void {
    {
        var arena: ast.AstArena = .init(db.allocator);
        defer arena.deinit();
        const types = try arena.allocator().alloc(cast.Target, parameters.len);
        for (types, parameters) |*to, value| {
            to.* = if (value) |known| .ofValue(known) else .{ .column_type = .untyped };
        }
        const description = try db.describeText(&arena, query, types);
        cursor.columns = try copyColumns(cursor.arena.allocator(), description.columns.?);
    }
    scope.cursor = cursor;
    cursor.source = try db.runQueryWithin(scope, query, parameters);
    // Others see what the query has changed only when it has done all of it.
    if (scope.access != .write) return;
    const keeps_rows = cursor.keeps_rows;
    cursor.keeps_rows = true;
    const is_scroll = cursor.is_scroll;
    cursor.is_scroll = true;
    defer cursor.is_scroll = is_scroll;
    _ = try cursor.goForward(db, null, null);
    cursor.place = 0;
    cursor.is_after = false;
    cursor.keeps_rows = keeps_rows;
}

fn copyColumns(arena: Allocator, columns: []const Column) Allocator.Error![]const Column {
    const copy = try arena.alloc(Column, columns.len);
    for (copy, columns) |*to, *from| {
        to.* = .{ .name = try arena.dupe(u8, from.name), .type = typing.keptType(from.type) };
    }
    return copy;
}

fn existing(db: *Database, name: []const u8) EngineError!*Cursor {
    if (db.cursors.find(name)) |cursor| return cursor;
    const text = "cursor \"{s}\" does not exist";
    return db.failAs("34000", EngineError.AnalysisError, "", text, .{name});
}

pub fn fetch(db: *Database, stmt: *const ast.FetchStmt) EngineError!QueryResult {
    const cursor = try existing(db, stmt.name);
    if (cursor.has_failed) {
        const text = "portal \"{s}\" cannot be run";
        return db.failAs("55000", EngineError.AnalysisError, "", text, .{cursor.name});
    }
    if (stmt.is_move) {
        const count = try cursor.move(db, stmt.step, null);
        return .{ .message = messageOf(db, "MOVE", count) };
    }
    const names = try db.allocator.alloc([]const u8, cursor.columns.len);
    defer db.allocator.free(names);
    for (names, cursor.columns) |*name, *column| name.* = column.name;
    var rows: Rows = .{ .table = try .init(db.allocator, names) };
    errdefer rows.table.deinit();
    const count = try cursor.move(db, stmt.step, &rows);
    var result = try rows.table.toResult(messageOf(db, "FETCH", count));
    result.is_binary = cursor.is_binary;
    return result;
}

fn messageOf(db: *Database, word: []const u8, count: u64) []const u8 {
    // SAFETY: a u64 has 20 digits at most.
    return std.fmt.bufPrint(&db.cursors.message, "{s} {d}", .{ word, count }) catch unreachable;
}

/// Without a name, all cursors.
pub fn close(db: *Database, name: ?[]const u8) EngineError!QueryResult {
    const own = name orelse {
        db.cursors.closeAll();
        return .{ .message = "CLOSE CURSOR ALL" };
    };
    _ = try existing(db, own);
    assert(db.cursors.close(own));
    return .{ .message = "CLOSE CURSOR" };
}

/// What a FETCH gives. The next one with the same text can have other columns, if there is another
/// cursor with the name by then.
pub fn describe(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.FetchStmt,
) EngineError!typing.Description {
    const cursor = if (stmt.is_move) null else db.cursors.find(stmt.name);
    const columns = if (cursor) |own| try copyColumns(arena, own.columns) else null;
    return .{ .columns = columns, .parameters = &.{} };
}

// ── What the statements say ──

/// Returns null if the next word begins another statement.
pub fn parse(parser: *Parser) Parser.Error!?ast.Stmt {
    if (parser.matchWord("DECLARE")) return .{ .declare_cursor = try parseDeclare(parser) };
    if (parser.matchWord("FETCH")) return .{ .fetch = try parseFetch(parser, false) };
    if (parser.matchWord("MOVE")) return .{ .fetch = try parseFetch(parser, true) };
    if (!parser.matchWord("CLOSE")) return null;
    if (parser.match(.kw_all)) return .{ .close_cursor = .{ .name = null } };
    return .{ .close_cursor = .{ .name = try parser.expectIdentifier() } };
}

/// Behind DECLARE.
fn parseDeclare(parser: *Parser) Parser.Error!ast.DeclareStmt {
    var stmt: ast.DeclareStmt = .{ .name = try parser.expectIdentifier(), .query = undefined };
    var is_asensitive = false;
    while (true) {
        const start = parser.peek();
        if (parser.matchWord("BINARY")) {
            stmt.is_binary = true;
        } else if (parser.matchWord("INSENSITIVE")) {
            stmt.is_insensitive = true;
        } else if (parser.matchWord("ASENSITIVE")) {
            is_asensitive = true;
        } else if (parser.matchWord("SCROLL")) {
            if (stmt.is_scroll == false) return refuseBoth(parser, start, "SCROLL and NO SCROLL");
            stmt.is_scroll = true;
        } else if (parser.match(.kw_no)) {
            if (!parser.matchWord("SCROLL")) return parser.failWith("expected SCROLL");
            if (stmt.is_scroll == true) return refuseBoth(parser, start, "SCROLL and NO SCROLL");
            stmt.is_scroll = false;
        } else break;
        if (stmt.is_insensitive and is_asensitive) {
            return refuseBoth(parser, start, "ASENSITIVE and INSENSITIVE");
        }
    }
    if (!parser.matchWord("CURSOR")) return parser.failWith("expected CURSOR");
    if (parser.match(.kw_with)) {
        stmt.is_held = true;
        if (!parser.matchWord("HOLD")) return parser.failWith("expected HOLD");
    } else if (parser.matchWord("WITHOUT")) {
        if (!parser.matchWord("HOLD")) return parser.failWith("expected HOLD");
    }
    _ = try parser.expect(.kw_for);
    const start = parser.peek();
    stmt.query_start = start.start;
    // `checkQuery` says what is wrong with changes in WITH.
    const with: ast.With = if (parser.match(.kw_with)) try parser.parseWith(true) else .{};
    const query = try parser.parseSelectAfter(start, with);
    stmt.query = try parser.arena.create(ast.SelectStmt, query);
    return stmt;
}

fn refuseBoth(parser: *Parser, token: Token, comptime what: []const u8) Parser.Error {
    return parser.refuse(token, "42P11", "cannot specify both " ++ what, .{});
}

/// Behind FETCH or MOVE.
fn parseFetch(parser: *Parser, is_move: bool) Parser.Error!ast.FetchStmt {
    const step = try parseStep(parser);
    if (!parser.match(.kw_from)) _ = parser.match(.kw_in);
    return .{ .name = try parser.expectIdentifier(), .is_move = is_move, .step = step };
}

fn parseStep(parser: *Parser) Parser.Error!ast.CursorStep {
    if (parser.match(.kw_all)) return .to_end;
    if (try parseCount(parser)) |count| return .{ .by = count };
    // A cursor can have such a word as its name.
    if (parser.checkAhead(.semicolon, 1) or parser.checkAhead(.eof, 1)) return .{ .by = 1 };
    if (parser.matchWord("NEXT")) return .{ .by = 1 };
    if (parser.matchWord("PRIOR")) return .{ .by = -1 };
    if (parser.matchWord("FIRST")) return .{ .to = 1 };
    if (parser.matchWord("LAST")) return .{ .to = -1 };
    if (parser.matchWord("ABSOLUTE")) return .{ .to = try expectCount(parser) };
    if (parser.matchWord("RELATIVE")) return .{ .past = try expectCount(parser) };
    if (parser.matchWord("FORWARD")) {
        if (parser.match(.kw_all)) return .to_end;
        return .{ .by = try parseCount(parser) orelse 1 };
    }
    if (parser.matchWord("BACKWARD")) {
        if (parser.match(.kw_all)) return .to_start;
        return .{ .by = -(try parseCount(parser) orelse 1) };
    }
    return .{ .by = 1 };
}

fn expectCount(parser: *Parser) Parser.Error!i64 {
    return try parseCount(parser) orelse parser.failWith("expected a number");
}

/// A whole number with or without a sign, or null.
fn parseCount(parser: *Parser) Parser.Error!?i64 {
    const is_negative = parser.match(.minus);
    const has_sign = is_negative or parser.match(.plus);
    const token = parser.peek();
    if (!parser.match(.integer_literal)) {
        return if (has_sign) parser.failWith("expected a number") else null;
    }
    const count = std.fmt.parseInt(i32, parser.lexeme(token), 10) catch
        return parser.refuse(token, "42601", "the number is too large", .{});
    return if (is_negative) -@as(i64, count) else count;
}
