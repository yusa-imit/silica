//! Triggers: SQL that runs before or after a statement changes the rows of a table.
//!
//! The body has one or more statements, in which `NEW.x` and `OLD.x` stand for the values of the
//! row that changes. They are a part of the statement that fired the trigger: they see what it has
//! written, and an error in them is its error, so that nothing of it stays.
//!
//! The order is the one of PostgreSQL. The triggers for the statement come first and last, also if
//! no row changes. Between them are those for each row, row by row. Triggers for the same event go
//! by name. Those before a row run for all rows before the first one is written.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const Expr = ast.Expr;
const Parser = @import("parser.zig").Parser;
const rewrite = @import("rewrite.zig");
const Row = executor.Row;
const executor = @import("executor.zig");
const Value = executor.Value;

/// A trigger whose body fires it again has to stop before the stack is full.
const depth_max = 32;

/// A row before and after a statement. `old` is null for a new row, and `new` for a deleted one.
pub const ChangedRow = struct {
    old: ?[]const Value,
    new: ?[]const Value,
    /// Where the row is in its table. Empty until a new row has a place.
    key: []const u8 = "",

    fn event(self: ChangedRow) ast.TriggerEvent {
        if (self.old == null) return .insert;
        return if (self.new == null) .delete else .update;
    }
};

/// The order in which the triggers after a statement fire, if it does several things.
pub const events_after = [_]ast.TriggerEvent{ .truncate, .delete, .update, .insert };

/// What a statement can do to the rows of a table.
pub const Events = struct {
    insert: bool = false,
    /// The columns that the statement sets, or null if it updates no row.
    update: ?[]const []const u8 = null,
    delete: bool = false,
    truncate: bool = false,

    fn has(self: Events, trigger: *const Catalog.TriggerInfo) bool {
        return switch (trigger.event) {
            .insert => self.insert,
            .delete => self.delete,
            .truncate => self.truncate,
            .update => {
                const set = self.update orelse return false;
                if (trigger.update_columns.len == 0) return true;
                for (set) |name| if (indexOf(trigger.update_columns, name) != null) return true;
                return false;
            },
        };
    }
};

const Trigger = struct {
    event: ast.TriggerEvent,
    timing: ast.TriggerTiming,
    level: ast.TriggerLevel,
    condition: ?*const Expr,
    body: []const ast.Stmt,
};

/// The triggers of a table that a statement fires.
pub const Triggers = struct {
    db: *Database,
    /// The columns of the table.
    names: []const []const u8,
    /// Their types, or nothing if there is no trigger.
    types: []const cast.Target,
    /// By name.
    items: []const Trigger,

    /// `arena` owns the result.
    pub fn load(
        db: *Database,
        arena: *ast.AstArena,
        target: *const Database.WriteTarget,
        events: Events,
    ) EngineError!Triggers {
        if (target.view != null) {
            // Older versions took INSTEAD OF for a view, and wrote to its table all the same.
            const of_view: Triggers = try .loadFor(db, arena, target.named, &.{}, events);
            for (of_view.items) |trigger| {
                if (trigger.timing == .instead_of) return EngineError.ViewNotUpdatable;
            }
        }
        return .loadFor(db, arena, target.table.name, target.names, events);
    }

    /// `load` for a table with the columns `names`.
    pub fn loadFor(
        db: *Database,
        arena: *ast.AstArena,
        table: []const u8,
        names: []const []const u8,
        events: Events,
    ) EngineError!Triggers {
        const gpa = arena.allocator();
        const stored = db.catalog.listTriggersForTable(db.allocator, table) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        defer {
            for (stored) |info| info.deinit();
            db.allocator.free(stored);
        }
        var items: std.ArrayList(Trigger) = .empty;
        for (stored) |*info| {
            if (!info.enabled or !events.has(info)) continue;
            const condition: ?*const Expr = if (info.when_condition) |sql|
                try conditionOf(db, arena, table, sql)
            else
                null;
            try items.append(gpa, .{
                .event = info.event,
                .timing = info.timing,
                .level = info.level,
                .condition = condition,
                .body = try parseBody(db, arena, info.body),
            });
        }
        const types = if (items.items.len > 0) try typesOf(db, gpa, table, names) else &.{};
        return .{ .db = db, .names = names, .types = types, .items = items.items };
    }

    fn typesOf(
        db: *Database,
        arena: Allocator,
        table: []const u8,
        names: []const []const u8,
    ) EngineError![]const cast.Target {
        const types = try arena.alloc(cast.Target, names.len);
        @memset(types, .{ .column_type = .untyped });
        if (names.len == 0) return types;
        const info = try db.openTable(table);
        defer info.deinit(db.allocator);
        for (types, names) |*to, name| {
            const place = info.columnIndex(name) orelse continue;
            to.* = .ofColumn(&info.columns[place]);
        }
        return types;
    }

    /// WHEN of a trigger. The triggers of a view do not run, and its columns are not needed.
    fn conditionOf(
        db: *Database,
        arena: *ast.AstArena,
        table: []const u8,
        sql: []const u8,
    ) EngineError!*const Expr {
        const info = db.catalog.getTable(table) catch |err| switch (err) {
            error.TableNotFound => return db.parseStoredExpr(arena, sql),
            else => return EngineError.StorageError,
        };
        defer info.deinit(db.allocator);
        return db.storedExpr(arena, &info, &.{ "new", "old" }, sql);
    }

    /// Before the statement looks for its rows.
    pub fn beforeStatement(self: *const Triggers) EngineError!void {
        for ([_]ast.TriggerEvent{ .insert, .update, .delete, .truncate }) |event| {
            try self.fireAll(event, .before, .statement, null);
        }
    }

    /// Whether `beforeStatement` has fired a trigger for an event.
    pub fn hasBefore(self: *const Triggers, event: ast.TriggerEvent) bool {
        for (self.items) |trigger| {
            if (trigger.event != event or trigger.level != .statement) continue;
            if (trigger.timing == .before) return true;
        }
        return false;
    }

    /// Before the first of `rows` is written. Returns whether a trigger could have changed the
    /// table, so that the caller has to look whether the rows are still what they were.
    pub fn beforeRows(self: *const Triggers, rows: []const ChangedRow) EngineError!bool {
        for (rows) |row| try self.fireAll(row.event(), .before, .row, row);
        for (self.items) |trigger| {
            if (trigger.timing == .before and trigger.level == .row) return rows.len > 0;
        }
        return false;
    }

    /// After all rows are written.
    pub fn after(self: *const Triggers, rows: []const ChangedRow) EngineError!void {
        for (rows) |row| try self.afterRow(row);
        for (events_after) |event| try self.afterStatement(event);
    }

    pub fn afterRow(self: *const Triggers, row: ChangedRow) EngineError!void {
        try self.fireAll(row.event(), .after, .row, row);
    }

    pub fn afterStatement(self: *const Triggers, event: ast.TriggerEvent) EngineError!void {
        try self.fireAll(event, .after, .statement, null);
    }

    fn fireAll(
        self: *const Triggers,
        event: ast.TriggerEvent,
        timing: ast.TriggerTiming,
        level: ast.TriggerLevel,
        row: ?ChangedRow,
    ) EngineError!void {
        assert((row != null) == (level == .row));
        for (self.items) |*trigger| {
            if (trigger.event != event or trigger.timing != timing) continue;
            if (trigger.level == level) try self.fire(trigger, row);
        }
    }

    fn fire(self: *const Triggers, trigger: *const Trigger, row: ?ChangedRow) EngineError!void {
        const db = self.db;
        if (db.trigger_depth == depth_max) return EngineError.ExecutionError;
        db.trigger_depth += 1;
        defer db.trigger_depth -= 1;

        var arena: ast.AstArena = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        var values: RowValues = .{
            .arena = gpa,
            .names = self.names,
            .types = self.types,
            .row = row,
        };
        if (trigger.condition) |stored| {
            const condition = try values.expr(stored);
            const no_row: Row = .{ .columns = &.{}, .values = &.{}, .allocator = gpa };
            if (!try db.isTrue(gpa, condition, &no_row)) return;
        }
        for (trigger.body) |statement| {
            try db.runInside(try rewrite.map(gpa, &values, ast.Stmt, statement));
        }
    }
};

/// The statements of a body.
fn parseBody(
    db: *Database,
    arena: *ast.AstArena,
    body: []const u8,
) EngineError![]const ast.Stmt {
    const gpa = arena.allocator();
    const text = try gpa.dupe(u8, body);
    var parser = Parser.init(gpa, text, arena) catch return EngineError.ParseError;
    defer parser.deinit();
    try db.restoreNames(&parser);
    var statements: std.ArrayList(ast.Stmt) = .empty;
    while (parser.parseStatement() catch return EngineError.ParseError) |statement| {
        try statements.append(gpa, statement);
    }
    return statements.items;
}

fn indexOf(names: []const []const u8, name: []const u8) ?usize {
    for (names, 0..) |candidate, i| if (std.ascii.eqlIgnoreCase(candidate, name)) return i;
    return null;
}

/// `NEW.x` or `OLD.x`, or null for any other expression.
fn rowReference(expr: *const Expr) ?struct { is_new: bool, column: []const u8 } {
    if (expr.* != .column_ref) return null;
    const prefix = expr.column_ref.prefix orelse return null;
    const is_new = std.ascii.eqlIgnoreCase(prefix, "new");
    if (!is_new and !std.ascii.eqlIgnoreCase(prefix, "old")) return null;
    return .{ .is_new = is_new, .column = expr.column_ref.name };
}

/// Writes the values of the row in the places of NEW.x and OLD.x.
const RowValues = struct {
    arena: Allocator,
    names: []const []const u8,
    types: []const cast.Target,
    row: ?ChangedRow,

    pub const Error = EngineError;
    pub const enters_queries = true;

    pub fn expr(self: *RowValues, from: *const Expr) Error!*const Expr {
        const reference = rowReference(from) orelse return rewrite.children(self.arena, self, from);
        const row = self.row orelse return EngineError.AnalysisError;
        const values = (if (reference.is_new) row.new else row.old) orelse
            return EngineError.AnalysisError;
        const index = indexOf(self.names, reference.column) orelse
            return EngineError.AnalysisError;
        const to = try self.arena.create(Expr);
        to.* = try cast.columnToExpr(self.arena, values[index], self.types[index]);
        return to;
    }
};

/// What of a trigger can name a column. What stands before its statements says when they run.
pub const Parts = enum { conditions, all };

/// Whether a trigger of a table needs one of its columns by name.
pub fn namesColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    column: []const u8,
    parts: Parts,
) EngineError!bool {
    const Reference = struct {
        column: []const u8,

        pub const enters_queries = true;

        pub fn holds(self: @This(), expr: *const Expr) ?bool {
            const reference = rowReference(expr) orelse return null;
            return std.ascii.eqlIgnoreCase(reference.column, self.column);
        }
    };
    const reference: Reference = .{ .column = column };
    const stored = db.catalog.listTriggersForTable(db.allocator, table) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
    defer {
        for (stored) |info| info.deinit();
        db.allocator.free(stored);
    }
    for (stored) |info| {
        if (indexOf(info.update_columns, column) != null) return true;
        if (info.when_condition) |sql| {
            const condition = db.parseStoredExpr(arena, sql) catch continue;
            if (rewrite.any(reference, *const Expr, condition)) return true;
        }
        if (parts == .conditions) continue;
        const body = parseBody(db, arena, info.body) catch continue;
        for (body) |statement| if (rewrite.any(reference, ast.Stmt, statement)) return true;
    }
    return false;
}

// ── CREATE TRIGGER ─────────────────────────

/// Refuse a trigger that could not do what it says. The tables and columns in the body can still
/// come after it, so they are looked up when it fires.
pub fn check(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTriggerStmt,
) EngineError!void {
    // A view has no rows of its own that change. INSTEAD OF is not there yet.
    if (stmt.timing == .instead_of) {
        return db.refuse("0A000", stmt.name, "INSTEAD OF triggers are not supported", .{});
    }
    const table = try db.openTable(stmt.table_name);
    defer table.deinit(db.allocator);
    const names = try arena.allocator().alloc([]const u8, table.columns.len);
    for (names, table.columns) |*name, column| name.* = column.name;
    for (stmt.update_columns) |name| {
        if (indexOf(names, name) == null) return db.noColumn(stmt.table_name, name);
    }
    if (stmt.event == .truncate and stmt.level == .row) {
        const text = "a trigger for TRUNCATE has to be FOR EACH STATEMENT";
        return db.refuse("0A000", stmt.name, text, .{});
    }

    const references: WrongReference = .{
        .names = names,
        .event = stmt.event,
        .level = stmt.level,
    };
    if (stmt.when_condition) |condition| {
        if (rewrite.any(references, *const Expr, condition)) return wrongReference(db, stmt);
        if (rewrite.any(OtherColumn{}, *const Expr, condition)) {
            const text = "WHEN of a trigger reads only NEW and OLD, as in NEW.id";
            return db.refuse("42P17", stmt.name, text, .{});
        }
    }
    const body = parseBody(db, arena, stmt.body) catch |err| {
        if (err != error.ParseError) return err;
        const text = "the body of the trigger \"{s}\" has a syntax error";
        return db.fail(err, stmt.name, text, .{stmt.name});
    };
    if (body.len == 0) {
        const text = "the body of the trigger \"{s}\" is empty";
        return db.fail(EngineError.ParseError, stmt.name, text, .{stmt.name});
    }
    for (body) |statement| {
        switch (statement) {
            .select, .insert, .update, .delete, .merge => {},
            // Such a statement ends the transaction, or changes the tables under the one that
            // is running.
            else => {
                const text = "a trigger can only have SELECT, INSERT, UPDATE, DELETE and MERGE";
                return db.refuse("0A000", stmt.name, text, .{});
            },
        }
        if (rewrite.any(references, ast.Stmt, statement)) return wrongReference(db, stmt);
    }
}

fn wrongReference(db: *Database, stmt: *const ast.CreateTriggerStmt) EngineError {
    const text = "the trigger \"{s}\" has a parameter, or a NEW or OLD that is not there for it";
    return db.refuse("42P17", stmt.name, text, .{stmt.name});
}

/// Finds a value that the trigger does not have: a parameter, or NEW or OLD where there is none.
const WrongReference = struct {
    names: []const []const u8,
    event: ast.TriggerEvent,
    level: ast.TriggerLevel,

    pub const enters_queries = true;

    pub fn holds(self: WrongReference, expr: *const Expr) ?bool {
        if (expr.* == .bind_parameter) return true;
        const reference = rowReference(expr) orelse return null;
        if (self.level == .statement) return true;
        if (self.event == if (reference.is_new) ast.TriggerEvent.delete else .insert) return true;
        return indexOf(self.names, reference.column) == null;
    }
};

/// Finds a column in WHEN that is neither one of NEW nor of OLD.
const OtherColumn = struct {
    pub const enters_queries = false;

    pub fn holds(_: OtherColumn, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        return rowReference(expr) == null;
    }
};
