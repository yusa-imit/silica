//! Views whose rows are those of one table, so that INSERT, UPDATE and DELETE can change the table
//! through them, as in PostgreSQL. Such a view can read another one.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Expr = ast.Expr;
const hidden_column = @import("hidden_column.zig");
const instead_of = @import("instead_of.zig");
const Parser = @import("parser.zig").Parser;
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const select_plan = @import("select_plan.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const typing = @import("typing.zig");

const depth_max = 64;

pub const UpdatableView = struct {
    base_table: []const u8,
    /// The view that a statement names, then the one that it reads, and so on to the one that
    /// reads the table.
    levels: []const Level,
    /// Whether the last one names a hidden column of the table, such as `ctid`.
    reads_hidden: bool,

    /// The one that reads the table.
    pub fn inner(self: *const UpdatableView) *const Level {
        return &self.levels[self.levels.len - 1];
    }

    /// The view that computes a column which the statement names, and what it calls it. The place
    /// is one of the first view's columns.
    pub fn computes(self: *const UpdatableView, first_place: usize) ComputedColumn {
        return self.computesBelow(0, first_place);
    }

    pub const ComputedColumn = struct { view: []const u8, column: []const u8 };

    /// As `computes`, for a column of the view on a level.
    pub fn computesBelow(
        self: *const UpdatableView,
        first_level: usize,
        first_place: usize,
    ) ComputedColumn {
        var place = first_place;
        for (self.levels[first_level..]) |*level| {
            const column = &level.columns[place];
            place = column.place orelse return .{ .view = level.name, .column = column.name };
        }
        unreachable; // SAFETY: only for a column that has no place in the table.
    }

    /// Whether a view has a condition that only a row of the view below it can answer.
    pub fn hasOwnConditions(self: *const UpdatableView) bool {
        return for (self.levels) |*level| {
            if (level.where_clause != null and level.condition == null) break true;
        } else false;
    }

    /// Whether the new rows have to be ones of the view on a level.
    pub fn isChecked(self: *const UpdatableView, level: usize) bool {
        if (self.levels[level].check_option != .none) return true;
        return for (self.levels[0..level]) |*above| {
            if (above.check_option == .cascaded) break true;
        } else false;
    }
};

pub const Level = struct {
    name: []const u8,
    /// About the rows of what the view reads. Null if the view has all of them.
    where_clause: ?*const Expr,
    /// The same in terms of the table. Null if that is not possible.
    condition: ?*const Expr,
    check_option: ast.CheckOption,
    columns: []const Column,
};

pub const Column = struct {
    name: []const u8,
    /// Its place in what the view reads. Null if the view computes something.
    place: ?u16,
    /// Its place in the table.
    index: ?u16,
    /// What it is in terms of what the view reads.
    value: *const Expr,
    /// The same in terms of the table. Null if there is no such expression.
    expr: ?*const Expr,
};

/// A view as it is stored.
const Found = struct {
    name: []const u8,
    query: ast.SelectStmt,
    names: []const []const u8,
    check_option: ast.CheckOption,

    fn read(db: *Database, arena: *ast.AstArena, name: []const u8) EngineError!?Found {
        const gpa = arena.allocator();
        const info = db.catalog.getView(name) catch return null;
        defer info.deinit();
        const names = try gpa.alloc([]const u8, info.column_names.len);
        for (names, info.column_names) |*to, from| to.* = try gpa.dupe(u8, from);
        return .{
            .name = try gpa.dupe(u8, name),
            .query = try typed(db, arena, parse(db, arena, info.sql) orelse return null),
            .names = names,
            .check_option = info.options.check,
        };
    }

    /// The table or the view that it reads, if it has the rows of that.
    fn source(self: *const Found, db: *Database) ?[]const u8 {
        if (obstacleIn(db, &self.query) != null) return null;
        return self.query.from.?.table_name.name;
    }
};

/// Null if the name is not one of a view, or of one that has other rows than its table. `arena`
/// owns the result.
pub fn find(db: *Database, arena: *ast.AstArena, name: []const u8) EngineError!?UpdatableView {
    const gpa = arena.allocator();
    var views: std.ArrayList(Found) = .empty;
    var next = name;
    while (views.items.len < depth_max) {
        const found = try Found.read(db, arena, next) orelse return null;
        try views.append(gpa, found);
        next = found.source(db) orelse return null;
        if (db.catalog.tableExists(next) catch false) break;
    } else return null;

    const table = db.catalog.getTable(next) catch |err| return Database.catalogError(err);
    defer table.deinit(db.allocator);
    const levels = try gpa.alloc(Level, views.items.len);
    // The hidden columns of the table are no columns here, but an expression can read them.
    var below = try columnsOfTable(arena, &table);
    var place = levels.len;
    while (place > 0) {
        place -= 1;
        const view = &views.items[place];
        const where = view.query.where;
        const is_inner = place + 1 == levels.len;
        const condition = if (is_inner or where == null)
            where
        else
            try onTable(gpa, below, where.?, .refused);
        below = try columnsOf(arena, view, below);
        levels[place] = .{
            .name = view.name,
            .where_clause = where,
            .condition = condition,
            .check_option = view.check_option,
            .columns = below,
        };
    }
    const inner = &views.items[levels.len - 1].query;
    const reads_hidden = hidden_column.isIn(*const ast.SelectStmt, inner);
    return .{ .base_table = next, .levels = levels, .reads_hidden = reads_hidden };
}

/// The table as if it was a view that has all of it.
fn columnsOfTable(arena: *ast.AstArena, table: *const TableInfo) Allocator.Error![]const Column {
    const gpa = arena.allocator();
    const columns = try gpa.alloc(Column, table.columns.len);
    for (columns, table.columns, 0..) |*to, *column, i| {
        const name = try gpa.dupe(u8, column.name);
        const value = try arena.create(Expr, .{ .column_ref = .{ .name = name } });
        const place: u16 = @intCast(i);
        to.* = .{ .name = name, .place = place, .index = place, .value = value, .expr = value };
    }
    return columns;
}

/// The columns of a view that reads those of `below`.
fn columnsOf(
    arena: *ast.AstArena,
    view: *const Found,
    below: []const Column,
) Allocator.Error![]const Column {
    const gpa = arena.allocator();
    var columns: std.ArrayList(Column) = .empty;
    for (view.query.columns) |result| switch (result) {
        .all_columns, .table_all_columns => for (below, 0..) |*column, i| {
            const own: Expr = .{ .column_ref = .{ .name = column.name } };
            try columns.append(gpa, .{
                .name = column.name,
                .place = @intCast(i),
                .index = column.index,
                .value = try arena.create(Expr, own),
                .expr = column.expr,
            });
        },
        .expr => |expr| {
            const name = columnRefName(expr.value);
            const place: ?u16 = for (below, 0..) |*column, i| {
                if (std.ascii.eqlIgnoreCase(column.name, name orelse break null)) {
                    break @intCast(i);
                }
            } else null;
            try columns.append(gpa, .{
                .name = expr.alias orelse ast.outputName(expr.value),
                .place = place,
                .index = if (place) |own| below[own].index else null,
                .value = expr.value,
                .expr = try onTable(gpa, below, expr.value, .refused),
            });
        },
    };
    const named = @min(view.names.len, columns.items.len);
    for (columns.items[0..named], view.names[0..named]) |*column, name| column.name = name;
    return columns.items;
}

/// The name of the column that an expression reads, or null if it computes something.
fn columnRefName(expr: *const Expr) ?[]const u8 {
    const inner = rewrite.bare(expr);
    return if (inner.* == .column_ref) inner.column_ref.name else null;
}

/// What happens to an expression with a query inside. The query can read the columns too.
const Queries = enum { refused, kept_as_they_are };

/// `expr`, which reads `columns`, in terms of the table. Null if that is not possible.
pub fn onTable(
    arena: Allocator,
    columns: []const Column,
    expr: *const Expr,
    queries: Queries,
) Allocator.Error!?*const Expr {
    const strangers: Strangers = .{ .columns = columns, .refuses_queries = queries == .refused };
    if (rewrite.any(strangers, *const Expr, expr)) return null;
    var mapper: Mapper = .{ .arena = arena, .columns = columns };
    return try mapper.expr(expr);
}

/// The names of the columns that an expression reads outside of its queries.
pub fn namesIn(arena: Allocator, expr: *const Expr) Allocator.Error![]const []const u8 {
    var collector: Collector = .{ .arena = arena };
    _ = try collector.expr(expr);
    return collector.names.items;
}

const Collector = struct {
    arena: Allocator,
    names: std.ArrayList([]const u8) = .empty,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *Collector, from: *const Expr) Error!*const Expr {
        if (from.* == .column_ref) {
            try self.names.append(self.arena, from.column_ref.name);
            return from;
        }
        return rewrite.children(self.arena, self, from);
    }
};

/// The first column in `expr` that is none of `columns`, or null.
pub fn unknownColumn(columns: []const Column, expr: *const Expr) ?[]const u8 {
    var name: ?[]const u8 = null;
    _ = rewrite.any(Unknown{ .columns = columns, .name = &name }, *const Expr, expr);
    return name;
}

const Unknown = struct {
    columns: []const Column,
    name: *?[]const u8,

    pub const enters_queries = false;

    pub fn holds(self: Unknown, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        if (Mapper.columnNamed(self.columns, expr) != null) return false;
        self.name.* = expr.column_ref.name;
        return true;
    }
};

const Mapper = struct {
    arena: Allocator,
    columns: []const Column,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *Mapper, from: *const Expr) Error!*const Expr {
        if (from.* == .column_ref) return columnNamed(self.columns, from).?.expr.?;
        return rewrite.children(self.arena, self, from);
    }

    fn columnNamed(columns: []const Column, from: *const Expr) ?*const Column {
        for (columns) |*column| {
            if (std.ascii.eqlIgnoreCase(column.name, from.column_ref.name)) return column;
        }
        return null;
    }
};

/// Finds what is nothing in terms of the table.
const Strangers = struct {
    columns: []const Column,
    refuses_queries: bool,

    pub const enters_queries = true;

    pub fn holds(self: Strangers, from: *const Expr) ?bool {
        if (from.* != .column_ref) return null;
        const column = Mapper.columnNamed(self.columns, from) orelse return true;
        return column.expr == null;
    }

    pub fn holdsForQuery(self: Strangers, _: *const ast.SelectStmt) bool {
        return self.refuses_queries;
    }
};

fn parse(db: *Database, arena: *ast.AstArena, text: []const u8) ?ast.SelectStmt {
    const sql = arena.allocator().dupe(u8, text) catch return null;
    var parser = Parser.init(arena.allocator(), sql, arena) catch return null;
    defer parser.deinit();
    db.restoreNames(&parser) catch return null;
    const statement = (parser.parseStatement() catch return null) orelse return null;
    return switch (statement) {
        .create_view => |view| view.select,
        .select => |select| select,
        else => null,
    };
}

/// The query with the values that its literals become, or as it is if nobody can read the view.
fn typed(
    db: *Database,
    arena: *ast.AstArena,
    query: ast.SelectStmt,
) EngineError!ast.SelectStmt {
    const stmt: ast.Stmt = .{ .select = query };
    const needs_types = try db.needsTypes(stmt);
    const known: typing.Known = .{ .shown = .none };
    const result = typing.shareTypes(arena, db.typeSource(), stmt, known, needs_types) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else query;
    return result.select;
}

const others = " are not automatically updatable.";

/// Why the rows of a query are not those of one table or view, or null if they are.
fn obstacleIn(db: *Database, query: *const ast.SelectStmt) ?[]const u8 {
    if (query.distinct or query.distinct_on.len > 0) return "Views containing DISTINCT" ++ others;
    if (query.group_by.len > 0 or query.grouping_sets != null) {
        return "Views containing GROUP BY" ++ others;
    }
    if (query.having != null) return "Views containing HAVING" ++ others;
    if (query.set_operation != null) {
        return "Views containing UNION, INTERSECT, or EXCEPT" ++ others;
    }
    if (query.with.queries.len > 0) return "Views containing WITH" ++ others;
    // A statement would change rows that the view does not show.
    if (query.limit != null or query.offset != null) {
        return "Views containing LIMIT or OFFSET" ++ others;
    }
    for (query.columns) |column| if (column == .expr) {
        for (std.enums.values(select_plan.Call)) |call| {
            if (!select_plan.contains(call, column.expr.value)) continue;
            return switch (call) {
                .aggregate => "Views that return aggregate functions" ++ others,
                .window => "Views that return window functions" ++ others,
                .set => "Views that return set-returning functions" ++ others,
            };
        }
    };
    const no_table = "Views that do not select from a single table or view" ++ others;
    const from = query.from orelse return no_table;
    if (query.joins.len > 0 or from.* != .table_name) return no_table;
    if (from.table_name.tablesample != null) return "Views containing TABLESAMPLE" ++ others;
    const name = from.table_name.name;
    const has_rows = (db.catalog.tableExists(name) catch false) or
        (db.catalog.viewExists(name) catch false);
    return if (has_rows) null else no_table;
}

/// Says why a statement cannot change the rows of a view, and what would help.
pub fn refuse(db: *Database, name: []const u8, command: ast.PolicyCommand) EngineError {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    // It can be one that the view reads.
    var view = Found.read(db, &arena, name) catch |err| return err;
    for (0..depth_max) |_| {
        const source = (if (view) |*own| own.source(db) else null) orelse break;
        if (db.catalog.tableExists(source) catch false) break;
        view = Found.read(db, &arena, source) catch |err| return err;
    }
    const own = schema.ownName(if (view) |*found| found.name else name);
    const err = switch (command) {
        .insert => refused(db, name, "cannot insert into view \"{s}\"", own),
        .delete => refused(db, name, "cannot delete from view \"{s}\"", own),
        else => refused(db, name, "cannot update view \"{s}\"", own),
    };
    if (view) |*found| if (obstacleIn(db, &found.query)) |why| db.detail.explain("{s}", .{why});
    const what, const event = switch (command) {
        .insert => .{ "inserting into", "INSERT" },
        .delete => .{ "deleting from", "DELETE" },
        else => .{ "updating", "UPDATE" },
    };
    const hint = "To enable {s} the view, provide an INSTEAD OF {s} trigger.";
    db.detail.suggest(hint, .{ what, event });
    return err;
}

/// Refuses a statement whose view reads another one with INSTEAD OF triggers for it.
pub fn checkTriggers(
    db: *Database,
    view: *const UpdatableView,
    command: ast.PolicyCommand,
) EngineError!void {
    const event: ast.TriggerEvent = switch (command) {
        .insert => .insert,
        .delete => .delete,
        else => .update,
    };
    const outer = &view.levels[0];
    for (view.levels[1..]) |*level| {
        const has = instead_of.has(&db.catalog, level.name, event) catch |err|
            return Database.catalogError(err);
        if (!has) continue;
        const own = schema.ownName(outer.name);
        const text = "cannot change the rows of view \"{s}\"";
        const err = db.failAs("0A000", EngineError.ViewNotUpdatable, outer.name, text, .{own});
        const why = "It reads view \"{s}\", which has INSTEAD OF triggers.";
        db.detail.explain(why, .{schema.ownName(level.name)});
        return err;
    }
}

fn refused(
    db: *Database,
    name: []const u8,
    comptime text: []const u8,
    own: []const u8,
) EngineError {
    return db.fail(EngineError.ViewNotUpdatable, name, text, .{own});
}
