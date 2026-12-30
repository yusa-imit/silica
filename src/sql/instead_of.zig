//! INSERT, UPDATE and DELETE on a view with INSTEAD OF triggers. The triggers do the work: the
//! statement finds the rows of the view and computes the new ones, and a trigger gets both.
//!
//! The view stands for a table without any rule here. An UPDATE or a DELETE reads its rows as a
//! SELECT does, together with those of the tables beside it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const ColumnInfo = @import("catalog.zig").ColumnInfo;
const TableInfo = @import("catalog.zig").TableInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const planner = @import("planner.zig");
const typing = @import("typing.zig");

/// Whether triggers do what a statement does to the rows of a view.
pub fn has(catalog: *Catalog, name: []const u8, event: ast.TriggerEvent) !bool {
    if (!try catalog.viewExists(name)) return false;
    var arena: std.heap.ArenaAllocator = .init(catalog.allocator);
    defer arena.deinit();
    for (try catalog.triggersOf(arena.allocator(), name)) |trigger| {
        const is_meant = trigger.timing == .instead_of and trigger.is_enabled;
        if (is_meant and trigger.events.contains(event)) return true;
    }
    return false;
}

/// The view as the target of a statement. `arena` owns all of it.
pub fn target(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
) EngineError!Database.WriteTarget {
    const gpa = arena.allocator();
    const types = try typesOf(db, arena, name);
    const columns = try gpa.alloc(ColumnInfo, types.len);
    const names = try gpa.alloc([]const u8, types.len);
    const named = try gpa.alloc(Database.TargetColumn, types.len);
    for (columns, names, named, types, 0..) |*column, *own, *shown, *found, i| {
        column.* = .{
            .name = found.name,
            .column_type = found.type.column_type,
            .flags = .{},
            .modifier = found.type.modifier,
        };
        own.* = found.name;
        shown.* = .{ .name = found.name, .index = @intCast(i) };
    }
    const defaults = try gpa.alloc(?*const ast.Expr, types.len);
    @memset(defaults, null);
    const own_defaults = db.catalog.viewDefaults(gpa, name) catch |err|
        return Database.catalogError(err);
    const no_table: TableInfo = .{ .name = "", .columns = &.{}, .constraints = &.{} };
    for (own_defaults) |own| for (columns, defaults) |*column, *default| {
        if (!std.mem.eql(u8, column.name, own.name)) continue;
        default.* = try db.storedValue(arena, &no_table, column, own.value);
    };
    return .{
        .table = .{
            .name = try gpa.dupe(u8, name),
            .columns = columns,
            .constraints = &.{},
            .stands_for_view = true,
        },
        .names = names,
        .shown_names = names,
        .named = name,
        .view = null,
        .columns = named,
        .conditions = &.{},
        .defaults = defaults,
        .checks = &.{},
        .generated = &.{},
        .row_policies = &.{},
        .reader = db.rowReader(),
    };
}

/// The columns of a view with their types.
pub fn typesOf(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
) EngineError![]const typing.Column {
    return typing.columnsOfView(arena, db.typeSource(), name) catch |err| db.typingError(err);
}

/// The rows of the view that an UPDATE or a DELETE is for, with those of the tables beside it.
pub const Rows = struct {
    db: *Database,
    /// Owns the names.
    arena: Allocator,
    ops: *engine.OperatorChain,
    source: RowIterator,
    /// The columns of the view, as the rows have them.
    names: []const []const u8,
    /// Where they are in a row, once there is one.
    places: []const usize = &.{},
    /// All columns of a row.
    all_names: []const []const u8 = &.{},
    row: ?Row = null,

    /// `columns` are those of the view, which the plan calls `name`.
    pub fn open(
        db: *Database,
        arena: Allocator,
        plan: *const planner.PlanNode,
        name: []const u8,
        columns: []const []const u8,
        outer: *const engine.OperatorChain,
    ) EngineError!Rows {
        const names = try arena.alloc([]const u8, columns.len);
        for (names, columns) |*to, column| to.* = try executor.qualifiedName(arena, name, column);
        const ops = try db.allocator.create(engine.OperatorChain);
        ops.* = .{ .common = outer.common, .outer_row = outer.outer_row };
        errdefer ops.deinit(db.allocator);
        const query: planner.LogicalPlan = .{ .root = plan, .plan_type = .select_query };
        const source = try db.openQuery(query, ops);
        return .{ .db = db, .arena = arena, .ops = ops, .source = source, .names = names };
    }

    pub fn close(self: *Rows) void {
        if (self.row) |*row| row.deinit();
        self.source.close();
        self.ops.deinit(self.db.allocator);
    }

    /// The result is valid until the next call.
    pub fn next(self: *Rows) EngineError!?*const Row {
        if (self.row) |*row| row.deinit();
        self.row = null;
        self.row = self.source.next() catch |err| return engine.rowError(err);
        const row = if (self.row) |*row| row else return null;
        if (self.all_names.len == 0) try self.findPlaces(row);
        return row;
    }

    /// The operators keep the names of a row, and they are gone when RETURNING is read.
    fn findPlaces(self: *Rows, row: *const Row) EngineError!void {
        const all_names = try self.arena.alloc([]const u8, row.columns.len);
        for (all_names, row.columns) |*to, from| to.* = try self.arena.dupe(u8, from);
        const places = try self.arena.alloc(usize, self.names.len);
        for (places, self.names) |*place, name| {
            place.* = for (row.columns, 0..) |column, i| {
                if (std.ascii.eqlIgnoreCase(column, name)) break i;
            } else return EngineError.ExecutionError;
        }
        self.places = places;
        self.all_names = all_names;
    }

    /// The values of the view in the last row.
    pub fn values(self: *const Rows, gpa: Allocator) Allocator.Error![]const Value {
        const own = try gpa.alloc(Value, self.places.len);
        for (own, self.places) |*value, place| value.* = self.row.?.values[place];
        return own;
    }

    /// The last row, with other values of the view. It borrows all values.
    pub fn with(self: *const Rows, gpa: Allocator, new: []const Value) Allocator.Error!Row {
        const row = &self.row.?;
        const all = try gpa.dupe(Value, row.values);
        for (self.places, new) |place, value| all[place] = value;
        return .{ .columns = self.all_names, .values = all, .allocator = gpa, .outer = row.outer };
    }
};
