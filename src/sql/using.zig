//! `JOIN ... USING (id)` and `NATURAL JOIN`, where a column of the left side and the one with the
//! same name on the right side become one.
//!
//! `a.id` and `b.id` are still there, so the rows keep the columns of both sides. `*` has the
//! shared columns first, once each. `id` alone is the shared column. That is the one of the left
//! side, which comes first in the row, unless the left side can be missing or has another type.
//! Then the row gets one more column before those of the left side, with the value. If that is a
//! column of the right side as it is, both are the same for GROUP BY.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const planner_mod = @import("planner.zig");
const SharedNames = @import("row_names.zig").SharedNames;
const ColumnRef = planner_mod.ColumnRef;
const Planner = planner_mod.Planner;
const PlanError = planner_mod.PlanError;
const PlanNode = planner_mod.PlanNode;
const ValueType = planner_mod.ValueType;

/// The places that two columns with one name have in the rows of a join.
pub const Shared = struct { left: usize, right: usize };

/// What a join with USING does to the columns of its sides.
pub const Using = struct {
    /// Where the left side of the JOIN begins. With a comma before it, there are other tables on
    /// the left of the join.
    start: usize,
    columns: []const Shared,
};

// ── Planning ─────────────────────────

/// `join` with the condition that USING stands for. The analyzer has looked at the names.
pub fn planJoin(
    planner: *Planner,
    join: PlanNode.Join,
    using: ast.Using,
    start: usize,
) PlanError!*const PlanNode {
    const arena = planner.arena.allocator();
    const left = try planner_mod.planColumns(arena, join.left);
    const right = try planner_mod.planColumns(arena, join.right);
    const places = try sharedPlaces(arena, join, using, start, left, right);

    var condition: ?*const Expr = null;
    const types = try arena.alloc(ValueType, places.len);
    var values: std.ArrayList(PlanNode.ProjectColumn) = .empty;
    var is_in_row = using.alias != null;
    for (places, types) |place, *shared| {
        const column = left[place.left];
        const other = right[place.right - left.len];
        const a = try readColumn(planner, column);
        const b = try readColumn(planner, other);
        const equality: Expr = .{ .binary_op = .{ .left = a, .op = .equal, .right = b } };
        const part = try planner.arena.create(Expr, equality);
        condition = if (condition) |before|
            try planner.arena.create(Expr, .{ .binary_op = .{
                .left = before,
                .op = .@"and",
                .right = part,
            } })
        else
            part;
        shared.* = commonType(column.col_type, other.col_type);
        const sides: [2]Side = .{
            .{ .value = a, .column = column },
            .{ .value = b, .column = other },
        };
        const value = try sharedValue(planner, join.join_type, sides, shared.*);
        if (value != a) is_in_row = true;
        try values.append(arena, .{ .expr = value, .alias = column.column });
    }

    var joined = join;
    joined.on_condition = condition orelse
        if (join.join_type == .inner) null else try planner.arena.create(Expr, .{
            .boolean_literal = true,
        });
    if (joined.on_condition == null) joined.join_type = .cross;
    joined.using = .{ .start = start, .columns = places };
    const node = try planner.createNode(.{ .join = joined });
    if (!is_in_row) return node;
    planner.using_count += 1;
    return planner.createNode(.{ .shared_columns = .{
        .input = node,
        .place = start,
        .table = using.alias orelse
            try std.fmt.allocPrint(arena, "\x00using{d}", .{planner.using_count}),
        .columns = values.items,
        .types = types,
    } });
}

fn sharedPlaces(
    arena: Allocator,
    join: PlanNode.Join,
    using: ast.Using,
    start: usize,
    left: []const ColumnRef,
    right: []const ColumnRef,
) Allocator.Error![]const Shared {
    const stars_left = try starPlaces(arena, join.left);
    const stars_right = try starPlaces(arena, join.right);
    var places: std.ArrayList(Shared) = .empty;
    const names = using.columns orelse names: {
        var names: std.ArrayList([]const u8) = .empty;
        for (stars_left) |place| {
            if (place >= start) try names.append(arena, left[place].column);
        }
        break :names names.items;
    };
    for (names) |name| {
        const to = placeOf(right, stars_right, 0, name) orelse continue;
        const from = placeOf(left, stars_left, start, name).?;
        try places.append(arena, .{ .left = from, .right = left.len + to });
    }
    assert(using.columns == null or places.items.len == names.len);
    return places.items;
}

fn placeOf(
    columns: []const ColumnRef,
    stars: []const usize,
    start: usize,
    name: []const u8,
) ?usize {
    return for (stars) |place| {
        if (place < start) continue;
        if (std.ascii.eqlIgnoreCase(columns[place].column, name)) break place;
    } else null;
}

fn readColumn(planner: *Planner, column: ColumnRef) PlanError!*const Expr {
    return planner.arena.create(Expr, .{ .column_ref = .{
        .prefix = if (column.table.len > 0) column.table else null,
        .name = column.column,
    } });
}

const Side = struct { value: *const Expr, column: ColumnRef };

/// The side that has the value of a shared column. One that can be missing is no choice, and of the
/// others the first one that has the type. For PostgreSQL, NUMERIC(6, 2) is not quite NUMERIC.
fn sideOf(join_type: ast.JoinType, left: ColumnRef, right: ColumnRef, shared: ValueType) u1 {
    return switch (join_type) {
        .right => 1,
        .inner, .cross => @intFromBool(left.col_type != shared and
            right.col_type == shared and !right.has_modifier),
        else => 0,
    };
}

/// The value of a shared column.
fn sharedValue(
    planner: *Planner,
    join_type: ast.JoinType,
    sides: [2]Side,
    shared: ValueType,
) PlanError!*const Expr {
    if (join_type == .full) {
        const arguments = try planner.arena.allocator().alloc(*const Expr, 2);
        for (arguments, sides) |*argument, side| {
            argument.* = try withType(planner, side, shared);
        }
        return planner.arena.create(Expr, .{ .function_call = .{
            .name = "coalesce",
            .args = arguments,
        } });
    }
    const side = sideOf(join_type, sides[0].column, sides[1].column, shared);
    return withType(planner, sides[side], shared);
}

/// The type of a value that comes from one of two columns. PostgreSQL has the same rule for UNION.
fn commonType(left: ValueType, right: ValueType) ValueType {
    const ranks = [_][]const ValueType{
        &.{ .integer, .numeric, .real },
        &.{ .date, .timestamp, .timestamptz },
    };
    for (ranks) |types| {
        const a = std.mem.findScalar(ValueType, types, left) orelse continue;
        const b = std.mem.findScalar(ValueType, types, right) orelse continue;
        return types[@max(a, b)];
    }
    return left;
}

fn withType(planner: *Planner, side: Side, shared: ValueType) PlanError!*const Expr {
    if (side.column.col_type == shared) return side.value;
    const target: ast.DataType = switch (shared) {
        .numeric => .type_numeric,
        .real => .type_double,
        .timestamp => .type_timestamp,
        .timestamptz => .type_timestamptz,
        else => return side.value,
    };
    return planner.arena.create(Expr, .{ .cast = .{
        .expr = side.value,
        .target_type = target,
    } });
}

/// The places of the columns that `*` gives, in its order.
pub fn starPlaces(arena: Allocator, node: *const PlanNode) Allocator.Error![]const usize {
    switch (node.*) {
        .filter => |filter| return starPlaces(arena, filter.input),
        .shared_columns => |shared| {
            const places = try arena.dupe(usize, try starPlaces(arena, shared.input));
            const count = shared.columns.len;
            const first = for (places, 0..) |place, i| {
                if (place >= shared.place) break i;
            } else places.len;
            for (places[first..][0..count], shared.place..) |*place, to| place.* = to;
            for (places[first..][count..]) |*place| place.* += count;
            return places;
        },
        .join => |join| {
            const left = try starPlaces(arena, join.left);
            const right = try starPlaces(arena, join.right);
            const width = (try planner_mod.planColumns(arena, join.left)).len;
            var places: std.ArrayList(usize) = .empty;
            const using: Using = join.using orelse .{ .start = 0, .columns = &.{} };
            for (left) |place| if (place < using.start) try places.append(arena, place);
            for (using.columns) |shared| try places.append(arena, shared.left);
            for (left) |place| {
                if (place < using.start) continue;
                for (using.columns) |shared| {
                    if (shared.left == place) break;
                } else try places.append(arena, place);
            }
            for (right) |place| for (using.columns) |shared| {
                if (shared.right == place + width) break;
            } else try places.append(arena, place + width);
            return places.items;
        },
        else => {
            const columns = try planner_mod.planColumns(arena, node);
            var places: std.ArrayList(usize) = try .initCapacity(arena, columns.len);
            for (columns, 0..) |*column, i| {
                if (!column.is_hidden) places.appendAssumeCapacity(i);
            }
            return places.items;
        },
    }
}

/// For each column of the rows, the place of the one that it is a copy of: a shared column has the
/// value of one side, if that has its type and cannot be missing. Others are their own.
pub fn originPlaces(arena: Allocator, node: *const PlanNode) Allocator.Error![]const usize {
    switch (node.*) {
        .filter => |filter| return originPlaces(arena, filter.input),
        .shared_columns => |shared| {
            const count = shared.columns.len;
            const input = try arena.dupe(usize, try originPlaces(arena, shared.input));
            for (input) |*place| {
                if (place.* >= shared.place) place.* += count;
            }
            const join = shared.input.join;
            const columns = try planner_mod.planColumns(arena, shared.input);
            const own = try arena.alloc(usize, count);
            for (own, join.using.?.columns, 0..) |*place, pair, i| {
                place.* = shared.place + i;
                if (shared.columns[i].expr.* != .column_ref) continue;
                const left = columns[pair.left];
                const right = columns[pair.right];
                const sides = [2]usize{ pair.left, pair.right };
                place.* = input[sides[sideOf(join.join_type, left, right, shared.types[i])]];
            }
            const parts = .{ input[0..shared.place], own, input[shared.place..] };
            return std.mem.concat(arena, usize, &parts);
        },
        .join => |join| {
            const left = try originPlaces(arena, join.left);
            const right = try arena.dupe(usize, try originPlaces(arena, join.right));
            for (right) |*place| place.* += left.len;
            return std.mem.concat(arena, usize, &.{ left, right });
        },
        else => {
            const places = try arena.alloc(usize, (try planner_mod.planColumns(arena, node)).len);
            for (places, 0..) |*place, i| place.* = i;
            return places;
        },
    }
}

/// The columns of the rows with the shared ones.
pub fn columnsOf(
    arena: Allocator,
    shared: PlanNode.SharedColumns,
) Allocator.Error![]const ColumnRef {
    const input = try planner_mod.planColumns(arena, shared.input);
    const columns = try arena.alloc(ColumnRef, shared.columns.len);
    for (columns, shared.columns, shared.types) |*column, value, own| column.* = .{
        .table = shared.table,
        .column = value.alias.?,
        .col_type = own,
    };
    const parts = .{ input[0..shared.place], columns, input[shared.place..] };
    return std.mem.concat(arena, ColumnRef, &parts);
}

// ── Execution ────────────────────────

/// Puts the values of shared columns into the row.
pub const SharedColumnsOp = struct {
    db: *@import("engine.zig").Database,
    input: RowIterator,
    /// The first of the shared columns in the row.
    place: usize,
    shared: []const PlanNode.ProjectColumn,
    /// Belong to this.
    names: []const []const u8,
    shared_names: SharedNames = .{},

    pub fn next(self: *SharedColumnsOp) ExecError!?Row {
        var row = try self.input.next() orelse return null;
        errdefer row.deinit();
        const gpa = row.allocator;
        const values = try gpa.alloc(Value, self.names.len + row.values.len);
        errdefer gpa.free(values);
        const own = values[self.place..][0..self.names.len];
        var done: usize = 0;
        errdefer for (own[0..done]) |value| value.free(gpa);
        for (own, self.shared) |*value, column| {
            const db = self.db;
            value.* = try executor.evalExpr(db.io, gpa, column.expr, &row, &db.catalog);
            done += 1;
        }
        const names = self.shared_names.next() orelse
            try self.shared_names.start(gpa, try self.withNames(gpa, row.columns));
        @memcpy(values[0..self.place], row.values[0..self.place]);
        @memcpy(values[self.place + own.len ..], row.values[self.place..]);
        row.rename(names);
        gpa.free(row.values);
        row.values = values;
        return row;
    }

    pub fn close(self: *SharedColumnsOp) void {
        self.shared_names.close();
        self.input.close();
    }

    pub fn columns(self: *SharedColumnsOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const names = try self.input.columns(gpa);
        defer gpa.free(names);
        return self.withNames(gpa, names);
    }

    fn withNames(
        self: *const SharedColumnsOp,
        gpa: Allocator,
        names: []const []const u8,
    ) Allocator.Error![]const []const u8 {
        const parts = .{ names[0..self.place], self.names, names[self.place..] };
        return std.mem.concat(gpa, []const u8, &parts);
    }

    pub fn iterator(self: *SharedColumnsOp) RowIterator {
        return RowIterator.from(self);
    }

    pub fn create(
        db: *@import("engine.zig").Database,
        shared: PlanNode.SharedColumns,
        input: RowIterator,
    ) Allocator.Error!*SharedColumnsOp {
        const gpa = db.allocator;
        const names = try gpa.alloc([]const u8, shared.columns.len);
        var done: usize = 0;
        errdefer {
            for (names[0..done]) |name| gpa.free(name);
            gpa.free(names);
        }
        for (names, shared.columns) |*name, column| {
            name.* = try executor.qualifiedName(gpa, shared.table, column.alias.?);
            done += 1;
        }
        const op = try gpa.create(SharedColumnsOp);
        op.* = .{
            .db = db,
            .input = input,
            .place = shared.place,
            .shared = shared.columns,
            .names = names,
        };
        return op;
    }

    pub fn destroy(self: *SharedColumnsOp) void {
        const gpa = self.db.allocator;
        for (self.names) |name| gpa.free(name);
        gpa.free(self.names);
        gpa.destroy(self);
    }
};
