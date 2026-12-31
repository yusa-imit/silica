//! Finds out what the tables of several joins have to do with each other, so that `join_order.zig`
//! can choose their order.
//!
//! `a.x = b.x AND b.x = c.x` says that `a.x = c.x` too. So columns that are equal to each other
//! are kept as one class, and each table can be joined to any other one that has a column of it.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const EngineError = @import("engine.zig").EngineError;
const join_order = @import("join_order.zig");
const Set = join_order.Set;
const planner = @import("planner.zig");
const ColumnRef = planner.ColumnRef;
const PlanNode = planner.PlanNode;
const rewrite = @import("rewrite.zig");
const row_guess = @import("row_guess.zig");

/// A condition for the rows of several inputs.
pub const Part = struct {
    expr: *const Expr,
    inputs: Set,
    /// Whether it says that a value of one input is equal to a value of another one.
    is_tie: bool,
};

/// Columns with the same value, each of another input.
pub const Equal = struct {
    members: []const Member,

    pub const Member = struct {
        input: usize,
        /// The place of the column in the rows of the input.
        place: usize,
        expr: *const Expr,
    };

    pub fn memberOf(self: *const Equal, input: usize) ?*const Member {
        return for (self.members) |*member| {
            if (member.input == input) break member;
        } else null;
    }

    /// One of those that are joined already.
    pub fn memberIn(self: *const Equal, joined: Set) ?*const Member {
        return for (self.members) |*member| {
            if (join_order.has(joined, member.input)) break member;
        } else null;
    }
};

pub const Choice = struct {
    /// The places of the inputs in FROM.
    order: []const usize,
    equals: []const Equal,
    /// Which of the parts `equals` stands for.
    is_equal: []const bool,
};

pub const Graph = struct {
    arena: Allocator,
    guesser: *row_guess.Guesser,
    /// The columns of each input.
    columns: []const []const ColumnRef,
    rows: []const row_guess.Rows,
    parts: []const Part,

    /// A faster order than `written`. Null if there is none, or if nobody can tell.
    pub fn choose(self: *const Graph, written: []const usize) EngineError!?Choice {
        const is_equal = try self.arena.alloc(bool, self.parts.len);
        const equals = try self.findEquals(is_equal);
        var links: std.ArrayList(join_order.Link) = .empty;
        for (self.parts, is_equal) |*part, is_known| if (!is_known) {
            try links.append(self.arena, .{
                .tables = part.inputs,
                .share = try self.guesser.shareOfPart(part.expr),
                .is_tie = part.is_tie,
            });
        };
        const tables = try self.arena.alloc(join_order.Table, self.rows.len);
        for (tables, self.rows) |*table, *rows| {
            table.* = .{ .row_count = rows.count, .read_count = rows.read_count };
        }
        const graph: join_order.Graph = .{
            .tables = tables,
            .classes = try self.classesOf(equals),
            .links = links.items,
            .keys = try self.findKeys(equals),
        };
        const order = try graph.findFaster(self.arena, written) orelse return null;
        return .{ .order = order, .equals = equals, .is_equal = is_equal };
    }

    /// Finds the columns that the parts say are equal. `is_equal` gets which parts do.
    fn findEquals(self: *const Graph, is_equal: []bool) Allocator.Error![]const Equal {
        const Groups = std.ArrayList(std.ArrayList(Equal.Member));
        var groups: Groups = .empty;
        for (self.parts, is_equal) |*part, *is_known| {
            const left, const right = self.pairOf(part) orelse {
                is_known.* = false;
                continue;
            };
            is_known.* = true;
            const one = groupOf(groups.items, &left);
            const other = groupOf(groups.items, &right);
            if (one == null and other == null) {
                var group: std.ArrayList(Equal.Member) = .empty;
                try group.appendSlice(self.arena, &.{ left, right });
                try groups.append(self.arena, group);
            } else if (one == null) {
                try groups.items[other.?].append(self.arena, left);
            } else if (other == null) {
                try groups.items[one.?].append(self.arena, right);
            } else if (one != other) {
                const joined = groups.items[other.?];
                try groups.items[one.?].appendSlice(self.arena, joined.items);
                _ = groups.swapRemove(other.?);
            }
        }
        // `a.x = b.x AND a.y = b.x` ties two columns of one input. Then each part stays.
        var i: usize = 0;
        while (i < groups.items.len) {
            if (isOfDifferentInputs(groups.items[i].items)) {
                i += 1;
                continue;
            }
            const group = groups.swapRemove(i);
            for (self.parts, is_equal) |*part, *is_known| {
                const left, _ = self.pairOf(part) orelse continue;
                if (groupOf(&.{group}, &left) != null) is_known.* = false;
            }
        }
        const equals = try self.arena.alloc(Equal, groups.items.len);
        for (equals, groups.items) |*equal, *group| equal.* = .{ .members = group.items };
        return equals;
    }

    fn groupOf(groups: []const std.ArrayList(Equal.Member), member: *const Equal.Member) ?usize {
        return for (groups, 0..) |*group, i| {
            for (group.items) |*other| {
                if (other.input == member.input and other.place == member.place) return i;
            }
        } else null;
    }

    fn isOfDifferentInputs(members: []const Equal.Member) bool {
        var inputs: Set = 0;
        return for (members) |*member| {
            if (join_order.has(inputs, member.input)) break false;
            inputs |= join_order.bit(member.input);
        } else true;
    }

    /// The columns that a part says are equal. Null if it says something else, or if a value can be
    /// equal to two others that are not equal, as it is with values of different types.
    fn pairOf(self: *const Graph, part: *const Part) ?[2]Equal.Member {
        if (!part.is_tie) return null;
        const binary = &rewrite.bare(part.expr).binary_op;
        assert(binary.op == .equal);
        const left, const left_type = self.memberFor(binary.left) orelse return null;
        const right, const right_type = self.memberFor(binary.right) orelse return null;
        const has_order = switch (left_type) {
            .null_type, .real, .record, .array, .range, .multirange, .json, .jsonpath => false,
            else => true,
        };
        return if (has_order and left_type == right_type) .{ left, right } else null;
    }

    fn memberFor(
        self: *const Graph,
        expr: *const Expr,
    ) ?struct { Equal.Member, planner.ValueType } {
        const bare = rewrite.bare(expr);
        if (bare.* != .column_ref) return null;
        const input, const place = placeOf(self.columns, bare.column_ref) orelse return null;
        const member: Equal.Member = .{ .input = input, .place = place, .expr = expr };
        return .{ member, self.columns[input][place].col_type };
    }

    fn classesOf(
        self: *const Graph,
        equals: []const Equal,
    ) EngineError![]const join_order.Class {
        const classes = try self.arena.alloc(join_order.Class, equals.len);
        for (classes, equals) |*class, *equal| {
            const members = try self.arena.alloc(join_order.Class.Member, equal.members.len);
            for (members, equal.members) |*member, *own| {
                const rows = &self.rows[own.input];
                const name = self.nameOf(own);
                member.* = .{
                    .table = own.input,
                    .distinct = try self.guesser.distinctOf(rows, name),
                    .found = try self.guesser.foundOf(rows, name),
                };
            }
            class.* = .{ .members = members };
        }
        return classes;
    }

    fn nameOf(self: *const Graph, member: *const Equal.Member) []const u8 {
        return self.columns[member.input][member.place].column;
    }

    /// The unique indexes whose columns all are equal to some of other inputs.
    fn findKeys(self: *const Graph, equals: []const Equal) EngineError![]const join_order.Key {
        var keys: std.ArrayList(join_order.Key) = .empty;
        for (self.rows, 0..) |*rows, input| {
            const table = rows.table orelse continue;
            for (table.info.indexes) |*index| {
                if (!index.allowsOne() or !index.isPlain()) continue;
                const column_count = index.columnCount();
                if (column_count == 1) continue; // How many values it has says it all.
                const classes = try self.arena.alloc(usize, column_count);
                const has_all = for (classes, 0..) |*class, i| {
                    class.* = for (equals, 0..) |*equal, number| {
                        const member = equal.memberOf(input) orelse continue;
                        const place = table.info.columnIndex(self.nameOf(member));
                        if (place == index.columnAt(i)) break number;
                    } else break false;
                } else true;
                if (!has_all) continue;
                try keys.append(self.arena, .{
                    .table = input,
                    .classes = classes,
                    .share = try self.guesser.shareOfKey(rows, index),
                });
                break;
            }
        }
        return keys.items;
    }
};

/// Which input has a column, and where. Null for one of a query around these joins.
pub fn placeOf(columns: []const []const ColumnRef, name: ast.Name) ?struct { usize, usize } {
    for (columns, 0..) |of_input, input| for (of_input, 0..) |column, place| {
        if (!std.ascii.eqlIgnoreCase(column.column, name.name)) continue;
        const prefix = name.prefix orelse return .{ input, place };
        if (std.mem.eql(u8, prefix, column.table)) return .{ input, place };
    };
    return null;
}
