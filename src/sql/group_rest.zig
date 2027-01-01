//! The conditions of an EXISTS that read the row around the query and are no `inner = outer`.
//!
//! In `EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.id AND o.amount > u.limit)`, the group of
//! a user has the amounts of the orders. So nobody has to read these again for each user:
//! `o.amount > u.limit` is decided for the amounts of the group, up to the first one for which it
//! is true.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Row = executor.Row;
const Value = executor.Value;
const interrupt = @import("interrupt.zig");
const quick_condition = @import("quick_condition.zig");
const QuickCondition = quick_condition.QuickCondition;
const rewrite = @import("rewrite.zig");
const RowNames = @import("row_names.zig").RowNames;
const row_store = @import("row_store.zig");

pub const Rest = struct {
    gpa: Allocator,
    /// All of the conditions. Their columns have the names of `pair`.
    condition: *const Expr,
    /// The columns of the query that they read, which are the first ones of `pair`.
    inner: []const *const Expr,
    /// Those of the row around it, which are behind them.
    outer: []const *const Expr,
    /// The values of a row of a group, and those of the row that asks.
    pair: []Value,
    names: *RowNames,
    quick: ?QuickCondition = null,
    lists: row_store.ValueLists = .{},
    rows: std.ArrayList(GroupRow) = .empty,

    const GroupRow = struct {
        values: []const Value,
        /// The one of the same group that came before it.
        next: ?u32,
    };

    /// `parts` has at least one condition. `arena` has to live as long as the result.
    /// `isInner` says whose a column is.
    pub fn create(
        gpa: Allocator,
        arena: Allocator,
        parts: []const *const Expr,
        columns: anytype,
    ) Allocator.Error!Rest {
        assert(parts.len > 0);
        var inner: Side = .{ .arena = arena, .letter = 'i' };
        var outer: Side = .{ .arena = arena, .letter = 'o' };
        var renamer: Renamer(@TypeOf(columns)) = .{
            .columns = columns,
            .inner = &inner,
            .outer = &outer,
        };
        var condition: ?*const Expr = null;
        for (parts) |part| {
            const own = try renamer.expr(part);
            const before = condition orelse {
                condition = own;
                continue;
            };
            const both = try arena.create(Expr);
            both.* = .{ .binary_op = .{ .left = before, .op = .@"and", .right = own } };
            condition = both;
        }
        const pair = try arena.alloc(Value, inner.exprs.items.len + outer.exprs.items.len);
        const both_names = [_][]const []const u8{ inner.names.items, outer.names.items };
        const list = try std.mem.concat(gpa, []const u8, &both_names);
        errdefer gpa.free(list);
        return .{
            .gpa = gpa,
            .condition = condition.?, // SAFETY: there is at least one part
            .inner = inner.exprs.items,
            .outer = outer.exprs.items,
            .pair = pair,
            .names = try RowNames.create(gpa, list),
        };
    }

    pub fn deinit(self: *Rest) void {
        if (self.quick) |*quick| quick.deinit();
        self.names.release();
        self.rows.deinit(self.gpa);
    }

    /// Takes a copy of the values of `inner` for a row, and gives its number. `next` is the one of
    /// the row before it in the same group.
    pub fn add(
        self: *Rest,
        arena: Allocator,
        values: []const Value,
        next: ?u32,
    ) Allocator.Error!u32 {
        assert(values.len == self.inner.len);
        const own = try self.lists.take(arena, values.len);
        for (own, values) |*to, from| to.* = try from.dupe(arena);
        try self.rows.append(self.gpa, .{ .values = own, .next = next });
        return @intCast(self.rows.items.len - 1);
    }

    pub const Found = struct {
        is_true: bool,
        /// How many rows were looked at.
        row_count: u32,
    };

    /// Whether the conditions are true for one of the rows of a group, of which `first` is one.
    /// Null if the row has no value for a name.
    pub fn find(self: *Rest, db: *Database, row: *const Row, first: u32) EvalError!?Found {
        const outer_values = self.pair[self.inner.len..];
        for (outer_values, self.outer) |*value, expr| {
            value.* = executor.lentValue(row, expr) orelse return null;
        }
        const pair: Row = .{
            .columns = self.names.list,
            .names = self.names,
            .values = self.pair,
            .allocator = self.gpa,
            .outer = row,
        };
        const context: quick_condition.Context = .{
            .io = db.io,
            .gpa = self.gpa,
            .catalog = &db.catalog,
        };
        var found: Found = .{ .is_true = false, .row_count = 0 };
        var next: ?u32 = first;
        while (next) |place| {
            try interrupt.goOn();
            const own = &self.rows.items[place];
            next = own.next;
            found.row_count += 1;
            @memcpy(self.pair[0..self.inner.len], own.values);
            if (self.quick == null) {
                self.quick = .of(context, self.condition, &pair);
            }
            const truth = if (self.quick) |*quick|
                try quick.decide(context, &pair)
            else
                try executor.evalCondition(db.io, self.gpa, self.condition, &pair, &db.catalog);
            if (truth != true) continue;
            found.is_true = true;
            break;
        }
        return found;
    }

    /// The columns that the conditions read on one side, each of them once.
    const Side = struct {
        arena: Allocator,
        letter: u8,
        exprs: std.ArrayList(*const Expr) = .empty,
        names: std.ArrayList([]const u8) = .empty,

        fn nameOf(self: *Side, expr: *const Expr) Allocator.Error![]const u8 {
            const name = expr.column_ref;
            for (self.exprs.items, self.names.items) |own, own_name| {
                if (isSame(own.column_ref, name)) return own_name;
            }
            // No other column of the statement has such a name.
            const number = self.exprs.items.len;
            const text = try std.fmt.allocPrint(self.arena, "\x00{c}{d}", .{ self.letter, number });
            try self.exprs.append(self.arena, expr);
            try self.names.append(self.arena, text);
            return text;
        }

        fn isSame(name: ast.Name, other: ast.Name) bool {
            if (!std.mem.eql(u8, name.name, other.name)) return false;
            const table = name.prefix orelse return other.prefix == null;
            return std.mem.eql(u8, table, other.prefix orelse return false);
        }
    };

    fn Renamer(comptime Columns: type) type {
        return struct {
            columns: Columns,
            inner: *Side,
            outer: *Side,

            pub const Error = Allocator.Error;
            pub const enters_queries = false;

            pub fn expr(self: *@This(), from: *const Expr) Error!*const Expr {
                const arena = self.inner.arena;
                if (from.* != .column_ref) return rewrite.children(arena, self, from);
                const side = if (self.columns.isInner(from.column_ref)) self.inner else self.outer;
                const own = try arena.create(Expr);
                own.* = .{ .column_ref = .{ .name = try side.nameOf(from), .prefix = null } };
                return own;
            }
        };
    }
};
