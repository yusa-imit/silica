//! Aggregate functions and GROUP BY, with the rules of PostgreSQL. Windows use the same functions.
//!
//! A value that a function cannot take is an error. It is never left out of the result.

const std = @import("std");
const assert = std.debug.assert;
const Io = std.Io;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const planner = @import("planner.zig");
const AggFunc = planner.AggFunc;
const AggregateExpr = planner.PlanNode.AggregateExpr;
const sort_key = @import("sort_key.zig");
const Evaluator = sort_key.Evaluator;

pub const Error = executor.EvalError;

/// No function takes more values of a row.
const args_max = 2;

// ── Functions ───────────────────────

/// One function for one group. It gets the values one after the other, and can tell the result
/// for those that it has at any time.
pub const Accumulator = struct {
    gpa: Allocator,
    func: AggFunc,
    /// How many values the function has taken.
    count: i64 = 0,
    sum: Sum = .{},
    /// The value of min and max.
    best: Value = .null_value,
    truth: ?bool = null,
    bits: ?i64 = null,
    points: Points = .{},
    elements: std.ArrayList(Value) = .empty,
    text: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *Accumulator) void {
        self.best.free(self.gpa);
        for (self.elements.items) |element| element.free(self.gpa);
        self.elements.deinit(self.gpa);
        self.text.deinit(self.gpa);
    }

    /// Take the arguments for one more row. The caller keeps them.
    pub fn add(self: *Accumulator, args: []const Value) Error!void {
        const takes_null = switch (self.func) {
            .array_agg, .json_agg, .json_object_agg, .string_agg => true,
            else => false,
        };
        if (!takes_null) for (args) |arg| if (arg == .null_value) return;
        switch (self.func) {
            .count, .count_star => {},
            .sum, .avg => try self.sum.add(args[0]),
            .min => try self.keepBest(args[0], .lt),
            .max => try self.keepBest(args[0], .gt),
            .bool_and, .every => self.truth = try truthOf(args[0]) and self.truth orelse true,
            .bool_or => self.truth = try truthOf(args[0]) or self.truth orelse false,
            .bit_and => self.bits = try integerOf(args[0]) & (self.bits orelse -1),
            .bit_or => self.bits = try integerOf(args[0]) | (self.bits orelse 0),
            .array_agg => {
                try self.elements.ensureUnusedCapacity(self.gpa, 1);
                self.elements.appendAssumeCapacity(try args[0].dupe(self.gpa));
            },
            .string_agg => return self.addText(args[0], args[1]),
            .json_agg => {
                try self.text.appendSlice(self.gpa, if (self.count == 0) "[" else ", ");
                try appendJson(self.gpa, &self.text, args[0]);
            },
            .json_object_agg => try self.addMember(args[0], args[1]),
            .var_pop, .var_samp, .variance, .stddev_pop, .stddev_samp, .stddev => {
                self.points.add(0, try realOf(args[0]));
            },
            .corr,
            .covar_pop,
            .covar_samp,
            .regr_slope,
            .regr_intercept,
            .regr_r2,
            .regr_count,
            .regr_avgx,
            .regr_avgy,
            .regr_sxx,
            .regr_syy,
            .regr_sxy,
            => self.points.add(try realOf(args[0]), try realOf(args[1])),
            // `computeOrderedSet` and `AggregateOp` have these.
            .percentile_cont, .percentile_disc, .mode, .grouping => unreachable,
        }
        self.count += 1;
    }

    fn keepBest(self: *Accumulator, value: Value, order: std.math.Order) Error!void {
        if (self.best != .null_value and value.compare(self.best) != order) return;
        const copy = try value.dupe(self.gpa);
        self.best.free(self.gpa);
        self.best = copy;
    }

    fn addText(self: *Accumulator, value: Value, separator: Value) Error!void {
        if (value == .null_value) return;
        if (self.count > 0) try self.appendText(separator);
        try self.appendText(value);
        self.count += 1;
    }

    fn appendText(self: *Accumulator, value: Value) Error!void {
        if (value == .null_value) return;
        const text = try cast.format(self.gpa, value);
        defer self.gpa.free(text);
        try self.text.appendSlice(self.gpa, text);
    }

    fn addMember(self: *Accumulator, key: Value, value: Value) Error!void {
        if (key == .null_value) return error.InvalidValue;
        const name = try cast.format(self.gpa, key);
        defer self.gpa.free(name);
        try self.text.appendSlice(self.gpa, if (self.count == 0) "{ " else ", ");
        try appendJson(self.gpa, &self.text, .{ .text = name });
        try self.text.appendSlice(self.gpa, " : ");
        try appendJson(self.gpa, &self.text, value);
    }

    /// The value for what the function has taken. The caller owns it.
    pub fn result(self: *const Accumulator) Error!Value {
        const func = self.func;
        if (self.count == 0) return switch (func) {
            .count, .count_star, .regr_count => .{ .integer = 0 },
            else => .null_value,
        };
        return switch (func) {
            .count, .count_star, .regr_count => .{ .integer = self.count },
            .sum => self.sum.total(),
            .avg => self.sum.average(self.count),
            .min, .max => try self.best.dupe(self.gpa),
            .bool_and, .bool_or, .every => .{ .boolean = self.truth.? },
            .bit_and, .bit_or => .{ .integer = self.bits.? },
            .array_agg => try (Value{ .array = self.elements.items }).dupe(self.gpa),
            .string_agg => .{ .text = try self.gpa.dupe(u8, self.text.items) },
            .json_agg => .{ .text = try std.mem.concat(self.gpa, u8, &.{ self.text.items, "]" }) },
            .json_object_agg => .{
                .text = try std.mem.concat(self.gpa, u8, &.{ self.text.items, " }" }),
            },
            else => if (self.points.result(func)) |real| .{ .real = real } else .null_value,
        };
    }
};

/// The sum of the values of sum and avg. Integers and decimals are added exactly.
const Sum = struct {
    has_number: bool = false,
    integers: i128 = 0,
    decimals: ?Value.Numeric = null,
    reals: ?f64 = null,
    interval: ?Value.Interval = null,

    fn add(self: *Sum, value: Value) Error!void {
        if (value == .interval) {
            if (self.has_number) return error.TypeError;
            const sum = self.interval orelse {
                self.interval = value.interval;
                return;
            };
            self.interval = try addInterval(sum, value.interval);
            return;
        }
        if (self.interval != null) return error.TypeError;
        self.has_number = true;
        switch (value) {
            .integer => |integer| self.integers += integer, // No i64 is large enough to overflow.
            .numeric => |numeric| {
                self.decimals = if (self.decimals) |sum| try addNumeric(sum, numeric) else numeric;
            },
            .real => |real| {
                const before = self.reals orelse {
                    self.reals = real;
                    return;
                };
                self.reals = before + real;
                const is_too_large = std.math.isInf(before + real) and
                    std.math.isFinite(before) and std.math.isFinite(real);
                if (is_too_large) return error.ValueOutOfRange;
            },
            else => return error.TypeError,
        }
    }

    fn total(self: Sum) Error!Value {
        if (self.interval) |interval| return .{ .interval = interval };
        if (self.reals != null) return .{ .real = self.toReal() };
        const whole: Value.Numeric = .{ .value = self.integers, .scale = 0 };
        if (self.decimals) |decimals| return .{ .numeric = try addNumeric(decimals, whole) };
        // PostgreSQL gives NUMERIC for a sum of BIGINT, so that no sum is too large.
        const integer = std.math.cast(i64, self.integers) orelse return .{ .numeric = whole };
        return .{ .integer = integer };
    }

    fn average(self: Sum, count: i64) Error!Value {
        assert(count > 0);
        if (self.interval != null) return error.TypeError;
        return .{ .real = self.toReal() / @as(f64, @floatFromInt(count)) };
    }

    fn toReal(self: Sum) f64 {
        var sum: f64 = @floatFromInt(self.integers);
        if (self.decimals) |decimals| sum += executor.numericToReal(decimals);
        return sum + (self.reals orelse 0);
    }
};

fn addNumeric(a: Value.Numeric, b: Value.Numeric) Error!Value.Numeric {
    const scale = @max(a.scale, b.scale);
    const x = try rescale(a, scale);
    const y = try rescale(b, scale);
    const sum = std.math.add(i128, x, y) catch return error.ValueOutOfRange;
    return .{ .value = sum, .scale = scale };
}

fn rescale(numeric: Value.Numeric, scale: u8) Error!i128 {
    assert(scale >= numeric.scale);
    var value = numeric.value;
    for (numeric.scale..scale) |_| {
        value = std.math.mul(i128, value, 10) catch return error.ValueOutOfRange;
    }
    return value;
}

fn addInterval(a: Value.Interval, b: Value.Interval) Error!Value.Interval {
    return .{
        .months = std.math.add(i32, a.months, b.months) catch return error.ValueOutOfRange,
        .days = std.math.add(i32, a.days, b.days) catch return error.ValueOutOfRange,
        .micros = std.math.add(i64, a.micros, b.micros) catch return error.ValueOutOfRange,
    };
}

/// Sums for variance and regression, as PostgreSQL has them (Youngs and Cramer): the squares are
/// those of the distances from the mean, which stay small.
const Points = struct {
    count: f64 = 0,
    sum_x: f64 = 0,
    sum_y: f64 = 0,
    squares_x: f64 = 0,
    squares_y: f64 = 0,
    products: f64 = 0,

    fn add(self: *Points, y: f64, x: f64) void {
        self.count += 1;
        self.sum_x += x;
        self.sum_y += y;
        if (self.count == 1) return;
        const distance_x = x * self.count - self.sum_x;
        const distance_y = y * self.count - self.sum_y;
        const scale = 1 / (self.count * (self.count - 1));
        self.squares_x += distance_x * distance_x * scale;
        self.squares_y += distance_y * distance_y * scale;
        self.products += distance_x * distance_y * scale;
    }

    /// Null for NULL: there are too few points, or they are all in one place.
    fn result(self: Points, func: AggFunc) ?f64 {
        const count = self.count;
        assert(count >= 1);
        return switch (func) {
            .var_pop => self.squares_x / count,
            .stddev_pop => @sqrt(self.squares_x / count),
            .var_samp, .variance => if (count < 2) null else self.squares_x / (count - 1),
            .stddev_samp, .stddev => if (count < 2) null else @sqrt(self.squares_x / (count - 1)),
            .covar_pop => self.products / count,
            .covar_samp => if (count < 2) null else self.products / (count - 1),
            .corr => if (self.squares_x == 0 or self.squares_y == 0)
                null
            else
                self.products / @sqrt(self.squares_x * self.squares_y),
            .regr_slope => if (self.squares_x == 0) null else self.products / self.squares_x,
            .regr_intercept => if (self.squares_x == 0)
                null
            else
                (self.sum_y - self.sum_x * self.products / self.squares_x) / count,
            .regr_r2 => if (self.squares_x == 0)
                null
            else if (self.squares_y == 0)
                1
            else
                self.products * self.products / (self.squares_x * self.squares_y),
            .regr_avgx => self.sum_x / count,
            .regr_avgy => self.sum_y / count,
            .regr_sxx => self.squares_x,
            .regr_syy => self.squares_y,
            .regr_sxy => self.products,
            else => unreachable, // The accumulator answers for the others.
        };
    }
};

fn truthOf(value: Value) Error!bool {
    return switch (value) {
        .boolean => |boolean| boolean,
        .integer => |integer| integer != 0,
        else => error.TypeError,
    };
}

fn integerOf(value: Value) Error!i64 {
    return if (value == .integer) value.integer else error.TypeError;
}

fn realOf(value: Value) Error!f64 {
    return switch (value) {
        .integer => |integer| @floatFromInt(integer),
        .real => |real| real,
        .numeric => |numeric| executor.numericToReal(numeric),
        else => error.TypeError,
    };
}

/// Append a value as JSON, as to_json of PostgreSQL writes it.
fn appendJson(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    value: Value,
) Allocator.Error!void {
    switch (value) {
        .null_value => return out.appendSlice(gpa, "null"),
        .array => |elements| {
            try out.append(gpa, '[');
            for (elements, 0..) |element, i| {
                if (i > 0) try out.append(gpa, ',');
                try appendJson(gpa, out, element);
            }
            return out.append(gpa, ']');
        },
        else => {},
    }
    const text = try cast.format(gpa, value);
    defer gpa.free(text);
    const is_bare = switch (value) {
        .integer, .numeric, .boolean => true,
        .real => |real| std.math.isFinite(real),
        else => false,
    };
    if (is_bare) return out.appendSlice(gpa, text);
    if (value == .timestamp) std.mem.replaceScalar(u8, text, ' ', 'T');
    const json = try std.json.Stringify.valueAlloc(gpa, text, .{});
    defer gpa.free(json);
    try out.appendSlice(gpa, json);
}

// ── Calls ────────────────────────────

/// The value of a call for a group of rows. The caller owns it.
pub fn compute(
    evaluator: Evaluator,
    call: *const AggregateExpr,
    rows: []const *const Row,
) Error!Value {
    switch (call.func) {
        .percentile_cont, .percentile_disc, .mode => {
            return computeOrderedSet(evaluator, call, rows);
        },
        else => {},
    }
    var accumulator: Accumulator = .{ .gpa = evaluator.gpa, .func = call.func };
    defer accumulator.deinit();
    if (call.distinct or call.order_by.len > 0) {
        try addSorted(&accumulator, evaluator, call, rows);
    } else {
        for (rows) |row| try addRow(&accumulator, evaluator, call.filter, call.args, row);
    }
    return accumulator.result();
}

/// Give the values of one more row to a function.
pub fn addRow(
    accumulator: *Accumulator,
    evaluator: Evaluator,
    filter: ?*const ast.Expr,
    args: []const *const ast.Expr,
    row: *const Row,
) Error!void {
    if (!try evaluator.keeps(filter, row)) return;
    assert(args.len <= args_max);
    var values: [args_max]Value = @splat(.null_value);
    defer for (values) |value| value.free(evaluator.gpa);
    for (values[0..args.len], args) |*value, arg| value.* = try evaluator.eval(arg, row);
    try accumulator.add(values[0..args.len]);
}

/// The values of a row for a function that gets them in an order.
const Entry = struct {
    args: []const Value,
    keys: []const Value,

    fn lessThan(items: []const ast.OrderByItem, a: Entry, b: Entry) bool {
        return sort_key.compareAll(items, a.keys, b.keys) == .lt;
    }

    /// The order for DISTINCT: rows with the same arguments are neighbors.
    fn lessThanOfAll(items: []const ast.OrderByItem, a: Entry, b: Entry) bool {
        const order = sort_key.compareAll(items, a.keys, b.keys);
        if (order != .eq) return order == .lt;
        for (a.args, b.args) |x, y| switch (x.compare(y)) {
            .lt => return true,
            .gt => return false,
            .eq => {},
        };
        return false;
    }
};

/// Give the values to a function in the order of ORDER BY, and each only once for DISTINCT.
fn addSorted(
    accumulator: *Accumulator,
    evaluator: Evaluator,
    call: *const AggregateExpr,
    rows: []const *const Row,
) Error!void {
    var arena_state: std.heap.ArenaAllocator = .init(evaluator.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var in_arena = evaluator;
    in_arena.gpa = arena;

    var entries: std.ArrayList(Entry) = .empty;
    for (rows) |row| {
        if (!try in_arena.keeps(call.filter, row)) continue;
        try entries.append(arena, .{
            .args = try in_arena.evalAll(call.args, row),
            .keys = try in_arena.evalKeys(call.order_by, row),
        });
    }
    if (call.distinct) {
        std.sort.block(Entry, entries.items, call.order_by, Entry.lessThanOfAll);
    } else {
        std.sort.block(Entry, entries.items, call.order_by, Entry.lessThan);
    }
    for (entries.items, 0..) |entry, i| {
        const is_repeated = call.distinct and i > 0 and
            sort_key.equalAll(entries.items[i - 1].args, entry.args);
        if (!is_repeated) try accumulator.add(entry.args);
    }
}

/// percentile_cont, percentile_disc and mode, which read the sorted values of the group.
fn computeOrderedSet(
    evaluator: Evaluator,
    call: *const AggregateExpr,
    rows: []const *const Row,
) Error!Value {
    assert(call.order_by.len == 1);
    var arena_state: std.heap.ArenaAllocator = .init(evaluator.gpa);
    defer arena_state.deinit();
    var in_arena = evaluator;
    in_arena.gpa = arena_state.allocator();

    var entries: std.ArrayList(Entry) = .empty;
    for (rows) |row| {
        if (!try in_arena.keeps(call.filter, row)) continue;
        const keys = try in_arena.evalKeys(call.order_by, row);
        if (keys[0] == .null_value) continue;
        try entries.append(in_arena.gpa, .{ .args = &.{}, .keys = keys });
    }
    if (entries.items.len == 0) return .null_value;
    std.sort.block(Entry, entries.items, call.order_by, Entry.lessThan);
    if (call.func == .mode) return modeOf(entries.items).dupe(evaluator.gpa);

    const argument = try in_arena.eval(call.args[0], rows[0]);
    if (argument == .null_value) return .null_value;
    const fraction = try realOf(argument);
    if (!(fraction >= 0 and fraction <= 1)) return error.ValueOutOfRange;
    if (call.func == .percentile_cont) {
        return .{ .real = try interpolated(entries.items, fraction) };
    }
    const count: f64 = @floatFromInt(entries.items.len);
    const place: usize = @intFromFloat(@max(@ceil(fraction * count), 1));
    return entries.items[place - 1].keys[0].dupe(evaluator.gpa);
}

/// The most frequent of the sorted values, the first if there are several.
fn modeOf(entries: []const Entry) Value {
    assert(entries.len > 0);
    var best = entries[0].keys[0];
    var best_len: usize = 0;
    var start: usize = 0;
    for (entries, 0..) |entry, i| {
        if (entry.keys[0].compare(entries[start].keys[0]) != .eq) start = i;
        if (i - start + 1 <= best_len) continue;
        best_len = i - start + 1;
        best = entries[start].keys[0];
    }
    return best;
}

fn interpolated(entries: []const Entry, fraction: f64) Error!f64 {
    const place = fraction * @as(f64, @floatFromInt(entries.len - 1));
    const low = try realOf(entries[@intFromFloat(@floor(place))].keys[0]);
    const high = try realOf(entries[@intFromFloat(@ceil(place))].keys[0]);
    return low + (place - @floor(place)) * (high - low);
}

// ── Operator ───────────────────────

/// GROUP BY. Reads all rows, sorts them by the keys, and gives one row for each group.
pub const AggregateOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    group_by: []const *const ast.Expr,
    aggregates: []const AggregateExpr,
    /// See `PlanNode.Aggregate`.
    group_names: []const ?[]const u8 = &.{},
    grouping_sets: ?[]const []const usize = null,
    catalog: ?*Catalog = null,
    /// The names of the columns of the result. See `columns`.
    names: []const []const u8 = &.{},
    result_rows: std.ArrayList(Row) = .empty,
    index: usize = 0,
    is_materialized: bool = false,

    /// A row and its values for `group_by`.
    const Member = struct {
        row: *const Row,
        keys: []const Value,

        /// `set` has the places of the keys that count.
        fn compare(set: []const usize, a: Member, b: Member) std.math.Order {
            for (set) |place| {
                const order = a.keys[place].compare(b.keys[place]);
                if (order != .eq) return order;
            }
            return .eq;
        }

        fn lessThan(set: []const usize, a: Member, b: Member) bool {
            return compare(set, a, b) == .lt;
        }
    };

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        group_by: []const *const ast.Expr,
        aggregates: []const AggregateExpr,
    ) AggregateOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .group_by = group_by,
            .aggregates = aggregates,
        };
    }

    fn materialize(self: *AggregateOp) ExecError!void {
        assert(self.names.len == 0);
        const gpa = self.allocator;
        self.names = try self.columns(gpa);

        var rows: std.ArrayList(Row) = .empty;
        defer {
            for (rows.items) |*row| row.deinit();
            rows.deinit(gpa);
        }
        while (try self.input.next()) |next_row| {
            var row = next_row;
            errdefer row.deinit();
            try rows.append(gpa, row);
        }

        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var evaluator: Evaluator = .{ .io = self.io, .gpa = arena, .catalog = self.catalog };
        const members = try arena.alloc(Member, rows.items.len);
        for (members, rows.items) |*member, *row| {
            member.* = .{ .row = row, .keys = try evaluator.evalAll(self.group_by, row) };
        }

        if (self.grouping_sets) |sets| {
            for (sets) |set| try self.addGroups(arena, members, set);
        } else {
            const set = try arena.alloc(usize, self.group_by.len);
            for (set, 0..) |*place, i| place.* = i;
            try self.addGroups(arena, members, set);
        }
        self.is_materialized = true;
    }

    /// Add the groups of one grouping set to the result.
    fn addGroups(
        self: *AggregateOp,
        arena: Allocator,
        members: []Member,
        set: []const usize,
    ) ExecError!void {
        std.sort.block(Member, members, set, Member.lessThan);
        const rows = try arena.alloc(*const Row, members.len);
        for (rows, members) |*row, member| row.* = member.row;

        // Without a key there is one group, even without rows.
        if (set.len == 0) return self.addGroup(members, rows, set);
        var start: usize = 0;
        for (members, 0..) |member, i| {
            if (Member.compare(set, members[start], member) == .eq) continue;
            try self.addGroup(members[start..i], rows[start..i], set);
            start = i;
        }
        if (start < members.len) try self.addGroup(members[start..], rows[start..], set);
    }

    fn addGroup(
        self: *AggregateOp,
        members: []const Member,
        rows: []const *const Row,
        set: []const usize,
    ) ExecError!void {
        assert(members.len == rows.len);
        const gpa = self.allocator;
        const names = try gpa.dupe([]const u8, self.names);
        errdefer gpa.free(names);
        const values = try gpa.alloc(Value, names.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        for (0..self.group_by.len) |place| {
            const is_in_set = std.mem.findScalar(usize, set, place) != null;
            values[count] = if (is_in_set) try members[0].keys[place].dupe(gpa) else .null_value;
            count += 1;
        }
        const evaluator: Evaluator = .{ .io = self.io, .gpa = gpa, .catalog = self.catalog };
        for (self.aggregates) |*call| {
            values[count] = if (call.func == .grouping)
                groupingOf(call.keys, set)
            else
                try compute(evaluator, call, rows);
            count += 1;
        }
        try self.result_rows.append(gpa, .{
            .columns = names,
            .values = values,
            .allocator = gpa,
        });
    }

    /// The value of grouping(): a bit for each argument, which is 1 if the row is not grouped by
    /// it.
    fn groupingOf(keys: []const usize, set: []const usize) Value {
        var bits: i64 = 0;
        for (keys) |key| {
            const is_in_set = std.mem.findScalar(usize, set, key) != null;
            bits = bits << 1 | @intFromBool(!is_in_set);
        }
        return .{ .integer = bits };
    }

    pub fn next(self: *AggregateOp) ExecError!?Row {
        if (!self.is_materialized) try self.materialize();
        if (self.index >= self.result_rows.items.len) return null;
        defer self.index += 1;
        return self.result_rows.items[self.index];
    }

    pub fn close(self: *AggregateOp) void {
        for (self.result_rows.items[self.index..]) |*row| row.deinit();
        self.result_rows.deinit(self.allocator);
        self.input.close();
        self.allocator.free(self.names);
    }

    pub fn columns(self: *AggregateOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const input = try self.input.columns(gpa);
        defer gpa.free(input);
        const keys_len = self.group_by.len;
        const names = try gpa.alloc([]const u8, keys_len + self.aggregates.len);
        for (names[0..keys_len], self.group_by, 0..) |*name, expr, i| {
            const own = if (i < self.group_names.len) self.group_names[i] else null;
            name.* = own orelse keyName(input, expr);
        }
        for (names[keys_len..], self.aggregates) |*name, call| {
            name.* = call.alias orelse @tagName(call.func);
        }
        return names;
    }

    /// A column of a table keeps the name of the table, so that `u.id` and `p.id` stay apart.
    fn keyName(input: []const []const u8, expr: *const ast.Expr) []const u8 {
        if (expr.* == .column_ref) {
            if (executor.findColumn(input, expr.column_ref)) |index| return input[index];
        }
        return ast.outputName(expr);
    }

    pub fn iterator(self: *AggregateOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;

/// The rows of a test: the arguments of one call.
fn expectAggregate(func: AggFunc, rows: []const []const Value, expected: Value) !void {
    var accumulator: Accumulator = .{ .gpa = testing.allocator, .func = func };
    defer accumulator.deinit();
    for (rows) |args| try accumulator.add(args);
    const result = try accumulator.result();
    defer result.free(testing.allocator);
    errdefer std.log.err("{t}: {any} instead of {any}", .{ func, result, expected });
    if (expected == .real and result == .real) {
        return testing.expectApproxEqAbs(expected.real, result.real, 1e-12);
    }
    try testing.expectEqual(std.meta.activeTag(expected), std.meta.activeTag(result));
    try testing.expect(expected.compare(result) == .eq);
}

fn integers(comptime values: []const ?i64) []const []const Value {
    comptime var rows: [values.len][]const Value = undefined;
    inline for (&rows, values) |*row, value| {
        row.* = &.{if (value) |integer| .{ .integer = integer } else .null_value};
    }
    const result = rows;
    return &result;
}

fn reals(comptime values: []const ?f64) []const []const Value {
    comptime var rows: [values.len][]const Value = undefined;
    inline for (&rows, values) |*row, value| {
        row.* = &.{if (value) |real| .{ .real = real } else .null_value};
    }
    const result = rows;
    return &result;
}

/// Points (y, x).
fn points(comptime values: []const [2]?f64) []const []const Value {
    comptime var rows: [values.len][]const Value = undefined;
    inline for (&rows, values) |*row, pair| {
        const y: Value = if (pair[0]) |real| .{ .real = real } else .null_value;
        const x: Value = if (pair[1]) |real| .{ .real = real } else .null_value;
        row.* = &.{ y, x };
    }
    const result = rows;
    return &result;
}

test "functions of one number" {
    const Case = struct { AggFunc, []const []const Value, Value };
    const cases = [_]Case{
        .{ .count_star, &.{ &.{}, &.{} }, .{ .integer = 2 } },
        .{ .count, integers(&.{ 1, null, 1 }), .{ .integer = 2 } },
        .{ .count, &.{}, .{ .integer = 0 } },
        .{ .sum, integers(&.{ 1, null, 3 }), .{ .integer = 4 } },
        .{ .sum, integers(&.{null}), .null_value },
        .{ .sum, &.{}, .null_value },
        .{ .sum, reals(&.{ 0.5, null, 2 }), .{ .real = 2.5 } },
        .{ .avg, integers(&.{ 1, null, 4 }), .{ .real = 2.5 } },
        .{ .avg, reals(&.{}), .null_value },
        .{ .min, integers(&.{ 3, null, 2, 7 }), .{ .integer = 2 } },
        .{ .max, integers(&.{ 3, null, 2, 7 }), .{ .integer = 7 } },
        .{ .max, integers(&.{ null, null }), .null_value },
        .{ .bit_and, integers(&.{ 15, 14, null, 6 }), .{ .integer = 6 } },
        .{ .bit_and, integers(&.{42}), .{ .integer = 42 } },
        .{ .bit_or, integers(&.{ 1, null, 2, 4 }), .{ .integer = 7 } },
        .{ .bit_or, integers(&.{ null, null }), .null_value },
        .{ .var_pop, reals(&.{ 1, 2, 3 }), .{ .real = 2.0 / 3.0 } },
        .{ .var_pop, reals(&.{ 2, null, 4 }), .{ .real = 1 } },
        .{ .var_pop, reals(&.{5}), .{ .real = 0 } },
        .{ .var_pop, reals(&.{ null, null }), .null_value },
        .{ .var_samp, reals(&.{ 1, 2, 3 }), .{ .real = 1 } },
        .{ .var_samp, reals(&.{ 1, 3 }), .{ .real = 2 } },
        .{ .var_samp, reals(&.{5}), .null_value },
        .{ .variance, integers(&.{ 2, 4 }), .{ .real = 2 } },
        .{ .variance, reals(&.{5}), .null_value },
        .{ .stddev_pop, reals(&.{ 1, 2, 3 }), .{ .real = @sqrt(2.0 / 3.0) } },
        .{ .stddev_pop, reals(&.{5}), .{ .real = 0 } },
        .{ .stddev_samp, reals(&.{ 1, 2, 3 }), .{ .real = 1 } },
        .{ .stddev_samp, reals(&.{5}), .null_value },
        .{ .stddev, reals(&.{ 1, 2, 3 }), .{ .real = 1 } },
        .{ .stddev, reals(&.{5}), .null_value },
        // The squares of these numbers have no room for the difference.
        .{ .var_pop, reals(&.{ 1e9 + 1, 1e9 + 2, 1e9 + 3 }), .{ .real = 2.0 / 3.0 } },
    };
    for (cases) |case| try expectAggregate(case[0], case[1], case[2]);
}

test "functions of truth values" {
    const t: Value = .{ .boolean = true };
    const f: Value = .{ .boolean = false };
    const Case = struct { AggFunc, []const Value, Value };
    const cases = [_]Case{
        .{ .bool_and, &.{ t, t, t }, t },
        .{ .bool_and, &.{ t, f, t }, f },
        .{ .bool_and, &.{ .null_value, t, .null_value }, t },
        .{ .bool_and, &.{ .null_value, .null_value }, .null_value },
        .{ .bool_or, &.{ f, t, f }, t },
        .{ .bool_or, &.{ f, .null_value, f }, f },
        .{ .bool_or, &.{.null_value}, .null_value },
        .{ .every, &.{ t, t }, t },
        .{ .every, &.{ f, t }, f },
    };
    for (cases) |case| {
        var rows: [3][]const Value = undefined;
        for (rows[0..case[1].len], case[1]) |*row, *value| row.* = value[0..1];
        try expectAggregate(case[0], rows[0..case[1].len], case[2]);
    }
}

test "functions of points" {
    const line = points(&.{ .{ 1, 1 }, .{ null, 2 }, .{ 2, 2 }, .{ 3, null }, .{ 3, 3 } });
    const cloud = points(&.{ .{ 1, 3 }, .{ 2, 1 }, .{ 3, 2 } });
    const one = points(&.{.{ 5, 3 }});
    const same_x = points(&.{ .{ 1, 5 }, .{ 2, 5 }, .{ 3, 5 } });
    const same_y = points(&.{ .{ 5, 1 }, .{ 5, 2 } });
    const none = points(&.{ .{ null, 1 }, .{ 2, null } });
    const Case = struct { AggFunc, []const []const Value, Value };
    const cases = [_]Case{
        .{ .corr, line, .{ .real = 1 } },
        .{ .corr, one, .null_value },
        .{ .covar_pop, cloud, .{ .real = -1.0 / 3.0 } },
        .{ .covar_pop, none, .null_value },
        .{ .covar_samp, cloud, .{ .real = -0.5 } },
        .{ .covar_samp, one, .null_value },
        .{ .regr_slope, line, .{ .real = 1 } },
        .{ .regr_slope, one, .null_value },
        .{ .regr_slope, same_x, .null_value },
        .{ .regr_intercept, line, .{ .real = 0 } },
        .{ .regr_intercept, one, .null_value },
        .{ .regr_r2, line, .{ .real = 1 } },
        .{ .regr_r2, one, .null_value },
        .{ .regr_r2, same_y, .{ .real = 1 } },
        .{ .regr_count, line, .{ .integer = 3 } },
        .{ .regr_count, none, .{ .integer = 0 } },
        .{ .regr_avgx, line, .{ .real = 2 } },
        .{ .regr_avgy, cloud, .{ .real = 2 } },
        .{ .regr_avgy, none, .null_value },
        .{ .regr_sxx, line, .{ .real = 2 } },
        .{ .regr_syy, line, .{ .real = 2 } },
        .{ .regr_sxy, cloud, .{ .real = -1 } },
        .{ .regr_sxy, none, .null_value },
    };
    for (cases) |case| try expectAggregate(case[0], case[1], case[2]);
}

test "functions that collect values" {
    const a: Value = .{ .text = "a" };
    const b: Value = .{ .text = "b\"" };
    const one: Value = .{ .integer = 1 };
    const null_value: Value = .null_value;
    const comma: Value = .{ .text = ", " };
    const Case = struct { AggFunc, []const []const Value, Value };
    const cases = [_]Case{
        .{ .array_agg, &.{ &.{one}, &.{null_value} }, .{ .array = &.{ one, null_value } } },
        .{ .array_agg, &.{}, .null_value },
        .{
            .string_agg,
            &.{ &.{ a, comma }, &.{ null_value, comma }, &.{ one, comma } },
            .{ .text = "a, 1" },
        },
        .{ .string_agg, &.{ &.{ a, comma }, &.{ a, null_value } }, .{ .text = "aa" } },
        .{ .string_agg, &.{&.{ null_value, comma }}, .null_value },
        .{ .json_agg, &.{ &.{one}, &.{b}, &.{null_value} }, .{ .text = "[1, \"b\\\"\", null]" } },
        .{ .json_agg, &.{&.{.{ .date = 0 }}}, .{ .text = "[\"1970-01-01\"]" } },
        .{ .json_agg, &.{&.{.{ .timestamp = 0 }}}, .{ .text = "[\"1970-01-01T00:00:00\"]" } },
        .{ .json_agg, &.{&.{.{ .array = &.{ one, a } }}}, .{ .text = "[[1,\"a\"]]" } },
        .{ .json_agg, &.{}, .null_value },
        .{
            .json_object_agg,
            &.{ &.{ a, one }, &.{ one, null_value } },
            .{ .text = "{ \"a\" : 1, \"1\" : null }" },
        },
        .{ .json_object_agg, &.{}, .null_value },
    };
    for (cases) |case| try expectAggregate(case[0], case[1], case[2]);
}

test "a value that a function cannot take is an error" {
    const largest: Value = .{ .numeric = .{ .value = std.math.maxInt(i128), .scale = 0 } };
    const day: Value = .{ .interval = .{ .months = 0, .days = 1, .micros = 0 } };
    const Case = struct { AggFunc, []const []const Value, Error };
    const cases = [_]Case{
        .{ .sum, &.{&.{.{ .text = "7" }}}, error.TypeError },
        .{ .avg, &.{&.{.{ .boolean = true }}}, error.TypeError },
        .{ .var_pop, &.{&.{.{ .text = "7" }}}, error.TypeError },
        .{ .bit_or, reals(&.{1}), error.TypeError },
        .{ .bool_and, reals(&.{1}), error.TypeError },
        .{ .sum, &.{ &.{largest}, &.{largest} }, error.ValueOutOfRange },
        .{ .sum, reals(&.{ 1e308, 1e308 }), error.ValueOutOfRange },
        .{ .sum, &.{ &.{day}, &.{.{ .integer = 0 }} }, error.TypeError },
        .{ .sum, &.{ &.{.{ .integer = 0 }}, &.{day} }, error.TypeError },
        .{ .json_object_agg, &.{&.{ .null_value, .null_value }}, error.InvalidValue },
    };
    for (cases) |case| {
        var accumulator: Accumulator = .{ .gpa = testing.allocator, .func = case[0] };
        defer accumulator.deinit();
        const rows = case[1];
        for (rows[0 .. rows.len - 1]) |args| try accumulator.add(args);
        try testing.expectError(case[2], accumulator.add(rows[rows.len - 1]));
    }
}

test "sums keep all digits" {
    const large: Value = .{ .integer = std.math.maxInt(i64) };
    const half: Value = .{ .numeric = .{ .value = 5, .scale = 1 } };
    const cent: Value = .{ .numeric = .{ .value = 1, .scale = 2 } };
    try expectAggregate(.sum, &.{ &.{large}, &.{large} }, .{ .numeric = .{
        .value = 2 * @as(i128, std.math.maxInt(i64)),
        .scale = 0,
    } });
    const negative: Value = .{ .integer = -large.integer };
    try expectAggregate(.sum, &.{ &.{large}, &.{large}, &.{negative} }, large);
    const mixed: Value = .{ .numeric = .{ .value = 351, .scale = 2 } };
    try expectAggregate(.sum, &.{ &.{half}, &.{cent}, &.{.{ .integer = 3 }} }, mixed);
    const day: Value = .{ .interval = .{ .months = 0, .days = 1, .micros = 0 } };
    const two: Value = .{ .interval = .{ .months = 0, .days = 2, .micros = 0 } };
    try expectAggregate(.sum, &.{ &.{day}, &.{day} }, two);
}
