//! Aggregate functions and GROUP BY, with the rules of PostgreSQL. Windows use the same functions.
//!
//! A value that a function cannot take is an error. It is never left out of the result.

const std = @import("std");
const assert = std.debug.assert;
const Io = std.Io;
const Allocator = std.mem.Allocator;
const arithmetic = @import("arithmetic.zig");
const array_part = @import("array_part.zig");
const ast = @import("ast.zig");
const bits_function = @import("bits_function.zig");
const Operation = @import("bits.zig").Operation;
const call_failure = @import("call_failure.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const executor = @import("executor.zig");
const extended = @import("extended.zig");
const interrupt = @import("interrupt.zig");
const json = @import("json.zig");
const json_function = @import("json_function.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const money = @import("money.zig");
const numeric = @import("numeric.zig");
const OwnAggregate = @import("aggregate_step.zig").OwnAggregate;
const rootOf = @import("numeric_function.zig").rootOf;
const planner = @import("planner.zig");
const range_mod = @import("range.zig");
const SharedNames = @import("row_names.zig").SharedNames;
const AggFunc = planner.AggFunc;
const AggregateExpr = planner.PlanNode.AggregateExpr;
const reason = @import("reason.zig");
const sort_key = @import("sort_key.zig");
const stable_sort = @import("stable_sort.zig");
const Evaluator = sort_key.Evaluator;
const VectorSum = @import("vector_sum.zig").VectorSum;

pub const Error = executor.EvalError;

/// No function of Silica takes more values of a row.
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
    /// The value of min and max, and the sum of MONEY.
    best: Value = .null_value,
    truth: ?bool = null,
    bits: ?i64 = null,
    points: Points = .{},
    /// The sum of the squares, for the variance of numbers without a REAL.
    squares: ?*numeric.Total = null,
    elements: std.ArrayList(Value) = .empty,
    text: std.ArrayList(u8) = .empty,
    /// `text` has the bytes of a BYTEA.
    is_blob: bool = false,
    /// The keys of the object, if there can be no two of the same.
    keys: ?*json_function.Keys = null,
    vectors: ?*VectorSum = null,
    /// What `func` runs if a user has made it. `best` is its state then.
    own: ?*const OwnAggregate = null,

    pub fn deinit(self: *Accumulator) void {
        self.sum.deinit(self.gpa);
        if (self.squares) |squares| {
            squares.deinit(self.gpa);
            self.gpa.destroy(squares);
        }
        self.best.free(self.gpa);
        for (self.elements.items) |element| element.free(self.gpa);
        self.elements.deinit(self.gpa);
        self.text.deinit(self.gpa);
        if (self.keys) |keys| {
            keys.deinit(self.gpa);
            self.gpa.destroy(keys);
        }
        if (self.vectors) |vectors| {
            vectors.deinit(self.gpa);
            self.gpa.destroy(vectors);
        }
    }

    /// Take the arguments for one more row. The caller keeps them.
    pub fn add(self: *Accumulator, args: []const Value) Error!void {
        if (self.own) |own| return self.takeStep(own, args);
        const reasons = reason.total();
        self.take(args) catch |err| {
            if (err != error.TypeError or reason.total() != reasons) return err;
            var operands: [args_max]executor.Operand = undefined;
            for (operands[0..args.len], args) |*operand, arg| operand.* = .{ .value = arg };
            return call_failure.tell(err, self.gpa, @tagName(self.func), operands[0..args.len]);
        };
    }

    /// As PostgreSQL does it for a function with or without STRICT.
    fn takeStep(self: *Accumulator, own: *const OwnAggregate, args: []const Value) Error!void {
        const state = if (self.count == 0) own.initial else self.best;
        if (own.is_strict) {
            for (args) |arg| if (arg == .null_value) return;
            if (state == .null_value) {
                if (self.count > 0) return; // It stays NULL.
                self.best = try args[0].dupe(self.gpa);
                self.count = 1;
                return;
            }
        }
        const next = try own.next(self.gpa, state, args);
        self.best.free(self.gpa);
        self.best = next;
        self.count += 1;
    }

    fn take(self: *Accumulator, args: []const Value) Error!void {
        const takes_null = switch (self.func) {
            .array_agg, .string_agg => true,
            else => self.func.jsonRules() != null,
        };
        if (!takes_null) for (args) |arg| if (arg == .null_value) return;
        switch (self.func) {
            .count, .count_star => {},
            .sum, .avg => if (args[0] == .extended)
                try self.addExtended(args[0].extended)
            else
                try self.sum.add(self.gpa, args[0]),
            .min => try self.keepBest(args[0], .lt),
            .max => try self.keepBest(args[0], .gt),
            .bool_and, .every => self.truth = try truthOf(args[0]) and self.truth orelse true,
            .bool_or => self.truth = try truthOf(args[0]) or self.truth orelse false,
            .bit_and, .bit_or, .bit_xor => |own| try self.addBits(own, args[0]),
            .any_value => if (self.best == .null_value) {
                self.best = try args[0].dupe(self.gpa);
            },
            .range_agg => {
                if (!range_mod.isValue(args[0])) return error.TypeError;
                const parts = range_mod.partsOf(args[0]);
                try self.elements.ensureUnusedCapacity(self.gpa, parts.len);
                for (parts) |*part| {
                    self.elements.appendAssumeCapacity(.{ .range = try part.dupe(self.gpa) });
                }
            },
            .range_intersect_agg => {
                if (!range_mod.isValue(args[0])) return error.TypeError;
                const shared = if (self.best == .null_value)
                    try args[0].dupe(self.gpa)
                else
                    try range_mod.combined(self.gpa, .shared, self.best, args[0]);
                self.best.free(self.gpa);
                self.best = shared;
            },
            .array_agg => {
                const first = if (self.elements.items.len > 0) self.elements.items[0] else null;
                try array_part.checkNext(first, args[0]);
                try self.elements.ensureUnusedCapacity(self.gpa, 1);
                self.elements.appendAssumeCapacity(try args[0].dupe(self.gpa));
            },
            .string_agg => return self.addText(args[0], args[1]),
            .var_pop, .var_samp, .variance, .stddev_pop, .stddev_samp, .stddev => {
                if (args[0] == .real)
                    self.points.addOne(args[0].real)
                else
                    try self.addExact(args[0]);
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
            .rank, .dense_rank, .percent_rank, .cume_dist => unreachable, // SAFETY: the same.
            .own => unreachable, // SAFETY: `takeStep` is for these.
            else => {
                // SAFETY: the others make JSON documents.
                const rules = self.func.jsonRules() orelse unreachable;
                var output: std.Io.Writer.Allocating = .fromArrayList(self.gpa, &self.text);
                defer self.text = output.toArrayList();
                self.writeJson(&output.writer, args, &rules) catch |err| switch (err) {
                    error.WriteFailed => return error.OutOfMemory,
                    else => |other| return other,
                };
            },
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
        self.is_blob = value == .blob;
        if (self.count > 0) try self.appendText(separator);
        try self.appendText(value);
        self.count += 1;
    }

    fn appendText(self: *Accumulator, value: Value) Error!void {
        if (value == .null_value) return;
        if (self.is_blob) {
            const blob = try cast.cast(self.gpa, value, .{ .column_type = .blob }, .explicit);
            defer blob.free(self.gpa);
            return self.text.appendSlice(self.gpa, blob.blob);
        }
        const text = try cast.format(self.gpa, value);
        defer self.gpa.free(text);
        try self.text.appendSlice(self.gpa, text);
    }

    /// The next element of an array, or the next member of an object.
    fn writeJson(
        self: *Accumulator,
        writer: *std.Io.Writer,
        args: []const Value,
        rules: *const AggFunc.JsonRules,
    ) (std.Io.Writer.Error || json_function.Error)!void {
        const start: []const u8 = if (rules.is_object) "{ " else "[";
        if (self.count == 0) try writer.writeAll(start);
        if (rules.is_object and args[0] == .null_value) {
            if (!rules.is_binary) return json_function.noKey();
            return json_function.refuse("field name must not be null", .{});
        }
        const is_left_out = rules.is_strict and args[args.len - 1] == .null_value;
        if (is_left_out and !rules.has_unique_keys) return;
        const is_first = writer.end == start.len;
        if (rules.is_object) {
            if (rules.has_unique_keys) {
                if (self.keys == null) {
                    const keys = try self.gpa.create(json_function.Keys);
                    keys.* = .{};
                    self.keys = keys;
                }
                try self.keys.?.add(self.gpa, args[0], rules.is_binary);
                if (is_left_out) return;
            }
            if (!is_first) try writer.writeAll(", ");
            return json_function.writeMember(self.gpa, writer, args[0], args[1]);
        }
        if (!is_first) try writer.writeAll(", ");
        // As in PostgreSQL, what has parts gets a line of its own.
        const has_parts = args[0] == .array or args[0] == .record;
        if (!is_first and has_parts) try writer.writeAll("\n ");
        return json_function.writeValue(self.gpa, writer, args[0]);
    }

    fn jsonResult(self: *const Accumulator, rules: *const AggFunc.JsonRules) Error!Value {
        const end = if (rules.is_object) " }" else "]";
        const text = try std.mem.concat(self.gpa, u8, &.{ self.text.items, end });
        if (!rules.is_binary) return .{ .json = text };
        defer self.gpa.free(text);
        return .{ .jsonb = try json.normalized(self.gpa, text) };
    }

    /// The value for what the function has taken. The caller owns it.
    pub fn result(self: *const Accumulator) Error!Value {
        const func = self.func;
        if (self.own) |own| {
            return own.finish(self.gpa, if (self.count == 0) own.initial else self.best);
        }
        if (self.count == 0) return switch (func) {
            .count, .count_star, .regr_count => .{ .integer = 0 },
            else => .null_value,
        };
        return switch (func) {
            .count, .count_star, .regr_count => .{ .integer = self.count },
            .sum, .avg => if (self.vectors) |vectors|
                .{ .extended = try vectors.result(self.gpa, self.count) }
            else if (self.best == .extended)
                try self.best.dupe(self.gpa)
            else if (func == .sum)
                self.sum.total(self.gpa)
            else
                self.sum.average(self.gpa, self.count),
            .min, .max, .any_value, .range_intersect_agg => try self.best.dupe(self.gpa),
            .range_agg => {
                const ranges = try self.gpa.alloc(range_mod.Range, self.elements.items.len);
                defer self.gpa.free(ranges);
                for (ranges, self.elements.items) |*to, element| to.* = element.range.*;
                return .{ .multirange = try range_mod.joined(self.gpa, ranges) };
            },
            .bool_and, .bool_or, .every => .{ .boolean = self.truth.? },
            .bit_and, .bit_or, .bit_xor => if (self.bits) |number|
                .{ .integer = number }
            else
                try self.best.dupe(self.gpa),
            .array_agg => try (Value{ .array = self.elements.items }).dupe(self.gpa),
            .string_agg => {
                const text = try self.gpa.dupe(u8, self.text.items);
                return if (self.is_blob) .{ .blob = text } else .{ .text = text };
            },
            else => if (func.jsonRules()) |*rules|
                try self.jsonResult(rules)
            else if (self.squares) |squares|
                try self.exactVariance(squares)
            else if (self.points.result(func)) |real|
                .{ .real = real }
            else
                .null_value,
        };
    }

    /// For `bit_and` and its like, of integers or of BIT.
    fn addBits(self: *Accumulator, func: AggFunc, value: Value) Error!void {
        const operation: Operation = switch (func) {
            .bit_and => .@"and",
            .bit_or => .@"or",
            .bit_xor => .xor,
            else => unreachable, // SAFETY: the caller has looked.
        };
        if (value == .extended) {
            const own = value.extended;
            const next = if (self.best == .extended)
                try bits_function.folded(self.gpa, operation, self.best.extended, own)
            else
                try bits_function.folded(self.gpa, .@"or", own, own);
            self.best.free(self.gpa);
            self.best = .{ .extended = next };
            return;
        }
        const number = try integerOf(value);
        const before = self.bits orelse if (operation == .@"and") @as(i64, -1) else 0;
        self.bits = switch (operation) {
            .@"and" => number & before,
            .@"or" => number | before,
            .xor => number ^ before,
        };
    }

    /// For `sum` and `avg` of vectors, and for `sum` of MONEY.
    fn addExtended(self: *Accumulator, value: []const u8) Error!void {
        if (!extended.Kind.ofValue(value).isVector()) {
            if (self.func != .sum) return error.TypeError;
            const before = if (self.best == .extended) self.best.extended else null;
            const sum = try money.sumOf(self.gpa, before, value);
            self.best.free(self.gpa);
            self.best = .{ .extended = sum };
            return;
        }
        const vectors = self.vectors orelse created: {
            const vectors = try self.gpa.create(VectorSum);
            vectors.* = .init(if (self.func == .sum) .sum else .avg);
            self.vectors = vectors;
            break :created vectors;
        };
        try vectors.add(self.gpa, value);
    }

    /// For a variance. PostgreSQL gives the one of exact numbers as an exact number.
    fn addExact(self: *Accumulator, value: Value) Error!void {
        const number: Value.Numeric = switch (value) {
            .integer => |integer| .ofInteger(integer),
            .numeric => |number| number,
            else => return error.TypeError,
        };
        const squares = self.squares orelse created: {
            const squares = try self.gpa.create(numeric.Total);
            squares.* = .{};
            self.squares = squares;
            break :created squares;
        };
        try self.sum.add(self.gpa, .{ .numeric = number });
        const square = try numeric.multiply(self.gpa, number, number);
        defer square.free(self.gpa);
        try squares.include(self.gpa, square);
    }

    /// `(n * sum(x * x) - sum(x) * sum(x)) / (n * (n - 1))`, or by `n * n` for all of the numbers.
    fn exactVariance(self: *const Accumulator, squares: *const numeric.Total) Error!Value {
        const is_sample = self.func != .var_pop and self.func != .stddev_pop;
        if (is_sample and self.count < 2) return .null_value;
        var scratch: std.heap.ArenaAllocator = .init(self.gpa);
        defer scratch.deinit();
        const arena = scratch.allocator();
        const count: Value.Numeric = .ofInteger(self.count);
        const sum = try self.sum.decimals.?.result(arena);
        if (!sum.isFinite()) return .{ .numeric = .nan };
        const square = try numeric.multiply(arena, sum, sum);
        const all = try numeric.multiply(arena, count, try squares.result(arena));
        const above = try numeric.subtract(arena, all, square);
        if (above.isZero()) return .{ .numeric = .of(0, 0) };
        const other: Value.Numeric = .ofInteger(if (is_sample) self.count - 1 else self.count);
        const below = try numeric.multiply(arena, count, other);
        const variance = try numeric.divide(arena, above, below);
        const own = switch (self.func) {
            .stddev, .stddev_samp, .stddev_pop => try rootOf(arena, variance, variance.scale),
            else => variance,
        };
        return .{ .numeric = try own.dupe(self.gpa) };
    }
};

/// The sum of the values of sum and avg. Integers and decimals are added exactly, and their average
/// is a NUMERIC.
const Sum = struct {
    has_number: bool = false,
    integers: i128 = 0,
    /// Null if no NUMERIC was there.
    decimals: ?numeric.Total = null,
    reals: ?f64 = null,
    interval: ?Value.Interval = null,

    fn deinit(self: *Sum, gpa: Allocator) void {
        if (self.decimals) |*decimals| decimals.deinit(gpa);
    }

    fn add(self: *Sum, gpa: Allocator, value: Value) Error!void {
        if (value == .interval) {
            if (self.has_number) return error.TypeError;
            const sum = self.interval orelse {
                self.interval = value.interval;
                return;
            };
            self.interval = try arithmetic.addIntervals(sum, value.interval);
            return;
        }
        if (self.interval != null) return error.TypeError;
        self.has_number = true;
        switch (value) {
            .integer => |integer| self.integers += integer, // No i64 is large enough to overflow.
            .numeric => |decimal| {
                if (self.decimals == null) self.decimals = .{};
                try self.decimals.?.include(gpa, decimal);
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

    fn total(self: *const Sum, gpa: Allocator) Error!Value {
        if (self.interval) |interval| return .{ .interval = interval };
        if (self.reals != null) return .{ .real = try self.toReal(gpa) };
        const whole: Value.Numeric = .of(self.integers, 0);
        if (self.decimals) |*decimals| {
            const sum = try decimals.result(gpa);
            defer sum.free(gpa);
            return .{ .numeric = try numeric.add(gpa, sum, whole) };
        }
        // PostgreSQL gives NUMERIC for a sum of BIGINT, so that no sum is too large.
        const integer = std.math.cast(i64, self.integers) orelse return .{ .numeric = whole };
        return .{ .integer = integer };
    }

    fn average(self: *const Sum, gpa: Allocator, count: i64) Error!Value {
        assert(count > 0);
        if (self.reals != null) {
            return .{ .real = try self.toReal(gpa) / @as(f64, @floatFromInt(count)) };
        }
        const sum = try self.total(gpa);
        defer sum.free(gpa);
        if (sum == .interval) return arithmetic.apply(gpa, .divide, sum, .{ .integer = count });
        const dividend = if (sum == .integer) numeric.ofInteger(sum.integer) else sum.numeric;
        return .{ .numeric = try numeric.divide(gpa, dividend, .ofInteger(count)) };
    }

    fn toReal(self: *const Sum, gpa: Allocator) Error!f64 {
        var sum: f64 = @floatFromInt(self.integers);
        if (self.decimals) |*decimals| {
            const part = try decimals.result(gpa);
            defer part.free(gpa);
            sum += numeric.toReal(part);
        }
        return sum + (self.reals orelse 0);
    }
};

/// Sums for variance and regression, as PostgreSQL has them (Youngs and Cramer): the squares are
/// those of the distances from the mean, which stay small.
const Points = struct {
    count: f64 = 0,
    sum_x: f64 = 0,
    sum_y: f64 = 0,
    squares_x: f64 = 0,
    squares_y: f64 = 0,
    products: f64 = 0,

    /// A number that stands for itself, for a variance. The last bit is that of PostgreSQL.
    fn addOne(self: *Points, x: f64) void {
        if (!std.math.isFinite(x)) self.squares_x = std.math.nan(f64);
        self.count += 1;
        self.sum_x += x;
        if (self.count == 1) return;
        const distance = x * self.count - self.sum_x;
        self.squares_x += distance * distance / (self.count * (self.count - 1));
    }

    fn add(self: *Points, y: f64, x: f64) void {
        // An infinite number has no distance to the others, and one that is none has no place.
        const nan = std.math.nan(f64);
        if (!std.math.isFinite(x)) self.squares_x = nan;
        if (!std.math.isFinite(y)) self.squares_y = nan;
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) self.products = nan;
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
        .numeric => |decimal| numeric.toReal(decimal),
        else => error.TypeError,
    };
}

// ── Calls ────────────────────────────

/// Give the values of one more row to a function.
pub fn addRow(
    accumulator: *Accumulator,
    evaluator: Evaluator,
    filter: ?*const ast.Expr,
    args: []const *const ast.Expr,
    row: *const Row,
) Error!void {
    if (!try evaluator.keeps(filter, row)) return;
    if (args.len > args_max) {
        const values = try evaluator.evalAll(args, row);
        defer sort_key.freeValues(evaluator.gpa, values);
        return accumulator.add(values);
    }
    // SAFETY: `look` writes those that it counts.
    var values: [args_max]Value = undefined;
    // SAFETY: the same.
    var are_lent: [args_max]bool = undefined;
    var glance: sort_key.Glance = .{ .values = &values, .are_lent = &are_lent };
    defer glance.forget(evaluator.gpa);
    try accumulator.add(try evaluator.look(&glance, args, row));
}

/// The values of a row for a function that gets them in an order.
const Entry = struct {
    args: []const Value,
    keys: []const Value,
    /// The place of another entry whose arguments have the same hash, for DISTINCT.
    next: ?usize = null,

    fn lessThan(items: []const ast.OrderByItem, a: Entry, b: Entry) bool {
        return sort_key.compareAll(items, a.keys, b.keys) == .lt;
    }

    /// The order for DISTINCT: that of the arguments, where ORDER BY does not say more.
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

/// A call for one group of rows, which come one after the other.
const Call = struct {
    accumulator: Accumulator,
    /// What the function needs of the rows, if it gets their values in an order.
    entries: std.ArrayList(Entry) = .empty,
    /// The place of the last entry with a hash, for DISTINCT.
    places: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    /// The arguments of an ordered-set aggregate beside what it sorts, once there is a row.
    direct: []const Value = &.{},

    const Kind = enum { any_order, sorted, ordered_set };

    fn kindOf(expr: *const AggregateExpr) Kind {
        return switch (expr.func) {
            .percentile_cont, .percentile_disc, .mode => .ordered_set,
            .rank, .dense_rank, .percent_rank, .cume_dist => .ordered_set,
            else => if (expr.distinct or expr.order_by.len > 0) .sorted else .any_order,
        };
    }

    /// `kept` owns what stays in memory. It does not have to be able to free it.
    fn add(
        self: *Call,
        evaluator: Evaluator,
        kept: Allocator,
        expr: *const AggregateExpr,
        row: *const Row,
    ) Error!void {
        const kind = kindOf(expr);
        if (kind == .any_order) {
            return addRow(&self.accumulator, evaluator, expr.filter, expr.args, row);
        }
        if (!try evaluator.keeps(expr.filter, row)) return;
        if (expr.distinct and kind == .sorted) return self.addDistinct(evaluator, kept, expr, row);
        var in_kept = evaluator;
        in_kept.gpa = kept;
        const keys = try in_kept.evalKeys(expr.order_by, row);
        if (kind == .sorted) {
            const args = try in_kept.evalAll(expr.args, row);
            return self.entries.append(kept, .{ .args = args, .keys = keys });
        }
        if (keys[0] == .null_value and !expr.func.isHypothetical()) return;
        if (self.entries.items.len == 0) self.direct = try in_kept.evalAll(expr.args, row);
        try self.entries.append(kept, .{ .args = &.{}, .keys = keys });
    }

    /// Keeps the values of the row if none before it had the same ones. ORDER BY has some of them.
    fn addDistinct(
        self: *Call,
        evaluator: Evaluator,
        kept: Allocator,
        expr: *const AggregateExpr,
        row: *const Row,
    ) Error!void {
        const args = try evaluator.evalAll(expr.args, row);
        defer sort_key.freeValues(evaluator.gpa, args);
        var hasher: std.hash.Wyhash = .init(0);
        for (args) |arg| executor.hashValue(&hasher, arg);
        const place = try self.places.getOrPut(kept, hasher.final());
        const last: ?usize = if (place.found_existing) place.value_ptr.* else null;
        var next = last;
        while (next) |i| : (next = self.entries.items[i].next) {
            if (sort_key.equalAll(self.entries.items[i].args, args)) return;
        }
        place.value_ptr.* = self.entries.items.len;
        const own_args = try kept.alloc(Value, args.len);
        for (own_args, args) |*to, from| to.* = try from.dupe(kept);
        var in_kept = evaluator;
        in_kept.gpa = kept;
        const keys = try in_kept.evalKeys(expr.order_by, row);
        try self.entries.append(kept, .{ .args = own_args, .keys = keys, .next = last });
    }

    /// The value for all rows. The caller owns it. No row can come after this.
    fn result(self: *Call, gpa: Allocator, expr: *const AggregateExpr) Error!Value {
        switch (kindOf(expr)) {
            .any_order => {},
            .sorted => try self.addSorted(gpa, expr),
            .ordered_set => return self.valueOfSet(gpa, expr),
        }
        return self.accumulator.result();
    }

    /// Give the values to the function in the order of ORDER BY.
    fn addSorted(self: *Call, gpa: Allocator, expr: *const AggregateExpr) Error!void {
        const entries = self.entries.items;
        if (expr.distinct) {
            try stable_sort.sort(Entry, gpa, entries, expr.order_by, Entry.lessThanOfAll);
        } else {
            try stable_sort.sort(Entry, gpa, entries, expr.order_by, Entry.lessThan);
        }
        for (entries) |entry| {
            try interrupt.goOn();
            try self.accumulator.add(entry.args);
        }
    }

    /// The functions that read the sorted values of the group.
    fn valueOfSet(self: *Call, gpa: Allocator, expr: *const AggregateExpr) Error!Value {
        const entries = self.entries.items;
        if (expr.func.isHypothetical()) return self.placeOfRow(gpa, expr);
        if (entries.len == 0) return .null_value;
        try stable_sort.sort(Entry, gpa, entries, expr.order_by, Entry.lessThan);
        if (expr.func == .mode) return modeOf(entries).dupe(gpa);
        return valuesAt(gpa, expr, entries, self.direct[0]);
    }

    /// The place that a row with the values `direct` would have among those of the group.
    fn placeOfRow(self: *Call, gpa: Allocator, expr: *const AggregateExpr) Error!Value {
        const entries = self.entries.items;
        const items = expr.order_by;
        var before: usize = 0;
        var same: usize = 0;
        for (entries) |*entry| switch (sort_key.compareAll(items, entry.keys, self.direct)) {
            .lt => {
                // The ones before it come together at the start.
                std.mem.swap(Entry, &entries[before], entry);
                before += 1;
            },
            .eq => same += 1,
            .gt => {},
        };
        const count: f64 = @floatFromInt(entries.len);
        const part: f64 = @floatFromInt(before);
        switch (expr.func) {
            .rank => return .{ .integer = @intCast(before + 1) },
            .percent_rank => return .{ .real = if (entries.len == 0) 0 else part / count },
            .cume_dist => {
                const not_after: f64 = @floatFromInt(before + same + 1);
                return .{ .real = not_after / (count + 1) };
            },
            else => assert(expr.func == .dense_rank),
        }
        const others = entries[0..before];
        try stable_sort.sort(Entry, gpa, others, items, Entry.lessThan);
        var place: i64 = 1;
        for (others, 0..) |entry, i| {
            const is_new = i == 0 or
                sort_key.compareAll(items, others[i - 1].keys, entry.keys) != .eq;
            place += @intFromBool(is_new);
        }
        return .{ .integer = place };
    }

    /// As `valueAt`. A list of parts gives a list of values.
    fn valuesAt(
        gpa: Allocator,
        expr: *const AggregateExpr,
        entries: []const Entry,
        given: Value,
    ) Error!Value {
        if (given != .array) return valueAt(gpa, expr, entries, given);
        const values = try gpa.alloc(Value, given.array.len);
        @memset(values, .null_value);
        errdefer {
            for (values) |value| value.free(gpa);
            gpa.free(values);
        }
        for (values, given.array) |*value, part| value.* = try valuesAt(gpa, expr, entries, part);
        return .{ .array = values };
    }

    /// The value that a part of the sorted ones is not above.
    fn valueAt(
        gpa: Allocator,
        expr: *const AggregateExpr,
        entries: []const Entry,
        given: Value,
    ) Error!Value {
        if (given == .null_value) return .null_value;
        const fraction = realOf(given) catch |err| return noSet(gpa, expr, entries, given, err);
        if (!(fraction >= 0 and fraction <= 1)) {
            const text = "percentile value {d} is not between 0 and 1";
            const err: Error = error.ValueOutOfRange;
            return reason.give(err, "22003", text, .{fraction});
        }
        if (expr.func == .percentile_cont) {
            return interpolated(gpa, entries, fraction) catch |err|
                noSet(gpa, expr, entries, given, err);
        }
        const count: f64 = @floatFromInt(entries.len);
        const place: usize = @intFromFloat(@max(@ceil(fraction * count), 1));
        return entries[place - 1].keys[0].dupe(gpa);
    }
};

/// Says which types the function has got.
fn noSet(
    gpa: Allocator,
    expr: *const AggregateExpr,
    entries: []const Entry,
    fraction: Value,
    err: Error,
) Error {
    if (err != error.TypeError) return err;
    const values = [_]Value{ fraction, entries[0].keys[0] };
    const exprs = [_]*const ast.Expr{ expr.args[0], expr.order_by[0].expr };
    return call_failure.tellOf(err, gpa, @tagName(expr.func), &exprs, &values);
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

fn interpolated(gpa: Allocator, entries: []const Entry, fraction: f64) Error!Value {
    const place = fraction * @as(f64, @floatFromInt(entries.len - 1));
    const part = place - @floor(place);
    const from = entries[@intFromFloat(@floor(place))].keys[0];
    const to = entries[@intFromFloat(@ceil(place))].keys[0];
    if (from == .interval and to == .interval) {
        const distance = try arithmetic.apply(gpa, .subtract, to, from);
        const own_part = try arithmetic.apply(gpa, .multiply, distance, .{ .real = part });
        return arithmetic.apply(gpa, .add, own_part, from);
    }
    const low = try realOf(from);
    return .{ .real = low + part * (try realOf(to) - low) };
}

// ── Operator ───────────────────────

/// The rows with the same values for the keys of one grouping set.
const Group = struct {
    /// All values of GROUP BY in the first row.
    keys: []const Value,
    calls: []Call,
    /// Another group of the set whose keys have the same hash.
    next: ?*Group,

    /// `set` has the places of the keys that count.
    fn compare(set: []const usize, a: []const Value, b: []const Value) std.math.Order {
        for (set) |place| {
            const order = a[place].compare(b[place]);
            if (order != .eq) return order;
        }
        return .eq;
    }

    fn lessThan(set: []const usize, a: *Group, b: *Group) bool {
        return compare(set, a.keys, b.keys) == .lt;
    }
};

/// The groups of one grouping set.
const Grouping = struct {
    /// The places of the keys that make a group.
    set: []const usize,
    groups: std.ArrayList(*Group) = .empty,
    /// The first group with a hash.
    places: std.AutoHashMapUnmanaged(u64, *Group) = .empty,

    fn find(self: *const Grouping, hash: u64, keys: []const Value) ?*Group {
        var next = self.places.get(hash);
        while (next) |group| : (next = group.next) {
            if (Group.compare(self.set, group.keys, keys) == .eq) return group;
        }
        return null;
    }

    fn hashOf(self: *const Grouping, keys: []const Value) u64 {
        var hasher: std.hash.Wyhash = .init(0);
        for (self.set) |place| executor.hashValue(&hasher, keys[place]);
        return hasher.final();
    }
};

/// GROUP BY. Gives one row for each group, in the order of the keys, or in that of the rows if they
/// have one. In memory are only the groups, and the values that a function has to sort.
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
    /// What the functions of a user run, by the places of `aggregates`. Empty if there are none.
    own: []const ?*const OwnAggregate = &.{},
    shared_names: SharedNames = .{},
    result_rows: std.ArrayList(Row) = .empty,
    index: usize = 0,
    /// The places of the keys that the rows are sorted by, if somebody wants only the first groups:
    /// the groups come as soon as they are complete then. Empty if the rows have no order.
    sorted_places: []const usize = &.{},
    work: ?Work = null,
    is_done: bool = false,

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

    /// What is in memory while the operator reads rows.
    const Work = struct {
        /// For what all groups share.
        shared: std.heap.ArenaAllocator,
        glance: sort_key.Glance,
        /// For the groups.
        arena: std.heap.ArenaAllocator,
        groupings: []Grouping = &.{},

        /// No group that was there is needed any more.
        fn forgetGroups(self: *Work) void {
            for (self.groupings) |*grouping| for (grouping.groups.items) |group| {
                for (group.calls) |*call| call.accumulator.deinit();
            };
            self.groupings = &.{};
            _ = self.arena.reset(.retain_capacity);
        }
    };

    fn begin(self: *AggregateOp) ExecError!void {
        assert(self.names.len == 0);
        const gpa = self.allocator;
        self.names = try self.columns(gpa);
        self.work = .{
            .shared = .init(gpa),
            .glance = .{ .values = &.{}, .are_lent = &.{} },
            .arena = .init(gpa),
        };
        const work = &self.work.?;
        const shared = work.shared.allocator();
        work.glance = try .init(shared, self.group_by.len);
        try self.openOwn(shared); // A group needs them.
        work.groupings = try self.openGroupings(work.arena.allocator());
    }

    fn end(self: *AggregateOp) void {
        const work = if (self.work) |*work| work else return;
        work.forgetGroups();
        work.arena.deinit();
        work.shared.deinit();
        self.own = &.{};
        self.work = null;
    }

    fn evaluator(self: *const AggregateOp) Evaluator {
        return .{ .io = self.io, .gpa = self.allocator, .catalog = self.catalog };
    }

    /// Reads rows until there are groups that no other row can belong to. These are all groups if
    /// the rows have no order.
    fn readGroups(self: *AggregateOp) ExecError!void {
        if (self.work == null) try self.begin();
        const work = &self.work.?;
        if (self.onlyCounts()) {
            try self.countRows(work.groupings[0].groups.items[0]);
        } else while (try self.input.lend()) |next_row| {
            var row = next_row;
            defer row.deinit();
            defer work.glance.forget(self.allocator);
            const keys = try self.evaluator().look(&work.glance, self.group_by, &row);
            const is_complete = self.startsNext(keys);
            if (is_complete) try self.finishGroups();
            try self.addToGroups(keys, &row);
            if (is_complete) return;
        }
        try self.finishGroups();
        self.is_done = true;
        self.end();
    }

    /// Whether the groups so far are complete when a row with these keys comes.
    fn startsNext(self: *const AggregateOp, keys: []const Value) bool {
        if (self.sorted_places.len == 0) return false;
        const groups = self.work.?.groupings[0].groups.items;
        if (groups.len == 0) return false;
        return Group.compare(self.sorted_places, groups[0].keys, keys) != .eq;
    }

    fn addToGroups(self: *AggregateOp, keys: []const Value, row: *const Row) ExecError!void {
        const work = &self.work.?;
        const arena = work.arena.allocator();
        for (work.groupings) |*grouping| {
            const group = try self.groupOf(arena, grouping, keys);
            for (group.calls, self.aggregates) |*call, *expr| {
                if (expr.func == .grouping) continue;
                try call.add(self.evaluator(), arena, expr, row);
            }
        }
    }

    /// Makes the rows of the groups, and begins anew.
    fn finishGroups(self: *AggregateOp) ExecError!void {
        const work = &self.work.?;
        for (work.groupings) |*grouping| {
            const groups = grouping.groups.items;
            try stable_sort.sort(*Group, self.allocator, groups, grouping.set, Group.lessThan);
            for (groups) |group| {
                try interrupt.goOn();
                try self.addResult(grouping.set, group);
            }
        }
        work.forgetGroups();
        if (self.sorted_places.len == 0) return;
        work.groupings = try self.openGroupings(work.arena.allocator());
    }

    /// Whether the result is nothing but the number of rows: `SELECT count(*) FROM t`.
    fn onlyCounts(self: *const AggregateOp) bool {
        if (self.group_by.len > 0 or self.grouping_sets != null) return false;
        for (self.aggregates) |*expr| {
            if (expr.func != .count_star or expr.filter != null) return false;
        }
        return true;
    }

    fn countRows(self: *AggregateOp, group: *Group) ExecError!void {
        while (true) {
            var count = try self.input.skip(std.math.maxInt(u32));
            if (count == 0) {
                var row = try self.input.lend() orelse return;
                row.deinit();
                count = 1;
            }
            for (group.calls) |*call| call.accumulator.count += @intCast(count);
        }
    }

    fn openOwn(self: *AggregateOp, arena: Allocator) ExecError!void {
        const has_own = for (self.aggregates) |*expr| {
            if (expr.func == .own) break true;
        } else false;
        if (!has_own) return;
        const own = try arena.alloc(?*const OwnAggregate, self.aggregates.len);
        for (own, self.aggregates) |*to, *expr| {
            to.* = if (expr.func != .own)
                null
            else
                try OwnAggregate.open(arena, self.evaluator(), expr.own_name);
        }
        self.own = own;
    }

    fn openGroupings(self: *const AggregateOp, arena: Allocator) ExecError![]Grouping {
        const all = try arena.alloc(usize, self.group_by.len);
        for (all, 0..) |*place, i| place.* = i;
        const sets = self.grouping_sets orelse &.{all};
        const groupings = try arena.alloc(Grouping, sets.len);
        for (groupings, sets) |*grouping, set| {
            grouping.* = .{ .set = set };
            if (set.len > 0) continue;
            // Without a key there is one group, even without rows.
            const keys = try arena.alloc(Value, self.group_by.len);
            @memset(keys, .null_value);
            _ = try self.addGroup(arena, grouping, grouping.hashOf(keys), keys);
        }
        return groupings;
    }

    fn groupOf(
        self: *const AggregateOp,
        arena: Allocator,
        grouping: *Grouping,
        keys: []const Value,
    ) Allocator.Error!*Group {
        if (grouping.set.len == 0) return grouping.groups.items[0];
        const hash = grouping.hashOf(keys);
        return grouping.find(hash, keys) orelse self.addGroup(arena, grouping, hash, keys);
    }

    fn addGroup(
        self: *const AggregateOp,
        arena: Allocator,
        grouping: *Grouping,
        hash: u64,
        keys: []const Value,
    ) Allocator.Error!*Group {
        const own_keys = try arena.alloc(Value, keys.len);
        for (own_keys, keys) |*to, from| to.* = try from.dupe(arena);
        const calls = try arena.alloc(Call, self.aggregates.len);
        for (calls, self.aggregates, 0..) |*call, *expr, i| {
            const own = if (self.own.len > 0) self.own[i] else null;
            call.* = .{ .accumulator = .{ .gpa = self.allocator, .func = expr.func, .own = own } };
        }
        const place = try grouping.places.getOrPut(arena, hash);
        const group = try arena.create(Group);
        group.* = .{
            .keys = own_keys,
            .calls = calls,
            .next = if (place.found_existing) place.value_ptr.* else null,
        };
        place.value_ptr.* = group;
        try grouping.groups.append(arena, group);
        return group;
    }

    fn addResult(self: *AggregateOp, set: []const usize, group: *const Group) ExecError!void {
        const gpa = self.allocator;
        const names = try self.shared_names.of(gpa, self.names);
        errdefer names.release();
        const values = try gpa.alloc(Value, names.list.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        for (0..self.group_by.len) |place| {
            const is_in_set = std.mem.findScalar(usize, set, place) != null;
            values[count] = if (is_in_set) try group.keys[place].dupe(gpa) else .null_value;
            count += 1;
        }
        for (self.aggregates, group.calls) |*expr, *call| {
            values[count] = if (expr.func == .grouping)
                groupingOf(expr.keys, set)
            else
                try call.result(gpa, expr);
            count += 1;
        }
        try self.result_rows.append(gpa, .{
            .columns = names.list,
            .names = names,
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
        while (self.index >= self.result_rows.items.len) {
            if (self.is_done) return null;
            self.result_rows.clearRetainingCapacity();
            self.index = 0;
            try self.readGroups();
        }
        defer self.index += 1;
        return self.result_rows.items[self.index];
    }

    pub fn close(self: *AggregateOp) void {
        self.end();
        self.shared_names.close();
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
        .{
            .avg,
            integers(&.{ 1, null, 4 }),
            .{ .numeric = .of(25_000_000_000_000_000, 16) },
        },
        .{ .avg, reals(&.{ 1, null, 4 }), .{ .real = 2.5 } },
        .{ .avg, reals(&.{}), .null_value },
        .{ .min, integers(&.{ 3, null, 2, 7 }), .{ .integer = 2 } },
        .{ .max, integers(&.{ 3, null, 2, 7 }), .{ .integer = 7 } },
        .{ .max, integers(&.{ null, null }), .null_value },
        .{ .bit_and, integers(&.{ 15, 14, null, 6 }), .{ .integer = 6 } },
        .{ .bit_and, integers(&.{42}), .{ .integer = 42 } },
        .{ .bit_or, integers(&.{ 1, null, 2, 4 }), .{ .integer = 7 } },
        .{ .bit_or, integers(&.{ null, null }), .null_value },
        .{ .bit_xor, integers(&.{ 1, null, 2, 6 }), .{ .integer = 5 } },
        .{ .bit_xor, integers(&.{null}), .null_value },
        .{ .any_value, integers(&.{ null, 7, 8 }), .{ .integer = 7 } },
        .{ .var_pop, reals(&.{ 1, 2, 3 }), .{ .real = 2.0 / 3.0 } },
        .{ .var_pop, reals(&.{ 2, null, 4 }), .{ .real = 1 } },
        .{ .var_pop, reals(&.{5}), .{ .real = 0 } },
        .{ .var_pop, reals(&.{ null, null }), .null_value },
        .{ .var_samp, reals(&.{ 1, 2, 3 }), .{ .real = 1 } },
        .{ .var_samp, reals(&.{ 1, 3 }), .{ .real = 2 } },
        .{ .var_samp, reals(&.{5}), .null_value },
        .{ .variance, integers(&.{ 2, 4 }), .{ .numeric = .of(20_000_000_000_000_000, 16) } },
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
        .{ .json_agg, &.{ &.{one}, &.{b}, &.{null_value} }, .{ .json = "[1, \"b\\\"\", null]" } },
        .{ .json_agg, &.{&.{.{ .date = 0 }}}, .{ .json = "[\"1970-01-01\"]" } },
        .{ .json_agg, &.{&.{.{ .timestamp = 0 }}}, .{ .json = "[\"1970-01-01T00:00:00\"]" } },
        .{ .json_agg, &.{&.{.{ .array = &.{ one, a } }}}, .{ .json = "[[1,\"a\"]]" } },
        .{ .json_agg, &.{}, .null_value },
        .{
            .json_object_agg,
            &.{ &.{ a, one }, &.{ one, null_value } },
            .{ .json = "{ \"a\" : 1, \"1\" : null }" },
        },
        .{ .json_object_agg, &.{}, .null_value },
    };
    for (cases) |case| try expectAggregate(case[0], case[1], case[2]);
}

test "a value that a function cannot take is an error" {
    const day: Value = .{ .interval = .{ .months = 0, .days = 1, .micros = 0 } };
    const Case = struct { AggFunc, []const []const Value, Error };
    const cases = [_]Case{
        .{ .sum, &.{&.{.{ .text = "7" }}}, error.TypeError },
        .{ .avg, &.{&.{.{ .boolean = true }}}, error.TypeError },
        .{ .var_pop, &.{&.{.{ .text = "7" }}}, error.TypeError },
        .{ .bit_or, reals(&.{1}), error.TypeError },
        .{ .bool_and, reals(&.{1}), error.TypeError },
        .{ .sum, reals(&.{ 1e308, 1e308 }), error.ValueOutOfRange },
        .{ .sum, &.{ &.{day}, &.{.{ .integer = 0 }} }, error.TypeError },
        .{ .sum, &.{ &.{.{ .integer = 0 }}, &.{day} }, error.TypeError },
        .{ .json_object_agg, &.{&.{ .null_value, .null_value }}, error.InvalidArgument },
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
    const half: Value = .{ .numeric = .of(5, 1) };
    const cent: Value = .{ .numeric = .of(1, 2) };
    const twice: Value = .{ .numeric = .of(2 * @as(i128, std.math.maxInt(i64)), 0) };
    try expectAggregate(.sum, &.{ &.{large}, &.{large} }, twice);
    const negative: Value = .{ .integer = -large.integer };
    try expectAggregate(.sum, &.{ &.{large}, &.{large}, &.{negative} }, large);
    const mixed: Value = .{ .numeric = .of(351, 2) };
    try expectAggregate(.sum, &.{ &.{half}, &.{cent}, &.{.{ .integer = 3 }} }, mixed);
    const day: Value = .{ .interval = .{ .months = 0, .days = 1, .micros = 0 } };
    const two: Value = .{ .interval = .{ .months = 0, .days = 2, .micros = 0 } };
    try expectAggregate(.sum, &.{ &.{day}, &.{day} }, two);
}

test "DISTINCT keeps each value once in memory" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const args = [_]*const ast.Expr{&.{ .column_ref = .{ .name = "n" } }};
    const expr: AggregateExpr = .{ .func = .count, .args = &args, .distinct = true };
    const evaluator: Evaluator = .{ .io = testing.io, .gpa = testing.allocator, .catalog = null };
    var call: Call = .{ .accumulator = .{ .gpa = testing.allocator, .func = .count } };
    defer call.accumulator.deinit();
    for (0..1000) |i| {
        var values = [_]Value{.{ .integer = @intCast(i % 3) }};
        const row: Row = .{ .columns = &.{"n"}, .values = &values, .allocator = testing.allocator };
        try call.add(evaluator, arena.allocator(), &expr, &row);
    }
    try testing.expectEqual(3, call.entries.items.len);
    const count = try call.result(testing.allocator, &expr);
    try testing.expectEqual(3, count.integer);
}
