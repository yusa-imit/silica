//! The functions behind the operators, by the names that they have in PostgreSQL: `int4pl` is the
//! `+` of two INTEGERs. CREATE AGGREGATE needs functions, and these are the ones that it names.

const std = @import("std");
const Allocator = std.mem.Allocator;

const arithmetic = @import("arithmetic.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const numeric = @import("numeric.zig");
const reason = @import("reason.zig");
const system_function = @import("system_function.zig");
const Function = system_function.Function;
const Run = system_function.Run;
const fixed = system_function.fixed;

const Entry = struct { []const u8, Function };

fn plain(column_type: cast.ColumnType) Target {
    return .{ .column_type = column_type };
}

fn integerOf(bytes: u8) Target {
    return .{ .column_type = .integer, .modifier = .{ .precision = if (bytes == 8) 0 else bytes } };
}

fn listOf(element: cast.ColumnType) Target {
    return .{ .column_type = .array, .modifier = .{ .element = element } };
}

/// `{count, sum}`
const sums = listOf(.integer);
const boolean = plain(.boolean);
const bigint = integerOf(8);
const decimal = plain(.numeric);
const double = plain(.real);
const single: Target = .{ .column_type = .real, .modifier = .{ .precision = 4 } };

const functions = std.StaticStringMapWithEql(Function, std.ascii.eqlIgnoreCase).initComptime(
    integers() ++ floats() ++ comparisons() ++ others,
);

pub fn find(name: []const u8) ?*const Function {
    const place = functions.getIndex(name) orelse return null;
    return &functions.kvs.values[place];
}

/// How many functions there are. Each has a place in a list.
pub const count = functions.kvs.len;

pub fn placeOf(name: []const u8) ?usize {
    return functions.getIndex(name);
}

pub fn nameAt(place: usize) []const u8 {
    return functions.kvs.keys[place];
}

// ── Numbers ──────────────────────────

/// `a op b` for whole numbers of `size`.
fn operator(comptime op: ast.BinaryOp, comptime size: ast.IntegerSize) Run {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            const result = try executor.evalBinaryOp(arena, op, values[0], values[1]);
            return arithmetic.sized(result, size);
        }
    }.run;
}

fn sizeOf(comptime bytes: u8) ast.IntegerSize {
    return switch (bytes) {
        2 => .two,
        4 => .four,
        else => .eight,
    };
}

const Sign = struct { []const u8, ast.BinaryOp };

const calculations = [_]Sign{
    .{ "pl", .add },
    .{ "mi", .subtract },
    .{ "mul", .multiply },
    .{ "div", .divide },
};

fn integers() []const Entry {
    comptime {
        var entries: []const Entry = &.{};
        for ([_]u8{ 2, 4, 8 }) |bytes| {
            const own = integerOf(bytes);
            const start = std.fmt.comptimePrint("int{d}", .{bytes});
            const size = sizeOf(bytes);
            const more = calculations ++ [_]Sign{
                .{ "mod", .modulo },
                .{ "and", .bitwise_and },
                .{ "or", .bitwise_or },
                .{ "xor", .bitwise_xor },
            };
            for (more) |sign| entries = entries ++ [_]Entry{
                .{ start ++ sign[0], fixed(operator(sign[1], size), &.{ own, own }, own) },
            };
            entries = entries ++ [_]Entry{
                .{ start ++ "larger", fixed(extreme(.gt), &.{ own, own }, own) },
                .{ start ++ "smaller", fixed(extreme(.lt), &.{ own, own }, own) },
                .{ start ++ "um", fixed(negative(size), &.{own}, own) },
            };
            for ([_]u8{ 2, 4, 8 }) |other| {
                if (other == bytes) continue;
                const both = std.fmt.comptimePrint("int{d}{d}", .{ bytes, other });
                const wide = @max(bytes, other);
                const result = integerOf(wide);
                const types = [_]Target{ own, integerOf(other) };
                for (calculations) |sign| entries = entries ++ [_]Entry{
                    .{ both ++ sign[0], fixed(operator(sign[1], sizeOf(wide)), &types, result) },
                };
            }
        }
        return entries;
    }
}

fn floats() []const Entry {
    comptime {
        var entries: []const Entry = &.{};
        const Kind = struct { []const u8, Target };
        for ([_]Kind{ .{ "float4", single }, .{ "float8", double } }) |own| {
            const start, const target = own;
            for (calculations) |sign| entries = entries ++ [_]Entry{
                .{ start ++ sign[0], same(sign[1], target) },
            };
            entries = entries ++ [_]Entry{
                .{ start ++ "larger", most(.gt, target) },
                .{ start ++ "smaller", most(.lt, target) },
                .{ start ++ "um", fixed(negative(.eight), &.{target}, target) },
            };
        }
        return entries;
    }
}

fn negative(comptime size: ast.IntegerSize) Run {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            const zero: Value = .{ .integer = 0 };
            const result = if (values[0] == .real)
                Value{ .real = -values[0].real }
            else
                try arithmetic.apply(arena, .subtract, zero, values[0]);
            return arithmetic.sized(result, size);
        }
    }.run;
}

/// One more, or one less.
fn step(comptime op: ast.BinaryOp, comptime size: ast.IntegerSize) Run {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            const result = try executor.evalBinaryOp(arena, op, values[0], .{ .integer = 1 });
            return arithmetic.sized(result, size);
        }
    }.run;
}

// ── Comparisons ──────────────────────

/// The larger or the smaller of two values.
fn extreme(comptime order: std.math.Order) Run {
    return struct {
        fn run(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
            return if (values[0].compare(values[1]) == order) values[0] else values[1];
        }
    }.run;
}

fn comparisons() []const Entry {
    comptime {
        const signs = [_]Sign{
            .{ "eq", .equal },        .{ "ne", .not_equal },
            .{ "lt", .less_than },    .{ "le", .less_than_or_equal },
            .{ "gt", .greater_than }, .{ "ge", .greater_than_or_equal },
        };
        const Kind = struct { []const u8, Target, Target };
        var kinds: []const Kind = &.{
            .{ "bool", boolean, boolean },
            .{ "bytea", plain(.blob), plain(.blob) },
            .{ "date_", plain(.date), plain(.date) },
            .{ "float4", single, single },
            .{ "float8", double, double },
            .{ "interval_", plain(.interval), plain(.interval) },
            .{ "jsonb_", plain(.jsonb), plain(.jsonb) },
            .{ "network_", plain(.inet), plain(.inet) },
            .{ "numeric_", decimal, decimal },
            .{ "text_", plain(.text), plain(.text) },
            .{ "time_", plain(.time), plain(.time) },
            .{ "timestamp_", plain(.timestamp), plain(.timestamp) },
            .{ "timestamptz_", plain(.timestamptz), plain(.timestamptz) },
            .{ "uuid_", plain(.uuid), plain(.uuid) },
        };
        for ([_]u8{ 2, 4, 8 }) |bytes| for ([_]u8{ 2, 4, 8 }) |other| {
            const name = if (bytes == other)
                std.fmt.comptimePrint("int{d}", .{bytes})
            else
                std.fmt.comptimePrint("int{d}{d}", .{ bytes, other });
            kinds = kinds ++ [_]Kind{.{ name, integerOf(bytes), integerOf(other) }};
        };
        var entries: []const Entry = &.{};
        for (kinds) |kind| for (signs) |sign| {
            const is_equality = sign[1] == .equal or sign[1] == .not_equal;
            // `texteq`, but `text_lt`.
            const is_texteq = is_equality and std.mem.eql(u8, kind[0], "text_");
            const start = if (is_texteq) "text" else kind[0];
            entries = entries ++ [_]Entry{.{
                start ++ sign[0],
                fixed(operator(sign[1], .eight), &.{ kind[1], kind[2] }, boolean),
            }};
        };
        return entries;
    }
}

// ── The rest ─────────────────────────

fn same(comptime op: ast.BinaryOp, comptime target: Target) Function {
    return fixed(operator(op, .eight), &.{ target, target }, target);
}

fn mixed(
    comptime op: ast.BinaryOp,
    comptime left: Target,
    comptime right: Target,
    comptime result: Target,
) Function {
    return fixed(operator(op, .eight), &.{ left, right }, result);
}

fn most(comptime order: std.math.Order, comptime target: Target) Function {
    return fixed(extreme(order), &.{ target, target }, target);
}

const others = [_]Entry{
    .{ "boolor_statefunc", same(.@"or", boolean) },
    .{ "booland_statefunc", same(.@"and", boolean) },
    .{ "byteacat", same(.concat, plain(.blob)) },
    .{ "date_larger", most(.gt, plain(.date)) },
    .{ "date_mi", mixed(.subtract, plain(.date), plain(.date), integerOf(4)) },
    .{ "date_mii", mixed(.subtract, plain(.date), integerOf(4), plain(.date)) },
    .{ "date_pli", mixed(.add, plain(.date), integerOf(4), plain(.date)) },
    .{ "date_smaller", most(.lt, plain(.date)) },
    .{ "float8_accum", fixed(addPoint, &.{ listOf(.real), double }, listOf(.real)) },
    .{ "float8_avg", fixed(meanOf(.average), &.{listOf(.real)}, double) },
    .{ "float8_stddev_pop", fixed(meanOf(.stddev_pop), &.{listOf(.real)}, double) },
    .{ "float8_stddev_samp", fixed(meanOf(.stddev_samp), &.{listOf(.real)}, double) },
    .{ "float8_var_pop", fixed(meanOf(.var_pop), &.{listOf(.real)}, double) },
    .{ "float8_var_samp", fixed(meanOf(.var_samp), &.{listOf(.real)}, double) },
    .{ "int2_avg_accum", fixed(addCounted, &.{ sums, integerOf(2) }, sums) },
    .{ "int2_sum", Function{
        .kind = .{ .plain = .{ .run = addLoose, .holds = .always } },
        .arguments = &.{ bigint, integerOf(2) },
        .required = 2,
        .result = bigint,
        .is_strict = false,
    } },
    .{ "int4_avg_accum", fixed(addCounted, &.{ sums, integerOf(4) }, sums) },
    .{ "int4_sum", Function{
        .kind = .{ .plain = .{ .run = addLoose, .holds = .always } },
        .arguments = &.{ bigint, integerOf(4) },
        .required = 2,
        .result = bigint,
        .is_strict = false,
    } },
    .{ "int4inc", fixed(step(.add, .four), &.{integerOf(4)}, integerOf(4)) },
    .{ "int8_avg", fixed(averageOf, &.{sums}, decimal) },
    .{ "int8dec", fixed(step(.subtract, .eight), &.{bigint}, bigint) },
    .{ "int8inc", fixed(step(.add, .eight), &.{bigint}, bigint) },
    .{ "interval_div", mixed(.divide, plain(.interval), double, plain(.interval)) },
    .{ "interval_larger", most(.gt, plain(.interval)) },
    .{ "interval_mi", same(.subtract, plain(.interval)) },
    .{ "interval_mul", mixed(.multiply, plain(.interval), double, plain(.interval)) },
    .{ "interval_pl", same(.add, plain(.interval)) },
    .{ "interval_smaller", most(.lt, plain(.interval)) },
    .{ "jsonb_concat", same(.concat, plain(.jsonb)) },
    .{ "jsonb_contained", mixed(.json_contained_by, plain(.jsonb), plain(.jsonb), boolean) },
    .{ "jsonb_contains", mixed(.json_contains, plain(.jsonb), plain(.jsonb), boolean) },
    .{ "network_larger", most(.gt, plain(.inet)) },
    .{ "network_smaller", most(.lt, plain(.inet)) },
    .{ "numeric_add", same(.add, decimal) },
    .{ "numeric_div", same(.divide, decimal) },
    .{ "numeric_inc", fixed(step(.add, .eight), &.{decimal}, decimal) },
    .{ "numeric_larger", most(.gt, decimal) },
    .{ "numeric_mod", same(.modulo, decimal) },
    .{ "numeric_mul", same(.multiply, decimal) },
    .{ "numeric_smaller", most(.lt, decimal) },
    .{ "numeric_sub", same(.subtract, decimal) },
    .{ "numeric_uminus", fixed(negative(.eight), &.{decimal}, decimal) },
    .{ "text_larger", most(.gt, plain(.text)) },
    .{ "text_smaller", most(.lt, plain(.text)) },
    .{ "textcat", same(.concat, plain(.text)) },
    .{ "time_larger", most(.gt, plain(.time)) },
    .{ "time_smaller", most(.lt, plain(.time)) },
    .{ "timestamp_larger", most(.gt, plain(.timestamp)) },
    .{ "timestamp_mi", mixed(
        .subtract,
        plain(.timestamp),
        plain(.timestamp),
        plain(.interval),
    ) },
    .{ "timestamp_mi_interval", mixed(
        .subtract,
        plain(.timestamp),
        plain(.interval),
        plain(.timestamp),
    ) },
    .{ "timestamp_pl_interval", mixed(
        .add,
        plain(.timestamp),
        plain(.interval),
        plain(.timestamp),
    ) },
    .{ "timestamp_smaller", most(.lt, plain(.timestamp)) },
    .{ "timestamptz_larger", most(.gt, plain(.timestamptz)) },
    .{ "timestamptz_smaller", most(.lt, plain(.timestamptz)) },
    .{ "tsvector_concat", same(.concat, plain(.tsvector)) },
};

// ── States of PostgreSQL's aggregates ──

/// The first value is the sum so far, and stays NULL until a number comes.
fn addLoose(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    if (values[1] == .null_value) return values[0];
    if (values[0] == .null_value) return values[1];
    return arithmetic.apply(arena, .add, values[0], values[1]);
}

/// A state of another aggregate.
fn refuse(comptime text: []const u8) EvalError {
    return reason.give(@as(EvalError, error.TypeError), "XX000", text, .{});
}

const no_sum = "expected 2-element int8 array";

/// `{count, sum}` with one more number.
fn addCounted(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const state = values[0].array;
    if (state.len != 2 or state[0] != .integer or state[1] != .integer) {
        return refuse(no_sum);
    }
    const own = try arena.alloc(Value, 2);
    own[0] = try arithmetic.apply(arena, .add, state[0], .{ .integer = 1 });
    own[1] = try arithmetic.apply(arena, .add, state[1], values[1]);
    return .{ .array = own };
}

/// The average of the numbers in `{count, sum}`.
fn averageOf(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const state = values[0].array;
    if (state.len != 2 or state[0] != .integer or state[1] != .integer) {
        return refuse(no_sum);
    }
    if (state[0].integer == 0) return .null_value;
    const sum: Value.Numeric = .ofInteger(state[1].integer);
    return .{ .numeric = try numeric.divide(arena, sum, .ofInteger(state[0].integer)) };
}

const no_points = "float8_accum: expected 3-element float8 array";

/// The count, the sum, and the sum of the squares of the distances from the mean.
fn pointsOf(value: Value) EvalError![3]f64 {
    const state = value.array;
    if (state.len != 3) return refuse(no_points);
    // SAFETY: the loop gives each its value.
    var own: [3]f64 = undefined;
    for (&own, state) |*to, from| {
        to.* = if (from == .real) from.real else return refuse(no_points);
    }
    return own;
}

/// As in PostgreSQL (Youngs and Cramer).
fn addPoint(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const before = try pointsOf(values[0]);
    const x = values[1].real;
    const number = before[0] + 1;
    const sum = before[1] + x;
    var squares = before[2];
    if (before[0] > 0) {
        const distance = x * number - sum;
        squares += distance * distance / (number * before[0]);
        const is_too_large = std.math.isInf(sum) or std.math.isInf(squares);
        if (is_too_large) {
            if (!std.math.isInf(before[1]) and !std.math.isInf(x)) return error.ValueOutOfRange;
            squares = std.math.nan(f64);
        }
    } else if (!std.math.isFinite(x)) squares = std.math.nan(f64);
    const own = try arena.alloc(Value, 3);
    for (own, [_]f64{ number, sum, squares }) |*to, from| to.* = .{ .real = from };
    return .{ .array = own };
}

const Mean = enum { average, var_pop, var_samp, stddev_pop, stddev_samp };

fn meanOf(comptime wanted: Mean) Run {
    return struct {
        fn run(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
            const number, const sum, const squares = try pointsOf(values[0]);
            const least: f64 = switch (wanted) {
                .average, .var_pop, .stddev_pop => 1,
                .var_samp, .stddev_samp => 2,
            };
            if (number < least) return .null_value;
            return .{ .real = switch (wanted) {
                .average => sum / number,
                .var_pop => squares / number,
                .var_samp => squares / (number - 1),
                .stddev_pop => @sqrt(squares / number),
                .stddev_samp => @sqrt(squares / (number - 1)),
            } };
        }
    }.run;
}
