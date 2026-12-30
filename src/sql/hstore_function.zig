//! The functions and operators of the extension `hstore`. See `hstore.zig` for its type.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const extended = @import("extended.zig");
const extension = @import("extension.zig");
const hstore = @import("hstore.zig");
const Pair = hstore.Pair;
const Pairs = hstore.Pairs;
const json = @import("json.zig");
const SetFunction = @import("set_function.zig").Function;
const system_function = @import("system_function.zig");
const fixed = system_function.fixed;
const Function = system_function.Function;
const Run = system_function.Run;
const Value = @import("executor.zig").Value;

pub const name = "hstore";

pub const own: Target = extended.Kind.hstore.target(0);
const boolean: Target = .{ .column_type = .boolean };
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };
const as_json: Target = .{ .column_type = .json };
const as_jsonb: Target = .{ .column_type = .jsonb };
const text: Target = .{ .column_type = .text };
pub const texts: Target = .{ .column_type = .array, .modifier = .{ .element = .text } };
/// There are several functions with this name, for a text, for texts, and for others.
const several: Target = .{ .column_type = .untyped };

/// In the order of their names.
pub const functions = [_]extension.Entry{
    .{ "akeys", fixed(keysOf, &.{own}, texts) },
    .{ "avals", fixed(valuesOf, &.{own}, texts) },
    .{ "defined", fixed(isDefined, &.{ own, text }, boolean) },
    .{ "delete", fixed(delete, &.{ own, several }, own) },
    .{ "exist", fixed(hasKey, &.{ own, text }, boolean) },
    .{ "exists_all", fixed(hasKeys(.all), &.{ own, texts }, boolean) },
    .{ "exists_any", fixed(hasKeys(.any), &.{ own, texts }, boolean) },
    .{ "fetchval", fixed(valueAt, &.{ own, text }, text) },
    .{ "hs_concat", fixed(concat, &.{ own, own }, own) },
    .{ "hs_contained", fixed(isContained, &.{ own, own }, boolean) },
    .{ "hs_contains", fixed(contains, &.{ own, own }, boolean) },
    .{ "hstore", ofNulls(construct, &.{ several, several }, 1) },
    .{ "hstore_cmp", fixed(compare, &.{ own, own }, integer) },
    .{ "hstore_eq", fixed(comparing(.eq), &.{ own, own }, boolean) },
    .{ "hstore_ge", fixed(comparing(.gte), &.{ own, own }, boolean) },
    .{ "hstore_gt", fixed(comparing(.gt), &.{ own, own }, boolean) },
    .{ "hstore_le", fixed(comparing(.lte), &.{ own, own }, boolean) },
    .{ "hstore_lt", fixed(comparing(.lt), &.{ own, own }, boolean) },
    .{ "hstore_ne", fixed(comparing(.neq), &.{ own, own }, boolean) },
    .{ "hstore_to_array", fixed(toArray, &.{own}, texts) },
    .{ "hstore_to_json", fixed(toJson(.json, .texts), &.{own}, as_json) },
    .{ "hstore_to_json_loose", fixed(toJson(.json, .loose), &.{own}, as_json) },
    .{ "hstore_to_jsonb", fixed(toJson(.jsonb, .texts), &.{own}, as_jsonb) },
    .{ "hstore_to_jsonb_loose", fixed(toJson(.jsonb, .loose), &.{own}, as_jsonb) },
    .{ "hstore_to_matrix", fixed(toMatrix, &.{own}, texts) },
    .{ "isdefined", fixed(isDefined, &.{ own, text }, boolean) },
    .{ "isexists", fixed(hasKey, &.{ own, text }, boolean) },
    .{ "slice", fixed(part, &.{ own, texts }, own) },
    .{ "slice_array", fixed(valuesAt, &.{ own, texts }, texts) },
    .{ "tconvert", ofNulls(construct, &.{ text, text }, 2) },
};

/// One that takes NULLs too.
fn ofNulls(
    comptime run: Run,
    comptime arguments: []const Target,
    comptime required: u8,
) Function {
    var function = fixed(run, arguments, own);
    function.required = required;
    function.is_strict = false;
    return function;
}

fn valueOf(bytes: []u8) Value {
    return .{ .extended = bytes };
}

fn listOf(arena: Allocator, count: usize) Allocator.Error![]Value {
    return arena.alloc(Value, count);
}

fn ofText(found: ?[]const u8) Value {
    return if (found) |known| .{ .text = known } else .null_value;
}

/// `hstore('a', '1')`, `hstore(ARRAY['a', 'b'], ARRAY['1', '2'])`, `hstore(ARRAY['a', '1'])` and
/// `hstore(row)`.
fn construct(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    if (values[0] == .null_value) return .null_value;
    if (values.len == 1) return switch (values[0]) {
        .array => |elements| valueOf(try hstore.ofArray(arena, elements)),
        .record => valueOf(try ofRow(arena, values[0])),
        // Such a call is another way to write the CAST.
        .text => |own_text| valueOf(try hstore.read(arena, own_text)),
        else => error.TypeError,
    };
    switch (values[0]) {
        .array => |keys| return switch (values[1]) {
            .null_value => valueOf(try hstore.ofArrays(arena, keys, null)),
            .array => |list| valueOf(try hstore.ofArrays(arena, keys, list)),
            else => error.TypeError,
        },
        .text => |key| {
            const value = try hstore.textOf(values[1]);
            var pairs = [_]Pair{.{ .key = key, .value = value }};
            return valueOf(try hstore.create(arena, &pairs));
        },
        else => return error.TypeError,
    }
}

fn ofRow(arena: Allocator, row: Value) EvalError![]u8 {
    const pairs = try arena.alloc(Pair, row.record.values.len);
    var names = row.record.fieldNames();
    for (pairs, row.record.values) |*pair, value| pair.* = .{
        .key = try arena.dupe(u8, names.next()),
        .value = switch (value) {
            .null_value => null,
            .boolean => |truth| if (truth) "t" else "f",
            else => try cast.format(arena, value),
        },
    };
    return hstore.create(arena, pairs);
}

fn keysOf(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    const list = try listOf(arena, pairs.count);
    for (list, 0..) |*to, i| to.* = .{ .text = pairs.at(i).key };
    return .{ .array = list };
}

fn valuesOf(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    const list = try listOf(arena, pairs.count);
    for (list, 0..) |*to, i| to.* = ofText(pairs.at(i).value);
    return .{ .array = list };
}

fn toArray(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    const list = try listOf(arena, 2 * pairs.count);
    for (0..pairs.count) |i| {
        const pair = pairs.at(i);
        list[2 * i] = .{ .text = pair.key };
        list[2 * i + 1] = ofText(pair.value);
    }
    return .{ .array = list };
}

fn toMatrix(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    const rows = try listOf(arena, pairs.count);
    for (rows, 0..) |*row, i| {
        const pair = pairs.at(i);
        const both = try listOf(arena, 2);
        both[0] = .{ .text = pair.key };
        both[1] = ofText(pair.value);
        row.* = .{ .array = both };
    }
    return .{ .array = rows };
}

fn toJson(comptime kind: enum { json, jsonb }, comptime values_are: hstore.JsonValues) Run {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            const document = try hstore.toJson(arena, values[0].extended, values_are);
            return switch (kind) {
                .json => .{ .json = document },
                .jsonb => .{ .jsonb = json.normalized(arena, document) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidValue,
                } },
            };
        }
    }.run;
}

fn compare(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return .{ .integer = switch (hstore.order(values[0].extended, values[1].extended)) {
        .lt => -1,
        .eq => 0,
        .gt => 1,
    } };
}

fn comparing(comptime operator: std.math.CompareOperator) Run {
    return struct {
        fn run(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
            const order = hstore.order(values[0].extended, values[1].extended);
            return .{ .boolean = order.compare(operator) };
        }
    }.run;
}

fn hasKey(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return .{ .boolean = Pairs.of(values[0].extended).has(values[1].text) };
}

fn isDefined(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return .{ .boolean = Pairs.of(values[0].extended).valueOf(values[1].text) != null };
}

fn valueAt(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return ofText(Pairs.of(values[0].extended).valueOf(values[1].text));
}

/// A NULL among the keys does not count.
fn hasKeys(comptime wanted: enum { any, all }) Run {
    return struct {
        fn run(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
            const pairs: Pairs = .of(values[0].extended);
            const keys = try flat(values[1].array);
            for (keys) |key| {
                const known = try hstore.textOf(key) orelse continue;
                if (pairs.has(known) == (wanted == .any)) return .{ .boolean = wanted == .any };
            }
            return .{ .boolean = wanted == .all };
        }
    }.run;
}

/// The elements of an array that must not have more than one dimension.
fn flat(elements: []const Value) EvalError![]const Value {
    if (elements.len > 0 and elements[0] == .array) return hstore.refuseDimensions();
    return elements;
}

fn valuesAt(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    const list = try listOf(arena, values[1].array.len);
    for (list, try flat(values[1].array)) |*to, key| {
        const known = try hstore.textOf(key);
        to.* = if (known) |own_key| ofText(pairs.valueOf(own_key)) else .null_value;
    }
    return .{ .array = list };
}

fn part(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    var kept: std.ArrayList(Pair) = .empty;
    for (try flat(values[1].array)) |key| {
        const known = try hstore.textOf(key) orelse continue;
        if (pairs.find(known)) |place| try kept.append(arena, pairs.at(place));
    }
    return valueOf(try hstore.create(arena, kept.items));
}

/// Without a key, without several, or without the pairs of another value.
fn delete(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const pairs: Pairs = .of(values[0].extended);
    var kept: std.ArrayList(Pair) = .empty;
    for (0..pairs.count) |i| {
        const pair = pairs.at(i);
        const goes = switch (values[1]) {
            .text => |key| std.mem.eql(u8, key, pair.key),
            .array => |keys| for (try flat(keys)) |key| {
                const known = try hstore.textOf(key) orelse continue;
                if (std.mem.eql(u8, known, pair.key)) break true;
            } else false,
            .extended => |other| if (extended.Kind.ofValue(other) == .hstore)
                Pairs.of(other).hasPair(pair)
            else
                return error.TypeError,
            else => return error.TypeError,
        };
        if (!goes) try kept.append(arena, pair);
    }
    return valueOf(try hstore.create(arena, kept.items));
}

/// Where both have a key, the value of the second one stays.
fn concat(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const first: Pairs = .of(values[0].extended);
    const second: Pairs = .of(values[1].extended);
    const both = [_][]const Pair{ try second.list(arena), try first.list(arena) };
    return valueOf(try hstore.create(arena, try std.mem.concat(arena, Pair, &both)));
}

fn contains(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return .{ .boolean = hasAll(values[0].extended, values[1].extended) };
}

fn isContained(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return .{ .boolean = hasAll(values[1].extended, values[0].extended) };
}

fn hasAll(whole: []const u8, other: []const u8) bool {
    const pairs, const wanted = .{ Pairs.of(whole), Pairs.of(other) };
    return for (0..wanted.count) |i| {
        if (!pairs.hasPair(wanted.at(i))) break false;
    } else true;
}

// ── Rows ────────────────────────

/// The functions of the parser for those that give rows, or one of a type of rows. Such names mean
/// them only in a database that has the extension.
pub const row_functions = [_]extension.RowFunction{
    .{ .name = "each", .own = "each of hstore", .sign = "each(hstore)" },
    .{
        .name = "populate_record",
        .own = "populate_record of hstore",
        .sign = "populate_record(anyelement,hstore)",
    },
    .{ .name = "skeys", .own = "skeys of hstore", .sign = "skeys(hstore)" },
    .{ .name = "svals", .own = "svals of hstore", .sign = "svals(hstore)" },
};

pub const each_function: SetFunction = .{
    .columns = &.{ "key", "value" },
    .types = &.{ text, text },
    .takes_type = own,
    .rows = rowsOf(.pairs),
};
pub const keys_function: SetFunction = .{
    .types = &.{text},
    .takes_type = own,
    .rows = rowsOf(.keys),
};
pub const values_function: SetFunction = .{
    .types = &.{text},
    .takes_type = own,
    .rows = rowsOf(.values),
};

fn rowsOf(comptime what: enum { keys, values, pairs }) SetFunction.Rows {
    return struct {
        fn run(
            _: *Database,
            arena: Allocator,
            arguments: []const Value,
        ) EvalError![]const []const Value {
            const pairs: Pairs = .of(arguments[0].extended);
            const rows = try arena.alloc([]const Value, pairs.count);
            for (rows, 0..) |*row, i| {
                const pair = pairs.at(i);
                const both = [_]Value{ .{ .text = pair.key }, ofText(pair.value) };
                row.* = try arena.dupe(Value, switch (what) {
                    .keys => both[0..1],
                    .values => both[1..],
                    .pairs => &both,
                });
            }
            return rows;
        }
    }.run;
}

// ── Operators ────────────────────────

/// An operator with an `hstore` at one side.
const Operator = struct {
    op: ast.BinaryOp,
    left: Target = own,
    right: Target = own,
    result: Target,
    function: Function,

    fn of(op: ast.BinaryOp, right: Target, comptime function_name: []const u8) Operator {
        const function = functionOf(function_name);
        return .{ .op = op, .right = right, .result = function.result, .function = function };
    }
};

fn functionOf(comptime own_name: []const u8) Function {
    return for (functions) |entry| {
        if (std.mem.eql(u8, entry[0], own_name)) break entry[1];
    } else unreachable; // SAFETY: a compiler looks.
}

/// Beside a text of the statement, the first one that fits counts, as in PostgreSQL: one between
/// two values of the type, and otherwise one that takes a text.
const operators = [_]Operator{
    .of(.concat, own, "hs_concat"),
    .of(.json_all_keys_exist, texts, "exists_all"),
    .of(.json_any_key_exists, texts, "exists_any"),
    .of(.json_contained_by, own, "hs_contained"),
    .of(.json_contains, own, "hs_contains"),
    .of(.json_extract, text, "fetchval"),
    .of(.json_extract, texts, "slice_array"),
    .of(.json_key_exists, text, "exist"),
    .of(.subtract, own, "delete"),
    .of(.subtract, text, "delete"),
    .of(.subtract, texts, "delete"),
};

/// The operator between two types, or null if there is none. A text of the statement is `untyped`.
pub fn find(op: ast.BinaryOp, left: Target, right: Target) ?*const Operator {
    if (!isOwn(left) and !isOwn(right)) return null;
    return for (&operators) |*operator| {
        if (operator.op != op) continue;
        if (fits(left, operator.left) and fits(right, operator.right)) break operator;
    } else null;
}

pub fn isOwn(target: Target) bool {
    return target.column_type == .extended and target.extendedKind() == .hstore;
}

fn fits(given: Target, wanted: Target) bool {
    if (given.column_type == .untyped) return true;
    if (given.column_type == .citext) return wanted.column_type == .text;
    if (given.column_type != wanted.column_type) return false;
    if (given.column_type == .array) return switch (given.modifier.element) {
        .text, .untyped => given.objectType() == null,
        else => false,
    };
    return given.column_type != .extended or isOwn(given);
}

/// Whether one of two values is an `hstore`, and none is NULL.
pub fn isBeside(left: Value, right: Value) bool {
    if (left == .null_value or right == .null_value) return false;
    return for ([_]Value{ left, right }) |side| {
        if (side == .extended and extended.Kind.ofValue(side.extended) == .hstore) break true;
    } else false;
}

/// `left op right`. The caller owns the result. Null if there is no such operator between them. A
/// text is a key where one can stand, and what `typing.zig` finds to be more has a CAST.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) EvalError!?Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const is_key = op == .subtract and right == .text;
    const other: Target = if (is_key) text else openType(right);
    const operator = find(op, openType(left), other) orelse return null;
    const values = [_]Value{
        try cast.cast(arena, left, operator.left, .assignment),
        try cast.cast(arena, right, operator.right, .assignment),
    };
    const run = operator.function.kind.plain.run;
    // SAFETY: none of these functions uses the database.
    const result = try run(undefined, arena, &values);
    return try result.dupe(gpa);
}

fn openType(value: Value) Target {
    return if (value == .text) .{ .column_type = .untyped } else .ofValue(value);
}
