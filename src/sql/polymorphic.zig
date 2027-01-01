//! Parameters without a type of their own: `anyelement` and its like. An argument gives them one,
//! and the result of the function has the same.
//!
//! In a `Target` they are `untyped`, and the precision of the modifier has the kind. A call means a
//! function with the types of its arguments, and the name of that one has them behind a mark:
//! `overload.zig` says which names functions have. Only the record without them is in the catalog,
//! and `stored_function.read` puts the types of the name into what it reads.
//!
//! It is the same with a parameter that is a `record`, but each of them has a type of its own, and
//! stays a `record` if the argument is a row without a type, such as `ROW(1, 2)`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const Target = cast.Target;
const overload = @import("overload.zig");
const range = @import("range.zig");
const stored_function = @import("stored_function.zig");
const Parameter = stored_function.Parameter;
const StoredFunction = stored_function.StoredFunction;
const system_types = @import("system_types.zig");

pub const Kind = enum(u8) {
    element = 1,
    array,
    nonarray,
    @"enum",
    range,
    multirange,
    // The arguments for these can have several types that become one without a CAST.
    compatible,
    compatible_array,
    compatible_nonarray,
    compatible_range,
    compatible_multirange,

    pub fn of(target: Target) ?Kind {
        if (target.column_type != .untyped) return null;
        return std.enums.fromInt(Kind, target.modifier.precision);
    }

    pub fn number(kind: Kind) u32 {
        return switch (kind) {
            .element => 2283,
            .array => 2277,
            .nonarray => 2776,
            .@"enum" => 3500,
            .range => 3831,
            .multirange => 4537,
            .compatible => 5077,
            .compatible_array => 5078,
            .compatible_nonarray => 5079,
            .compatible_range => 5080,
            .compatible_multirange => 4538,
        };
    }

    pub fn name(kind: Kind) []const u8 {
        return system_types.find(kind.number()).?.type.name;
    }

    pub fn named(word: []const u8) ?Kind {
        return for (std.enums.values(Kind)) |kind| {
            if (std.mem.eql(u8, kind.name(), word)) break kind;
        } else null;
    }

    pub fn isArray(kind: Kind) bool {
        return kind == .array or kind == .compatible_array;
    }

    pub fn isCompatible(kind: Kind) bool {
        return @backingInt(kind) >= @backingInt(Kind.compatible);
    }

    fn isRange(kind: Kind) bool {
        return kind == .range or kind == .compatible_range;
    }

    fn isMultirange(kind: Kind) bool {
        return kind == .multirange or kind == .compatible_multirange;
    }

    pub fn asTarget(kind: Kind) Target {
        return .{ .column_type = .untyped, .modifier = .{ .precision = @backingInt(kind) } };
    }
};

pub fn has(function: *const StoredFunction) bool {
    return for (function.declared) |*parameter| {
        if (Kind.of(parameter.type) != null or parameter.type.isAnyRow()) break true;
    } else false;
}

/// The type of a result that no argument of a call can tell. Null if there is none.
pub fn unknownResult(function: *const StoredFunction) ?Kind {
    for (function.declared) |*parameter| {
        if (!parameter.mode.isOutput()) continue;
        const kind = Kind.of(parameter.type) orelse continue;
        if (!isTold(function, kind)) return kind;
    }
    if (function.result.kind != .value) return null;
    const kind = Kind.of(function.result.kind.value) orelse return null;
    return if (isTold(function, kind)) null else kind;
}

/// Whether an argument tells what this one stands for.
pub fn isTold(function: *const StoredFunction, wanted: Kind) bool {
    const needs_range = wanted.isRange() or wanted.isMultirange();
    return for (function.parameters) |*parameter| {
        const kind = Kind.of(parameter.type) orelse continue;
        if (kind.isCompatible() != wanted.isCompatible()) continue;
        if (!needs_range or kind.isRange() or kind.isMultirange()) break true;
    } else false;
}

/// Says what `unknownResult` would need.
pub const Unknown = struct {
    kind: Kind,

    pub fn format(self: Unknown, out: *std.Io.Writer) std.Io.Writer.Error!void {
        const kind = self.kind;
        try out.print("A result of type {s} requires at least one input of type ", .{kind.name()});
        const needs_range = kind.isRange() or kind.isMultirange();
        try out.writeAll(if (kind.isCompatible())
            if (needs_range)
                "anycompatiblerange or anycompatiblemultirange."
            else
                "anycompatible, anycompatiblearray, anycompatiblenonarray, " ++
                    "anycompatiblerange, or anycompatiblemultirange."
        else if (needs_range)
            "anyrange or anymultirange."
        else
            "anyelement, anyarray, anynonarray, anyenum, anyrange, or anymultirange.");
    }
};

// ── What the arguments say ──

/// The type for `anyelement`, and the one for `anycompatible`. Null if no argument tells it.
pub const Types = struct {
    element: ?Target = null,
    compatible: ?Target = null,
    /// One for each parameter that is a `record`, as far as there are arguments for them.
    rows: []const Target = &.{},

    /// What CREATE FUNCTION takes them for when it looks at a body, as PostgreSQL does.
    pub const example: Types = .{ .element = integer, .compatible = integer };
    const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };

    pub fn elementFor(types: *const Types, kind: Kind) ?Target {
        return if (kind.isCompatible()) types.compatible else types.element;
    }

    /// The type of a parameter or a result. Null if it is not known.
    pub fn of(types: *const Types, declared: Target) ?Target {
        const kind = Kind.of(declared) orelse return declared;
        const own = types.elementFor(kind) orelse return null;
        if (kind.isArray()) return Target.arrayOf(own);
        if (!kind.isRange() and !kind.isMultirange()) return own;
        for (std.enums.values(range.Kind)) |each| {
            if (isSame(each.element(), own)) {
                return if (kind.isRange()) each.range() else each.multirange();
            }
        }
        return null;
    }
};

/// The types that arguments give to the parameters. Null if the arguments do not fit together: two
/// for `anyelement` have to have the same type. `given` has `untyped` for a text or a NULL.
pub fn settle(
    arena: Allocator,
    parameters: []const Parameter,
    given: []const Target,
) Allocator.Error!?Types {
    var types: Types = .{};
    var compatible: std.ArrayList(Target) = .empty;
    var rows: std.ArrayList(Target) = .empty;
    var has_compatible = false;
    for (parameters[0..given.len], given) |*parameter, own| {
        if (parameter.type.isAnyRow()) {
            try rows.append(arena, if (own.column_type == .record) own else parameter.type);
        }
        const kind = Kind.of(parameter.type) orelse continue;
        has_compatible = has_compatible or kind.isCompatible();
        if (own.column_type == .untyped) continue;
        const element = elementOf(kind, own) orelse return null;
        if (element.column_type == .untyped) continue; // `ARRAY[]` or a list of NULLs
        if (kind.isCompatible()) {
            try compatible.append(arena, element);
        } else if (types.element) |known| {
            if (!isSame(known, element)) return null;
        } else types.element = element;
    }
    types.rows = rows.items;
    if (has_compatible) types.compatible = common(compatible.items) orelse return null;
    for (parameters[0..given.len]) |*parameter| {
        const kind = Kind.of(parameter.type) orelse continue;
        const element = types.elementFor(kind) orelse continue;
        const fits = switch (kind) {
            .nonarray, .compatible_nonarray => element.column_type != .array,
            .@"enum" => element.column_type == .@"enum",
            .array, .compatible_array => element.column_type != .array,
            else => true,
        };
        if (!fits) return null;
    }
    return types;
}

/// What an argument for a parameter says of its family. Null if the parameter does not take it.
fn elementOf(kind: Kind, given: Target) ?Target {
    var own = given;
    // The type of a column has a length, and the one of a value has none.
    if (own.column_type != .@"enum" and own.objectType() == null and !own.hasNamedPrecision()) {
        own.modifier.precision = 0;
        own.modifier.scale = 0;
    }
    own.modifier.length = 0;
    if (kind.isArray()) {
        const array = own.withoutDomain();
        return if (array.column_type == .array) array.element() else null;
    }
    const is_wanted = if (kind.isRange())
        own.column_type == .range
    else if (kind.isMultirange())
        own.column_type == .multirange
    else
        return own;
    return if (is_wanted) (own.rangeKind() orelse return null).element() else null;
}

/// The type that all of these become. Null if there is none, and TEXT if nothing is known.
fn common(types: []const Target) ?Target {
    if (types.len == 0) return .{ .column_type = .text };
    var best = types[0];
    for (types[1..]) |own| {
        if (isSame(own, best)) continue;
        if (overload.categoryOf(own) != overload.categoryOf(best)) return null;
        const is_wider = !overload.isPreferred(best) and overload.becomes(best, own) and
            !overload.becomes(own, best);
        if (is_wider) best = own;
    }
    for (types) |own| if (!overload.becomes(own, best)) return null;
    return best;
}

fn isSame(a: Target, b: Target) bool {
    return overload.isSame(a, b) and overload.haveSameDomain(a, b);
}

// ── The name of a function with types ──

const mark = 0x01;

/// The name of a function for arguments of these types.
pub fn nameFor(arena: Allocator, name: []const u8, types: *const Types) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    writeName(&out.writer, name, types) catch return error.OutOfMemory;
    return out.written();
}

fn writeName(out: *std.Io.Writer, name: []const u8, types: *const Types) std.Io.Writer.Error!void {
    try out.writeAll(name);
    if (!overload.isChosen(name)) try out.writeByte(overload.mark);
    try out.writeByte(mark);
    for ([_]?Target{ types.element, types.compatible }) |known| {
        try stored_function.writeType(out, known orelse .{ .column_type = .untyped });
    }
    for (types.rows) |row| try stored_function.writeType(out, row);
}

/// The name that the function has in the catalog, and the types behind it.
pub fn split(name: []const u8) struct { []const u8, ?[]const u8 } {
    const start = std.mem.findScalarPos(u8, name, @min(1, name.len), overload.mark) orelse
        return .{ name, null };
    const end = std.mem.findScalarPos(u8, name, start, mark) orelse return .{ name, null };
    return .{ name[0..if (end == start + 1) start else end], name[end + 1 ..] };
}

pub fn keptName(name: []const u8) []const u8 {
    return split(name)[0];
}

/// Gives the parameters and the result of a function the types that stand in its name.
pub fn apply(function: *StoredFunction, declared: []Parameter, types: *const Types) void {
    var row_count: usize = 0;
    for (declared) |*parameter| {
        const stated = parameter.type;
        if (stated.isAnyRow() and row_count < types.rows.len) {
            parameter.type = types.rows[row_count];
            row_count += 1;
        } else if (Kind.of(stated) != null) {
            parameter.type = types.of(stated) orelse stated;
        } else continue;
        parameter.stated = stated;
    }
    if (function.aggregate) |*own| own.state = types.of(own.state) orelse own.state;
    if (function.result.kind != .value) return;
    const result = &function.result.kind.value;
    result.* = types.of(result.*) orelse return;
}

test "the name of a function with types" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_][]const u8{ "first", "app.first", "first\x002", "" }) |name| {
        try std.testing.expectEqualStrings(name, keptName(name));
        try std.testing.expectEqual(null, split(name)[1]);
        if (name.len == 0) continue;
        const own = try nameFor(arena, name, &.example);
        try std.testing.expectEqualStrings(name, keptName(own));
        try std.testing.expectEqualStrings(overload.nameOf(name), overload.nameOf(own));
        try std.testing.expect(overload.isChosen(own));
        try std.testing.expect(split(own)[1] != null);
    }
}
