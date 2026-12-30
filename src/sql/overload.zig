//! Functions with the same name and other parameters, and which one of them a call means.
//!
//! In the catalog the first function has its name for itself. Each further one has a zero byte and
//! a number behind it, which no name in a statement can have. `StoredFunction.name` is this whole
//! name, and so is the name in a call once somebody has chosen: `typing.zig` with the types of the
//! arguments, or `sql_function.zig` with their values.
//!
//! Behind that, a function with `anyelement` has the types of a call, see `polymorphic.zig`.
//!
//! The choice is that of PostgreSQL: the function with exactly the types of the arguments, or else
//! the one with the most of them, then the one with the most types that are preferred.

const std = @import("std");
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const Target = cast.Target;
const Catalog = @import("catalog.zig").Catalog;
const polymorphic = @import("polymorphic.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const Parameter = stored_function.Parameter;
const system_types = @import("system_types.zig");

pub const mark = 0;

/// The name of a function as statements write it.
pub fn nameOf(full: []const u8) []const u8 {
    // Columns that `select_plan.zig` makes begin with a zero byte.
    return full[0 .. std.mem.findScalarPos(u8, full, 1, mark) orelse return full];
}

pub fn isChosen(full: []const u8) bool {
    return nameOf(full).len < full.len;
}

/// All functions with a name, the first one before the others. A name that somebody has chosen
/// already stands for itself.
pub fn all(
    own: *Catalog,
    arena: Allocator,
    name: []const u8,
) anyerror![]const *const StoredFunction {
    var found: std.ArrayList(*const StoredFunction) = .empty;
    if (own.getFunction(name)) |function| {
        try found.append(arena, function);
    } else |err| if (err != error.TypeNotFound) return err;
    if (isChosen(name)) return found.items;
    for (try own.overloadsOf(arena, name)) |full| {
        try found.append(arena, try own.getFunction(full));
    }
    return found.items;
}

/// The function of a list that has these parameters.
pub fn withTypes(
    functions: []const *const StoredFunction,
    parameters: []const Parameter,
) ?*const StoredFunction {
    return for (functions) |function| {
        if (haveSameTypes(function.parameters, parameters)) break function;
    } else null;
}

/// The limits of a type, such as the length of a VARCHAR(10), are no part of it here.
pub fn haveSameTypes(a: []const Parameter, b: []const Parameter) bool {
    if (a.len != b.len) return false;
    return for (a, b) |*left, *right| {
        if (!isSame(left.type, right.type) or !haveSameDomain(left.type, right.type)) break false;
    } else true;
}

pub fn haveSameDomain(a: Target, b: Target) bool {
    const left = a.modifier.domain orelse return b.modifier.domain == null;
    const right = b.modifier.domain orelse return false;
    return std.mem.eql(u8, left.name, right.name);
}

/// A name in the catalog for another function that is called `name`.
pub fn freeName(own: *Catalog, arena: Allocator, name: []const u8) ![]const u8 {
    if (!try own.hasEntry(.function, name)) return name;
    const taken = try own.overloadsOf(arena, name);
    var number: usize = 2;
    while (true) : (number += 1) {
        const full = try std.fmt.allocPrint(arena, "{s}{c}{d}", .{ name, mark, number });
        for (taken) |other| {
            if (std.mem.eql(u8, other, full)) break;
        } else return full;
    }
}

pub const Choice = union(enum) {
    one: *const StoredFunction,
    /// No function takes the arguments.
    none,
    /// More than one does, and none better than the others.
    many,
};

/// The function that takes arguments of these types. The type of a text or a NULL of the statement
/// is `untyped`.
pub fn choose(
    arena: Allocator,
    functions: []const *const StoredFunction,
    given: []const Target,
) Allocator.Error!Choice {
    const types = try withTexts(arena, given);
    var left: std.ArrayList(*const StoredFunction) = .empty;
    for (functions) |function| {
        if (!function.takesCount(types.len)) continue;
        const parameters = function.arguments();
        const fits = for (types, parameters[0..types.len]) |from, *to| {
            if (!becomes(from, to.type)) break false;
        } else try polymorphic.settle(arena, parameters, types) != null;
        if (fits) try left.append(arena, function);
    }
    if (left.items.len == 0) return .none;
    for ([_]Measure{ .all_same, .same, .preferred }) |measure| {
        if (left.items.len == 1) break;
        measure.keepBest(&left, types);
    }
    if (left.items.len > 1) try keepCategories(arena, &left, types);
    if (left.items.len > 1) keepLikeOthers(&left, types);
    return if (left.items.len == 1) .{ .one = left.items[0] } else .many;
}

/// The types of arguments, where an array of nothing but texts and NULLs is one of TEXT.
pub fn withTexts(arena: Allocator, given: []const Target) Allocator.Error![]const Target {
    const types = try arena.dupe(Target, given);
    for (types) |*own| {
        const is_open = own.column_type == .array and own.element().column_type == .untyped;
        if (is_open) own.* = Target.arrayOf(.{ .column_type = .text });
    }
    return types;
}

const Measure = enum {
    /// Whether all arguments have the types of the parameters.
    all_same,
    /// How many of them have.
    same,
    /// How many of them have, or become the preferred type among those like it.
    preferred,

    fn keepBest(
        self: Measure,
        left: *std.ArrayList(*const StoredFunction),
        types: []const Target,
    ) void {
        var best: usize = 0;
        for (left.items) |function| best = @max(best, self.of(function, types));
        var count: usize = 0;
        for (left.items) |function| if (self.of(function, types) == best) {
            left.items[count] = function;
            count += 1;
        };
        left.shrinkRetainingCapacity(count);
    }

    fn of(self: Measure, function: *const StoredFunction, types: []const Target) usize {
        var count: usize = 0;
        for (types, function.arguments()[0..types.len]) |from, *to| {
            if (from.column_type == .untyped) continue;
            const is_better = self == .preferred and isPreferred(to.type) and
                categoryOf(from) == categoryOf(to.type);
            const is_same = isSame(from, to.type) and
                (self != .all_same or haveSameDomain(from, to.type));
            count += @intFromBool(is_better or is_same);
        }
        return if (self == .all_same) @intFromBool(count == types.len) else count;
    }
};

/// Looks at the arguments without a type. Each is a text if one of the functions takes a text
/// there, or else what all of them take.
fn keepCategories(
    arena: Allocator,
    left: *std.ArrayList(*const StoredFunction),
    types: []const Target,
) Allocator.Error!void {
    const Slot = struct { place: usize, category: u8, has_preferred: bool };
    var slots: std.ArrayList(Slot) = .empty;
    for (types, 0..) |own, place| {
        if (own.column_type != .untyped) continue;
        var slot: Slot = .{ .place = place, .category = 0, .has_preferred = false };
        var is_common = true;
        for (left.items) |function| {
            const to = function.arguments()[place].type;
            const category = categoryOf(to);
            if (slot.category == 0 or category == 'S' and slot.category != 'S') {
                slot = .{ .place = place, .category = category, .has_preferred = isPreferred(to) };
            } else if (category == slot.category) {
                slot.has_preferred = slot.has_preferred or isPreferred(to);
            } else is_common = false;
        }
        if (!is_common and slot.category != 'S') return;
        try slots.append(arena, slot);
    }
    var kept: std.ArrayList(*const StoredFunction) = .empty;
    for (left.items) |function| {
        const fits = for (slots.items) |*slot| {
            const to = function.arguments()[slot.place].type;
            if (categoryOf(to) != slot.category) break false;
            if (slot.has_preferred and !isPreferred(to)) break false;
        } else true;
        if (fits) try kept.append(arena, function);
    }
    if (kept.items.len > 0) left.* = kept;
}

/// If all arguments that have a type have the same one, the others are taken to have it too.
fn keepLikeOthers(left: *std.ArrayList(*const StoredFunction), types: []const Target) void {
    var common: ?Target = null;
    for (types) |own| {
        if (own.column_type == .untyped) continue;
        if (common) |other| if (!isSame(own, other)) return;
        common = own;
    }
    const wanted = common orelse return;
    var found: ?*const StoredFunction = null;
    for (left.items) |function| {
        const fits = for (function.arguments()[0..types.len]) |*to| {
            if (!becomes(wanted, to.type)) break false;
        } else true;
        if (!fits) continue;
        if (found != null) return;
        found = function;
    }
    left.items[0] = found orelse return;
    left.shrinkRetainingCapacity(1);
}

pub fn isSame(a: Target, b: Target) bool {
    if (a.column_type != b.column_type) return false;
    if (a.isOtherOwn(b) or hasOwnType(a) != hasOwnType(b)) return false;
    if (a.extendedKind() != b.extendedKind()) return false;
    if (a.column_type == .array) return isSame(a.element(), b.element());
    return system_types.numberOf(a) == system_types.numberOf(b);
}

fn hasOwnType(target: Target) bool {
    return target.modifier.enumeration != null or target.modifier.composite != null;
}

/// The letter of `typcategory` in the system table `pg_type`.
pub fn categoryOf(target: Target) u8 {
    if (target.column_type == .array) return 'A';
    if (target.modifier.enumeration != null) return 'E';
    if (target.column_type == .record) return 'C';
    if (target.column_type == .citext) return 'S';
    const number = system_types.numberOf(target) orelse return 'U';
    return if (system_types.find(number)) |found| found.type.category else 'U';
}

pub fn isPreferred(target: Target) bool {
    if (target.column_type == .array or hasOwnType(target)) return false;
    const number = system_types.numberOf(target) orelse return false;
    return if (system_types.find(number)) |found| found.type.isPreferred() else false;
}

/// Whether a value becomes one of another type without a CAST, as an argument does.
pub fn becomes(from: Target, to: Target) bool {
    if (from.column_type == .untyped or to.column_type == .untyped or isSame(from, to)) return true;
    if (from.column_type == .array and to.column_type == .array) {
        return becomes(from.element(), to.element());
    }
    if (hasOwnType(from) or hasOwnType(to)) {
        // A row of any type is a `record`.
        return from.column_type == .record and to.column_type == .record and !hasOwnType(to);
    }
    if (from.column_type == .extended) {
        // A `vector` becomes a `halfvec` and an array of REAL, but not the other way round.
        const kind = from.extendedKind() orelse return false;
        if (kind != .vector) return false;
        return to.modifier.element == .real or to.extendedKind() == .halfvec;
    }
    if (from.column_type == .array or to.column_type == .array) return false;
    if (from.column_type == .citext) return categoryOf(to) == 'S';
    const source = system_types.numberOf(from) orelse return false;
    const wanted = system_types.numberOf(to) orelse return false;
    return for (&casts) |*own| {
        if (own.from != source) continue;
        break std.mem.findScalar(u32, own.to, wanted) != null;
    } else isObject(source) and wanted == system_types.oid;
}

fn isObject(number: u32) bool {
    return if (system_types.find(number)) |found| found.type.isObject() else false;
}

const Casts = struct { from: u32, to: []const u32 };

const above_int2 = [_]u32{ system_types.int4, system_types.int8 } ++ above_int8;
const above_int8 = [_]u32{
    system_types.float4, system_types.float8, system_types.numeric, system_types.oid,
    24,                  2202,                2203,                 2204,
    2205,                2206,                4089,                 4096,
};
const texts = [_]u32{
    system_types.name,
    system_types.text,
    system_types.bpchar,
    system_types.varchar,
};

/// Those of `pg_cast` in PostgreSQL that need no CAST.
const casts = [_]Casts{
    .{ .from = system_types.int2, .to = &above_int2 },
    .{ .from = system_types.int4, .to = above_int2[1..] },
    .{ .from = system_types.int8, .to = &above_int8 },
    .{ .from = system_types.numeric, .to = &.{ system_types.float4, system_types.float8 } },
    .{ .from = system_types.float4, .to = &.{system_types.float8} },
    .{ .from = system_types.oid, .to = above_int8[4..] },
    .{ .from = system_types.name, .to = &.{system_types.text} },
    .{ .from = system_types.code, .to = &.{system_types.text} },
    .{ .from = system_types.text, .to = &(texts ++ .{2205}) },
    .{ .from = system_types.varchar, .to = &(texts ++ .{2205}) },
    .{ .from = system_types.bpchar, .to = &texts },
    .{ .from = system_types.cidr, .to = &.{system_types.inet} },
    .{ .from = system_types.date, .to = &.{ system_types.timestamp, system_types.timestamptz } },
    .{ .from = system_types.timestamp, .to = &.{system_types.timestamptz} },
    .{ .from = system_types.time, .to = &.{system_types.interval} },
};
