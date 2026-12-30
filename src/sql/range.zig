//! Ranges: `[2024-03-01,2024-04-01)` is all days of March. A multirange has several of them, in
//! order and with a gap between each two.
//!
//! The types and the operators are those of PostgreSQL. A range of integers or days has only one
//! form, `[1,4)`, also if somebody writes `[1,3]` or `(0,3]`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;

const cast = @import("cast.zig");
const TypeName = @import("cast_failure.zig").TypeName;
const infinity = @import("infinity.zig");
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = cast.Error;

/// Which type a range has. A `TypeModifier` keeps the number, also in the file of a database.
pub const Kind = enum(u8) {
    int4 = 1,
    int8 = 2,
    num = 3,
    ts = 4,
    tstz = 5,
    date = 6,

    pub fn of(precision: u16) ?Kind {
        return std.enums.fromInt(Kind, precision);
    }

    /// The type of the ends.
    pub fn element(kind: Kind) cast.Target {
        return switch (kind) {
            .int4 => .{ .column_type = .integer, .modifier = .{ .precision = 4 } },
            .int8 => .{ .column_type = .integer },
            .num => .{ .column_type = .numeric },
            .ts => .{ .column_type = .timestamp },
            .tstz => .{ .column_type = .timestamptz },
            .date => .{ .column_type = .date },
        };
    }

    pub fn range(kind: Kind) cast.Target {
        const precision = @backingInt(kind);
        return .{ .column_type = .range, .modifier = .{ .precision = precision } };
    }

    pub fn multirange(kind: Kind) cast.Target {
        const precision = @backingInt(kind);
        return .{ .column_type = .multirange, .modifier = .{ .precision = precision } };
    }

    pub fn name(kind: Kind) []const u8 {
        return switch (kind) {
            inline else => |own| @tagName(own) ++ "range",
        };
    }

    pub fn multirangeName(kind: Kind) []const u8 {
        return switch (kind) {
            inline else => |own| @tagName(own) ++ "multirange",
        };
    }

    /// What PostgreSQL has in `pg_type.dat`.
    pub const Numbers = struct {
        range: u32,
        multirange: u32,
        /// Of arrays of the two.
        ranges: u32,
        multiranges: u32,
    };

    pub fn numbers(kind: Kind) Numbers {
        const range_number: u32, const multirange_number: u32, const multiranges: u32 =
            switch (kind) {
                .int4 => .{ 3904, 4451, 6150 },
                .num => .{ 3906, 4532, 6151 },
                .ts => .{ 3908, 4533, 6152 },
                .tstz => .{ 3910, 4534, 6153 },
                .date => .{ 3912, 4535, 6155 },
                .int8 => .{ 3926, 4536, 6157 },
            };
        return .{
            .range = range_number,
            .ranges = range_number + 1,
            .multirange = multirange_number,
            .multiranges = multiranges,
        };
    }

    /// The range or the multirange with the name.
    pub fn find(wanted: []const u8) ?struct { Kind, enum { range, multirange } } {
        for (std.enums.values(Kind)) |kind| {
            if (std.mem.eql(u8, wanted, kind.name())) return .{ kind, .range };
            if (std.mem.eql(u8, wanted, kind.multirangeName())) return .{ kind, .multirange };
        }
        return null;
    }

    /// Whether there is nothing between a value and the next one.
    fn isDiscrete(kind: Kind) bool {
        return kind == .int4 or kind == .int8 or kind == .date;
    }
};

pub const Range = struct {
    /// NULL if the range has no end at this side.
    lower: Value = .null_value,
    upper: Value = .null_value,
    /// Whether the end itself is in the range.
    has_lower: bool = false,
    has_upper: bool = false,
    is_empty: bool = false,

    pub const empty: Range = .{ .is_empty = true };

    /// The range between two values, as its type has it.
    pub fn init(kind: Kind, wanted: Range) Error!Range {
        var range = wanted;
        if (range.lower == .null_value) range.has_lower = false;
        if (range.upper == .null_value) range.has_upper = false;
        const has_both = range.lower != .null_value and range.upper != .null_value;
        if (has_both) switch (range.lower.compare(range.upper)) {
            .gt => {
                const text = "range lower bound must be less than or equal to range upper bound";
                return reason.give(error.InvalidValue, "22000", text, .{});
            },
            .eq => if (!range.has_lower or !range.has_upper) return empty,
            .lt => {},
        };
        if (!kind.isDiscrete()) return range;
        if (!range.has_lower and isFinite(range.lower)) {
            range.lower = try next(kind, range.lower);
            range.has_lower = true;
        }
        if (range.has_upper and isFinite(range.upper)) {
            range.upper = try next(kind, range.upper);
            range.has_upper = false;
        }
        const is_empty = has_both and !range.has_upper and
            range.lower.compare(range.upper) == .eq;
        return if (is_empty) empty else range;
    }

    pub fn dupe(range: *const Range, gpa: Allocator) Allocator.Error!*const Range {
        const own = try range.withOwnEnds(gpa);
        errdefer own.freeEnds(gpa);
        return own.placed(gpa);
    }

    /// The range in memory for it. Its ends belong to that from now on.
    pub fn placed(range: Range, gpa: Allocator) Allocator.Error!*const Range {
        const copy = try gpa.create(Range);
        copy.* = range;
        return copy;
    }

    pub fn free(range: *const Range, gpa: Allocator) void {
        range.freeEnds(gpa);
        gpa.destroy(range);
    }

    /// Only a NUMERIC with many digits has memory of its own.
    fn withOwnEnds(range: *const Range, gpa: Allocator) Allocator.Error!Range {
        var own = range.*;
        own.lower = try range.lower.dupe(gpa);
        errdefer own.lower.free(gpa);
        own.upper = try range.upper.dupe(gpa);
        return own;
    }

    pub fn freeEnds(range: *const Range, gpa: Allocator) void {
        range.lower.free(gpa);
        range.upper.free(gpa);
    }

    fn lowerEnd(range: *const Range) End {
        return .{ .value = range.lower, .is_in = range.has_lower, .side = .lower };
    }

    fn upperEnd(range: *const Range) End {
        return .{ .value = range.upper, .is_in = range.has_upper, .side = .upper };
    }

    /// The order of an index: the empty range, and then by the lower and the upper ends.
    pub fn order(a: *const Range, b: *const Range) Order {
        if (a.is_empty or b.is_empty) {
            return std.math.order(@intFromBool(b.is_empty), @intFromBool(a.is_empty));
        }
        const lower = a.lowerEnd().order(b.lowerEnd());
        return if (lower == .eq) a.upperEnd().order(b.upperEnd()) else lower;
    }

    fn isBefore(_: void, a: Range, b: Range) bool {
        return a.order(&b) == .lt;
    }

    pub fn holds(range: *const Range, value: Value) bool {
        if (range.is_empty) return false;
        if (range.lower != .null_value) switch (range.lower.compare(value)) {
            .lt => {},
            .eq => if (!range.has_lower) return false,
            .gt => return false,
        };
        if (range.upper != .null_value) switch (range.upper.compare(value)) {
            .lt => return false,
            .eq => if (!range.has_upper) return false,
            .gt => {},
        };
        return true;
    }

    /// Whether the other range is a part of this one. The empty range is one of each.
    fn holdsAll(range: *const Range, other: *const Range) bool {
        if (other.is_empty) return true;
        if (range.is_empty) return false;
        return range.lowerEnd().order(other.lowerEnd()) != .gt and
            range.upperEnd().order(other.upperEnd()) != .lt;
    }

    pub fn overlaps(a: *const Range, b: *const Range) bool {
        if (a.is_empty or b.is_empty) return false;
        return a.lowerEnd().order(b.upperEnd()) != .gt and
            b.lowerEnd().order(a.upperEnd()) != .gt;
    }

    /// Whether both together are one range without a gap, and neither has a part of the other.
    fn touches(a: *const Range, b: *const Range) bool {
        if (a.is_empty or b.is_empty) return false;
        return a.upperEnd().meets(b.lowerEnd()) or b.upperEnd().meets(a.lowerEnd());
    }

    /// The smallest range with both in it.
    fn around(a: *const Range, b: *const Range) Range {
        if (a.is_empty) return b.*;
        if (b.is_empty) return a.*;
        const has_a_first = a.lowerEnd().order(b.lowerEnd()) != .gt;
        const has_a_last = a.upperEnd().order(b.upperEnd()) != .lt;
        return between(if (has_a_first) a else b, if (has_a_last) a else b);
    }

    fn shared(a: *const Range, b: *const Range) Range {
        if (!a.overlaps(b)) return empty;
        const has_a_first = a.lowerEnd().order(b.lowerEnd()) != .lt;
        const has_a_last = a.upperEnd().order(b.upperEnd()) != .gt;
        return between(if (has_a_first) a else b, if (has_a_last) a else b);
    }

    /// From where one range begins to where another one ends.
    fn between(first: *const Range, last: *const Range) Range {
        return .{
            .lower = first.lower,
            .has_lower = first.has_lower,
            .upper = last.upper,
            .has_upper = last.has_upper,
        };
    }

    /// What `a` has before `b`, and what it has behind it.
    fn without(a: *const Range, b: *const Range) [2]Range {
        if (!a.overlaps(b)) return .{ a.*, empty };
        var parts: [2]Range = .{ empty, empty };
        if (a.lowerEnd().order(b.lowerEnd()) == .lt) parts[0] = .{
            .lower = a.lower,
            .has_lower = a.has_lower,
            .upper = b.lower,
            .has_upper = !b.has_lower,
        };
        if (a.upperEnd().order(b.upperEnd()) == .gt) parts[1] = .{
            .lower = b.upper,
            .has_lower = !b.has_upper,
            .upper = a.upper,
            .has_upper = a.has_upper,
        };
        return parts;
    }
};

/// One end of a range.
const End = struct {
    value: Value,
    is_in: bool,
    side: enum { lower, upper },

    fn order(a: End, b: End) Order {
        const a_is_open = a.value == .null_value;
        const b_is_open = b.value == .null_value;
        if (a_is_open and b_is_open and a.side == b.side) return .eq;
        if (a_is_open) return if (a.side == .lower) .lt else .gt;
        if (b_is_open) return if (b.side == .lower) .gt else .lt;
        const by_value = a.value.compare(b.value);
        return if (by_value == .eq) std.math.order(a.place(), b.place()) else by_value;
    }

    /// Whether the end is just before its value, at it, or just behind it.
    fn place(end: End) i8 {
        if (end.is_in) return 0;
        return if (end.side == .lower) 1 else -1;
    }

    /// Whether this upper end and a lower one are at the same place, which one of the two has.
    fn meets(upper: End, lower: End) bool {
        if (upper.value == .null_value or lower.value == .null_value) return false;
        return upper.value.compare(lower.value) == .eq and upper.is_in != lower.is_in;
    }
};

fn isFinite(value: Value) bool {
    return value != .null_value and !infinity.isValue(value);
}

/// The value behind another one, of a type where there is nothing between the two.
fn next(kind: Kind, value: Value) Error!Value {
    const target = kind.element();
    if (value == .date) {
        const day = value.date + 1; // It is not the last number, which is infinity.
        if (day <= cast.day_last) return .{ .date = day };
        return reason.give(error.ValueOutOfRange, "22008", "date out of range", .{});
    }
    const last: i64 = if (kind == .int4) std.math.maxInt(i32) else std.math.maxInt(i64);
    if (value.integer < last) return .{ .integer = value.integer + 1 };
    const type_name: TypeName = .{ .target = target };
    return reason.give(error.ValueOutOfRange, "22003", "{f} out of range", .{type_name});
}

// ── Several ranges ──

/// The kind of a range or a multirange as far as its ends tell. Null if it has none.
pub fn kindOf(value: Value) ?Kind {
    for (partsOf(value)) |*part| for ([_]Value{ part.lower, part.upper }) |end| switch (end) {
        .integer => |number| return if (std.math.cast(i32, number) != null) .int4 else .int8,
        .numeric => return .num,
        .timestamp => return .ts,
        .timestamptz => return .tstz,
        .date => return .date,
        else => {},
    };
    return null;
}

/// The parts of a range or a multirange, which has no empty ones.
pub fn partsOf(value: Value) []const Range {
    return switch (value) {
        .range => |range| if (range.is_empty) &.{} else range[0..1],
        .multirange => |ranges| ranges,
        else => unreachable, // SAFETY: `isValue` or the types of a function have looked.
    };
}

pub fn isValue(value: Value) bool {
    return value == .range or value == .multirange;
}

/// The ranges of a multirange with ends of their own.
pub fn dupeAll(gpa: Allocator, ranges: []const Range) Allocator.Error![]const Range {
    const copy = try gpa.dupe(Range, ranges);
    errdefer gpa.free(copy);
    for (copy, ranges, 0..) |*own, *range, i| {
        errdefer for (copy[0..i]) |*done| done.freeEnds(gpa);
        own.* = try range.withOwnEnds(gpa);
    }
    return copy;
}

pub fn freeAll(gpa: Allocator, ranges: []const Range) void {
    for (ranges) |*range| range.freeEnds(gpa);
    gpa.free(ranges);
}

/// How two lists of parts can lie. Each is in order.
pub const Relation = enum {
    overlaps,
    contains,
    is_contained,
    is_before,
    is_after,
    /// The first ends no later than the second.
    ends_not_after,
    /// The first begins no earlier than the second.
    begins_not_before,
    touches,

    pub fn has(relation: Relation, a: []const Range, b: []const Range) bool {
        switch (relation) {
            .overlaps => return for (a) |*own| {
                if (anyOverlaps(b, own)) break true;
            } else false,
            .contains => return for (b) |*part| {
                const is_there = for (a) |*own| {
                    if (own.holdsAll(part)) break true;
                } else false;
                if (!is_there) break false;
            } else true,
            .is_contained => return Relation.contains.has(b, a),
            else => {},
        }
        if (a.len == 0 or b.len == 0) return false;
        const a_last, const b_last = .{ &a[a.len - 1], &b[b.len - 1] };
        return switch (relation) {
            .overlaps, .contains, .is_contained => unreachable, // SAFETY: they are above.
            .is_before => a_last.upperEnd().order(b[0].lowerEnd()) == .lt,
            .is_after => b_last.upperEnd().order(a[0].lowerEnd()) == .lt,
            .ends_not_after => a_last.upperEnd().order(b_last.upperEnd()) != .gt,
            .begins_not_before => a[0].lowerEnd().order(b[0].lowerEnd()) != .lt,
            .touches => a_last.upperEnd().meets(b[0].lowerEnd()) or
                b_last.upperEnd().meets(a[0].lowerEnd()),
        };
    }

    fn anyOverlaps(ranges: []const Range, wanted: *const Range) bool {
        return for (ranges) |*range| {
            if (range.overlaps(wanted)) break true;
        } else false;
    }
};

/// A multirange as it has to be: without empty parts, in order, and those without a gap between
/// them as one. The caller owns the result.
pub fn joined(gpa: Allocator, ranges: []const Range) Allocator.Error![]const Range {
    const sorted = try gpa.dupe(Range, ranges);
    defer gpa.free(sorted);
    std.mem.sort(Range, sorted, {}, Range.isBefore);
    var count: usize = 0;
    for (sorted) |*range| {
        if (range.is_empty) continue;
        const last = if (count > 0) &sorted[count - 1] else null;
        if (last) |own| if (own.overlaps(range) or own.touches(range)) {
            own.* = own.around(range);
            continue;
        };
        sorted[count] = range.*;
        count += 1;
    }
    return dupeAll(gpa, sorted[0..count]);
}

pub const Combination = enum { both, shared, without };

/// `a + b`, `a * b` or `a - b`. Of two ranges, the result has to be a range too.
pub fn combined(gpa: Allocator, how: Combination, a: Value, b: Value) Error!Value {
    if (a == .range and b == .range) {
        const range = try combinedRange(how, a.range, b.range);
        return .{ .range = try range.dupe(gpa) };
    }
    if (a != .multirange or b != .multirange) return Error.TypeError;
    var parts: std.ArrayList(Range) = .empty;
    defer parts.deinit(gpa);
    switch (how) {
        .both => {
            try parts.appendSlice(gpa, a.multirange);
            try parts.appendSlice(gpa, b.multirange);
        },
        .shared => for (a.multirange) |*own| for (b.multirange) |*other| {
            try parts.append(gpa, own.shared(other));
        },
        .without => for (a.multirange) |*own| {
            var rest = own.*;
            for (b.multirange) |*other| {
                const before, const behind = rest.without(other);
                // The parts of `b` are in order, so nothing takes from the first one any more.
                if (rest.overlaps(other)) {
                    try parts.append(gpa, before);
                    rest = behind;
                }
            }
            try parts.append(gpa, rest);
        },
    }
    return .{ .multirange = try joined(gpa, parts.items) };
}

fn combinedRange(how: Combination, a: *const Range, b: *const Range) Error!Range {
    switch (how) {
        .shared => return a.shared(b),
        .both => {
            if (a.is_empty or b.is_empty) return a.around(b);
            if (a.overlaps(b) or a.touches(b)) return a.around(b);
        },
        .without => {
            const before, const behind = a.without(b);
            if (before.is_empty) return behind;
            if (behind.is_empty) return before;
        },
    }
    const name = if (how == .both) "union" else "difference";
    const text = "result of range {s} would not be contiguous";
    return reason.give(error.InvalidValue, "22000", text, .{name});
}

/// The smallest range with all parts in it.
pub fn whole(parts: []const Range) Range {
    if (parts.len == 0) return .empty;
    return Range.between(&parts[0], &parts[parts.len - 1]);
}

/// The smallest range with both in it.
pub fn merged(a: *const Range, b: *const Range) Range {
    return a.around(b);
}

pub fn orderOf(a: []const Range, b: []const Range) Order {
    const count = @min(a.len, b.len);
    for (a[0..count], b[0..count]) |*own, *other| {
        const order = own.order(other);
        if (order != .eq) return order;
    }
    return std.math.order(a.len, b.len);
}

// ── Texts ──

const blank = " \t\n\r\x0b\x0c";
const word_empty = "empty";

/// `[1,4)`, `(,"2024-03-01 00:00:00"]` or `empty`. The caller owns the text.
pub fn format(gpa: Allocator, range: *const Range) Allocator.Error![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    try appendRange(gpa, &text, range);
    return text.toOwnedSlice(gpa);
}

/// `{[1,4),[7,9)}`. The caller owns the text.
pub fn formatAll(gpa: Allocator, ranges: []const Range) Allocator.Error![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    try text.append(gpa, '{');
    for (ranges, 0..) |*range, i| {
        if (i > 0) try text.append(gpa, ',');
        try appendRange(gpa, &text, range);
    }
    try text.append(gpa, '}');
    return text.toOwnedSlice(gpa);
}

fn appendRange(
    gpa: Allocator,
    text: *std.ArrayList(u8),
    range: *const Range,
) Allocator.Error!void {
    if (range.is_empty) return text.appendSlice(gpa, word_empty);
    try text.append(gpa, if (range.has_lower) '[' else '(');
    try appendEnd(gpa, text, range.lower);
    try text.append(gpa, ',');
    try appendEnd(gpa, text, range.upper);
    try text.append(gpa, if (range.has_upper) ']' else ')');
}

fn appendEnd(gpa: Allocator, text: *std.ArrayList(u8), value: Value) Allocator.Error!void {
    if (value == .null_value) return;
    const own = try cast.format(gpa, value);
    defer gpa.free(own);
    // Only a time has something that needs quotes, which is a space.
    const needs_quotes = std.mem.findScalar(u8, own, ' ') != null;
    if (needs_quotes) try text.append(gpa, '"');
    try text.appendSlice(gpa, own);
    if (needs_quotes) try text.append(gpa, '"');
}

/// The ends are in the memory of the arena.
pub fn parse(arena: Allocator, kind: Kind, text: []const u8) Error!Range {
    var rest = std.mem.trimStart(u8, text, blank);
    if (std.ascii.startsWithIgnoreCase(rest, word_empty)) {
        rest = std.mem.trimStart(u8, rest[word_empty.len..], blank);
        return if (rest.len == 0) .empty else malformed(text, "Junk after \"empty\" key word.");
    }
    var range: Range = .{};
    if (rest.len == 0 or (rest[0] != '[' and rest[0] != '(')) {
        return malformed(text, "Missing left parenthesis or bracket.");
    }
    range.has_lower = rest[0] == '[';
    rest = rest[1..];
    range.lower = try takeEnd(arena, kind, text, &rest);
    rest = std.mem.cutPrefix(u8, rest, ",") orelse
        return malformed(text, "Missing comma after lower bound.");
    range.upper = try takeEnd(arena, kind, text, &rest);
    if (rest[0] == ',') return malformed(text, "Too many commas.");
    range.has_upper = rest[0] == ']';
    if (std.mem.trimStart(u8, rest[1..], blank).len > 0) {
        return malformed(text, "Junk after right parenthesis or bracket.");
    }
    return .init(kind, range);
}

/// Goes to the `,`, `)` or `]` behind an end.
fn takeEnd(arena: Allocator, kind: Kind, whole_text: []const u8, rest: *[]const u8) Error!Value {
    if (rest.len > 0 and isStop(rest.*[0])) return .null_value;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(arena);
    var is_quoted = false;
    while (rest.len > 0) {
        const byte = rest.*[0];
        if (!is_quoted and isStop(byte)) {
            // An error of the end speaks of its own text.
            return cast.cast(arena, .{ .text = text.items }, kind.element(), .explicit);
        }
        rest.* = rest.*[1..];
        if (byte == '\\') {
            if (rest.len == 0) break;
            try text.append(arena, rest.*[0]);
            rest.* = rest.*[1..];
        } else if (byte == '"') {
            const is_double = is_quoted and rest.len > 0 and rest.*[0] == '"';
            if (is_double) {
                try text.append(arena, '"');
                rest.* = rest.*[1..];
            } else is_quoted = !is_quoted;
        } else try text.append(arena, byte);
    }
    return malformed(whole_text, "Unexpected end of input.");
}

fn isStop(byte: u8) bool {
    return byte == ',' or byte == ')' or byte == ']';
}

fn malformed(text: []const u8, comptime detail: []const u8) Error {
    const err =
        reason.give(error.InvalidValue, "22P02", "malformed range literal: \"{s}\"", .{text});
    reason.explain(detail, .{});
    return err;
}

/// The ranges are in the memory of the arena.
pub fn parseAll(arena: Allocator, kind: Kind, text: []const u8) Error![]const Range {
    var rest = std.mem.trimStart(u8, text, blank);
    rest = std.mem.cutPrefix(u8, rest, "{") orelse
        return malformedAll(text, "Missing left brace.");
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(arena);
    var count: usize = 0;
    while (true) : (count += 1) {
        rest = std.mem.trimStart(u8, rest, blank);
        if (rest.len == 0) return malformedAll(text, "Unexpected end of input.");
        if (rest[0] == '}' and count == 0) break;
        if (rest[0] == '[' or rest[0] == '(') {
            const len = lengthOfFirst(rest) orelse
                return malformedAll(text, "Unexpected end of input.");
            try ranges.append(arena, try parse(arena, kind, rest[0..len]));
            rest = rest[len..];
        } else if (std.ascii.startsWithIgnoreCase(rest, word_empty)) {
            rest = rest[word_empty.len..];
        } else return malformedAll(text, "Expected range start.");
        rest = std.mem.trimStart(u8, rest, blank);
        if (rest.len == 0) return malformedAll(text, "Unexpected end of input.");
        if (rest[0] == '}') break;
        rest = std.mem.cutPrefix(u8, rest, ",") orelse
            return malformedAll(text, "Expected comma or end of multirange.");
    }
    if (std.mem.trimStart(u8, rest[1..], blank).len > 0) {
        return malformedAll(text, "Junk after closing right brace.");
    }
    return joined(arena, ranges.items);
}

/// Up to the first `)` or `]` outside of quotes.
fn lengthOfFirst(text: []const u8) ?usize {
    var is_quoted = false;
    var i: usize = 0;
    while (i < text.len) : (i += 1) switch (text[i]) {
        '\\' => i += 1,
        '"' => is_quoted = !is_quoted,
        ')', ']' => if (!is_quoted) return i + 1,
        else => {},
    };
    return null;
}

fn malformedAll(text: []const u8, comptime detail: []const u8) Error {
    const err =
        reason.give(error.InvalidValue, "22P02", "malformed multirange literal: \"{s}\"", .{text});
    reason.explain(detail, .{});
    return err;
}

// ── Values ──

/// The value as one of a range type.
pub fn convert(gpa: Allocator, value: Value, kind: Kind) Error!*const Range {
    switch (value) {
        .range => |range| return range.dupe(gpa),
        .text => |text| {
            var scratch: std.heap.ArenaAllocator = .init(gpa);
            defer scratch.deinit();
            const range = try parse(scratch.allocator(), kind, text);
            return range.dupe(gpa);
        },
        else => return Error.TypeError,
    }
}

/// The value as one of a multirange type. The caller owns the result.
pub fn convertAll(gpa: Allocator, value: Value, kind: Kind) Error![]const Range {
    return switch (value) {
        .range => |range| joined(gpa, range[0..1]),
        .multirange => |ranges| dupeAll(gpa, ranges),
        .text => |text| {
            var scratch: std.heap.ArenaAllocator = .init(gpa);
            defer scratch.deinit();
            const ranges = try parseAll(scratch.allocator(), kind, text);
            return dupeAll(gpa, ranges);
        },
        else => Error.TypeError,
    };
}

// ── Tests ──

const expectEqual = std.testing.expectEqual;

/// A set of the points -0.5, 0, 0.5, ..., 2.5, the first of which is the lowest bit.
const Points = u7;

const Model = struct {
    range: Range,
    points: Points,

    /// All ranges of NUMERIC between two of the numbers 0, 1 and 2, or without an end.
    fn all(buffer: []Model) Error![]const Model {
        var count: usize = 0;
        for (0..4) |lower| for (0..4) |upper| for (0..4) |flags| {
            const range = Range.init(.num, .{
                .lower = endOf(lower),
                .upper = endOf(upper),
                .has_lower = flags & 1 > 0,
                .has_upper = flags & 2 > 0,
            }) catch continue; // The lower end is above the upper one.
            var points: Points = 0;
            for (0..7) |i| if (range.holds(pointOf(i))) {
                points |= @as(Points, 1) << @intCast(i);
            };
            buffer[count] = .{ .range = range, .points = points };
            count += 1;
        };
        return buffer[0..count];
    }

    fn endOf(place: usize) Value {
        return if (place == 3) .null_value else pointOf(2 * place + 1);
    }

    fn pointOf(place: usize) Value {
        return .{ .numeric = .of(5 * (@as(i128, place) - 1), 1) };
    }

    fn pointsOf(value: Value) Points {
        var points: Points = 0;
        for (partsOf(value)) |*part| for (0..7) |i| if (part.holds(pointOf(i))) {
            points |= @as(Points, 1) << @intCast(i);
        };
        return points;
    }

    /// How many ranges it takes to have these points.
    fn runsOf(points: Points) usize {
        return @popCount(points & ~(points << 1));
    }
};

test "relations and combinations of ranges are those of sets" {
    const gpa = std.testing.allocator;
    var buffer: [64]Model = undefined;
    const models = try Model.all(&buffer);
    for (models) |*a| for (models) |*b| {
        const x, const y = .{ a.points, b.points };
        const left: Value, const right: Value = .{ .{ .range = &a.range }, .{ .range = &b.range } };
        const own, const other = .{ partsOf(left), partsOf(right) };
        try expectEqual(x & y != 0, Relation.overlaps.has(own, other));
        try expectEqual(y & ~x == 0, Relation.contains.has(own, other));
        try expectEqual(x & ~y == 0, Relation.is_contained.has(own, other));
        const has_both = x != 0 and y != 0;
        const x_first, const x_last = .{ @ctz(x), 7 - @as(u8, @clz(x)) };
        const y_first, const y_last = .{ @ctz(y), 7 - @as(u8, @clz(y)) };
        try expectEqual(has_both and x_last <= y_first, Relation.is_before.has(own, other));
        try expectEqual(has_both and y_last <= x_first, Relation.is_after.has(own, other));
        try expectEqual(has_both and x_last <= y_last, Relation.ends_not_after.has(own, other));
        const begins_later = has_both and x_first >= y_first;
        try expectEqual(begins_later, Relation.begins_not_before.has(own, other));
        const is_one = Model.runsOf(x | y) == 1;
        const touches = has_both and x & y == 0 and is_one;
        try expectEqual(touches, Relation.touches.has(own, other));

        const order = if (!has_both)
            std.math.order(x, y)
        else
            std.math.order(x_first, y_first).differ() orelse std.math.order(x_last, y_last);
        try expectEqual(order, a.range.order(&b.range));

        for (std.enums.values(Combination), [_]Points{ x | y, x & y, x & ~y }) |how, wanted| {
            const result = combined(gpa, how, left, right) catch |err| {
                try expectEqual(error.InvalidValue, err);
                try expectEqual(2, Model.runsOf(wanted));
                continue;
            };
            defer result.free(gpa);
            try expectEqual(wanted, Model.pointsOf(result));
            try std.testing.expect(Model.runsOf(wanted) <= 1);
        }
    };
}

test "combinations of multiranges are those of sets" {
    const gpa = std.testing.allocator;
    var buffer: [64]Model = undefined;
    const models = try Model.all(&buffer);
    // Each has two of the ranges, which are far enough from each other in the list to differ.
    for (models, 0..) |*a, i| for (models, 0..) |*b, j| {
        const c, const d = .{ &models[(i + 17) % models.len], &models[(j + 23) % models.len] };
        const left = try joined(gpa, &.{ a.range, c.range });
        defer gpa.free(left);
        const right = try joined(gpa, &.{ b.range, d.range });
        defer gpa.free(right);
        const x, const y = .{ a.points | c.points, b.points | d.points };
        try expectEqual(Model.runsOf(x), left.len);
        const values: [2]Value = .{ .{ .multirange = left }, .{ .multirange = right } };
        for (std.enums.values(Combination), [_]Points{ x | y, x & y, x & ~y }) |how, wanted| {
            const result = try combined(gpa, how, values[0], values[1]);
            defer result.free(gpa);
            try expectEqual(wanted, Model.pointsOf(result));
            try expectEqual(Model.runsOf(wanted), result.multirange.len);
        }
        try expectEqual(x & y != 0, Relation.overlaps.has(left, right));
        try expectEqual(y & ~x == 0, Relation.contains.has(left, right));
    };
}

test "the text of a range has what it needs to be read again" {
    const gpa = std.testing.allocator;
    var buffer: [64]Model = undefined;
    for (try Model.all(&buffer)) |*model| {
        const text = try format(gpa, &model.range);
        defer gpa.free(text);
        const again = try parse(gpa, .num, text);
        try expectEqual(.eq, model.range.order(&again));
        const texts = try formatAll(gpa, partsOf(.{ .range = &model.range }));
        defer gpa.free(texts);
        const ranges = try parseAll(gpa, .num, texts);
        defer gpa.free(ranges);
        try expectEqual(.eq, orderOf(partsOf(.{ .range = &model.range }), ranges));
    }
}
