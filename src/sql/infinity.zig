//! The days and the moments that come after all others, or before them.
//!
//! A DATE, a TIMESTAMP or a TIMESTAMPTZ that is `infinity` says that something never ends, and
//! `-infinity` that it has always been. As in PostgreSQL, they are the last and the first number of
//! the integer, so they have their place in the order without any help. No day and no moment of the
//! calendar has one of these numbers.

const std = @import("std");
const maxInt = std.math.maxInt;
const minInt = std.math.minInt;

const Value = @import("executor.zig").Value;

/// Whether days or microseconds since 1970 are one of the two.
pub fn is(moment: anytype) bool {
    const Int = @TypeOf(moment);
    return moment == minInt(Int) or moment == maxInt(Int);
}

pub fn isValue(value: Value) bool {
    return switch (value) {
        .date => |days| is(days),
        .timestamp, .timestamptz => |micros| is(micros),
        else => false,
    };
}

/// The one of another type that is on the same side.
pub fn as(Int: type, moment: anytype) Int {
    std.debug.assert(is(moment));
    return if (moment < 0) minInt(Int) else maxInt(Int);
}

/// The day that a text names, if it is one of the two.
pub fn read(text: []const u8) ?i32 {
    const is_before = std.mem.startsWith(u8, text, "-");
    const has_sign = is_before or std.mem.startsWith(u8, text, "+");
    const word = if (has_sign) text[1..] else text;
    if (!std.ascii.eqlIgnoreCase(word, "infinity")) return null;
    return if (is_before) minInt(i32) else maxInt(i32);
}

pub fn textOf(moment: anytype) []const u8 {
    std.debug.assert(is(moment));
    return if (moment < 0) "-infinity" else "infinity";
}

test "both are read and written" {
    for ([_][]const u8{ "infinity", "-infinity" }) |text| {
        const day = read(text).?;
        try std.testing.expectEqualStrings(text, textOf(day));
        try std.testing.expectEqualStrings(text, textOf(as(i64, day)));
        try std.testing.expectEqual(day, as(i32, as(i64, day)));
    }
    for ([_][]const u8{ "", "-", "+", "inf", "--infinity", "infinity 10:00" }) |text| {
        try std.testing.expectEqual(null, read(text));
    }
}
