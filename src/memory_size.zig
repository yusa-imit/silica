//! Amounts of memory among the options of the command.

const std = @import("std");
const testing = std.testing;

/// The option for the memory that holds pages of the database.
pub const cache_flag = "cache-size";
pub const cache_default = "128mb";
const cache_bytes_min = 128 << 10;
/// The command makes databases with pages of this size.
const page_bytes = 4096;

/// Bytes, or with kb, mb or gb.
pub fn parse(text: []const u8) ?u64 {
    const units = [_]struct { []const u8, u6 }{ .{ "kb", 10 }, .{ "mb", 20 }, .{ "gb", 30 } };
    for (units) |unit| {
        if (!std.ascii.endsWithIgnoreCase(text, unit[0])) continue;
        const count = std.fmt.parseInt(u32, text[0 .. text.len - 2], 10) catch return null;
        return @as(u64, count) << unit[1];
    }
    return std.fmt.parseInt(u64, text, 10) catch null;
}

/// How many pages fit into what `cache_flag` says, or null if it says nothing that is possible.
pub fn cachePages(text: []const u8) ?u32 {
    const bytes = parse(text) orelse return null;
    if (bytes < cache_bytes_min) return null;
    return std.math.cast(u32, @divFloor(bytes, page_bytes));
}

test "a size has a unit or none" {
    try testing.expectEqual(128 << 20, parse("128mb"));
    try testing.expectEqual(4 << 30, parse("4GB"));
    try testing.expectEqual(1000, parse("1000"));
    for ([_][]const u8{ "", "mb", "1.5gb", "-1", "12tb" }) |wrong| {
        try testing.expectEqual(null, parse(wrong));
    }
}

test "the size of the cache in pages" {
    try testing.expectEqual(32_768, cachePages(cache_default));
    try testing.expectEqual(32, cachePages("128kb"));
    try testing.expectEqual(1 << 28, cachePages("1024gb"));
    for ([_][]const u8{ "", "0", "127kb", "-1mb", "4000000000gb" }) |wrong| {
        try testing.expectEqual(null, cachePages(wrong));
    }
}
