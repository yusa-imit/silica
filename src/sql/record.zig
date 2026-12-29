//! A row as one value: `ROW(1, 'a')`, `NEW` in a trigger, or the `u` of `SELECT to_jsonb(u) FROM
//! users u`. No column can hold one.

const std = @import("std");
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const Value = @import("executor.zig").Value;

/// Behind the name of each field.
const name_end = 0;

pub const Record = struct {
    /// The names of the fields, each with a byte 0 behind it. Empty for `ROW(1, 'a')`, whose
    /// fields are f1 and f2.
    names: []const u8 = "",
    values: []const Value,

    pub fn dupe(self: Record, gpa: Allocator) Allocator.Error!Record {
        const names = try gpa.dupe(u8, self.names);
        errdefer gpa.free(names);
        const values = try gpa.alloc(Value, self.values.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        for (values, self.values) |*to, value| {
            to.* = try value.dupe(gpa);
            count += 1;
        }
        return .{ .names = names, .values = values };
    }

    pub fn free(self: Record, gpa: Allocator) void {
        gpa.free(self.names);
        for (self.values) |value| value.free(gpa);
        gpa.free(self.values);
    }

    pub fn fieldNames(self: Record) Names {
        return .{ .rest = self.names };
    }

    /// Whether all fields are NULL or, for `IS NOT NULL`, whether none is.
    pub fn hasOnly(self: Record, kind: enum { nulls, values }) bool {
        for (self.values) |value| if ((value == .null_value) != (kind == .nulls)) return false;
        return true;
    }
};

pub const Names = struct {
    rest: []const u8,
    count: usize = 0,
    buffer: [24]u8 = undefined,

    /// The name of the next field, which lasts until the one after it is asked for.
    pub fn next(self: *Names) []const u8 {
        self.count += 1;
        if (std.mem.cutScalar(u8, self.rest, name_end)) |parts| {
            self.rest = parts[1];
            return parts[0];
        }
        // SAFETY: a usize has at most 20 digits.
        return std.fmt.bufPrint(&self.buffer, "f{d}", .{self.count}) catch unreachable;
    }
};

/// The names of a record. The caller owns them.
pub fn joinNames(gpa: Allocator, names: []const []const u8) Allocator.Error![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    for (names) |name| {
        try text.appendSlice(gpa, name);
        try text.append(gpa, name_end);
    }
    return text.toOwnedSlice(gpa);
}

/// How many names `joinNames` has put together.
pub fn countOf(names: []const u8) usize {
    return std.mem.countScalar(u8, names, name_end);
}

/// `(1,"a b",)`, with nothing for NULL. The caller owns the text.
pub fn format(gpa: Allocator, record: Record) Allocator.Error![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    try text.append(gpa, '(');
    for (record.values, 0..) |value, i| {
        if (i > 0) try text.append(gpa, ',');
        if (value == .null_value) continue;
        const own = if (value == .boolean)
            try gpa.dupe(u8, if (value.boolean) "t" else "f")
        else
            try cast.format(gpa, value);
        defer gpa.free(own);
        try appendField(gpa, &text, own);
    }
    try text.append(gpa, ')');
    return text.toOwnedSlice(gpa);
}

fn appendField(gpa: Allocator, text: *std.ArrayList(u8), field: []const u8) Allocator.Error!void {
    const needs_quotes = field.len == 0 or
        std.mem.findAny(u8, field, "\"\\(), \t\n\r\x0b\x0c") != null;
    if (!needs_quotes) return text.appendSlice(gpa, field);
    try text.append(gpa, '"');
    for (field) |byte| {
        if (byte == '"' or byte == '\\') try text.append(gpa, byte);
        try text.append(gpa, byte);
    }
    try text.append(gpa, '"');
}

test "the text of a record has quotes where they are needed" {
    const gpa = std.testing.allocator;
    const numbers = [_]Value{ .{ .integer = 1 }, .{ .integer = 2 } };
    const values = [_]Value{
        .{ .integer = 1 },
        .null_value,
        .{ .text = "" },
        .{ .text = "a b" },
        .{ .text = "q\"\\" },
        .{ .boolean = true },
        .{ .text = "ok" },
        .{ .array = &numbers },
    };
    const text = try format(gpa, .{ .values = &values });
    defer gpa.free(text);
    try std.testing.expectEqualStrings("(1,,\"\",\"a b\",\"q\"\"\\\\\",t,ok,\"{1,2}\")", text);
}

test "the fields of a record have their own names or numbers" {
    const gpa = std.testing.allocator;
    const joined = try joinNames(gpa, &.{ "id", "a name" });
    defer gpa.free(joined);
    var own: Names = .{ .rest = joined };
    try std.testing.expectEqualStrings("id", own.next());
    try std.testing.expectEqualStrings("a name", own.next());
    var numbers: Names = .{ .rest = "" };
    try std.testing.expectEqualStrings("f1", numbers.next());
    try std.testing.expectEqualStrings("f2", numbers.next());
}
