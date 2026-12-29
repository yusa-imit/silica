//! A row as one value: `ROW(1, 'a')`, `NEW` in a trigger, or the `u` of `SELECT to_jsonb(u) FROM
//! users u`. A column can hold one if CREATE TYPE has made its type, see `composite.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const reason = @import("reason.zig");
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

/// Reads what `format` writes. Adds the texts of the `count` fields, with null for NULL. The caller
/// owns them, also after an error.
pub fn parse(
    gpa: Allocator,
    text: []const u8,
    count: usize,
    fields: *std.ArrayList(?[]const u8),
) cast.Error!void {
    const blank = " \t\n\r\x0b\x0c";
    var rest = std.mem.trimStart(u8, text, blank);
    rest = std.mem.cutPrefix(u8, rest, "(") orelse
        return malformed(text, "Missing left parenthesis.");
    for (0..count) |i| {
        if (i > 0) rest = std.mem.cutPrefix(u8, rest, ",") orelse
            return malformed(text, "Too few columns.");
        try fields.ensureUnusedCapacity(gpa, 1);
        const is_null = rest.len > 0 and (rest[0] == ',' or rest[0] == ')');
        const field = if (is_null) null else try takeField(gpa, text, &rest);
        fields.appendAssumeCapacity(field);
    }
    rest = std.mem.cutPrefix(u8, rest, ")") orelse return malformed(text, "Too many columns.");
    if (std.mem.trimStart(u8, rest, blank).len > 0) {
        return malformed(text, "Junk after right parenthesis.");
    }
}

fn takeField(gpa: Allocator, whole: []const u8, rest: *[]const u8) cast.Error![]const u8 {
    var field: std.ArrayList(u8) = .empty;
    errdefer field.deinit(gpa);
    var is_quoted = false;
    while (rest.len > 0) {
        const byte = rest.*[0];
        if (!is_quoted and (byte == ',' or byte == ')')) return field.toOwnedSlice(gpa);
        rest.* = rest.*[1..];
        if (byte == '"') {
            const is_double = is_quoted and rest.len > 0 and rest.*[0] == '"';
            if (!is_double) {
                is_quoted = !is_quoted;
                continue;
            }
            rest.* = rest.*[1..];
        } else if (byte == '\\') {
            if (rest.len == 0) break;
            try field.append(gpa, rest.*[0]);
            rest.* = rest.*[1..];
            continue;
        }
        try field.append(gpa, byte);
    }
    return malformed(whole, "Unexpected end of input.");
}

fn malformed(text: []const u8, comptime detail: []const u8) cast.Error {
    const refused =
        reason.give(error.InvalidValue, "22P02", "malformed record literal: \"{s}\"", .{text});
    reason.explain(detail, .{});
    return refused;
}

test "the text of a record is read as it is written" {
    const gpa = std.testing.allocator;
    const Case = struct { []const u8, []const ?[]const u8 };
    for ([_]Case{
        .{ "(1,,\"\",\"a b\",\"q\"\"\\\\\",t)", &.{ "1", null, "", "a b", "q\"\\", "t" } },
        .{ " ( a b,c\\,d) ", &.{ " a b", "c,d" } },
        .{ "(\"(1,2)\"x)", &.{"(1,2)x"} },
        .{ "()", &.{null} },
        .{ "()", &.{} },
    }) |case| {
        var fields: std.ArrayList(?[]const u8) = .empty;
        defer {
            for (fields.items) |own| if (own) |text| gpa.free(text);
            fields.deinit(gpa);
        }
        try parse(gpa, case[0], case[1].len, &fields);
        for (case[1], fields.items) |wanted, found| {
            if (wanted) |text| {
                try std.testing.expectEqualStrings(text, found.?);
            } else try std.testing.expectEqual(null, found);
        }
    }
    const wrong = [_][]const u8{
        "", "1,2", "(1)", "(1,2,3)", "(1,2", "(1,2) x", "(1,\"2)", "(1,\\",
    };
    for (wrong) |text| {
        var fields: std.ArrayList(?[]const u8) = .empty;
        defer {
            for (fields.items) |own| if (own) |field| gpa.free(field);
            fields.deinit(gpa);
        }
        try std.testing.expectError(error.InvalidValue, parse(gpa, text, 2, &fields));
    }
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
