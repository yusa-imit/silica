//! The types that `CREATE TYPE ... AS ENUM` makes. A value of such a type is one of its labels, and
//! the labels have the order in which the type lists them.
//!
//! A row has the label and its place, so that whoever reads the row does not need the type.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const tokenizer = @import("tokenizer.zig");

pub const Enumeration = struct {
    name: []const u8,
    /// In the order of their places.
    labels: []const Label,

    pub fn find(self: *const Enumeration, text: []const u8) ?Label {
        return self.labels[self.indexOf(text) orelse return null];
    }

    pub fn indexOf(self: *const Enumeration, text: []const u8) ?usize {
        for (self.labels, 0..) |label, i| if (std.mem.eql(u8, label.text, text)) return i;
        return null;
    }
};

pub const Label = struct {
    text: []const u8,
    /// What the order of the values goes by.
    place: u64,

    pub fn order(a: Label, b: Label) std.math.Order {
        return std.math.order(a.place, b.place);
    }
};

/// How many bytes a label can have, as in PostgreSQL.
pub const label_len_max = 63;

/// There is room between two labels for the ones that ALTER TYPE puts there.
const place_step = 1 << 32;

/// The place of a label in a new list.
pub fn placeAt(index: usize) u64 {
    return (@as(u64, index) + 1) * place_step;
}

/// The place for a new label at `index` of the list, or null if there is none between the labels
/// beside it.
pub fn placeBetween(labels: []const Label, index: usize) ?u64 {
    const before = if (index > 0) labels[index - 1].place else 0;
    if (index == labels.len) return std.math.add(u64, before, place_step) catch null;
    const after = labels[index].place;
    assert(before < after);
    const middle = before + (after - before) / 2;
    return if (middle > before) middle else null;
}

// ── The record of a type ──

/// The first two bytes of a record. In one of Silica 2.0, they are how many labels it has, which is
/// not 0, and each label is there as its text in the statement, with the quotes.
const mark = [_]u8{ 0, 0 };

pub fn write(gpa: Allocator, labels: []const Label) Allocator.Error![]u8 {
    var record: std.ArrayList(u8) = .empty;
    errdefer record.deinit(gpa);
    try record.appendSlice(gpa, &mark);
    for (labels) |label| {
        assert(label.text.len <= std.math.maxInt(u16));
        std.mem.writeInt(u64, try record.addManyAsArray(gpa, 8), label.place, .little);
        const len: u16 = @intCast(label.text.len);
        std.mem.writeInt(u16, try record.addManyAsArray(gpa, 2), len, .little);
        try record.appendSlice(gpa, label.text);
    }
    return record.toOwnedSlice(gpa);
}

/// The labels of a record. `arena` owns them.
pub fn read(
    arena: Allocator,
    record: []const u8,
) error{ OutOfMemory, InvalidSchemaData }![]const Label {
    if (record.len < mark.len) return error.InvalidSchemaData;
    var rest = record[mark.len..];
    var labels: std.ArrayList(Label) = .empty;
    if (std.mem.startsWith(u8, record, &mark)) {
        while (rest.len > 0) {
            if (rest.len < 8) return error.InvalidSchemaData;
            const place = std.mem.readInt(u64, rest[0..8], .little);
            rest = rest[8..];
            const text = try arena.dupe(u8, try takeText(&rest));
            const last = if (labels.last()) |label| label.place else 0;
            if (place <= last) return error.InvalidSchemaData;
            try labels.append(arena, .{ .text = text, .place = place });
        }
        return labels.items;
    }
    const count = std.mem.readInt(u16, record[0..2], .little);
    for (0..count) |i| {
        const written = try arena.dupe(u8, try takeText(&rest));
        const text = tokenizer.unquoteString(arena, written) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidSchemaData,
        };
        try labels.append(arena, .{ .text = text, .place = placeAt(i) });
    }
    return labels.items;
}

fn takeText(rest: *[]const u8) error{InvalidSchemaData}![]const u8 {
    if (rest.len < 2) return error.InvalidSchemaData;
    const len = std.mem.readInt(u16, rest.*[0..2], .little);
    if (rest.len - 2 < len) return error.InvalidSchemaData;
    defer rest.* = rest.*[2 + len ..];
    return rest.*[2..][0..len];
}

test "a record gives the labels back" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const labels = [_]Label{
        .{ .text = "sad", .place = 7 },
        .{ .text = "", .place = placeAt(0) },
        .{ .text = "it's", .place = placeAt(1) },
    };
    const record = try write(gpa, &labels);
    defer gpa.free(record);
    try std.testing.expectEqualDeep(&labels, try read(arena.allocator(), record));
    for (1..record.len) |len| {
        const is_whole = len == 2 or len == 2 + 10 + 3 or len == 2 + 10 + 3 + 10;
        if (is_whole) continue;
        const cut = read(arena.allocator(), record[0..len]);
        try std.testing.expectError(error.InvalidSchemaData, cut);
    }
}

test "a record of Silica 2.0 has the labels with their quotes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const labels = try read(arena.allocator(), "\x02\x00\x05\x00'sad'\x07\x00'it''s'");
    try std.testing.expectEqualDeep(&[_]Label{
        .{ .text = "sad", .place = placeAt(0) },
        .{ .text = "it's", .place = placeAt(1) },
    }, labels);
}

test "there is a place between two labels until they are neighbors" {
    const gpa = std.testing.allocator;
    var labels: std.ArrayList(Label) = .empty;
    defer labels.deinit(gpa);
    try labels.append(gpa, .{ .text = "a", .place = placeAt(0) });
    try labels.append(gpa, .{ .text = "b", .place = placeAt(1) });
    try std.testing.expectEqual(placeAt(2), placeBetween(labels.items, 2).?);
    var count: usize = 0;
    while (placeBetween(labels.items, 1)) |place| : (count += 1) {
        try std.testing.expect(labels.items[0].place < place and place < labels.items[1].place);
        labels.items[1].place = place;
    }
    try std.testing.expectEqual(32, count);
    try std.testing.expectEqual(placeAt(0) / 2, placeBetween(labels.items, 0).?);
}
