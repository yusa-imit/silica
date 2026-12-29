//! `data['tags'][0]` of a JSONB, and `UPDATE ... SET data['tags'][0] = '"new"'`.
//!
//! A step is the key of an object or the place in an array, which begins at 0 here and can count
//! from the end. What the steps lead through is made if it is missing: an array for a step that is
//! a number, and an object otherwise.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const cast = @import("cast.zig");
const json = @import("json.zig");
const json_function = @import("json_function.zig");
const Node = json.Node;
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = json_function.Error;

/// So many elements can be missing before a new one.
const gap_max = std.math.maxInt(u24);

/// What the steps lead to, or NULL. The caller owns the result.
pub fn get(gpa: Allocator, document: []const u8, steps: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const path = try textsOf(arena_state.allocator(), steps) orelse return .null_value;
    const part = try json_function.follow(document, path) orelse return .null_value;
    return .{ .jsonb = try gpa.dupe(u8, part) };
}

/// The document with a new value where the steps lead to. Without a document, there is a new one.
/// The caller owns the result.
pub fn set(gpa: Allocator, document: Value, steps: []const Value, new: Value) Error!Value {
    assert(steps.len > 0);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const path = try textsOf(arena, steps) orelse {
        const text = "jsonb subscript in assignment must not be null";
        return reason.give(error.TypeError, "22004", text, .{});
    };
    const node: Node = if (document != .null_value)
        try json.parse(arena, document.jsonb)
    else if (steps[0] == .integer) .{ .array = &.{} } else .{ .object = &.{} };
    const value: Node = if (new == .null_value) .null else try json.parse(arena, new.jsonb);
    const change: Change = .{ .arena = arena, .path = path, .new = value };
    return .{ .jsonb = try json.print(gpa, try change.in(node, 0), .jsonb) };
}

/// The steps as texts. Null if one of them is NULL.
fn textsOf(arena: Allocator, steps: []const Value) Error!?[]const Value {
    const texts = try arena.alloc(Value, steps.len);
    for (texts, steps) |*to, step| to.* = switch (step) {
        .null_value => return null,
        .text, .citext, .integer => .{ .text = try cast.format(arena, step) },
        else => return refuseStep(step),
    };
    return texts;
}

fn refuseStep(step: Value) Error {
    const TypeName = @import("cast_failure.zig").TypeName;
    const name: TypeName = .{ .target = .ofValue(step) };
    const text = "subscript type {f} is not supported";
    const refused: Error = reason.give(error.TypeError, "42804", text, .{name});
    reason.suggest("jsonb subscript must be coercible to either integer or text.", .{});
    return refused;
}

const Change = struct {
    arena: Allocator,
    path: []const Value,
    new: Node,

    /// The node with the change behind the first `level` steps.
    fn in(self: *const Change, node: Node, level: usize) Error!Node {
        if (level == self.path.len) return self.new;
        const step = self.path[level].text;
        return switch (node) {
            .object => |pairs| .{ .object = try self.inObject(pairs, step, level) },
            .array => |items| .{ .array = try self.inArray(items, step, level) },
            else => {
                const text = "cannot replace existing key";
                const refused: Error = reason.give(error.TypeError, "22023", text, .{});
                reason.explain("The path assumes key is a composite object, but it is a scalar " ++
                    "value.", .{});
                return refused;
            },
        };
    }

    fn inObject(
        self: *const Change,
        pairs: []const Node.Pair,
        key: []const u8,
        level: usize,
    ) Error![]const Node.Pair {
        for (pairs, 0..) |pair, i| if (std.mem.eql(u8, pair.key, key)) {
            const changed = try self.arena.dupe(Node.Pair, pairs);
            changed[i].value = try self.in(pair.value, level + 1);
            return changed;
        };
        const added: Node.Pair = .{ .key = key, .value = try self.made(level + 1) };
        return std.mem.concat(self.arena, Node.Pair, &.{ pairs, &.{added} });
    }

    fn inArray(
        self: *const Change,
        items: []const Node,
        step: []const u8,
        level: usize,
    ) Error![]const Node {
        const index = json_function.indexOf(step) orelse {
            const text = "path element at position {d} is not an integer: \"{s}\"";
            return reason.give(error.InvalidValue, "22P02", text, .{ level + 1, step });
        };
        const place = json.placeOf(index, items.len) orelse {
            const text = "path element at position {d} is out of range: {d}";
            return reason.give(error.TypeError, "22023", text, .{ level + 1, index });
        };
        const changed = try self.arena.alloc(Node, @max(items.len, try longEnough(place)));
        @memset(changed, .null);
        @memcpy(changed[0..items.len], items);
        changed[place] = if (place < items.len)
            try self.in(items[place], level + 1)
        else
            try self.made(level + 1);
        return changed;
    }

    /// What the steps after the first `level` need, around the new value.
    fn made(self: *const Change, level: usize) Error!Node {
        if (level == self.path.len) return self.new;
        const step = self.path[level].text;
        const inner = try self.made(level + 1);
        const index = json_function.indexOf(step) orelse {
            const pairs = try self.arena.dupe(Node.Pair, &.{.{ .key = step, .value = inner }});
            return .{ .object = pairs };
        };
        const items = try self.arena.alloc(Node, try longEnough(@max(index, 0)));
        @memset(items, .null);
        items[items.len - 1] = inner;
        return .{ .array = items };
    }

    /// The length of an array that has this place.
    fn longEnough(place: usize) Error!usize {
        if (place < gap_max) return place + 1;
        const text = "array size exceeds the maximum allowed ({d})";
        return reason.give(error.TypeError, "54000", text, .{gap_max});
    }
};

// ── Tests ──

const testing = std.testing;

test "a new value in a document" {
    const gpa = testing.allocator;
    const a: Value = .{ .text = "a" };
    const b: Value = .{ .text = "b" };
    const one: Value = .{ .integer = 1 };
    const cases = [_]struct { ?[]const u8, []const Value, []const u8 }{
        .{ "{\"a\": 1}", &.{a}, "{\"a\": 9}" },
        .{ "{\"a\": 1}", &.{b}, "{\"a\": 1, \"b\": 9}" },
        .{ "{}", &.{ a, one, b }, "{\"a\": [null, {\"b\": 9}]}" },
        .{ "[1, 2]", &.{.{ .integer = -1 }}, "[1, 9]" },
        .{ "[1]", &.{.{ .integer = 3 }}, "[1, null, null, 9]" },
        .{ null, &.{a}, "{\"a\": 9}" },
        .{ null, &.{one}, "[null, 9]" },
    };
    for (cases) |case| {
        const before, const steps, const expected = case;
        const document: Value = if (before) |text| .{ .jsonb = text } else .null_value;
        const changed = try set(gpa, document, steps, .{ .jsonb = "9" });
        defer changed.free(gpa);
        try testing.expectEqualStrings(expected, changed.jsonb);
        const read = try get(gpa, changed.jsonb, steps);
        defer read.free(gpa);
        try testing.expectEqualStrings("9", read.jsonb);
    }
}
