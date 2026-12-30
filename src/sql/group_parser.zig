//! What stands behind GROUP BY.
//!
//! Each item with a comma behind it is a list of sets of keys: `a` has one set, and `ROLLUP (a, b)`
//! has three. The sets of the whole clause are all combinations of one set of each item, so
//! `a, ROLLUP (b)` groups by `a, b` and by `a`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const rewrite = @import("rewrite.zig");

const Set = []const *const Expr;

/// As in PostgreSQL.
const sets_max = 4096;
const cube_items_max = 12;

pub const Groups = struct {
    /// The keys of a clause with nothing but keys.
    keys: Set = &.{},
    sets: ?[]const Set = null,
};

pub fn parse(parser: *Parser) Error!Groups {
    const arena = parser.arena.allocator();
    const start = parser.peek();
    const is_distinct = parser.match(.kw_distinct);
    if (!is_distinct) _ = parser.match(.kw_all);
    var keys: std.ArrayList(*const Expr) = .empty;
    var sets: []const Set = &.{&.{}};
    var has_sets = false;
    while (true) {
        const item = try parseItem(parser);
        has_sets = has_sets or item.is_list;
        if (!has_sets) try keys.appendSlice(arena, item.sets[0]);
        if (sets.len * item.sets.len > sets_max) {
            const text = "too many grouping sets present (maximum {d})";
            return parser.refuse(start, "54001", text, .{sets_max});
        }
        sets = try combine(arena, sets, item.sets);
        if (!parser.match(.comma)) break;
    }
    if (!has_sets) return .{ .keys = keys.items };
    return .{ .sets = if (is_distinct) try withoutDoubles(arena, sets) else sets };
}

/// All combinations of a set on the left and one on the right.
fn combine(arena: Allocator, left: []const Set, right: []const Set) Error![]const Set {
    if (left.len == 1 and left[0].len == 0) return right;
    const sets = try arena.alloc(Set, left.len * right.len);
    for (left, 0..) |a, i| for (right, 0..) |b, j| {
        sets[i * right.len + j] = try std.mem.concat(arena, *const Expr, &.{ a, b });
    };
    return sets;
}

const Item = struct {
    sets: []const Set,
    /// It is no list of keys only.
    is_list: bool,
};

fn parseItem(parser: *Parser) Error!Item {
    const arena = parser.arena.allocator();
    try parser.enter();
    defer parser.depth -= 1;
    if (parser.match(.kw_grouping)) {
        _ = try parser.expect(.kw_sets);
        _ = try parser.expect(.left_paren);
        var sets: std.ArrayList(Set) = .empty;
        while (true) {
            const start = parser.peek();
            const item = try parseItem(parser);
            if (sets.items.len + item.sets.len > sets_max) {
                const text = "too many grouping sets present (maximum {d})";
                return parser.refuse(start, "54001", text, .{sets_max});
            }
            try sets.appendSlice(arena, item.sets);
            if (!parser.match(.comma)) break;
        }
        _ = try parser.expect(.right_paren);
        return .{ .sets = sets.items, .is_list = true };
    }
    const start = parser.peek();
    if (parser.match(.kw_rollup)) return rollup(arena, try parseParts(parser));
    if (parser.match(.kw_cube)) {
        const parts = try parseParts(parser);
        if (parts.len <= cube_items_max) return cube(arena, parts);
        const text = "CUBE is limited to {d} elements";
        return parser.refuse(start, "54011", text, .{cube_items_max});
    }
    if (parser.checkAhead(.right_paren, 1) and parser.match(.left_paren)) {
        _ = parser.advance();
        return .{ .sets = &.{&.{}}, .is_list = true };
    }
    const sets = try arena.create(Set);
    sets.* = try parseKeys(parser);
    return .{ .sets = sets[0..1], .is_list = false };
}

/// The items of ROLLUP and CUBE. Those in parentheses belong together: `ROLLUP ((a, b), c)`.
fn parseParts(parser: *Parser) Error![]const Set {
    var parts: std.ArrayList(Set) = .empty;
    _ = try parser.expect(.left_paren);
    while (true) {
        try parts.append(parser.arena.allocator(), try parseKeys(parser));
        if (!parser.match(.comma)) break;
    }
    _ = try parser.expect(.right_paren);
    return parts.items;
}

/// An expression, or several ones in parentheses. `ROW (a, b)` is one value.
fn parseKeys(parser: *Parser) Error!Set {
    const is_open = parser.check(.left_paren);
    const expr = try parser.parseExpr(0);
    const inner = rewrite.bare(expr);
    if (is_open and inner.* == .row_constructor) return inner.row_constructor;
    return parser.arena.allocator().dupe(*const Expr, &.{expr});
}

fn rollup(arena: Allocator, parts: []const Set) Error!Item {
    const sets = try arena.alloc(Set, parts.len + 1);
    for (sets, 0..) |*set, left_out| {
        set.* = try std.mem.concat(arena, *const Expr, parts[0 .. parts.len - left_out]);
    }
    return .{ .sets = sets, .is_list = true };
}

fn cube(arena: Allocator, parts: []const Set) Error!Item {
    const count = @as(usize, 1) << @intCast(parts.len);
    const sets = try arena.alloc(Set, count);
    for (sets, 0..) |*set, i| {
        var keys: std.ArrayList(*const Expr) = .empty;
        for (parts, 0..) |part, place| {
            // The first set has all of them, and the last one none.
            if ((count - 1 - i) >> @intCast(place) & 1 == 1) try keys.appendSlice(arena, part);
        }
        set.* = keys.items;
    }
    return .{ .sets = sets, .is_list = true };
}

/// The sets of GROUP BY DISTINCT. The order of the keys in a set makes no difference.
fn withoutDoubles(arena: Allocator, sets: []const Set) Error![]const Set {
    var kept: std.ArrayList(Set) = .empty;
    for (sets) |set| {
        const is_known = for (kept.items) |other| {
            if (holdsAll(other, set) and holdsAll(set, other)) break true;
        } else false;
        if (!is_known) try kept.append(arena, set);
    }
    return kept.items;
}

fn holdsAll(set: Set, keys: Set) bool {
    const written: rewrite.AsWritten = .{};
    return for (keys) |key| {
        const is_there = for (set) |own| {
            if (written.same(rewrite.bare(own), rewrite.bare(key))) break true;
        } else false;
        if (!is_there) break false;
    } else true;
}
