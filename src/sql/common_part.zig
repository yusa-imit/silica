//! Finds conditions that hold on every side of an OR.
//!
//! `(a.id = b.id AND a.x = 1) OR (a.id = b.id AND b.y = 2)` is true for no pair without the
//! equality. So it is `a.id = b.id AND (a.x = 1 OR b.y = 2)`, whose equality can be the condition
//! of a join, or find rows in an index. Without it, a join would decide the OR for every pair.
//!
//! `(a.x = 1 AND b.y = 2) OR (a.x = 3 AND b.y = 4)` has no part on both sides, but it tells
//! something about the rows of each table: `a.x = 1 OR a.x = 3` for those of `a`.
//!
//! AND and OR of true, false and unknown are a distributive lattice, so all this holds with NULL.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const push_down = @import("push_down.zig");
const Parts = push_down.Parts;
const rewrite = @import("rewrite.zig");

pub fn isOr(expr: *const Expr) bool {
    return expr.* == .binary_op and expr.binary_op.op == .@"or";
}

/// The same condition with what all sides of the OR have in front of it. Null if there is nothing.
/// Only parts that cannot fail go there, since they are decided before the others then.
pub fn takeOut(arena: Allocator, condition: *const Expr) Allocator.Error!?*const Expr {
    assert(isOr(condition));
    const sides = try sidesOf(arena, condition);
    const lists = try arena.alloc(Parts, sides.len);
    var common: Parts = .empty;
    for (lists, sides, 0..) |*list, side, i| {
        list.* = .empty;
        try push_down.splitParts(arena, side, list);
        if (i == 0) {
            for (list.items) |part| if (push_down.isSafe(part)) try common.append(arena, part);
        } else keepThoseIn(&common, list.items);
        // An OR of thousands of sides has nothing in common after the second one, most often.
        if (common.items.len == 0) return null;
    }
    const all = try allOf(arena, common.items);
    var rest: ?*const Expr = null;
    for (lists) |list| {
        var own: Parts = .empty;
        for (list.items) |part| if (!isIn(part, common.items)) try own.append(arena, part);
        // This side is true for all rows that the common parts are true for.
        if (own.items.len == 0) return all;
        rest = try join(arena, rest, .@"or", try allOf(arena, own.items));
    }
    return try join(arena, all, .@"and", rest.?);
}

/// What the OR says about the rows that `chosen` stands for: `chosen.has(part)` tells whether a
/// part reads only those. Null if a side says nothing about them.
pub fn about(
    arena: Allocator,
    condition: *const Expr,
    chosen: anytype,
) Allocator.Error!?*const Expr {
    assert(isOr(condition));
    var whole: ?*const Expr = null;
    for (try sidesOf(arena, condition)) |side| {
        var parts: Parts = .empty;
        try push_down.splitParts(arena, side, &parts);
        var own: Parts = .empty;
        for (parts.items) |part| if (try chosen.has(part)) try own.append(arena, part);
        if (own.items.len == 0) return null;
        whole = try join(arena, whole, .@"or", try allOf(arena, own.items));
    }
    return whole;
}

/// The conditions of which one has to be true, in their order.
fn sidesOf(arena: Allocator, condition: *const Expr) Allocator.Error![]const *const Expr {
    // `a OR b OR c` is a tree that is deep on its left side. The last one is found first.
    var sides: Parts = .empty;
    var waiting: Parts = .empty;
    try waiting.append(arena, condition);
    while (waiting.pop()) |next| {
        const expr = rewrite.bare(next);
        if (isOr(expr)) {
            try waiting.append(arena, expr.binary_op.left);
            try waiting.append(arena, expr.binary_op.right);
        } else try sides.append(arena, expr);
    }
    std.mem.reverse(*const Expr, sides.items);
    return sides.items;
}

fn keepThoseIn(common: *Parts, parts: []const *const Expr) void {
    var kept: usize = 0;
    for (common.items) |part| {
        if (!isIn(part, parts)) continue;
        common.items[kept] = part;
        kept += 1;
    }
    common.shrinkRetainingCapacity(kept);
}

fn isIn(part: *const Expr, parts: []const *const Expr) bool {
    return for (parts) |other| {
        if ((rewrite.WithoutParentheses{}).same(part, other)) break true;
    } else false;
}

fn allOf(arena: Allocator, parts: []const *const Expr) Allocator.Error!*const Expr {
    assert(parts.len > 0);
    var whole: ?*const Expr = null;
    for (parts) |part| whole = try join(arena, whole, .@"and", part);
    return whole.?;
}

fn join(
    arena: Allocator,
    left: ?*const Expr,
    op: ast.BinaryOp,
    right: *const Expr,
) Allocator.Error!*const Expr {
    const first = left orelse return right;
    const expr = try arena.create(Expr);
    expr.* = .{ .binary_op = .{ .left = first, .op = op, .right = right } };
    return expr;
}
