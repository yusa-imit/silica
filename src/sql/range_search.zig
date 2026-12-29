//! Which entries of a GiST index over ranges have the rows that a condition wants, such as
//! `room = 7 AND during && '[2024-03-01,2024-03-02)'`. See `range_entries.zig` for the entries.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const EngineError = @import("engine.zig").EngineError;
const range_entries = @import("range_entries.zig");
const Wanted = range_entries.Wanted;
const range_function = @import("range_function.zig");
const range_mod = @import("range.zig");
const Relation = range_mod.Relation;
const rewrite = @import("rewrite.zig");
const table_index = @import("table_index.zig");
const Span = table_index.Span;
const Value = @import("executor.zig").Value;

/// What a part of a condition says about the column with the ranges.
pub const Found = struct { wanted: Wanted, given: Value };

/// How the ranges of a column have to lie to the value of the expression. Null if an index does
/// not help with it. `is` tells whether an expression is the column.
pub fn read(part: *const Expr, context: anytype) ?struct { Wanted, *const Expr } {
    const expr = rewrite.bare(part);
    const sign, const left, const right = switch (expr.*) {
        .binary_op => |operation| .{
            range_function.signOf(operation.op) orelse return null,
            operation.left,
            operation.right,
        },
        .function_call => |call| .{
            range_function.signOfFunction(call.name) orelse return null,
            if (call.args.len == 2) call.args[0] else return null,
            call.args[1],
        },
        else => return null,
    };
    const is_left = context.is(left);
    if (!is_left and !context.is(right)) return null;
    const other = if (is_left) right else left;
    if (std.mem.eql(u8, sign, "=")) return .{ .equal, other };
    const relation = range_function.relationOf(sign) orelse return null;
    const own = if (is_left) relation else mirrored(relation) orelse return null;
    return .{ .{ .relation = own }, other };
}

/// What `b` is to `a` if `a` is this to `b`. PostgreSQL has no other side for the last two.
fn mirrored(relation: Relation) ?Relation {
    return switch (relation) {
        .overlaps, .touches => relation,
        .contains => .is_contained,
        .is_contained => .contains,
        .is_before => .is_after,
        .is_after => .is_before,
        .ends_not_after, .begins_not_before => null,
    };
}

/// The entries behind each group of the ranges that are wanted. Null if they are all.
pub fn spansOf(
    arena: Allocator,
    groups: []const []const u8,
    found: Found,
) EngineError!?[]Span {
    // NULL has nothing to do with any range.
    if (found.given == .null_value) return &.{};
    var spans: std.ArrayList(Span) = .empty;
    for (groups) |group| {
        const wanted, const given = .{ found.wanted, found.given };
        if (!try range_entries.addSpans(arena, &spans, group, wanted, given)) return null;
    }
    return table_index.joinSpans(spans.items);
}
