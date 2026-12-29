//! The functions of the extension `citext`, which look for one CITEXT in another one whatever the
//! case of their letters is. Each of them is made of those for texts, as in PostgreSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;

const Kind = enum {
    /// The last argument, which can be missing, has the options of a regular expression.
    pattern,
    replacing_pattern,
    place,
    replacing,
    part,
    letters,
};

const functions = std.StaticStringMapWithEql(Kind, std.ascii.eqlIgnoreCase).initComptime(.{
    .{ "regexp_match", .pattern },
    .{ "regexp_matches", .pattern },
    .{ "regexp_split_to_array", .pattern },
    .{ "regexp_split_to_table", .pattern },
    .{ "regexp_replace", .replacing_pattern },
    .{ "strpos", .place },
    .{ "replace", .replacing },
    .{ "split_part", .part },
    .{ "translate", .letters },
});

/// Whether there is such a function for so many arguments.
pub fn has(name: []const u8, count: usize) bool {
    return switch (functions.get(name) orelse return false) {
        .pattern => count == 2 or count == 3,
        .replacing_pattern => count == 3 or count == 4,
        .place => count == 2,
        .replacing, .part, .letters => count == 3,
    };
}

/// What the call of such a function, or of the operator `~`, stands for.
pub fn standFor(arena: Allocator, call: *const Expr) Allocator.Error!*const Expr {
    const own = call.function_call;
    if (own.is_operator) return withOption(arena, call, 2);
    assert(has(own.name, own.args.len));
    const args = own.args;
    switch (functions.get(own.name).?) {
        .pattern => return withOption(arena, call, 2),
        .replacing_pattern => return withOption(arena, call, 3),
        .place => return callOf(arena, own.name, &.{
            try callOf(arena, "lower", args[0..1]),
            try callOf(arena, "lower", args[1..2]),
        }),
        .replacing => return callOf(arena, "regexp_replace", &.{
            args[0], try literally(arena, args[1]), args[2], try textOf(arena, "gi"),
        }),
        .part => {
            const parts = try callOf(arena, "regexp_split_to_array", &.{
                args[0], try literally(arena, args[1]), try textOf(arena, "i"),
            });
            const places = try arena.dupe(ast.ArrayPlace, &.{.{ .last = args[2] }});
            return create(arena, .{ .array_subscript = .{ .array = parts, .places = places } });
        },
        .letters => {
            const small = try callOf(arena, "lower", args[1..2]);
            const capital = try callOf(arena, "upper", args[1..2]);
            const first = try callOf(arena, own.name, &.{ args[0], small, args[2] });
            return callOf(arena, own.name, &.{ first, capital, args[2] });
        },
    }
}

/// The call with the option `i`, unless its options have a `c`.
fn withOption(arena: Allocator, call: *const Expr, place: usize) Allocator.Error!*const Expr {
    const args = call.function_call.args;
    const option = try textOf(arena, "i");
    const options = if (args.len <= place) option else options: {
        const given = args[place];
        const looked_for = try textOf(arena, "c");
        const found = try callOf(arena, "strpos", &.{ given, looked_for });
        const zero = try create(arena, .{ .integer_literal = 0 });
        const has_none = try create(arena, .{
            .binary_op = .{ .op = .equal, .left = found, .right = zero },
        });
        const both = try create(arena, .{
            .binary_op = .{ .op = .concat, .left = given, .right = option },
        });
        const whens = try arena.alloc(std.meta.Child(@FieldType(
            @FieldType(Expr, "case_expr"),
            "when_clauses",
        )), 1);
        whens[0] = .{ .condition = has_none, .result = both };
        break :options try create(arena, .{
            .case_expr = .{ .operand = null, .when_clauses = whens, .else_expr = given },
        });
    };
    const copy = try arena.create(Expr);
    copy.* = call.*;
    copy.function_call.args = try std.mem.concat(arena, *const Expr, &.{
        args[0..place], &.{options},
    });
    return copy;
}

/// The regular expression that finds a text as it is.
fn literally(arena: Allocator, text: *const Expr) Allocator.Error!*const Expr {
    return callOf(arena, "regexp_replace", &.{
        text,
        try textOf(arena, "([^a-zA-Z_0-9])"),
        try textOf(arena, "\\\\\\1"),
        try textOf(arena, "g"),
    });
}

fn textOf(arena: Allocator, text: []const u8) Allocator.Error!*const Expr {
    return create(arena, .{ .string_literal = text });
}

fn callOf(
    arena: Allocator,
    name: []const u8,
    args: []const *const Expr,
) Allocator.Error!*const Expr {
    const own = try arena.dupe(*const Expr, args);
    return create(arena, .{ .function_call = .{ .name = name, .args = own } });
}

fn create(arena: Allocator, expr: Expr) Allocator.Error!*const Expr {
    const result = try arena.create(Expr);
    result.* = expr;
    return result;
}
