//! What a statement says of a call that no function takes, in the words of PostgreSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const cast_failure = @import("cast_failure.zig");
const executor = @import("executor.zig");
const reason = @import("reason.zig");
const rewrite = @import("rewrite.zig");

/// `function lower(integer) does not exist`
pub const NoFunction = struct {
    is_procedure: bool = false,
    name: []const u8,
    types: []const Target,

    pub fn format(self: NoFunction, writer: *Writer) Writer.Error!void {
        const kind = if (self.is_procedure) "procedure" else "function";
        try writer.print("{s} {s}(", .{ kind, self.name });
        for (self.types, 0..) |target, i| {
            if (i > 0) try writer.writeAll(", ");
            const name: cast_failure.TypeName = .{ .target = target };
            try writer.print("{f}", .{name});
        }
        try writer.writeAll(") does not exist");
    }

    pub fn hint(self: NoFunction) []const u8 {
        return if (self.is_procedure)
            "No procedure matches the given name and argument types. You might need to add " ++
                "explicit type casts."
        else
            "No function matches the given name and argument types. You might need to add " ++
                "explicit type casts.";
    }
};

/// Tells the session that no function with this name takes the values. Returns `err`. They can
/// have been converted already for a literal.
pub fn tell(
    err: anytype,
    gpa: Allocator,
    name: []const u8,
    operands: []const executor.Operand,
) @TypeOf(err) {
    const types = gpa.alloc(Target, operands.len) catch return err; // Then it says less.
    defer gpa.free(types);
    for (types, operands) |*to, *operand| {
        const has_type = if (operand.expr) |expr| switch (rewrite.bare(expr).*) {
            .string_literal, .null_literal => false,
            else => true,
        } else true;
        to.* = if (has_type) cast_failure.typeOf(operand.value) else .{ .column_type = .untyped };
    }
    return tellTypes(err, name, types);
}

pub fn tellTypes(err: anytype, name: []const u8, types: []const Target) @TypeOf(err) {
    const wrong: NoFunction = .{ .name = name, .types = types };
    const refused = reason.give(err, "42883", "{f}", .{wrong});
    reason.suggest("{s}", .{wrong.hint()});
    return refused;
}

/// As `tell`, with the expressions that have given the values.
pub fn tellOf(
    err: anytype,
    gpa: Allocator,
    name: []const u8,
    exprs: []const *const ast.Expr,
    values: []const executor.Value,
) @TypeOf(err) {
    const operands = gpa.alloc(executor.Operand, values.len) catch return err;
    defer gpa.free(operands);
    for (operands, exprs, values) |*operand, expr, value| {
        operand.* = .{ .value = value, .expr = expr };
    }
    return tell(err, gpa, name, operands);
}
