//! `text LIKE ANY (ARRAY['a%', 'b%'])` and `text !~ ALL (patterns)`: a text and each pattern of a
//! list, for the operators that are functions here. Each of them has a function for ANY and one for
//! ALL, whose name no statement can write.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Entry = function_mod.Entry;
const Error = function_mod.Error;
const function_mod = @import("function.zig");
const Function = function_mod.Function;
const pattern_mod = @import("pattern.zig");
const regexp_function = @import("regexp_function.zig");
const Value = @import("executor.zig").Value;

pub const Sign = enum {
    @"~~",
    @"!~~",
    @"~~*",
    @"!~~*",
    @"~",
    @"!~",
    @"~*",
    @"!~*",

    pub fn isNegated(self: Sign) bool {
        return @tagName(self)[0] == '!';
    }

    pub fn ignoresCase(self: Sign) bool {
        return std.mem.endsWith(u8, @tagName(self), "*");
    }

    pub fn isLike(self: Sign) bool {
        return std.mem.find(u8, @tagName(self), "~~") != null;
    }

    /// The operator that `LIKE`, `NOT ILIKE` and so on stand for.
    pub fn ofLike(ignores_case: bool, is_negated: bool) Sign {
        if (ignores_case) return if (is_negated) .@"!~~*" else .@"~~*";
        return if (is_negated) .@"!~~" else .@"~~";
    }
};

pub const Quantifier = enum { any, all };

pub fn nameOf(sign: Sign, quantifier: Quantifier) []const u8 {
    return switch (sign) {
        inline else => |own| switch (quantifier) {
            inline else => |which| @tagName(own) ++ " " ++ @tagName(which),
        },
    };
}

/// What a call stands for, or null if it is one of another function.
pub fn ofFunction(name: []const u8) ?struct { Sign, Quantifier } {
    const sign, const quantifier = std.mem.cutScalar(u8, name, ' ') orelse return null;
    return .{
        std.meta.stringToEnum(Sign, sign) orelse return null,
        std.meta.stringToEnum(Quantifier, quantifier) orelse return null,
    };
}

pub const functions = functions: {
    const signs = std.enums.values(Sign);
    var entries: [signs.len * 2]Entry = undefined; // SAFETY: the loop writes each of them.
    for (signs, 0..) |sign, i| {
        for (std.enums.values(Quantifier), 0..) |quantifier, j| {
            entries[i * 2 + j] = .{ nameOf(sign, quantifier), .{
                .arguments = &.{ .any, .texts },
                .required = 2,
                .takes_null = true,
                .call = Matching(sign, quantifier).call,
            } };
        }
    }
    break :functions entries;
};

fn Matching(comptime sign: Sign, comptime quantifier: Quantifier) type {
    return struct {
        fn call(gpa: Allocator, arguments: []const Value) Error!Value {
            const text, const patterns = .{ arguments[0], arguments[1] };
            if (patterns == .null_value) return .null_value;
            if (text == .null_value and patterns.array.len > 0) return .null_value;
            const has_met_null, const is_decided = try lookAt(gpa, text, patterns.array);
            if (is_decided) return .{ .boolean = quantifier == .any };
            return if (has_met_null) .null_value else .{ .boolean = quantifier == .all };
        }

        /// Whether there is a NULL in the list, and whether an element before the end has given the
        /// answer: a match for ANY, and none for ALL.
        fn lookAt(
            gpa: Allocator,
            text: Value,
            patterns: []const Value,
        ) Error!struct { bool, bool } {
            var has_met_null = false;
            for (patterns) |pattern| {
                if (pattern == .array) {
                    const has_null, const is_decided = try lookAt(gpa, text, pattern.array);
                    if (is_decided) return .{ has_met_null, true };
                    has_met_null = has_met_null or has_null;
                    continue;
                }
                if (pattern == .null_value) {
                    has_met_null = true;
                    continue;
                }
                const is_match = try fits(gpa, text, pattern.text) != sign.isNegated();
                if (is_match == (quantifier == .any)) return .{ has_met_null, true };
            }
            return .{ has_met_null, false };
        }

        fn fits(gpa: Allocator, text: Value, pattern: []const u8) Error!bool {
            const ignores_case = sign.ignoresCase() or text == .citext;
            const own = switch (text) {
                .text, .citext => |own| own,
                else => return error.TypeError,
            };
            if (sign.isLike()) {
                return pattern_mod.isLike(own, pattern, .{ .ignore_case = ignores_case });
            }
            return regexp_function.fits(gpa, own, pattern, ignores_case);
        }
    };
}
