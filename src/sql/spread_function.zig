//! Calls of built-in functions with the word VARIADIC: `concat(VARIADIC ARRAY['a', 'b'])` is
//! `concat('a', 'b')`. The parser puts the word behind the name of the function, where nobody can
//! write it, and the function under that name takes the array apart.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const function_mod = @import("function.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const json_function = @import("json_function.zig");
const range_function = @import("range_function.zig");
const text_function = @import("text_function.zig");
const Value = @import("executor.zig").Value;

const word = " variadic";

const names = [_][]const u8{
    "concat",                 "concat_ws",          "format",                  "json_build_array",
    "json_build_object",      "json_extract_path",  "jsonb_build_array",       "jsonb_build_object",
    "json_extract_path_text", "jsonb_extract_path", "jsonb_extract_path_text", "int4multirange",
    "int8multirange",         "nummultirange",      "tsmultirange",            "tstzmultirange",
    "datemultirange",
};

pub const functions = blk: {
    @setEvalBranchQuota(20_000);
    var entries: [names.len]Entry = undefined;
    for (&entries, names) |*entry, name| entry.* = .{ name ++ word, spread(name, find(name)) };
    const found = entries;
    break :blk found;
};

/// The name of the function that does a call of `name` with VARIADIC, or null if it takes none.
pub fn nameOf(name: []const u8) ?[]const u8 {
    inline for (names) |own| if (std.ascii.eqlIgnoreCase(own, name)) return own ++ word;
    return null;
}

/// Whether the parser has put the word behind the name.
pub fn isOne(name: []const u8) bool {
    return std.mem.endsWith(u8, name, word);
}

/// The name in the statement.
pub fn writtenName(name: []const u8) []const u8 {
    return if (isOne(name)) name[0 .. name.len - word.len] else name;
}

fn find(comptime name: []const u8) Function {
    for (text_function.functions ++ json_function.functions ++ range_function.functions) |entry| {
        if (std.mem.eql(u8, entry[0], name)) return entry[1];
    }
    @compileError("no function " ++ name);
}

fn spread(comptime name: []const u8, comptime function: Function) Function {
    assert(function.is_variadic);
    const fixed_count = function.arguments.len - 1;
    // `format` can do without values: a template without places for them is all it needs.
    const needs_array = !std.mem.eql(u8, name, "format");
    const Spread = struct {
        fn call(gpa: Allocator, given: []const Value) Error!Value {
            assert(given.len == fixed_count + 1);
            const array = given[fixed_count];
            if (array == .null_value and needs_array) return .null_value;
            var values: std.ArrayList(Value) = .empty;
            defer values.deinit(gpa);
            try values.appendSlice(gpa, given[0..fixed_count]);
            if (array != .null_value) try appendElements(gpa, &values, array);
            if (!function.takes_null) {
                for (values.items) |value| if (value == .null_value) return .null_value;
            }
            return function.call(gpa, values.items);
        }
    };
    return .{
        .arguments = function.arguments[0..fixed_count] ++ [_]Argument{.array},
        .required = fixed_count + 1,
        .takes_null = true,
        .call = Spread.call,
    };
}

/// The elements belong to the array. One with more dimensions is read like a text.
fn appendElements(gpa: Allocator, values: *std.ArrayList(Value), array: Value) Error!void {
    for (array.array) |element| {
        if (element == .array) try appendElements(gpa, values, element) else {
            try values.append(gpa, element);
        }
    }
}
