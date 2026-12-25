//! The functions that take values and give one, by their names. A table has what the evaluator
//! needs to check the arguments of a call, so that the functions only get what they can take.

const std = @import("std");
const Allocator = std.mem.Allocator;

const array_function = @import("array_function.zig");
const cast = @import("cast.zig");
const math_function = @import("math_function.zig");
const regexp_function = @import("regexp_function.zig");
const text_function = @import("text_function.zig");
const time_function = @import("time_function.zig");
const Value = @import("executor.zig").Value;
const ColumnType = @FieldType(cast.Target, "column_type");

pub const Error = @import("arithmetic.zig").Error || error{
    /// The function has no value there, such as the logarithm of 0.
    InvalidArgument,
    /// Not a regular expression.
    InvalidPattern,
    UnsupportedPattern,
};

/// What a function takes at one place. Other types are errors, as in PostgreSQL.
pub const Argument = enum {
    any,
    text,
    bytes,
    text_or_bytes,
    integer,
    /// INTEGER, NUMERIC or REAL.
    number,
    /// The same, but a text of the statement is a NUMERIC and not a REAL.
    decimal,
    /// A text of the statement is an array like the others of the call.
    array,
    /// What can be in the array of the call.
    element,
    /// DATE or TIMESTAMP.
    moment,
    /// The same, or TIME or INTERVAL.
    time,
    /// What `to_char` shows: a time or a number.
    shown,

    /// The type that a text of the statement gets here: `round('2.5')`. Null if it stays a text.
    /// The arrays of the call have elements of the type `element`.
    pub fn typeOfText(self: Argument, element: ColumnType) ?cast.Target {
        const column_type: ColumnType = switch (self) {
            .any, .text, .text_or_bytes => return null,
            .element => if (element == .untyped) return null else element,
            .bytes => .blob,
            .integer => .integer,
            .number => .real,
            .decimal => .numeric,
            .array => return .{ .column_type = .array, .modifier = .{ .element = element } },
            .moment, .time, .shown => .timestamp,
        };
        return .{ .column_type = column_type };
    }

    pub fn takes(self: Argument, value: Value) bool {
        return switch (self) {
            .any, .element => true,
            .text => value == .text,
            .bytes => value == .blob,
            .text_or_bytes => value == .text or value == .blob,
            .integer => value == .integer,
            .number, .decimal => value == .integer or value == .numeric or value == .real,
            .array => value == .array,
            .moment => value == .date or value == .timestamp,
            .time => switch (value) {
                .date, .timestamp, .time, .interval => true,
                else => false,
            },
            .shown => switch (value) {
                .date, .timestamp, .time, .interval, .integer, .numeric, .real => true,
                else => false,
            },
        };
    }
};

pub const Function = struct {
    arguments: []const Argument,
    /// The arguments after so many can be left out.
    required: usize,
    /// The last argument can come again and again.
    is_variadic: bool = false,
    /// If not, a NULL as an argument makes the result NULL.
    takes_null: bool = false,
    /// Gets as many values as the statement has arguments. The caller owns the result.
    call: *const fn (Allocator, []const Value) Error!Value,

    /// What the argument with this index has to be, or null if there can be none.
    pub fn argument(self: Function, index: usize) ?Argument {
        if (index < self.arguments.len) return self.arguments[index];
        return if (self.is_variadic) self.arguments[self.arguments.len - 1] else null;
    }
};

pub const Entry = struct { []const u8, Function };

const functions = std.StaticStringMap(Function).initComptime(
    array_function.functions ++ math_function.functions ++ regexp_function.functions ++
        text_function.functions ++ time_function.functions,
);

pub fn find(name: []const u8) ?Function {
    var buffer: [32]u8 = undefined;
    if (name.len > buffer.len) return null;
    return functions.get(std.ascii.lowerString(&buffer, name));
}
