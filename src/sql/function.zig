//! The functions that take values and give one, by their names. A table has what the evaluator
//! needs to check the arguments of a call, so that the functions only get what they can take.

const std = @import("std");
const Allocator = std.mem.Allocator;

const array_function = @import("array_function.zig");
const cast = @import("cast.zig");
const extended = @import("extended.zig");
const json_function = @import("json_function.zig");
const json_path_function = @import("json_path_function.zig");
const mac_address = @import("mac_address.zig");
const math_function = @import("math_function.zig");
const network_function = @import("network_function.zig");
const range_function = @import("range_function.zig");
const pattern_list = @import("pattern_list.zig");
const point = @import("point.zig");
const regexp_function = @import("regexp_function.zig");
const search_function = @import("search_function.zig");
const spread_function = @import("spread_function.zig");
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
    /// A text search configuration with another name than those there are.
    UnknownSearchConfig,
    UnknownTimeZone,
};

/// What a function takes at one place. Other types are errors, as in PostgreSQL.
pub const Argument = enum {
    any,
    text,
    bytes,
    text_or_bytes,
    integer,
    /// What `substring` looks for: the place where it begins, or a regular expression.
    place_or_pattern,
    /// How many characters `substring` gives, or the escape character of a pattern.
    count_or_escape,
    /// INTEGER, NUMERIC or REAL.
    number,
    /// The same, but a text of the statement is a NUMERIC and not a REAL.
    decimal,
    /// A text of the statement is an array like the others of the call.
    array,
    /// What can be in the array of the call.
    element,
    /// DATE, TIMESTAMP or TIMESTAMPTZ.
    moment,
    /// The same, but a text of the statement is a TIMESTAMPTZ.
    moment_in_zone,
    /// The same, or TIME or INTERVAL.
    time,
    interval,
    /// The name of a time zone, or how far it is ahead of UTC.
    zone,
    /// What `to_char` shows: a time or a number.
    shown,
    boolean,
    /// JSON, or JSONB, or a text that holds one of them.
    json,
    jsonb,
    /// JSON that goes into another one. A text of a column would leave open whether it is a string.
    new_jsonb,
    /// A list of texts.
    texts,
    /// A list of numbers.
    reals,
    search_vector,
    search_query,
    /// The name of a text search configuration.
    search_config,
    /// What full-text search reads: a text, or JSON with texts in it.
    document,
    /// INET or CIDR.
    network,
    /// A range or a multirange.
    range,
    /// JSONPATH.
    path,
    /// BIT or BIT VARYING.
    bits,
    /// MACADDR or MACADDR8.
    address,
    point,

    /// The type that a text of the statement gets here: `round('2.5')`. Null if it stays a text.
    /// The arrays of the call have elements of the type `element`.
    pub fn typeOfText(self: Argument, element: ColumnType) ?cast.Target {
        const column_type: ColumnType = switch (self) {
            .any, .text, .text_or_bytes, .place_or_pattern, .count_or_escape => return null,
            .zone, .range, .search_config, .document => return null,
            .element => if (element == .untyped) return null else element,
            .bytes => .blob,
            .integer => .integer,
            .number => .real,
            .decimal => .numeric,
            .array => return .{ .column_type = .array, .modifier = .{ .element = element } },
            .moment, .time, .shown => .timestamp,
            .moment_in_zone => .timestamptz,
            .interval => .interval,
            .boolean => .boolean,
            .json => .json,
            .jsonb, .new_jsonb => .jsonb,
            .texts => return texts_target,
            .reals => return reals_target,
            .search_vector => .tsvector,
            .search_query => .tsquery,
            .network => .inet,
            .path => .jsonpath,
            .bits => return extended.Kind.bit.target(0),
            .address => return extended.Kind.macaddr8.target(0),
            .point => return extended.Kind.point.target(0),
        };
        return .{ .column_type = column_type };
    }

    /// The type that a value of the type `own` gets here if it can stand for one of another type.
    /// Null if it stays as it is.
    pub fn typeOfValue(self: Argument, given: ColumnType) ?cast.Target {
        const own = if (given == .citext) .text else given;
        const holds_json = own == .json or own == .jsonb or own == .text;
        return switch (self) {
            .json => if (holds_json and own != .json) .{ .column_type = .json } else null,
            .interval => if (own == .time) .{ .column_type = .interval } else null,
            .jsonb => if (holds_json and own != .jsonb) .{ .column_type = .jsonb } else null,
            .new_jsonb => if (own == .json) .{ .column_type = .jsonb } else null,
            .texts => if (own == .array or own == .text) texts_target else null,
            .reals => if (own == .array) reals_target else null,
            else => null,
        };
    }

    const texts_target: cast.Target = .{
        .column_type = .array,
        .modifier = .{ .element = .text },
    };
    const reals_target: cast.Target = .{
        .column_type = .array,
        .modifier = .{ .element = .real },
    };

    /// Whether a value of this type can stand here, once it has the type of `typeOfValue`.
    pub fn takes(self: Argument, given: ColumnType) bool {
        const own = if (given == .citext) .text else given;
        return switch (self) {
            .any, .element => true,
            .text, .search_config => own == .text,
            .bytes => own == .blob,
            .text_or_bytes => own == .text or own == .blob,
            .integer => own == .integer,
            .place_or_pattern, .count_or_escape => own == .integer or own == .text,
            .number, .decimal => own == .integer or own == .numeric or own == .real,
            .array, .texts, .reals => own == .array,
            .boolean => own == .boolean,
            .json => own == .json,
            .jsonb, .new_jsonb => own == .jsonb,
            .zone => own == .text or own == .interval,
            .moment, .moment_in_zone => switch (own) {
                .date, .timestamp, .timestamptz => true,
                else => false,
            },
            .time => switch (own) {
                .date, .timestamp, .timestamptz, .time, .interval => true,
                else => false,
            },
            .interval => own == .interval,
            .shown => switch (own) {
                .date, .timestamp, .timestamptz, .time, .interval => true,
                .integer, .numeric, .real => true,
                else => false,
            },
            .search_vector => own == .tsvector,
            .search_query => own == .tsquery,
            .document => own == .text or own == .json or own == .jsonb,
            .network => own == .inet or own == .cidr,
            .range => own == .range or own == .multirange,
            .path => own == .jsonpath,
            .bits, .address, .point => own == .extended,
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
    /// The forms of the function for other arguments. None of these has others.
    others: []const Function = &.{},

    /// What the argument with this index has to be, or null if there can be none.
    pub fn argument(self: Function, index: usize) ?Argument {
        if (index < self.arguments.len) return self.arguments[index];
        return if (self.is_variadic) self.arguments[self.arguments.len - 1] else null;
    }

    /// Whether one of its forms takes so many arguments.
    pub fn takesCount(self: Function, count: usize) bool {
        const is_enough = count >= self.required;
        if (is_enough and (count == 0 or self.argument(count - 1) != null)) return true;
        return for (self.others) |other| {
            if (other.takesCount(count)) break true;
        } else false;
    }

    /// The form for arguments of these types. NULL and a text of the statement are `untyped`, and
    /// can be anything. It is the first form if none takes the arguments.
    pub fn formFor(self: Function, types: []const ColumnType) Function {
        if (self.others.len == 0 or self.fits(types)) return self;
        return for (self.others) |other| {
            if (other.fits(types)) break other;
        } else self;
    }

    fn fits(self: Function, types: []const ColumnType) bool {
        if (types.len < self.required) return false;
        return for (types, 0..) |own, i| {
            const wanted = self.argument(i) orelse break false;
            const has_place = own == .untyped or wanted.takes(own) or
                wanted.typeOfValue(own) != null;
            if (!has_place) break false;
        } else true;
    }
};

pub const Entry = struct { []const u8, Function };

const functions = std.StaticStringMap(Function).initComptime(
    array_function.functions ++ json_function.functions ++ json_path_function.functions ++
        mac_address.functions ++ math_function.functions ++ network_function.functions ++
        pattern_list.functions ++ point.functions ++ range_function.functions ++
        regexp_function.functions ++ search_function.functions ++ spread_function.functions ++
        text_function.functions ++ time_function.functions,
);

pub fn find(name: []const u8) ?Function {
    var buffer: [32]u8 = undefined;
    if (name.len > buffer.len) return null;
    return functions.get(std.ascii.lowerString(&buffer, name));
}
