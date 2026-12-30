//! The functions and operators of JSON and JSONB. The ones for JSONB read and give the text that
//! `json.normalized` makes, so that equal documents are equal values.
//!
//! Reference: https://www.postgresql.org/docs/16/functions-json.html and jsonfuncs.c.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const function = @import("function.zig");
const extended = @import("extended.zig");
const hstore = @import("hstore.zig");
const json = @import("json.zig");
const Entry = function.Entry;
pub const Error = function.Error;
const Node = json.Node;
const executor = @import("executor.zig");
const json_path_function = @import("json_path_function.zig");
const reason = @import("reason.zig");
const Record = @import("record.zig").Record;
const text_style = @import("text_style.zig");
const Value = executor.Value;

pub const functions = [_]Entry{
    .{ "array_to_json", .{
        .arguments = &.{ .array, .boolean },
        .required = 1,
        .call = Built(oneArray, .json).call,
    } },
    .{ "json_array_length", .{ .arguments = &.{.json}, .required = 1, .call = arrayLength } },
    .{ "json_build_array", builder(buildArray, .json) },
    .{ "json_build_array rows strict", arrayOfRows(.json) },
    .{ "json_build_array strict", builder(buildArrayStrict, .json) },
    .{ "json_build_object", builder(buildObject(.json, .{}), .json) },
    .{ "json_build_object strict", builder(buildObject(.json, .{ .is_strict = true }), .json) },
    .{ "json_build_object unique", builder(buildObject(.json, .{ .is_unique = true }), .json) },
    .{
        "json_build_object unique strict",
        builder(buildObject(.json, .{ .is_strict = true, .is_unique = true }), .json),
    },
    .{ "json_exists", .{
        .arguments = &.{ .jsonb, .text },
        .required = 2,
        .takes_null = true,
        .call = pathExists,
    } },
    .{ "json_extract_path", extractor(.json, extractPath) },
    .{ "json_extract_path_text", extractor(.json, extractPathText) },
    .{ "json_insert", inserter(insertPath) },
    .{ "json_key_exists", .{ .arguments = &.{ .jsonb, .text }, .required = 2, .call = keyExists } },
    .{ "json_object", .{
        .arguments = &.{ .texts, .texts },
        .required = 1,
        .call = Built(objectOfTexts, .json).call,
    } },
    .{ "json_object_keys", .{ .arguments = &.{.json}, .required = 1, .call = objectKeys } },
    .{ "json_pretty", .{ .arguments = &.{.jsonb}, .required = 1, .call = pretty } },
    .{ "json_query", .{ .arguments = &.{ .jsonb, .text }, .required = 2, .call = pathQuery } },
    .{ "json_set", inserter(setPath) },
    .{ "json_strip_nulls", .{ .arguments = &.{.json}, .required = 1, .call = stripNulls } },
    .{ "json_typeof", .{ .arguments = &.{.json}, .required = 1, .call = typeName } },
    .{ "json_value", .{ .arguments = &.{ .jsonb, .text }, .required = 2, .call = pathValue } },
    .{ "jsonb_array_length", .{ .arguments = &.{.jsonb}, .required = 1, .call = arrayLength } },
    .{ "jsonb_build_array", builder(buildArray, .jsonb) },
    .{ "jsonb_build_array rows strict", arrayOfRows(.jsonb) },
    .{ "jsonb_build_array strict", builder(buildArrayStrict, .jsonb) },
    .{ "jsonb_build_object", builder(buildObject(.jsonb, .{}), .jsonb) },
    .{ "jsonb_build_object strict", builder(buildObject(.jsonb, .{ .is_strict = true }), .jsonb) },
    .{ "jsonb_build_object unique", builder(buildObject(.jsonb, .{ .is_unique = true }), .jsonb) },
    .{
        "jsonb_build_object unique strict",
        builder(buildObject(.jsonb, .{ .is_strict = true, .is_unique = true }), .jsonb),
    },
    .{ "jsonb_exists", .{ .arguments = &.{ .jsonb, .text }, .required = 2, .call = keyExists } },
    .{ "jsonb_extract_path", extractor(.jsonb, extractPath) },
    .{ "jsonb_extract_path_text", extractor(.jsonb, extractPathText) },
    .{ "jsonb_insert", inserter(insertPath) },
    .{ "jsonb_object", .{
        .arguments = &.{ .texts, .texts },
        .required = 1,
        .call = Built(objectOfTexts, .jsonb).call,
    } },
    .{ "jsonb_object_keys", .{ .arguments = &.{.jsonb}, .required = 1, .call = objectKeys } },
    .{ "jsonb_pretty", .{ .arguments = &.{.jsonb}, .required = 1, .call = pretty } },
    .{ "jsonb_set", inserter(setPath) },
    .{ "jsonb_set_lax", .{
        .arguments = &.{ .jsonb, .texts, .new_jsonb, .boolean, .text },
        .required = 3,
        .takes_null = true,
        .call = setPathLax,
    } },
    .{ "jsonb_strip_nulls", .{ .arguments = &.{.jsonb}, .required = 1, .call = stripNulls } },
    .{ "jsonb_typeof", .{ .arguments = &.{.jsonb}, .required = 1, .call = typeName } },
    .{ "row_to_json", rowMaker(.json) },
    .{ "row_to_jsonb", rowMaker(.jsonb) },
    .{ "to_json", .{
        .arguments = &.{.any},
        .required = 1,
        .call = Built(oneValue, .json).call,
    } },
    .{ "to_jsonb", .{
        .arguments = &.{.any},
        .required = 1,
        .call = Built(oneValue, .jsonb).call,
    } },
};

const Kind = enum { json, jsonb };

fn rowMaker(comptime kind: Kind) function.Function {
    return .{
        .arguments = &.{ .any, .boolean },
        .required = 1,
        .call = Built(oneRow, kind).call,
    };
}

fn builder(comptime write: WriteFn, comptime kind: Kind) function.Function {
    return .{
        .arguments = &.{.any},
        .required = 0,
        .is_variadic = true,
        .takes_null = true,
        .call = Built(write, kind).call,
    };
}

fn extractor(
    comptime document: function.Argument,
    comptime call: *const fn (Allocator, []const Value) Error!Value,
) function.Function {
    return .{
        .arguments = &.{ document, .text },
        .required = 1,
        .is_variadic = true,
        .call = call,
    };
}

fn inserter(
    comptime call: *const fn (Allocator, []const Value) Error!Value,
) function.Function {
    return .{
        .arguments = &.{ .jsonb, .texts, .new_jsonb, .boolean },
        .required = 3,
        .call = call,
    };
}

// ── Values and documents ──

/// The text of a JSON value, or a text that holds one. It belongs to the value.
pub fn documentOf(value: Value) Error![]const u8 {
    switch (value) {
        .json, .jsonb => |text| return text,
        .text => |text| {
            try json.check(text);
            return text;
        },
        else => return error.TypeError,
    }
}

/// A part of a document as a value of the same type.
fn partOf(gpa: Allocator, document: Value, part: ?[]const u8) Error!Value {
    const text = try gpa.dupe(u8, part orelse return .null_value);
    return if (document == .jsonb) .{ .jsonb = text } else .{ .json = text };
}

/// A part of a document as text: a string without its quotes, and NULL for null.
pub fn textOf(gpa: Allocator, part: ?[]const u8) Error!Value {
    const text = part orelse return .null_value;
    return switch (json.kindOf(text)) {
        .null => .null_value,
        .string => .{ .text = try json.stringBytes(gpa, text) },
        else => .{ .text = try gpa.dupe(u8, text) },
    };
}

/// A day or a time of a day for JSON. The settings of the session do not count there, and the
/// minutes of the zone are always there: `2024-01-31 10:00:00+00:00`.
fn formatMoment(gpa: Allocator, value: Value) Error![]u8 {
    const fixed: text_style.Fixed = .begin();
    defer fixed.end();
    if (value != .timestamptz) return cast.format(gpa, value);
    return cast.formatInstant(gpa, value.timestamptz, .with_minutes);
}

/// Writes a value of any type as JSON. A TEXT is a string there, also if it holds JSON.
pub fn writeValue(gpa: Allocator, writer: *Writer, value: Value) (Writer.Error || Error)!void {
    switch (value) {
        .null_value => return writer.writeAll("null"),
        .json, .jsonb => |text| return writer.writeAll(text),
        .text, .citext => |text| return json.writeString(writer, text),
        .array => |elements| {
            try writer.writeByte('[');
            for (elements, 0..) |element, i| {
                if (i > 0) try writer.writeByte(',');
                try writeValue(gpa, writer, element);
            }
            return writer.writeByte(']');
        },
        .record => |record| return writeRecord(gpa, writer, record, false),
        .extended => |bytes| if (extended.Kind.ofValue(bytes) == .hstore) {
            return hstore.writeJson(writer, bytes, .texts);
        },
        else => {},
    }
    const text = switch (value) {
        .date, .timestamp, .timestamptz => try formatMoment(gpa, value),
        else => try cast.format(gpa, value),
    };
    defer gpa.free(text);
    const is_bare = switch (value) {
        .integer, .boolean => true,
        .numeric => |number| number.isFinite(),
        .real => |real| std.math.isFinite(real),
        else => false,
    };
    if (is_bare) return writer.writeAll(text);
    // `infinity` has no time.
    const is_instant = value == .timestamp or value == .timestamptz;
    if (is_instant) if (std.mem.findScalar(u8, text, ' ')) |place| {
        text[place] = 'T';
    };
    try json.writeString(writer, text);
}

/// Writes a row as an object. PostgreSQL puts each field on a line of its own if the object has to
/// be pretty, but not those of the rows in it.
pub fn writeRecord(
    gpa: Allocator,
    writer: *Writer,
    record: Record,
    is_pretty: bool,
) (Writer.Error || Error)!void {
    try writer.writeByte('{');
    var names = record.fieldNames();
    for (record.values, 0..) |value, i| {
        if (i > 0) try writer.writeAll(if (is_pretty) ",\n " else ",");
        try json.writeString(writer, names.next());
        try writer.writeByte(':');
        try writeValue(gpa, writer, value);
    }
    try writer.writeByte('}');
}

const WriteFn = fn (Allocator, *Writer, []const Value) (Writer.Error || Error)!void;

/// A function whose result is what `write` writes.
fn Built(comptime write: WriteFn, comptime kind: Kind) type {
    return struct {
        fn call(gpa: Allocator, args: []const Value) Error!Value {
            var output: Writer.Allocating = .init(gpa);
            defer output.deinit();
            write(gpa, &output.writer, args) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                else => |other| return other,
            };
            return switch (kind) {
                .json => .{ .json = try output.toOwnedSlice() },
                .jsonb => .{ .jsonb = try json.normalized(gpa, output.written()) },
            };
        }
    };
}

fn oneValue(gpa: Allocator, writer: *Writer, args: []const Value) (Writer.Error || Error)!void {
    try writeValue(gpa, writer, args[0]);
}

/// `row_to_json(row, is_pretty)`
fn oneRow(gpa: Allocator, writer: *Writer, args: []const Value) (Writer.Error || Error)!void {
    if (args[0] != .record) return error.TypeError;
    try writeRecord(gpa, writer, args[0].record, args.len > 1 and args[1].boolean);
}

/// `array_to_json(array, is_pretty)`
fn oneArray(gpa: Allocator, writer: *Writer, args: []const Value) (Writer.Error || Error)!void {
    if (args[0] != .array) return error.TypeError;
    const is_pretty = args.len > 1 and args[1].boolean;
    try writer.writeByte('[');
    for (args[0].array, 0..) |element, i| {
        if (i > 0) try writer.writeAll(if (is_pretty) ",\n " else ",");
        try writeValue(gpa, writer, element);
    }
    try writer.writeByte(']');
}

fn buildArray(gpa: Allocator, writer: *Writer, args: []const Value) (Writer.Error || Error)!void {
    try writer.writeByte('[');
    for (args, 0..) |value, i| {
        if (i > 0) try writer.writeAll(", ");
        try writeValue(gpa, writer, value);
    }
    try writer.writeByte(']');
}

fn buildArrayStrict(
    gpa: Allocator,
    writer: *Writer,
    args: []const Value,
) (Writer.Error || Error)!void {
    try writer.writeByte('[');
    var is_first = true;
    for (args) |value| {
        if (value == .null_value) continue;
        if (!is_first) try writer.writeAll(", ");
        is_first = false;
        try writeValue(gpa, writer, value);
    }
    try writer.writeByte(']');
}

/// `JSON_ARRAY(query)`, whose rows come as an array. NULL if there are none, as in PostgreSQL.
fn arrayOfRows(comptime kind: Kind) function.Function {
    return .{
        .arguments = &.{.array},
        .required = 1,
        .call = struct {
            fn call(gpa: Allocator, args: []const Value) Error!Value {
                if (args[0] != .array) return error.TypeError;
                if (args[0].array.len == 0) return .null_value;
                return Built(writeRows, kind).call(gpa, args[0].array);
            }

            fn writeRows(
                gpa: Allocator,
                writer: *Writer,
                values: []const Value,
            ) (Writer.Error || Error)!void {
                try writer.writeByte('[');
                var is_first = true;
                for (values) |value| {
                    if (value == .null_value) continue;
                    if (!is_first) try writer.writeAll(", ");
                    // As in PostgreSQL, what has parts gets a line of its own.
                    const has_parts = value == .array or value == .record;
                    if (!is_first and has_parts) try writer.writeAll("\n ");
                    is_first = false;
                    try writeValue(gpa, writer, value);
                }
                try writer.writeByte(']');
            }
        }.call,
    };
}

/// What an object keeps of its members.
const ObjectRules = struct { is_strict: bool = false, is_unique: bool = false };

fn buildObject(comptime kind: Kind, comptime rules: ObjectRules) WriteFn {
    return struct {
        fn write(
            gpa: Allocator,
            writer: *Writer,
            args: []const Value,
        ) (Writer.Error || Error)!void {
            if (args.len % 2 != 0) {
                const err = refuse("argument list must have even number of elements", .{});
                const hint = "The arguments of {t}_build_object() must consist of alternating " ++
                    "keys and values.";
                reason.suggest(hint, .{kind});
                return err;
            }
            var keys: Keys = .{};
            defer keys.deinit(gpa);
            try writer.writeByte('{');
            var is_first = true;
            var i: usize = 0;
            while (i < args.len) : (i += 2) {
                if (kind == .jsonb and args[i] == .null_value) {
                    return refuse("argument {d}: key must not be null", .{i + 1});
                }
                const is_left_out = rules.is_strict and args[i + 1] == .null_value;
                if (is_left_out and !rules.is_unique) continue;
                if (rules.is_unique) try keys.add(gpa, args[i], kind == .jsonb);
                if (is_left_out) continue;
                if (!is_first) try writer.writeAll(", ");
                is_first = false;
                try writeMember(gpa, writer, args[i], args[i + 1]);
            }
            try writer.writeByte('}');
        }
    }.write;
}

/// The keys that an object has, if there can be no two of the same.
pub const Keys = struct {
    names: std.StringHashMapUnmanaged(void) = .empty,

    pub fn deinit(self: *Keys, gpa: Allocator) void {
        var names = self.names.keyIterator();
        while (names.next()) |name| gpa.free(name.*);
        self.names.deinit(gpa);
    }

    pub fn add(self: *Keys, gpa: Allocator, key: Value, is_binary: bool) Error!void {
        if (key == .null_value) return noKey();
        const name = try cast.format(gpa, key);
        errdefer gpa.free(name);
        const place = try self.names.getOrPut(gpa, name);
        if (!place.found_existing) return;
        const text = "duplicate JSON object key value";
        if (is_binary) return reason.give(Error.InvalidArgument, "22030", text, .{});
        var shown: Writer.Allocating = .init(gpa);
        defer shown.deinit();
        json.writeString(&shown.writer, name) catch return error.OutOfMemory;
        return reason.give(Error.InvalidArgument, "22030", text ++ ": {s}", .{shown.written()});
    }
};

/// The statement fails and says this.
pub fn refuse(comptime format: []const u8, args: anytype) Error {
    return reason.give(Error.InvalidArgument, "22023", format, args);
}

/// `"key" : value`
pub fn writeMember(
    gpa: Allocator,
    writer: *Writer,
    key: Value,
    value: Value,
) (Writer.Error || Error)!void {
    switch (key) {
        .null_value => return noKey(),
        .array, .record, .json, .jsonb => {
            return refuse("key value must be scalar, not array, composite, or json", .{});
        },
        else => {},
    }
    const name = try cast.format(gpa, key);
    defer gpa.free(name);
    try json.writeString(writer, name);
    try writer.writeAll(" : ");
    try writeValue(gpa, writer, value);
}

pub fn noKey() Error {
    const text = "null value not allowed for object key";
    return reason.give(Error.InvalidArgument, "22004", text, .{});
}

/// `json_object('{key, value, ...}')`, `json_object('{{key, value}, ...}')`, and
/// `json_object(keys, values)`.
fn objectOfTexts(
    gpa: Allocator,
    writer: *Writer,
    args: []const Value,
) (Writer.Error || Error)!void {
    const first = args[0].array;
    const is_nested = first.len > 0 and first[0] == .array;
    if (args.len == 2) {
        const second = args[1].array;
        if (is_nested or (second.len > 0 and second[0] == .array)) {
            return wrongArray("wrong number of array subscripts");
        }
        if (first.len != second.len) return wrongArray("mismatched array dimensions");
    } else if (is_nested) {
        const pair = first[0].array;
        if (pair[0] == .array) return wrongArray("wrong number of array subscripts");
        if (pair.len != 2) return wrongArray("array must have two columns");
    } else if (first.len % 2 != 0) {
        return wrongArray("array must have even number of elements");
    }

    const members_count = if (args.len == 2 or is_nested) first.len else first.len / 2;
    try writer.writeByte('{');
    for (0..members_count) |i| {
        if (i > 0) try writer.writeAll(", ");
        const key, const value = if (args.len == 2)
            .{ first[i], args[1].array[i] }
        else if (is_nested)
            .{ first[i].array[0], first[i].array[1] }
        else
            .{ first[2 * i], first[2 * i + 1] };
        try writeMember(gpa, writer, key, value);
    }
    try writer.writeByte('}');
}

fn wrongArray(comptime text: []const u8) Error {
    return reason.give(Error.InvalidArgument, "2202E", text, .{});
}

// ── What a document says about itself ──

fn typeName(gpa: Allocator, args: []const Value) Error!Value {
    const kind = json.kindOf(try documentOf(args[0]));
    return .{ .text = try gpa.dupe(u8, @tagName(kind)) };
}

fn arrayLength(_: Allocator, args: []const Value) Error!Value {
    const text = try documentOf(args[0]);
    switch (json.kindOf(text)) {
        .array => {},
        .object => return refuse("cannot get array length of a non-array", .{}),
        else => return refuse("cannot get array length of a scalar", .{}),
    }
    return .{ .integer = @intCast(json.count(text)) };
}

fn refuseKeys(prefix: []const u8, kind: json.Kind) Error {
    const what = if (kind == .array) "an array" else "a scalar";
    return refuse("cannot call {s}_object_keys on {s}", .{ prefix, what });
}

/// A list of the keys. PostgreSQL gives a row for each.
fn objectKeys(gpa: Allocator, args: []const Value) Error!Value {
    const text = try documentOf(args[0]);
    const kind = json.kindOf(text);
    if (kind != .object) return refuseKeys(if (args[0] == .jsonb) "jsonb" else "json", kind);
    var keys: std.ArrayList(Value) = .empty;
    errdefer {
        for (keys.items) |key| key.free(gpa);
        keys.deinit(gpa);
    }
    var members: json.Members = .init(text);
    while (members.next()) |member| {
        const key = try json.stringBytes(gpa, member.key);
        errdefer gpa.free(key);
        try keys.append(gpa, .{ .text = key });
    }
    return .{ .array = try keys.toOwnedSlice(gpa) };
}

fn keyExists(_: Allocator, args: []const Value) Error!Value {
    return .{ .boolean = json.hasKey(try documentOf(args[0]), args[1].text) };
}

fn pretty(gpa: Allocator, args: []const Value) Error!Value {
    var output: Writer.Allocating = .init(gpa);
    defer output.deinit();
    writePretty(&output.writer, try documentOf(args[0]), 0) catch return error.OutOfMemory;
    return .{ .text = try output.toOwnedSlice() };
}

fn writePretty(writer: *Writer, text: []const u8, depth: usize) Writer.Error!void {
    const kind = json.kindOf(text);
    if (kind != .array and kind != .object) return writer.writeAll(text);
    try writer.writeByte(if (kind == .array) '[' else '{');
    var items: json.Items = .init(text);
    var is_first = true;
    while (items.next()) |item| {
        if (!is_first) try writer.writeByte(',');
        is_first = false;
        try writeLine(writer, depth + 1);
        if (kind == .array) {
            try writePretty(writer, item, depth + 1);
            continue;
        }
        try writer.print("{s}: ", .{item});
        try writePretty(writer, items.next() orelse "null", depth + 1);
    }
    try writeLine(writer, depth);
    try writer.writeByte(if (kind == .array) ']' else '}');
}

fn writeLine(writer: *Writer, depth: usize) Writer.Error!void {
    try writer.writeByte('\n');
    try writer.splatByteAll(' ', 4 * depth);
}

// ── Parts of a document ──

/// `document -> key` for an object and `document -> index` for an array.
fn field(document: Value, key: Value) Error!?[]const u8 {
    const text = try documentOf(document);
    const kind = json.kindOf(text);
    switch (key) {
        .text => |name| return if (kind == .object) json.member(text, name) else null,
        .integer => |index| {
            if (kind == .array) return json.element(text, index);
            // A JSONB with a single value is an array with one element for PostgreSQL.
            const is_single = document == .jsonb and kind != .object;
            return if (is_single and (index == 0 or index == -1)) text else null;
        },
        else => return error.TypeError,
    }
}

/// What a path of keys and indexes leads to.
pub fn follow(document: []const u8, path: []const Value) Error!?[]const u8 {
    var text = document;
    for (path) |step| {
        if (step == .null_value) return null;
        if (step != .text) return error.TypeError;
        text = switch (json.kindOf(text)) {
            .object => json.member(text, step.text),
            .array => json.element(text, indexOf(step.text) orelse return null),
            else => null,
        } orelse return null;
    }
    return text;
}

/// The number that a step of a path stands for, or null if it is something else.
pub fn indexOf(text: []const u8) ?i32 {
    if (std.mem.findScalar(u8, text, '_') != null) return null;
    return std.fmt.parseInt(i32, std.mem.trimStart(u8, text, " \t\n\r"), 10) catch null;
}

fn extractPath(gpa: Allocator, args: []const Value) Error!Value {
    return partOf(gpa, args[0], try follow(try documentOf(args[0]), args[1..]));
}

fn extractPathText(gpa: Allocator, args: []const Value) Error!Value {
    return textOf(gpa, try follow(try documentOf(args[0]), args[1..]));
}

// ── Changes ──

const Change = enum { delete, replace, create, insert_before, insert_after };

fn setPath(gpa: Allocator, args: []const Value) Error!Value {
    const creates = args.len < 4 or args[3].boolean;
    return changePath(gpa, args[0], args[1], args[2], if (creates) .create else .replace);
}

/// `jsonb_set` with another meaning of a NULL as the new value, which the last argument tells.
fn setPathLax(gpa: Allocator, args: []const Value) Error!Value {
    for (args, 0..) |arg, i| if (i != 2 and arg == .null_value) {
        return if (i < 4) .null_value else unknownUse();
    };
    if (args[2] != .null_value) return setPath(gpa, args[0..@min(args.len, 4)]);
    const Use = enum { use_json_null, delete_key, return_target, raise_exception };
    const use = if (args.len < 5)
        .use_json_null
    else
        std.meta.stringToEnum(Use, args[4].text) orelse return unknownUse();
    return switch (use) {
        .use_json_null => {
            const creates = args.len < 4 or args[3].boolean;
            const change: Change = if (creates) .create else .replace;
            return changePath(gpa, args[0], args[1], .{ .jsonb = "null" }, change);
        },
        .delete_key => changePath(gpa, args[0], args[1], .null_value, .delete),
        .return_target => args[0].dupe(gpa),
        .raise_exception => {
            const text = "JSON value must not be null";
            const err = reason.give(Error.InvalidArgument, "22004", text, .{});
            const detail = "Exception was raised because null_value_treatment is " ++
                "\"raise_exception\".";
            reason.explain(detail, .{});
            const hint = "To avoid, either change the null_value_treatment argument or ensure " ++
                "that an SQL NULL is not passed.";
            reason.suggest(hint, .{});
            return err;
        },
    };
}

fn unknownUse() Error {
    return refuse("null_value_treatment must be \"delete_key\", \"return_target\", " ++
        "\"use_json_null\", or \"raise_exception\"", .{});
}

fn insertPath(gpa: Allocator, args: []const Value) Error!Value {
    const is_after = args.len == 4 and args[3].boolean;
    const change: Change = if (is_after) .insert_after else .insert_before;
    return changePath(gpa, args[0], args[1], args[2], change);
}

fn changePath(
    gpa: Allocator,
    document: Value,
    path: Value,
    new: Value,
    change: Change,
) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const node = try json.parse(arena, try documentOf(document));
    if (path.array.len > 0 and path.array[0] == .array) {
        return wrongArray("wrong number of array subscripts");
    }
    if (node.isScalar()) {
        const verb = if (change == .delete) "delete" else "set";
        return refuse("cannot {s} path in scalar", .{verb});
    }
    const is_empty = switch (node) {
        .array => |items| items.len == 0,
        else => node.object.len == 0,
    };
    const adds = change != .delete and change != .replace;
    if (path.array.len == 0 or (is_empty and !adds)) return document.dupe(gpa);
    const new_node: Node = if (change == .delete) .null else try json.parse(arena, new.jsonb);
    const way: Way = .{ .steps = path.array };
    const changed = try changeNode(arena, node, way, new_node, change);
    return .{ .jsonb = try json.print(gpa, changed, .jsonb) };
}

/// A path, and how much of it is behind us.
const Way = struct {
    steps: []const Value,
    count: usize = 0,

    fn step(self: Way) Value {
        return self.steps[self.count];
    }

    fn isLast(self: Way) bool {
        return self.count + 1 == self.steps.len;
    }

    fn next(self: Way) Way {
        assert(!self.isLast());
        return .{ .steps = self.steps, .count = self.count + 1 };
    }
};

fn changeNode(
    arena: Allocator,
    node: Node,
    path: Way,
    new: Node,
    change: Change,
) Error!Node {
    if (path.step() == .null_value) {
        const text = "path element at position {d} is null";
        return reason.give(Error.InvalidArgument, "22004", text, .{path.count + 1});
    }
    return switch (node) {
        .array => |items| .{ .array = try changeArray(arena, items, path, new, change) },
        .object => |pairs| .{ .object = try changeObject(arena, pairs, path, new, change) },
        else => node, // The path leads further than the document.
    };
}

fn changeObject(
    arena: Allocator,
    pairs: []const Node.Pair,
    path: Way,
    new: Node,
    change: Change,
) Error![]const Node.Pair {
    const key = path.step().text;
    var result: std.ArrayList(Node.Pair) = .empty;
    var is_found = false;
    for (pairs) |pair| {
        if (!std.mem.eql(u8, pair.key, key)) {
            try result.append(arena, pair);
            continue;
        }
        is_found = true;
        const value = if (!path.isLast())
            try changeNode(arena, pair.value, path.next(), new, change)
        else switch (change) {
            .delete => continue,
            .replace, .create => new,
            .insert_before, .insert_after => {
                const err = refuse("cannot replace existing key", .{});
                reason.suggest("Try using the function jsonb_set to replace key value.", .{});
                return err;
            },
        };
        try result.append(arena, .{ .key = key, .value = value });
    }
    const adds = change != .delete and change != .replace;
    if (!is_found and path.isLast() and adds) {
        try result.append(arena, .{ .key = key, .value = new });
    }
    return result.items;
}

fn changeArray(
    arena: Allocator,
    items: []const Node,
    path: Way,
    new: Node,
    change: Change,
) Error![]const Node {
    const step = path.step().text;
    const index = indexOf(step) orelse {
        const text = "path element at position {d} is not an integer: \"{s}\"";
        return reason.give(Error.InvalidValue, "22P02", text, .{ path.count + 1, step });
    };
    // Null is the place before the first element.
    const place: ?usize = if (json.placeOf(index, items.len)) |i| @min(i, items.len) else null;
    const adds = path.isLast() and change != .delete and change != .replace;
    var result: std.ArrayList(Node) = .empty;
    if (place == null and adds) try result.append(arena, new);
    for (items, 0..) |item, i| {
        if (i != place) {
            try result.append(arena, item);
        } else if (!path.isLast()) {
            try result.append(arena, try changeNode(arena, item, path.next(), new, change));
        } else switch (change) {
            .delete => {},
            .replace, .create => try result.append(arena, new),
            .insert_before => try result.appendSlice(arena, &.{ new, item }),
            .insert_after => try result.appendSlice(arena, &.{ item, new }),
        }
    }
    if (place == items.len and adds) try result.append(arena, new);
    return result.items;
}

/// `document - key`, `document - index` and `document - keys`.
pub fn without(gpa: Allocator, document: []const u8, unwanted: Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const node = try json.parse(arena, document);
    if (node.isScalar()) return refuse("cannot delete from scalar", .{});
    const result: Node = switch (unwanted) {
        .text => try withoutKeys(arena, node, &.{unwanted}),
        .array => |keys| try withoutKeys(arena, node, keys),
        .integer => |index| result: {
            if (node != .array) {
                return refuse("cannot delete from object using integer index", .{});
            }
            const place = json.placeOf(index, node.array.len) orelse node.array.len;
            if (place >= node.array.len) break :result node;
            const others = [_][]const Node{ node.array[0..place], node.array[place + 1 ..] };
            break :result .{ .array = try std.mem.concat(arena, Node, &others) };
        },
        else => return error.TypeError,
    };
    return .{ .jsonb = try json.print(gpa, result, .jsonb) };
}

fn withoutKeys(arena: Allocator, node: Node, keys: []const Value) Error!Node {
    for (keys) |key| if (key != .text and key != .null_value) return error.TypeError;
    if (node == .array) {
        var items: std.ArrayList(Node) = .empty;
        for (node.array) |item| {
            if (item != .string or !isAmong(keys, item.string)) try items.append(arena, item);
        }
        return .{ .array = items.items };
    }
    var pairs: std.ArrayList(Node.Pair) = .empty;
    for (node.object) |pair| {
        if (!isAmong(keys, pair.key)) try pairs.append(arena, pair);
    }
    return .{ .object = pairs.items };
}

fn isAmong(keys: []const Value, key: []const u8) bool {
    return for (keys) |other| {
        if (other == .text and std.mem.eql(u8, other.text, key)) break true;
    } else false;
}

/// `a || b`: the members of two objects, or the elements of two arrays. Anything else counts as an
/// array with one element.
pub fn join(gpa: Allocator, a: []const u8, b: []const u8) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const left = try json.parse(arena, a);
    const right = try json.parse(arena, b);
    const joined: Node = if (left == .object and right == .object)
        .{ .object = try std.mem.concat(arena, Node.Pair, &.{ left.object, right.object }) }
    else
        .{ .array = try std.mem.concat(arena, Node, &.{
            if (left == .array) left.array else &.{left},
            if (right == .array) right.array else &.{right},
        }) };
    return .{ .jsonb = try json.print(gpa, joined, .jsonb) };
}

fn stripNulls(gpa: Allocator, args: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const node = try json.parse(arena, try documentOf(args[0]));
    const stripped = try withoutNulls(arena, node);
    if (args[0] == .jsonb) return .{ .jsonb = try json.print(gpa, stripped, .jsonb) };
    return .{ .json = try json.print(gpa, stripped, .compact) };
}

/// Only the members of objects go. A null in an array stays, because others have their place by it.
fn withoutNulls(arena: Allocator, node: Node) Error!Node {
    switch (node) {
        .array => |items| {
            const result = try arena.alloc(Node, items.len);
            for (result, items) |*to, item| to.* = try withoutNulls(arena, item);
            return .{ .array = result };
        },
        .object => |pairs| {
            var result: std.ArrayList(Node.Pair) = .empty;
            for (pairs) |pair| {
                if (pair.value == .null) continue;
                const value = try withoutNulls(arena, pair.value);
                try result.append(arena, .{ .key = pair.key, .value = value });
            }
            return .{ .object = result.items };
        },
        else => return node,
    }
}

// ── Operators ──

/// `left op right` for an operator that only JSON has, or null for any other operator. A value can
/// be a text that holds JSON.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) Error!?Value {
    assert(left != .null_value);
    assert(right != .null_value);
    switch (op) {
        .json_extract => return try partOf(gpa, left, try field(left, right)),
        .json_extract_text => return try textOf(gpa, try field(left, right)),
        .json_contains => return try contains(gpa, left, right),
        .json_contained_by => return try contains(gpa, right, left),
        .json_key_exists => {
            if (right != .text) return error.TypeError;
            return .{ .boolean = json.hasKey(try documentOf(left), right.text) };
        },
        .json_any_key_exists,
        .json_all_keys_exist,
        .json_path_extract,
        .json_path_extract_text,
        .json_delete_path,
        => {},
        else => return null,
    }
    const texts = try cast.cast(gpa, right, texts_target, .explicit);
    defer texts.free(gpa);
    return switch (op) {
        .json_any_key_exists => .{ .boolean = try hasKeys(left, texts.array, .any) },
        .json_all_keys_exist => .{ .boolean = try hasKeys(left, texts.array, .all) },
        .json_path_extract => {
            return try partOf(gpa, left, try follow(try documentOf(left), texts.array));
        },
        .json_path_extract_text => try textOf(gpa, try follow(try documentOf(left), texts.array)),
        .json_delete_path => {
            const document = try cast.cast(gpa, left, jsonb_target, .explicit);
            defer document.free(gpa);
            return try changePath(gpa, document, texts, .null_value, .delete);
        },
        else => unreachable, // The first switch has all others.
    };
}

const texts_target: cast.Target = .{ .column_type = .array, .modifier = .{ .element = .text } };
const jsonb_target: cast.Target = .{ .column_type = .jsonb };

fn contains(gpa: Allocator, whole: Value, part: Value) Error!Value {
    const a = try cast.cast(gpa, whole, jsonb_target, .explicit);
    defer a.free(gpa);
    const b = try cast.cast(gpa, part, jsonb_target, .explicit);
    defer b.free(gpa);
    return .{ .boolean = json.contains(a.jsonb, b.jsonb) };
}

fn hasKeys(document: Value, keys: []const Value, wanted: enum { any, all }) Error!bool {
    const text = try documentOf(document);
    for (keys) |key| {
        if (key == .null_value) continue;
        if (key != .text) return error.TypeError;
        if (json.hasKey(text, key.text) == (wanted == .any)) return wanted == .any;
    }
    return wanted == .all;
}

// ── SQL/JSON paths ──

/// A single value as text. NULL if there is none, or if it is an array or an object.
fn pathValue(gpa: Allocator, args: []const Value) Error!Value {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const document = args[0].jsonb;
    const part = try json_path_function.onlyOne(arena.allocator(), document, args[1].text) orelse
        return .null_value;
    return switch (json.kindOf(part)) {
        .array, .object => .null_value,
        else => textOf(gpa, part),
    };
}

/// An array or an object as JSON. NULL if there is none, or if it is a single value.
fn pathQuery(gpa: Allocator, args: []const Value) Error!Value {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const document = args[0].jsonb;
    const part = try json_path_function.onlyOne(arena.allocator(), document, args[1].text) orelse
        return .null_value;
    return switch (json.kindOf(part)) {
        .array, .object => .{ .jsonb = try gpa.dupe(u8, part) },
        else => .null_value,
    };
}

fn pathExists(gpa: Allocator, args: []const Value) Error!Value {
    if (args[0] == .null_value or args[1] == .null_value) return .{ .boolean = false };
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const path = args[1].text;
    const leads = try json_path_function.leadsSomewhere(arena.allocator(), args[0].jsonb, path);
    return .{ .boolean = leads };
}

/// Whether `IS JSON` takes values of a type.
pub fn isDocumentType(column_type: catalog.ColumnType) bool {
    return switch (column_type) {
        .text, .citext, .blob, .json, .jsonb => true,
        else => false,
    };
}

/// Whether a value is JSON of a kind, for `IS JSON`.
pub fn isJson(
    gpa: Allocator,
    value: Value,
    wanted: *const @FieldType(ast.Expr, "is_json"),
) Error!bool {
    const text = documentOf(if (value == .blob) .{ .text = value.blob } else value) catch
        return false;
    const kind = json.kindOf(text);
    const is_wanted = switch (wanted.json_type) {
        .value => true,
        .object => kind == .object,
        .array => kind == .array,
        .scalar => kind != .object and kind != .array,
    };
    if (!is_wanted or !wanted.has_unique_keys or value == .jsonb) return is_wanted;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    return hasUniqueKeys(arena.allocator(), try json.parse(arena.allocator(), text));
}

/// Whether no object in the document has two members with the same key.
fn hasUniqueKeys(arena: Allocator, node: Node) Allocator.Error!bool {
    switch (node) {
        .array => |elements| for (elements) |element| {
            if (!try hasUniqueKeys(arena, element)) return false;
        },
        .object => |pairs| {
            var names: std.StringHashMapUnmanaged(void) = .empty;
            for (pairs) |pair| {
                const place = try names.getOrPut(arena, pair.key);
                if (place.found_existing or !try hasUniqueKeys(arena, pair.value)) return false;
            }
        },
        else => {},
    }
    return true;
}

// ── Table functions ──

/// `json_each`, `json_array_elements`, `json_object_keys`, and the ones for JSONB and for texts.
pub const TableFunction = struct {
    gives: Gives,
    as_text: bool,
    is_jsonb: bool,

    /// What its rows have.
    const Gives = enum { keys_and_values, keys, elements };

    const names = std.StaticStringMap(Gives).initComptime(.{
        .{ "each", .keys_and_values },
        .{ "object_keys", .keys },
        .{ "array_elements", .elements },
    });

    pub fn find(name: []const u8) ?TableFunction {
        const as_text = std.mem.endsWith(u8, name, "_text");
        const base = if (as_text) name[0 .. name.len - "_text".len] else name;
        const is_jsonb = std.mem.startsWith(u8, base, "jsonb_");
        const prefix = if (is_jsonb) "jsonb_" else "json_";
        const base_name = std.mem.cutPrefix(u8, base, prefix) orelse return null;
        const gives = names.get(base_name) orelse return null;
        if (gives == .keys and as_text) return null;
        return .{ .gives = gives, .as_text = as_text or gives == .keys, .is_jsonb = is_jsonb };
    }

    pub fn columnType(self: TableFunction, column: usize) catalog.ColumnType {
        assert(column < self.columnCount());
        if (self.as_text or (self.gives == .keys_and_values and column == 0)) return .text;
        return if (self.is_jsonb) .jsonb else .json;
    }

    pub fn columnCount(self: TableFunction) usize {
        return if (self.gives == .keys_and_values) 2 else 1;
    }

    /// The document has no such rows. The texts are those of PostgreSQL.
    fn refuseKind(self: TableFunction, kind: json.Kind) Error {
        const is_scalar = kind != .array and kind != .object;
        const prefix = if (self.is_jsonb) "jsonb" else "json";
        const suffix = if (self.as_text and self.gives != .keys) "_text" else "";
        switch (self.gives) {
            .elements => if (self.is_jsonb) {
                const what = if (is_scalar) "a scalar" else "an object";
                return refuse("cannot extract elements from {s}", .{what});
            } else {
                const what = if (is_scalar) "a scalar" else "a non-array";
                return refuse("cannot call json_array_elements{s} on {s}", .{ suffix, what });
            },
            .keys => return refuseKeys(prefix, kind),
            .keys_and_values => if (self.is_jsonb) {
                return refuse("cannot call jsonb_each{s} on a non-object", .{suffix});
            } else if (is_scalar) {
                return refuse("cannot deconstruct a scalar", .{});
            } else return refuse("cannot deconstruct an array as an object", .{}),
        }
    }
};

/// The document that rows come from, as the type that the function reads. NULL stays NULL.
pub fn documentAs(gpa: Allocator, argument: Value, is_jsonb: bool) Error!Value {
    const target: cast.Target = .{ .column_type = if (is_jsonb) .jsonb else .json };
    return switch (argument) {
        .null_value => .null_value,
        .text, .citext, .json, .jsonb => cast.cast(gpa, argument, target, .explicit),
        else => error.TypeError,
    };
}

/// The rows of a table function, one after the other.
pub const TableRows = struct {
    function: TableFunction,
    document: Value,
    items: json.Items,

    /// `document` has to stay.
    pub fn init(table_function: TableFunction, document: Value) Error!TableRows {
        const text = try documentOf(document);
        const wanted: json.Kind = if (table_function.gives == .elements) .array else .object;
        const kind = json.kindOf(text);
        if (kind != wanted) return table_function.refuseKind(kind);
        return .{ .function = table_function, .document = document, .items = .init(text) };
    }

    /// Puts the values of the next row into `row`. False if there is none.
    pub fn next(self: *TableRows, gpa: Allocator, row: []Value) Error!bool {
        assert(row.len == self.function.columnCount());
        var part = self.items.next() orelse return false;
        if (self.function.gives != .elements) {
            row[0] = .{ .text = try json.stringBytes(gpa, part) };
            part = self.items.next() orelse "null";
        }
        if (self.function.gives == .keys) return true;
        errdefer if (row.len > 1) row[0].free(gpa);
        row[row.len - 1] = if (self.function.as_text)
            try textOf(gpa, part)
        else
            try partOf(gpa, self.document, part);
        return true;
    }
};
