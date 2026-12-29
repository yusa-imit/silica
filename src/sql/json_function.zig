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
const json = @import("json.zig");
const Entry = function.Entry;
pub const Error = function.Error;
const Node = json.Node;
const executor = @import("executor.zig");
const Record = @import("record.zig").Record;
const Value = executor.Value;

pub const functions = [_]Entry{
    .{ "array_to_json", .{
        .arguments = &.{ .array, .boolean },
        .required = 1,
        .call = Built(oneArray, .json).call,
    } },
    .{ "json_array_length", .{ .arguments = &.{.json}, .required = 1, .call = arrayLength } },
    .{ "json_build_array", builder(buildArray, .json) },
    .{ "json_build_object", builder(buildObject, .json) },
    .{ "json_exists", .{
        .arguments = &.{ .json, .text },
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
    .{ "json_query", .{ .arguments = &.{ .json, .text }, .required = 2, .call = pathQuery } },
    .{ "json_set", inserter(setPath) },
    .{ "json_strip_nulls", .{ .arguments = &.{.json}, .required = 1, .call = stripNulls } },
    .{ "json_typeof", .{ .arguments = &.{.json}, .required = 1, .call = typeName } },
    .{ "json_value", .{ .arguments = &.{ .json, .text }, .required = 2, .call = pathValue } },
    .{ "jsonb_array_length", .{ .arguments = &.{.jsonb}, .required = 1, .call = arrayLength } },
    .{ "jsonb_build_array", builder(buildArray, .jsonb) },
    .{ "jsonb_build_object", builder(buildObject, .jsonb) },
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
        else => {},
    }
    // The minutes of the zone are always there: `2024-01-31T10:00:00+00:00`.
    const text = if (value == .timestamptz)
        try cast.formatInstant(gpa, value.timestamptz, .with_minutes)
    else
        try cast.format(gpa, value);
    defer gpa.free(text);
    const is_bare = switch (value) {
        .integer, .numeric, .boolean => true,
        .real => |real| std.math.isFinite(real),
        else => false,
    };
    if (is_bare) return writer.writeAll(text);
    const is_instant = value == .timestamp or value == .timestamptz;
    if (is_instant) text[std.mem.findScalar(u8, text, ' ').?] = 'T';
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

fn buildObject(gpa: Allocator, writer: *Writer, args: []const Value) (Writer.Error || Error)!void {
    if (args.len % 2 != 0) return error.InvalidArgument;
    try writer.writeByte('{');
    var i: usize = 0;
    while (i < args.len) : (i += 2) {
        if (i > 0) try writer.writeAll(", ");
        try writeMember(gpa, writer, args[i], args[i + 1]);
    }
    try writer.writeByte('}');
}

/// `"key" : value`
pub fn writeMember(
    gpa: Allocator,
    writer: *Writer,
    key: Value,
    value: Value,
) (Writer.Error || Error)!void {
    switch (key) {
        .null_value, .array, .json, .jsonb => return error.InvalidArgument,
        else => {},
    }
    const name = try cast.format(gpa, key);
    defer gpa.free(name);
    try json.writeString(writer, name);
    try writer.writeAll(" : ");
    try writeValue(gpa, writer, value);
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
        if (is_nested or first.len != args[1].array.len) return error.InvalidArgument;
        for (args[1].array) |value| if (value == .array) return error.InvalidArgument;
    } else if (is_nested) {
        if (first[0].array.len != 2) return error.InvalidArgument;
        for (first[0].array) |value| if (value == .array) return error.InvalidArgument;
    } else if (first.len % 2 != 0) return error.InvalidArgument;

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

// ── What a document says about itself ──

fn typeName(gpa: Allocator, args: []const Value) Error!Value {
    const kind = json.kindOf(try documentOf(args[0]));
    return .{ .text = try gpa.dupe(u8, @tagName(kind)) };
}

fn arrayLength(_: Allocator, args: []const Value) Error!Value {
    const text = try documentOf(args[0]);
    if (json.kindOf(text) != .array) return error.InvalidArgument;
    return .{ .integer = @intCast(json.count(text)) };
}

/// A list of the keys. PostgreSQL gives a row for each.
fn objectKeys(gpa: Allocator, args: []const Value) Error!Value {
    const text = try documentOf(args[0]);
    if (json.kindOf(text) != .object) return error.InvalidArgument;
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
fn follow(document: []const u8, path: []const Value) Error!?[]const u8 {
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
fn indexOf(text: []const u8) ?i32 {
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
        return if (i < 4) .null_value else error.InvalidArgument;
    };
    if (args[2] != .null_value) return setPath(gpa, args[0..@min(args.len, 4)]);
    const Use = enum { use_json_null, delete_key, return_target, raise_exception };
    const use = if (args.len < 5)
        .use_json_null
    else
        std.meta.stringToEnum(Use, args[4].text) orelse return error.InvalidArgument;
    return switch (use) {
        .use_json_null => {
            const creates = args.len < 4 or args[3].boolean;
            const change: Change = if (creates) .create else .replace;
            return changePath(gpa, args[0], args[1], .{ .jsonb = "null" }, change);
        },
        .delete_key => changePath(gpa, args[0], args[1], .null_value, .delete),
        .return_target => args[0].dupe(gpa),
        .raise_exception => error.InvalidArgument,
    };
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
    if (node.isScalar()) return error.InvalidArgument;
    for (path.array) |step| {
        if (step == .array) return error.InvalidArgument;
    }
    const is_empty = switch (node) {
        .array => |items| items.len == 0,
        else => node.object.len == 0,
    };
    const adds = change != .delete and change != .replace;
    if (path.array.len == 0 or (is_empty and !adds)) return document.dupe(gpa);
    const new_node: Node = if (change == .delete) .null else try json.parse(arena, new.jsonb);
    const changed = try changeNode(arena, node, path.array, new_node, change);
    return .{ .jsonb = try json.print(gpa, changed, .jsonb) };
}

fn changeNode(
    arena: Allocator,
    node: Node,
    path: []const Value,
    new: Node,
    change: Change,
) Error!Node {
    assert(path.len > 0);
    if (path[0] == .null_value) return error.InvalidArgument;
    return switch (node) {
        .array => |items| .{ .array = try changeArray(arena, items, path, new, change) },
        .object => |pairs| .{ .object = try changeObject(arena, pairs, path, new, change) },
        else => node, // The path leads further than the document.
    };
}

fn changeObject(
    arena: Allocator,
    pairs: []const Node.Pair,
    path: []const Value,
    new: Node,
    change: Change,
) Error![]const Node.Pair {
    const key = path[0].text;
    var result: std.ArrayList(Node.Pair) = .empty;
    var is_found = false;
    for (pairs) |pair| {
        if (!std.mem.eql(u8, pair.key, key)) {
            try result.append(arena, pair);
            continue;
        }
        is_found = true;
        const value = if (path.len > 1)
            try changeNode(arena, pair.value, path[1..], new, change)
        else switch (change) {
            .delete => continue,
            .replace, .create => new,
            .insert_before, .insert_after => return error.InvalidArgument, // Only `jsonb_set` does.
        };
        try result.append(arena, .{ .key = key, .value = value });
    }
    const adds = change != .delete and change != .replace;
    if (!is_found and path.len == 1 and adds) {
        try result.append(arena, .{ .key = key, .value = new });
    }
    return result.items;
}

fn changeArray(
    arena: Allocator,
    items: []const Node,
    path: []const Value,
    new: Node,
    change: Change,
) Error![]const Node {
    const index = indexOf(path[0].text) orelse return error.InvalidValue;
    // Null is the place before the first element.
    const place: ?usize = if (json.placeOf(index, items.len)) |i| @min(i, items.len) else null;
    const adds = path.len == 1 and change != .delete and change != .replace;
    var result: std.ArrayList(Node) = .empty;
    if (place == null and adds) try result.append(arena, new);
    for (items, 0..) |item, i| {
        if (i != place) {
            try result.append(arena, item);
        } else if (path.len > 1) {
            try result.append(arena, try changeNode(arena, item, path[1..], new, change));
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
    if (node.isScalar()) return error.InvalidArgument;
    const result: Node = switch (unwanted) {
        .text => try withoutKeys(arena, node, &.{unwanted}),
        .array => |keys| try withoutKeys(arena, node, keys),
        .integer => |index| result: {
            if (node != .array) return error.InvalidArgument;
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

/// What a path such as `$.a.b[0]` leads to.
fn followPath(document: []const u8, path: []const u8) Error!?[]const u8 {
    if (path.len == 0 or path[0] != '$') return error.InvalidArgument;
    var text: ?[]const u8 = document;
    var at: usize = 1;
    // Reads the path to its end, so that a mistake in it is an error for every document.
    while (at < path.len) {
        const is_key = path[at] == '.';
        if (!is_key and path[at] != '[') return error.InvalidArgument;
        const start = at + 1;
        at = std.mem.findAnyPos(u8, path, start, if (is_key) ".[" else "]") orelse path.len;
        const step = path[start..at];
        if (step.len == 0 or std.mem.findAny(u8, step, "*\"? ()") != null) {
            return error.InvalidArgument;
        }
        if (is_key) {
            const object = text orelse continue;
            text = if (json.kindOf(object) == .object) json.member(object, step) else null;
        } else {
            const index = std.fmt.parseInt(u32, step, 10) catch return error.InvalidArgument;
            if (at == path.len) return error.InvalidArgument; // No `]`.
            at += 1;
            const array = text orelse continue;
            text = if (json.kindOf(array) == .array) json.element(array, index) else null;
        }
    }
    return text;
}

/// A single value as text. NULL if there is none, or if it is an array or an object.
fn pathValue(gpa: Allocator, args: []const Value) Error!Value {
    const part = try followPath(try documentOf(args[0]), args[1].text) orelse return .null_value;
    return switch (json.kindOf(part)) {
        .array, .object => .null_value,
        else => textOf(gpa, part),
    };
}

/// An array or an object as JSON. NULL if there is none, or if it is a single value.
fn pathQuery(gpa: Allocator, args: []const Value) Error!Value {
    const part = try followPath(try documentOf(args[0]), args[1].text) orelse return .null_value;
    return switch (json.kindOf(part)) {
        .array, .object => partOf(gpa, args[0], part),
        else => .null_value,
    };
}

fn pathExists(_: Allocator, args: []const Value) Error!Value {
    if (args[0] == .null_value or args[1] == .null_value) return .{ .boolean = false };
    return .{ .boolean = try followPath(try documentOf(args[0]), args[1].text) != null };
}

/// Whether a value is JSON of a kind, for `IS JSON`.
pub fn isJson(value: Value, wanted: ast.JsonTypeCheck) bool {
    const text = documentOf(value) catch return false;
    const kind = json.kindOf(text);
    return switch (wanted) {
        .value => true,
        .object => kind == .object,
        .array => kind == .array,
        .scalar => kind != .object and kind != .array,
    };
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
        if (json.kindOf(text) != wanted) return error.InvalidArgument;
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
