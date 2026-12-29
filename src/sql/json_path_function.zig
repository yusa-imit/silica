//! The functions that follow a JSONPATH through a JSONB: `jsonb_path_query` and the like, and the
//! operators `@?` and `@@`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Database = @import("engine.zig").Database;
const Entry = function.Entry;
const Error = function.Error;
const function = @import("function.zig");
const json = @import("json.zig");
const json_path = @import("json_path.zig");
const json_path_run = @import("json_path_run.zig");
const Item = json_path_run.Item;
const Options = json_path_run.Options;
const reason = @import("reason.zig");
const set_function = @import("set_function.zig");
const Value = @import("executor.zig").Value;

/// The function that the parser makes of `@?`, and the one that `@@` calls.
pub const exists_operator = "jsonb_path_exists_opr";
pub const match_operator = "jsonb_path_match_opr";

pub const functions = [_]Entry{
    .{ "jsonb_path_exists", ofPath(exists, false) },
    .{ "jsonb_path_exists_opr", ofOperator(exists) },
    .{ "jsonb_path_exists_tz", ofPath(exists, true) },
    .{ "jsonb_path_match", ofPath(match, false) },
    .{ "jsonb_path_match_opr", ofOperator(match) },
    .{ "jsonb_path_match_tz", ofPath(match, true) },
    .{ "jsonb_path_query_array", ofPath(queryArray, false) },
    .{ "jsonb_path_query_array_tz", ofPath(queryArray, true) },
    .{ "jsonb_path_query_first", ofPath(queryFirst, false) },
    .{ "jsonb_path_query_first_tz", ofPath(queryFirst, true) },
};

const Call = struct {
    gpa: Allocator,
    arena: Allocator,
    document: []const u8,
    path: json_path.Path,
    options: Options,

    fn init(gpa: Allocator, arena: Allocator, args: []const Value, uses_zone: bool) Error!Call {
        return .{
            .gpa = gpa,
            .arena = arena,
            .document = args[0].jsonb,
            .path = try json_path.parse(arena, args[1].jsonpath),
            .options = .{
                .variables = if (args.len > 2) args[2].jsonb else "{}",
                .is_silent = args.len > 3 and args[3].boolean,
                .uses_zone = uses_zone,
            },
        };
    }

    const Found = struct { items: []const Item, has_failed: bool };

    /// After an error that is silent, it has what was found before, as in PostgreSQL.
    fn findAll(self: *const Call) Error!Found {
        var found: std.ArrayList(Item) = .empty;
        const result = try json_path_run.run(
            self.arena,
            self.path,
            self.document,
            self.options,
            &found,
        );
        return .{ .items = found.items, .has_failed = result == .failed };
    }
};

const Body = fn (*const Call) Error!Value;

fn ofPath(comptime body: Body, comptime uses_zone: bool) function.Function {
    const Caller = struct {
        fn call(gpa: Allocator, args: []const Value) Error!Value {
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            const own: Call = try .init(gpa, arena.allocator(), args, uses_zone);
            return body(&own);
        }
    };
    return .{
        .arguments = &.{ .jsonb, .path, .jsonb, .boolean },
        .required = 2,
        .call = Caller.call,
    };
}

/// An operator is silent about what a path does not fit.
fn ofOperator(comptime body: Body) function.Function {
    const Caller = struct {
        fn call(gpa: Allocator, args: []const Value) Error!Value {
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            var own: Call = try .init(gpa, arena.allocator(), args, false);
            own.options = .{ .is_silent = true };
            return body(&own);
        }
    };
    return .{ .arguments = &.{ .jsonb, .path }, .required = 2, .call = Caller.call };
}

/// `document @@ path`.
pub fn matches(gpa: Allocator, document: Value, path: Value) Error!Value {
    return ofOperator(match).call(gpa, &.{ document, path });
}

fn exists(call: *const Call) Error!Value {
    const result = try json_path_run.run(
        call.arena,
        call.path,
        call.document,
        call.options,
        null,
    );
    return if (result == .failed) .null_value else .{ .boolean = result == .found };
}

fn match(call: *const Call) Error!Value {
    const found = (try call.findAll()).items;
    if (found.len == 1) switch (found[0].kind() orelse .string) {
        .boolean => return .{ .boolean = found[0].json[0] == 't' },
        .null => return .null_value,
        else => {},
    };
    if (call.options.is_silent) return .null_value;
    const format = "single boolean result is expected";
    return reason.give(error.InvalidArgument, "22038", format, .{});
}

fn queryArray(call: *const Call) Error!Value {
    const found = (try call.findAll()).items;
    var writer: std.Io.Writer.Allocating = .init(call.gpa);
    defer writer.deinit();
    writeArray(&writer.writer, call.arena, found) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |own| return own,
    };
    return .{ .jsonb = try writer.toOwnedSlice() };
}

fn writeArray(
    writer: *std.Io.Writer,
    arena: Allocator,
    found: []const Item,
) (std.Io.Writer.Error || Error)!void {
    try writer.writeByte('[');
    for (found, 0..) |item, i| {
        if (i > 0) try writer.writeAll(", ");
        try writer.writeAll(try item.textIn(arena));
    }
    try writer.writeByte(']');
}

fn queryFirst(call: *const Call) Error!Value {
    const found = (try call.findAll()).items;
    if (found.len == 0) return .null_value;
    return .{ .jsonb = try call.gpa.dupe(u8, try found[0].textIn(call.arena)) };
}

// ── A row for each ──

pub const query_function = rowsOf(false);
pub const query_function_tz = rowsOf(true);

fn rowsOf(comptime uses_zone: bool) set_function.Function {
    const Caller = struct {
        fn rows(
            _: *Database,
            arena: Allocator,
            args: []const Value,
        ) Error![]const []const Value {
            const call: Call = try .init(arena, arena, args, uses_zone);
            const found = (try call.findAll()).items;
            const all = try arena.alloc([]const Value, found.len);
            for (found, all) |item, *row| {
                const values = try arena.alloc(Value, 1);
                values[0] = .{ .jsonb = try item.textIn(arena) };
                row.* = values;
            }
            return all;
        }
    };
    return .{
        .args_min = 2,
        .args_max = 4,
        .types = &.{.{ .column_type = .jsonb }},
        .arguments = &.{ .jsonb, .path, .jsonb, .boolean },
        .rows = Caller.rows,
    };
}

// ── SQL/JSON ──

/// What JSON_VALUE and JSON_QUERY look for: the one thing that a path leads to. Null if there is
/// none, or more than one, or if the path does not fit.
pub fn onlyOne(arena: Allocator, document: []const u8, path: []const u8) Error!?[]const u8 {
    const found = try findSilently(arena, document, path) orelse return null;
    return if (found.len == 1) try found[0].textIn(arena) else null;
}

pub fn leadsSomewhere(arena: Allocator, document: []const u8, path: []const u8) Error!bool {
    const found = try findSilently(arena, document, path) orelse return false;
    return found.len > 0;
}

fn findSilently(arena: Allocator, document: []const u8, path: []const u8) Error!?[]const Item {
    const call: Call = .{
        .gpa = arena,
        .arena = arena,
        .document = document,
        .path = try json_path.parse(arena, path),
        .options = .{ .is_silent = true },
    };
    const found = try call.findAll();
    return if (found.has_failed) null else found.items;
}
