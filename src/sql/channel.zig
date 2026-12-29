//! LISTEN, UNLISTEN, NOTIFY and the functions for them. `src/tx/notification.zig` has what the
//! sessions share.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const EvalError = executor.EvalError;
const executor = @import("executor.zig");
const notice = @import("notice.zig");
const notification = @import("../tx/notification.zig");
const Parser = @import("parser.zig").Parser;
const SetFunction = @import("set_function.zig").Function;
const system_function = @import("system_function.zig");
const Value = executor.Value;

/// Returns null if the next word begins another statement.
pub fn parse(parser: *Parser) Parser.Error!?ast.ChannelStmt {
    if (parser.matchWord("LISTEN")) return .{ .listen = try parser.expectIdentifier() };
    if (parser.matchWord("UNLISTEN")) {
        return .{ .unlisten = if (parser.match(.star)) null else try parser.expectIdentifier() };
    }
    if (!parser.matchWord("NOTIFY")) return null;
    const name = try parser.expectIdentifier();
    if (!parser.match(.comma)) return .{ .notify = .{ .name = name, .payload = "" } };
    const text = try parser.expect(.string_literal);
    return .{ .notify = .{ .name = name, .payload = try parser.stringText(text) } };
}

pub fn execute(db: *Database, stmt: *const ast.ChannelStmt) EngineError!engine.QueryResult {
    switch (stmt.*) {
        .listen => |name| {
            try checkLeads(db, "LISTEN");
            try db.listener.listen(db.io, try shortened(db, name));
            return .{ .message = "LISTEN" };
        },
        .unlisten => |name| {
            try db.listener.unlisten(if (name) |own| try shortened(db, own) else null);
            return .{ .message = "UNLISTEN" };
        },
        .notify => |*own| {
            try send(db, try shortened(db, own.name), own.payload);
            return .{ .message = "NOTIFY" };
        },
    }
}

/// PostgreSQL cuts off what is too long for a name, so that the name is the same in all statements.
fn shortened(db: *Database, name: []const u8) EngineError![]const u8 {
    if (name.len <= notification.name_len_max) return name;
    var len: usize = notification.name_len_max;
    while (len > 0 and name[len] & 0xC0 == 0x80) len -= 1; // Not within a character.
    const text = "identifier \"{s}\" will be truncated to \"{s}\"";
    try notice.tellAs(db, "42622", text, .{ name, name[0..len] });
    return name[0..len];
}

/// Only the server that takes the changes tells anybody of them.
fn checkLeads(db: *Database, comptime statement: []const u8) EngineError!void {
    if (db.takesChanges()) return;
    return db.refuse("25006", "", "cannot execute " ++ statement ++ " during recovery", .{});
}

fn send(db: *Database, name: []const u8, payload: []const u8) EngineError!void {
    try checkLeads(db, "NOTIFY");
    if (name.len == 0) return db.refuse("22023", "", "channel name cannot be empty", .{});
    if (name.len > notification.name_len_max) {
        return db.refuse("22023", "", "channel name too long", .{});
    }
    if (payload.len > notification.payload_len_max) {
        return db.refuse("22023", "", "payload string too long", .{});
    }
    db.listener.send(db.io, name, payload) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.QueueFull => {
            return db.refuse("54000", "", "too many notifications in the NOTIFY queue", .{});
        },
    };
}

/// pg_notify. A NULL is an empty text.
pub fn notify(db: *Database, _: Allocator, values: []const Value) EvalError!Value {
    var texts: [2][]const u8 = @splat("");
    for (&texts, values) |*text, value| {
        if (value != .null_value) text.* = value.text;
    }
    send(db, texts[0], texts[1]) catch |err| return system_function.evalError(db, err);
    return .{ .text = "" };
}

/// pg_notification_queue_usage
pub fn queueUsage(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    return .{ .real = db.listener.channels.usage(db.io) };
}

pub const listening_function: SetFunction = .{
    .args_min = 0,
    .args_max = 0,
    .columns = &.{"pg_listening_channels"},
    .types = &.{.{ .column_type = .text }},
    .rows = listening,
};

fn listening(
    db: *Database,
    arena: Allocator,
    _: []const Value,
) EvalError![]const []const Value {
    const names = try db.listener.list(arena);
    const rows = try arena.alloc([]const Value, names.len);
    for (rows, names) |*row, name| row.* = try arena.dupe(Value, &.{.{ .text = name }});
    return rows;
}
