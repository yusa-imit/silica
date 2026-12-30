//! A trigger and its record in the catalog.
//!
//! Numbers are little-endian, and a text has its length (u32) before it.
//!
//!   0xffff: u16, version: u8, flags: u8, events: u8, table, name, WHEN
//!   count: u16, columns behind UPDATE OF
//!   the function and count: u16, its arguments, or the statements
//!   from version 2: the names behind OLD TABLE and NEW TABLE, constraint: u8
//!   for a constraint trigger: the table behind FROM
//!
//! A trigger without any of the last ones has version 1.
//!
//! The name of a record is the table, a zero byte and the name of the trigger. Older records begin
//! with the length of their table (u16), have only one event, and have the name of the trigger.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const count16 = @import("table_record.zig").count16;

pub const Events = std.EnumSet(ast.TriggerEvent);

pub const StoredTrigger = struct {
    name: []const u8,
    table: []const u8,
    timing: ast.TriggerTiming,
    events: Events,
    /// Those behind UPDATE OF. Without any, each column counts.
    update_columns: []const []const u8 = &.{},
    transition: ast.TransitionNames = .{},
    level: ast.TriggerLevel,
    /// Null if it is no constraint trigger.
    constraint: ?ast.TriggerConstraint = null,
    /// Empty if there is none.
    when_sql: []const u8 = "",
    action: ast.TriggerAction,
    is_enabled: bool = true,
    /// The name of its record. Empty for one that has none yet.
    record_name: []const u8 = "",

    pub fn of(stmt: *const ast.CreateTriggerStmt) StoredTrigger {
        return .{
            .name = stmt.name,
            .table = stmt.table_name,
            .timing = stmt.timing,
            .events = stmt.events,
            .update_columns = stmt.update_columns,
            .transition = stmt.transition,
            .level = stmt.level,
            .constraint = stmt.constraint,
            .when_sql = stmt.when_condition_sql orelse "",
            .action = stmt.action,
        };
    }

    /// The name for a new record. The caller owns it.
    pub fn newRecordName(self: *const StoredTrigger, gpa: Allocator) Allocator.Error![]u8 {
        return std.mem.concat(gpa, u8, &.{ self.table, "\x00", self.name });
    }

    pub fn before(_: void, a: *const StoredTrigger, b: *const StoredTrigger) bool {
        const order = std.mem.order(u8, a.table, b.table);
        return if (order == .eq) std.mem.lessThan(u8, a.name, b.name) else order == .lt;
    }
};

const mark = 0xffff;
const version_now = 2;

const Flags = packed struct(u8) {
    timing: enum(u2) { before, after, instead_of },
    is_for_statement: bool,
    is_enabled: bool,
    calls_function: bool,
    _: u3 = 0,
};

/// How a constraint trigger is stored. All bits are 0 for another one.
const ConstraintBits = packed struct(u8) {
    is_there: bool = false,
    is_deferrable: bool = false,
    is_deferred: bool = false,
    _: u5 = 0,
};

const Writer = std.Io.Writer;

/// The caller owns the result.
pub fn write(
    gpa: Allocator,
    trigger: *const StoredTrigger,
) error{ OutOfMemory, DefinitionTooLarge }![]u8 {
    var out: Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    writeRecord(&out.writer, trigger) catch |err| return switch (err) {
        // An Allocating writer can only fail for lack of memory.
        error.WriteFailed => error.OutOfMemory,
        error.DefinitionTooLarge => error.DefinitionTooLarge,
    };
    return out.toOwnedSlice();
}

fn writeRecord(
    out: *Writer,
    trigger: *const StoredTrigger,
) (Writer.Error || error{DefinitionTooLarge})!void {
    const flags: Flags = .{
        .timing = switch (trigger.timing) {
            .before => .before,
            .after => .after,
            .instead_of => .instead_of,
        },
        .is_for_statement = trigger.level == .statement,
        .is_enabled = trigger.is_enabled,
        .calls_function = trigger.action == .function,
    };
    var events: u8 = 0;
    var each = trigger.events.iterator();
    while (each.next()) |event| events |= @as(u8, 1) << @backingInt(event);
    try out.writeInt(u16, mark, .little);
    const has_more = !trigger.transition.isEmpty() or trigger.constraint != null;
    const version: u8 = if (has_more) version_now else 1;
    try out.writeAll(&.{ version, @bitCast(flags), events });
    for ([_][]const u8{ trigger.table, trigger.name, trigger.when_sql }) |text| {
        try writeText(out, text);
    }
    try writeTexts(out, trigger.update_columns);
    switch (trigger.action) {
        .statements => |sql| try writeText(out, sql),
        .function => |*call| {
            try writeText(out, call.name);
            try writeTexts(out, call.arguments);
        },
    }
    if (!has_more) return;
    try writeText(out, trigger.transition.old);
    try writeText(out, trigger.transition.new);
    const constraint = trigger.constraint orelse return out.writeByte(0);
    const bits: ConstraintBits = .{
        .is_there = true,
        .is_deferrable = constraint.flags.is_deferrable,
        .is_deferred = constraint.flags.is_deferred,
    };
    try out.writeByte(@bitCast(bits));
    try writeText(out, constraint.from);
}

fn writeTexts(
    out: *Writer,
    texts: []const []const u8,
) (Writer.Error || error{DefinitionTooLarge})!void {
    try out.writeInt(u16, try count16(texts.len), .little);
    for (texts) |text| try writeText(out, text);
}

fn writeText(out: *Writer, text: []const u8) Writer.Error!void {
    // The parser takes no text that is longer.
    try out.writeInt(u32, @intCast(text.len), .little);
    try out.writeAll(text);
}

/// What a record has. It borrows from `record` and `record_name`, and `arena` owns the rest.
pub fn read(arena: Allocator, record_name: []const u8, record: []const u8) Error!StoredTrigger {
    var in: Reader = .{ .arena = arena, .rest = record };
    if (record.len < 2) return error.InvalidSchemaData;
    const is_new = std.mem.readInt(u16, record[0..2], .little) == mark;
    var trigger = if (is_new) try in.readNew() else try in.readOld();
    if (!is_new) trigger.name = record_name;
    trigger.record_name = record_name;
    return trigger;
}

pub const Error = error{ OutOfMemory, InvalidSchemaData };

const Reader = struct {
    arena: Allocator,
    rest: []const u8,

    fn readNew(self: *Reader) Error!StoredTrigger {
        _ = try self.number(u16);
        const version = try self.number(u8);
        if (version == 0 or version > version_now) return error.InvalidSchemaData;
        const flag_bits = try self.number(u8);
        if (flag_bits & 3 == 3) return error.InvalidSchemaData;
        const flags: Flags = @bitCast(flag_bits);
        const event_bits = try self.number(u8);
        var events: Events = .empty;
        for (std.enums.values(ast.TriggerEvent)) |event| {
            const bit = @as(u8, 1) << @backingInt(event);
            if (event_bits & bit != 0) events.insert(event);
        }
        const table = try self.text(u32);
        const name = try self.text(u32);
        const when_sql = try self.text(u32);
        var trigger: StoredTrigger = .{
            .name = name,
            .table = table,
            .timing = switch (flags.timing) {
                .before => .before,
                .after => .after,
                .instead_of => .instead_of,
            },
            .events = events,
            .update_columns = try self.texts(u32),
            .level = if (flags.is_for_statement) .statement else .row,
            .when_sql = when_sql,
            .action = if (flags.calls_function)
                .{ .function = .{ .name = try self.text(u32), .arguments = try self.texts(u32) } }
            else
                .{ .statements = try self.text(u32) },
            .is_enabled = flags.is_enabled,
        };
        if (version > 1) try self.readMore(&trigger);
        return trigger;
    }

    fn readMore(self: *Reader, trigger: *StoredTrigger) Error!void {
        trigger.transition = .{ .old = try self.text(u32), .new = try self.text(u32) };
        const bits: ConstraintBits = @bitCast(try self.number(u8));
        if (!bits.is_there) return;
        const flags: ast.ConstraintFlags =
            .{ .is_deferrable = bits.is_deferrable, .is_deferred = bits.is_deferred };
        trigger.constraint = .{ .flags = flags, .from = try self.text(u32) };
    }

    /// The record of Silica 2.0.
    fn readOld(self: *Reader) Error!StoredTrigger {
        const table = try self.text(u16);
        const timing = try self.oneOf(ast.TriggerTiming);
        const event = try self.oneOf(ast.TriggerEvent);
        const update_columns = try self.texts(u16);
        const level = try self.oneOf(ast.TriggerLevel);
        const when_sql = if (try self.number(u8) == 1) try self.text(u32) else "";
        return .{
            .name = "",
            .table = table,
            .timing = timing,
            .events = .initOne(event),
            .update_columns = update_columns,
            .level = level,
            .when_sql = when_sql,
            .action = .{ .statements = try self.text(u32) },
            .is_enabled = try self.number(u8) != 0,
        };
    }

    fn oneOf(self: *Reader, comptime T: type) Error!T {
        return std.enums.fromInt(T, try self.number(u8)) orelse error.InvalidSchemaData;
    }

    fn number(self: *Reader, comptime T: type) Error!T {
        if (self.rest.len < @sizeOf(T)) return error.InvalidSchemaData;
        defer self.rest = self.rest[@sizeOf(T)..];
        return std.mem.readInt(T, self.rest[0..@sizeOf(T)], .little);
    }

    fn text(self: *Reader, comptime Length: type) Error![]const u8 {
        const len = try self.number(Length);
        if (self.rest.len < len) return error.InvalidSchemaData;
        defer self.rest = self.rest[len..];
        return self.rest[0..len];
    }

    fn texts(self: *Reader, comptime Length: type) Error![]const []const u8 {
        const result = try self.arena.alloc([]const u8, try self.number(u16));
        for (result) |*one| one.* = try self.text(Length);
        return result;
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;

test "a record gives the trigger back" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const trigger: StoredTrigger = .{
        .name = "keep",
        .table = "posts",
        .timing = .before,
        .events = .initMany(&.{ .insert, .update }),
        .update_columns = &.{ "title", "body" },
        .level = .row,
        .when_sql = "NEW.id > 1",
        .action = .{ .function = .{ .name = "touch", .arguments = &.{ "a", "" } } },
        .is_enabled = false,
        .record_name = "posts\x00keep",
    };
    const record = try write(gpa, &trigger);
    defer gpa.free(record);
    const found = try read(arena_state.allocator(), trigger.record_name, record);
    try testing.expectEqualDeep(trigger, found);
    for (0..record.len) |len| {
        const cut = read(arena_state.allocator(), "", record[0..len]);
        try testing.expectError(error.InvalidSchemaData, cut);
    }
}

test "a record has the transition tables and the constraint" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const triggers = [_]StoredTrigger{ .{
        .name = "count",
        .table = "posts",
        .timing = .after,
        .events = .initOne(.update),
        .transition = .{ .old = "before", .new = "after" },
        .level = .statement,
        .action = .{ .function = .{ .name = "count", .arguments = &.{} } },
        .record_name = "posts\x00count",
    }, .{
        .name = "last",
        .table = "posts",
        .timing = .after,
        .events = .initOne(.insert),
        .level = .row,
        .constraint = .{
            .flags = .{ .is_deferrable = true, .is_deferred = true },
            .from = "users",
        },
        .action = .{ .function = .{ .name = "look", .arguments = &.{"a"} } },
        .record_name = "posts\x00last",
    } };
    for (&triggers) |*trigger| {
        const record = try write(gpa, trigger);
        defer gpa.free(record);
        const found = try read(arena_state.allocator(), trigger.record_name, record);
        try testing.expectEqualDeep(trigger.*, found);
        for (0..record.len) |len| {
            const cut = read(arena_state.allocator(), "", record[0..len]);
            try testing.expectError(error.InvalidSchemaData, cut);
        }
    }
}

test "a record of Silica 2.0 has one event and its statements" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const record = [_]u8{ 1, 0, 't', 1, 1, 1, 0, 1, 0, 'n', 0, 0, 8, 0, 0, 0 } ++ "SELECT 1".* ++
        [_]u8{1};
    const found = try read(arena_state.allocator(), "old", &record);
    try testing.expectEqualDeep(StoredTrigger{
        .name = "old",
        .table = "t",
        .timing = .after,
        .events = .initOne(.update),
        .update_columns = &.{"n"},
        .level = .row,
        .action = .{ .statements = "SELECT 1" },
        .record_name = "old",
    }, found);
}
