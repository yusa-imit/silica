//! A policy of row security, and its record in the catalog.
//!
//! Numbers are little-endian.
//!
//!   the table: its length (u16) and its name
//!   kind: u8, with `has_roles` if there are some behind the rest
//!   command: u8
//!   USING and WITH CHECK, each: whether it is there: u8, and then its length (u32) and its text
//!   the count of the roles: u16, and for each its length (u16) and its name
//!
//! Silica 2.0 does not know the mark, and ends when it comes to one. So it does not show rows to
//! everybody that are there for some.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const count16 = @import("table_record.zig").count16;

pub const StoredPolicy = struct {
    policy_name: []const u8,
    table_name: []const u8,
    policy_type: ast.PolicyType = .permissive,
    command: ast.PolicyCommand = .all,
    /// The conditions as SQL.
    using_expr: ?[]const u8 = null,
    with_check_expr: ?[]const u8 = null,
    /// Empty if it is for everybody.
    roles: []const []const u8 = &.{},

    pub fn ofStatement(stmt: *const ast.CreatePolicyStmt) StoredPolicy {
        return .{
            .policy_name = stmt.policy_name,
            .table_name = stmt.table_name,
            .policy_type = stmt.policy_type,
            .command = stmt.command,
            .using_expr = stmt.using_expr_sql,
            .with_check_expr = stmt.with_check_expr_sql,
            .roles = stmt.roles,
        };
    }

    pub fn names(self: *const StoredPolicy, role: []const u8) bool {
        return for (self.roles) |name| {
            if (std.mem.eql(u8, name, role)) break true;
        } else false;
    }
};

const has_roles = 0x80;

pub const WriteError = error{ OutOfMemory, DefinitionTooLarge };

/// The caller owns the result.
pub fn write(gpa: Allocator, policy: *const StoredPolicy) WriteError![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    writeRecord(&out.writer, policy) catch |err| return switch (err) {
        // An Allocating writer can only fail for lack of memory.
        error.WriteFailed => error.OutOfMemory,
        error.DefinitionTooLarge => error.DefinitionTooLarge,
    };
    return out.toOwnedSlice();
}

fn writeRecord(
    out: *std.Io.Writer,
    policy: *const StoredPolicy,
) (std.Io.Writer.Error || error{DefinitionTooLarge})!void {
    try writeName(out, policy.table_name);
    const mark: u8 = if (policy.roles.len > 0) has_roles else 0;
    try out.writeByte(@as(u8, @backingInt(policy.policy_type)) | mark);
    try out.writeByte(@backingInt(policy.command));
    for ([_]?[]const u8{ policy.using_expr, policy.with_check_expr }) |sql| {
        try out.writeByte(@intFromBool(sql != null));
        const text = sql orelse continue;
        // The parser takes no text that is longer.
        try out.writeInt(u32, @intCast(text.len), .little);
        try out.writeAll(text);
    }
    if (policy.roles.len == 0) return;
    try out.writeInt(u16, try count16(policy.roles.len), .little);
    for (policy.roles) |name| try writeName(out, name);
}

fn writeName(
    out: *std.Io.Writer,
    name: []const u8,
) (std.Io.Writer.Error || error{DefinitionTooLarge})!void {
    try out.writeInt(u16, try count16(name.len), .little);
    try out.writeAll(name);
}

/// What `write` has written. `arena` owns the roles, and the rest points into `record`.
pub fn read(
    arena: Allocator,
    policy_name: []const u8,
    record: []const u8,
) error{ OutOfMemory, InvalidSchemaData }!StoredPolicy {
    var in: Reader = .{ .rest = record };
    var policy: StoredPolicy = .{ .policy_name = policy_name, .table_name = try in.text(u16) };
    const kind = try in.number(u8);
    policy.policy_type = std.enums.fromInt(ast.PolicyType, kind & ~@as(u8, has_roles)) orelse
        return error.InvalidSchemaData;
    policy.command = std.enums.fromInt(ast.PolicyCommand, try in.number(u8)) orelse
        return error.InvalidSchemaData;
    for ([_]*?[]const u8{ &policy.using_expr, &policy.with_check_expr }) |sql| {
        if (try in.number(u8) == 0) continue;
        const text = try in.text(u32);
        if (text.len > 0) sql.* = text;
    }
    if (kind & has_roles == 0) return policy;
    const roles = try arena.alloc([]const u8, try in.number(u16));
    for (roles) |*name| name.* = try in.text(u16);
    if (roles.len == 0) return error.InvalidSchemaData;
    policy.roles = roles;
    return policy;
}

const Reader = struct {
    rest: []const u8,

    fn number(self: *Reader, comptime Int: type) error{InvalidSchemaData}!Int {
        const size = @sizeOf(Int);
        if (self.rest.len < size) return error.InvalidSchemaData;
        defer self.rest = self.rest[size..];
        return std.mem.readInt(Int, self.rest[0..size], .little);
    }

    fn text(self: *Reader, comptime Length: type) error{InvalidSchemaData}![]const u8 {
        const length = try self.number(Length);
        if (self.rest.len < length) return error.InvalidSchemaData;
        defer self.rest = self.rest[length..];
        return self.rest[0..length];
    }
};

const testing = std.testing;

test "the record of a policy" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const old: StoredPolicy = .{
        .policy_name = "p",
        .table_name = "app.t",
        .policy_type = .restrictive,
        .command = .update,
        .using_expr = "id > 0",
    };
    const old_record = "\x05\x00app.t\x01\x03\x01\x06\x00\x00\x00id > 0\x00";
    try testing.expectEqualStrings(old_record, try write(gpa, &old));
    try testing.expectEqualDeep(old, try read(gpa, "p", old_record));

    var new = old;
    new.roles = &.{ "reader", "kim" };
    const record = try write(gpa, &new);
    try testing.expectEqualDeep(new, try read(gpa, "p", record));
    // An older version finds no such kind.
    try testing.expectEqual(0x81, record[7]);
    for (0..record.len) |len| {
        try testing.expectError(error.InvalidSchemaData, read(gpa, "p", record[0..len]));
    }
}
