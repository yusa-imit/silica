//! The types that `CREATE DOMAIN` makes. A value of a domain is one of another type, its base, that
//! fulfils the conditions of the domain. Operators and functions only see the base.
//!
//! The base can be a domain too. Then a value has to fulfil the conditions of both.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const TypeModifier = catalog.TypeModifier;

pub const Domain = struct {
    name: []const u8,
    /// The type of its values. The domain of its modifier is the one that this one is made of.
    base: cast.Target,
    is_not_null: bool = false,
    /// What a column gets that has no DEFAULT of its own. Empty if there is nothing.
    default_sql: []const u8 = "",
    checks: []const Check = &.{},

    /// The type of a column or a value of the domain.
    pub fn target(self: *const Domain) cast.Target {
        var result = self.base;
        result.modifier.domain = self;
        return result;
    }

    pub fn parent(self: *const Domain) ?*const Domain {
        return self.base.modifier.domain;
    }

    /// Whether the domain is the one with the name, or is made of it.
    pub fn isOf(self: *const Domain, name: []const u8) bool {
        var next: ?*const Domain = self;
        while (next) |domain| : (next = domain.parent()) {
            if (std.mem.eql(u8, domain.name, name)) return true;
        }
        return false;
    }

    /// Whether every value of the base is one of the domain.
    pub fn takesAll(self: *const Domain) bool {
        var next: ?*const Domain = self;
        while (next) |domain| : (next = domain.parent()) {
            if (domain.is_not_null or domain.checks.len > 0) return false;
        }
        return true;
    }

    pub fn findCheck(self: *const Domain, name: []const u8) ?usize {
        for (self.checks, 0..) |*check, i| if (std.mem.eql(u8, check.name, name)) return i;
        return null;
    }
};

pub const Check = struct {
    name: []const u8,
    /// The condition. It reads the value as `VALUE`.
    sql: []const u8,
    /// NOT VALID: columns that are older than the condition may break it.
    is_not_valid: bool = false,
};

/// The name of the value in a condition.
pub const value_name = "value";

// ── The record of a domain ──

/// The first byte of a record. In one of Silica 2.0, it is the number of a type.
const mark = 0xFF;

const Flags = packed struct(u8) {
    is_not_null: bool = false,
    _: u7 = 0,
};

const CheckFlags = packed struct(u8) {
    is_not_valid: bool = false,
    _: u7 = 0,
};

pub fn write(gpa: Allocator, domain: *const Domain) Allocator.Error![]u8 {
    var record: std.ArrayList(u8) = .empty;
    errdefer record.deinit(gpa);
    const flags: Flags = .{ .is_not_null = domain.is_not_null };
    const base = &domain.base;
    try record.appendSlice(gpa, &.{ mark, @bitCast(flags), @backingInt(base.column_type) });
    try record.appendSlice(gpa, &base.modifier.toBytes());
    try writeText(gpa, &record, base.modifier.typeName());
    try writeText(gpa, &record, domain.default_sql);
    for (domain.checks) |*check| {
        const check_flags: CheckFlags = .{ .is_not_valid = check.is_not_valid };
        try record.append(gpa, @bitCast(check_flags));
        try writeText(gpa, &record, check.name);
        try writeText(gpa, &record, check.sql);
    }
    return record.toOwnedSlice(gpa);
}

fn writeText(gpa: Allocator, record: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    // The parser takes no text that is longer.
    std.mem.writeInt(u32, try record.addManyAsArray(gpa, 4), @intCast(text.len), .little);
    try record.appendSlice(gpa, text);
}

pub const Error = error{ OutOfMemory, InvalidSchemaData };

/// What a record has. `arena` owns the texts.
pub const Record = struct {
    /// Its base has neither the enumeration nor the domain that `type_name` is.
    domain: Domain,
    /// Empty for a type of the system.
    type_name: []const u8,
};

pub fn read(arena: Allocator, name: []const u8, record: []const u8) Error!Record {
    if (record.len < 4) return error.InvalidSchemaData;
    if (record[0] != mark) return readOld(arena, name, record);
    const flags: Flags = @bitCast(record[1]);
    var rest = record[3..];
    const modifier: TypeModifier = try .fromBytes(rest);
    rest = rest[TypeModifier.size..];
    const type_name = try takeText(arena, &rest);
    const default_sql = try takeText(arena, &rest);
    var checks: std.ArrayList(Check) = .empty;
    while (rest.len > 0) {
        const check_flags: CheckFlags = @bitCast(rest[0]);
        rest = rest[1..];
        const check_name = try takeText(arena, &rest);
        try checks.append(arena, .{
            .name = check_name,
            .sql = try takeText(arena, &rest),
            .is_not_valid = check_flags.is_not_valid,
        });
    }
    return .{ .type_name = type_name, .domain = .{
        .name = name,
        .base = .{
            .column_type = std.enums.fromInt(catalog.ColumnType, record[2]) orelse
                return error.InvalidSchemaData,
            .modifier = modifier,
        },
        .is_not_null = flags.is_not_null,
        .default_sql = default_sql,
        .checks = checks.items,
    } };
}

/// Silica 2.0 read the condition of a domain and forgot it, and no column could have the domain.
fn readOld(arena: Allocator, name: []const u8, record: []const u8) Error!Record {
    const data_type = ast.DataType.ofSilica2(record[0]) orelse return error.InvalidSchemaData;
    const len = std.mem.readInt(u16, record[2..4], .little);
    if (record.len != 4 + @as(usize, len)) return error.InvalidSchemaData;
    var checks: []const Check = &.{};
    if (record[1] != 0) checks = try arena.dupe(Check, &.{.{
        .name = try std.fmt.allocPrint(arena, "{s}_check", .{name}),
        .sql = try arena.dupe(u8, record[4..]),
    }});
    const base: cast.Target = .fromAst(data_type, .{});
    return .{ .type_name = "", .domain = .{ .name = name, .base = base, .checks = checks } };
}

fn takeText(arena: Allocator, rest: *[]const u8) Error![]const u8 {
    if (rest.len < 4) return error.InvalidSchemaData;
    const len = std.mem.readInt(u32, rest.*[0..4], .little);
    if (rest.len - 4 < len) return error.InvalidSchemaData;
    defer rest.* = rest.*[4 + len ..];
    return arena.dupe(u8, rest.*[4..][0..len]);
}

test "a record gives the domain back" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const domain: Domain = .{
        .name = "price",
        .base = .{ .column_type = .numeric, .modifier = .{ .precision = 10, .scale = 2 } },
        .is_not_null = true,
        .default_sql = "0",
        .checks = &.{
            .{ .name = "price_check", .sql = "VALUE >= 0" },
            .{ .name = "small", .sql = "VALUE < 1000", .is_not_valid = true },
        },
    };
    const record = try write(gpa, &domain);
    defer gpa.free(record);
    const found = try read(arena.allocator(), "price", record);
    try std.testing.expectEqualDeep(domain, found.domain);
    try std.testing.expectEqualStrings("", found.type_name);

    const without_checks = record.len - (1 + 4 + "price_check".len + 4 + "VALUE >= 0".len) -
        (1 + 4 + "small".len + 4 + "VALUE < 1000".len);
    for (0..record.len) |len| {
        if (len == without_checks) continue;
        if (len == record.len - (1 + 4 + "small".len + 4 + "VALUE < 1000".len)) continue;
        const cut = read(arena.allocator(), "price", record[0..len]);
        try std.testing.expectError(error.InvalidSchemaData, cut);
    }
}

test "a record of Silica 2.0 has only the type" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_]struct { u8, catalog.ColumnType }{
        .{ 0, .integer },   .{ 2, .real },     .{ 3, .text },  .{ 9, .timestamp },
        .{ 10, .interval }, .{ 11, .numeric }, .{ 13, .uuid }, .{ 18, .jsonb },
    }) |case| {
        const stored = [_]u8{ case[0], 0, 0, 0 };
        const read_domain = (try read(arena.allocator(), "d", &stored)).domain;
        try std.testing.expectEqual(case[1], read_domain.base.column_type);
    }
    const unknown = read(arena.allocator(), "d", &.{ 21, 0, 0, 0 });
    try std.testing.expectError(error.InvalidSchemaData, unknown);
    const record = [_]u8{ 3, 0, 0, 0 };
    const found = try read(arena.allocator(), "email", &record);
    try std.testing.expectEqual(catalog.ColumnType.text, found.domain.base.column_type);
    try std.testing.expect(found.domain.takesAll());
    const long = record ++ [_]u8{1};
    try std.testing.expectError(error.InvalidSchemaData, read(arena.allocator(), "email", &long));
}
