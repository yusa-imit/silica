//! A setting as `pg_settings` shows it. Programs that look after a server read numbers there and do
//! not take the units of SHOW apart.

const std = @import("std");
const manager = @import("manager.zig");

const Allocator = std.mem.Allocator;
const Definition = manager.Definition;
const testing = std.testing;

/// The lowest or the highest value of a setting, as PostgreSQL shows it.
pub const Limit = struct {
    number: f64,

    pub fn format(limit: Limit, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        if (limit.number == std.math.floatMax(f64)) return writer.writeAll("1.79769e+308");
        return writer.print("{d}", .{limit.number});
    }
};

pub const Shown = struct {
    setting: []const u8,
    /// What the numbers count.
    unit: ?[]const u8,
    context: []const u8,
    vartype: []const u8,
    source: []const u8,
    min_val: ?[]const u8 = null,
    max_val: ?[]const u8 = null,
    enumvals: ?[]const []const u8 = null,
    boot_val: []const u8,
    reset_val: []const u8,

    /// `value` and `initial` are as SHOW prints them.
    pub fn of(
        arena: Allocator,
        definition: *const Definition,
        value: []const u8,
        initial: []const u8,
    ) !Shown {
        const default = try manager.canonical(arena, definition, definition.default, "");
        // Something else than SET has changed a fixed one.
        const reset = if (definition.is_fixed) value else initial;
        const unit = manager.unitOf(definition);
        var shown: Shown = .{
            .setting = try manager.withoutUnit(arena, definition, value),
            .unit = unit,
            .context = contextOf(definition),
            .vartype = typeOf(definition),
            .source = sourceOf(definition, value, default),
            .boot_val = try manager.withoutUnit(arena, definition, default),
            .reset_val = try manager.withoutUnit(arena, definition, reset),
        };
        switch (definition.kind) {
            .integer, .kilobytes, .milliseconds => |range| {
                const size: i64 = if (definition.is_in_blocks) 8 else 1;
                shown.min_val = try print(arena, @divFloor(range.min, size));
                shown.max_val = try print(arena, @divFloor(range.max, size));
            },
            .real => |range| {
                shown.min_val = try print(arena, Limit{ .number = range.min });
                shown.max_val = try print(arena, Limit{ .number = range.max });
            },
            .choice => |groups| {
                const words = try arena.alloc([]const u8, groups.len);
                for (words, groups) |*word, group| word.* = group[0];
                shown.enumvals = words;
            },
            .text, .boolean, .time_zone, .names, .date_style => {},
        }
        return shown;
    }

    fn print(arena: Allocator, number: anytype) ![]const u8 {
        const format = if (@TypeOf(number) == Limit) "{f}" else "{d}";
        return std.fmt.allocPrint(arena, format, .{number});
    }

    fn contextOf(definition: *const Definition) []const u8 {
        if (!definition.is_fixed) return "user";
        return if (definition.is_in_blocks) "postmaster" else "internal";
    }

    fn typeOf(definition: *const Definition) []const u8 {
        return switch (definition.kind) {
            .boolean => "bool",
            .integer, .kilobytes, .milliseconds => "integer",
            .real => "real",
            .choice => "enum",
            .text, .time_zone, .names, .date_style => "string",
        };
    }

    fn sourceOf(definition: *const Definition, value: []const u8, default: []const u8) []const u8 {
        if (std.mem.eql(u8, value, default)) return "default";
        return if (definition.is_fixed) "override" else "session";
    }
};

test "an amount is a number and a unit" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const time: Definition = .{
        .name = "patience",
        .kind = .{ .milliseconds = .{ .min = 0, .max = 2147483647 } },
        .default = "1min",
        .description = "",
    };
    const patience: Shown = try .of(arena, &time, "5s", "90s");
    try testing.expectEqualDeep(Shown{
        .setting = "5000",
        .unit = "ms",
        .context = "user",
        .vartype = "integer",
        .source = "session",
        .min_val = "0",
        .max_val = "2147483647",
        .boot_val = "60000",
        .reset_val = "90000",
    }, patience);

    const memory: Definition = .{
        .name = "room",
        .kind = .{ .kilobytes = .{ .min = 128, .max = 1 << 20 } },
        .default = "8MB",
        .description = "",
        .is_fixed = true,
        .is_in_blocks = true,
    };
    const room: Shown = try .of(arena, &memory, "128MB", "8MB");
    try testing.expectEqualDeep(Shown{
        .setting = "16384",
        .unit = "8kB",
        .context = "postmaster",
        .vartype = "integer",
        .source = "override",
        .min_val = "16",
        .max_val = "131072",
        .boot_val = "1024",
        .reset_val = "16384",
    }, room);
}

test "a choice names what it can be" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const definition: Definition = .{
        .name = "mood",
        .kind = .{ .choice = &.{ &.{"good"}, &.{ "bad", "awful" } } },
        .default = "good",
        .description = "",
    };
    const mood: Shown = try .of(arena_state.allocator(), &definition, "good", "good");
    try testing.expectEqualStrings("enum", mood.vartype);
    try testing.expectEqualStrings("default", mood.source);
    try testing.expectEqualDeep(@as([]const []const u8, &.{ "good", "bad" }), mood.enumvals.?);
    try testing.expectEqual(null, mood.unit);
}
