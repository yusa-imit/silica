//! What a statement tells its user besides its answer, such as RAISE NOTICE in a function.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Database = @import("engine.zig").Database;

pub const Level = enum {
    debug,
    log,
    info,
    notice,
    warning,

    pub fn name(self: Level) []const u8 {
        return switch (self) {
            .debug => "DEBUG",
            .log => "LOG",
            .info => "INFO",
            .notice => "NOTICE",
            .warning => "WARNING",
        };
    }
};

pub const Notice = struct {
    level: Level,
    sqlstate: [5:0]u8,
    message: []const u8,
    /// Empty if there is none, as the hint.
    detail: []const u8 = "",
    hint: []const u8 = "",
};

/// The notices that nobody has read yet.
pub const Notices = struct {
    arena: std.heap.ArenaAllocator,
    items: std.ArrayList(Notice) = .empty,

    /// More of them are left out, because nobody may ever read them.
    const count_max = 10_000;

    pub fn init(gpa: Allocator) Notices {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(self: *Notices) void {
        self.arena.deinit();
    }

    pub fn add(self: *Notices, notice: *const Notice) Allocator.Error!void {
        if (self.items.items.len == count_max) return;
        const gpa = self.arena.allocator();
        try self.items.append(gpa, .{
            .level = notice.level,
            .sqlstate = notice.sqlstate,
            .message = try gpa.dupe(u8, notice.message),
            .detail = try gpa.dupe(u8, notice.detail),
            .hint = try gpa.dupe(u8, notice.hint),
        });
    }

    pub fn clear(self: *Notices) void {
        self.items = .empty;
        _ = self.arena.reset(.retain_capacity);
    }

    /// Whether a setting of client_min_messages lets the user see a level.
    pub fn isShown(level: Level, setting: []const u8) bool {
        if (level == .info) return true;
        const wanted: Level = if (std.mem.startsWith(u8, setting, "debug"))
            .debug
        else if (std.mem.eql(u8, setting, "error"))
            return false
        else
            std.meta.stringToEnum(Level, setting) orelse .notice;
        // The order of PostgreSQL for a client: debug, log, notice, warning.
        return @backingInt(level) >= @backingInt(wanted);
    }
};

/// Tells the user something that is no mistake.
pub fn tell(db: *Database, comptime format: []const u8, args: anytype) Allocator.Error!void {
    const text = try std.fmt.allocPrint(db.allocator, format, args);
    defer db.allocator.free(text);
    try db.addNotice(&.{ .level = .notice, .sqlstate = "00000".*, .message = text });
}

test "client_min_messages says which notices are shown" {
    const isShown = Notices.isShown;
    try std.testing.expect(isShown(.notice, "notice"));
    try std.testing.expect(isShown(.warning, "notice"));
    try std.testing.expect(!isShown(.debug, "notice"));
    try std.testing.expect(!isShown(.log, "notice"));
    try std.testing.expect(isShown(.debug, "debug1"));
    try std.testing.expect(!isShown(.warning, "error"));
    try std.testing.expect(isShown(.info, "error"));
}
