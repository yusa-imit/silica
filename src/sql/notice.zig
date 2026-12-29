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
    /// The notice about what the CASCADE of the statement drops, if there is one.
    cascade: ?Cascade = null,
    /// Whether something runs that the user has not asked for, and need not know of.
    is_quiet: bool = false,

    const Cascade = struct {
        index: usize,
        count: usize = 1,
        /// The first ones, a line for each.
        list: []const u8,

        /// As in PostgreSQL.
        const listed_max = 100;
    };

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

    /// Says that a CASCADE drops `what`, such as `view v`. A statement has one notice for all.
    fn addCascade(self: *Notices, what: []const u8) Allocator.Error!void {
        const gpa = self.arena.allocator();
        const text = try std.mem.concat(gpa, u8, &.{ "drop cascades to ", what });
        if (self.cascade == null) {
            const index = self.items.items.len;
            if (index == count_max) return;
            const only: Notice = .{ .level = .notice, .sqlstate = "00000".*, .message = text };
            try self.items.append(gpa, only);
            self.cascade = .{ .index = index, .list = text };
            return;
        }
        const cascade = &self.cascade.?;
        const notice = &self.items.items[cascade.index];
        cascade.count += 1;
        const rest_count = cascade.count -| Cascade.listed_max;
        if (rest_count == 0) {
            cascade.list = try std.mem.concat(gpa, u8, &.{ cascade.list, "\n", text });
            notice.detail = cascade.list;
        } else {
            const more = "{s}\nand {d} other object{s}";
            const ending = if (rest_count == 1) "" else "s";
            const args = .{ cascade.list, rest_count, ending };
            notice.detail = try std.fmt.allocPrint(gpa, more, args);
        }
        const all = "drop cascades to {d} other objects";
        notice.message = try std.fmt.allocPrint(gpa, all, .{cascade.count});
    }

    pub fn clear(self: *Notices) void {
        self.items = .empty;
        self.cascade = null;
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
    try tellAs(db, "00000", format, args);
}

/// `tell` with an SQLSTATE that says what it is about.
pub fn tellAs(
    db: *Database,
    sqlstate: *const [5:0]u8,
    comptime format: []const u8,
    args: anytype,
) Allocator.Error!void {
    const text = try std.fmt.allocPrint(db.allocator, format, args);
    defer db.allocator.free(text);
    try db.addNotice(&.{ .level = .notice, .sqlstate = sqlstate.*, .message = text });
}

/// Tells the user what IF EXISTS or IF NOT EXISTS leaves out, with the SQLSTATE that it would have
/// as an error in PostgreSQL if that is where the text comes from there, and else `00000`.
pub fn skip(
    db: *Database,
    sqlstate: *const [5:0]u8,
    comptime format: []const u8,
    args: anytype,
) Allocator.Error!void {
    try tellAs(db, sqlstate, format ++ ", skipping", args);
}

/// Tells the user that a statement has not done all that it says.
pub fn warn(
    db: *Database,
    sqlstate: *const [5:0]u8,
    comptime format: []const u8,
    args: anytype,
) Allocator.Error!void {
    const text = try std.fmt.allocPrint(db.allocator, format, args);
    defer db.allocator.free(text);
    try db.addNotice(&.{ .level = .warning, .sqlstate = sqlstate.*, .message = text });
}

/// Tells the user what goes with something that CASCADE drops, such as `view v`.
pub fn tellCascade(db: *Database, what: []const u8) Allocator.Error!void {
    if (db.showsNotice(.notice)) try db.notices.addCascade(what);
}

test "a notice about all that a CASCADE drops" {
    const testing = std.testing;
    var notices: Notices = .init(testing.allocator);
    defer notices.deinit();
    try notices.addCascade("view v");
    const notice = &notices.items.items[0];
    try testing.expectEqualStrings("drop cascades to view v", notice.message);
    try testing.expectEqualStrings("", notice.detail);
    try notices.addCascade("view w");
    try testing.expectEqualStrings("drop cascades to 2 other objects", notice.message);
    const both = "drop cascades to view v\ndrop cascades to view w";
    try testing.expectEqualStrings(both, notice.detail);
    for (2..101) |_| try notices.addCascade("view x");
    try testing.expectEqualStrings("drop cascades to 101 other objects", notice.message);
    try testing.expect(std.mem.endsWith(u8, notice.detail, "\nand 1 other object"));
    try notices.addCascade("view y");
    try testing.expect(std.mem.endsWith(u8, notice.detail, " view x\nand 2 other objects"));
    try testing.expectEqual(1, notices.items.items.len);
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
