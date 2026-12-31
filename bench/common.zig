//! What the benchmarks share.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const silica = @import("silica");
const Database = silica.engine.Database;

/// A database in a file that is gone afterwards.
pub const TemporaryFile = struct {
    db: Database,
    io: Io,
    name: []const u8,

    pub fn open(
        io: Io,
        gpa: Allocator,
        name: []const u8,
        options: silica.engine.OpenOptions,
    ) !TemporaryFile {
        remove(io, name);
        return .{ .db = try .open(io, gpa, name, options), .io = io, .name = name };
    }

    pub fn close(self: *TemporaryFile) void {
        self.db.close();
        remove(self.io, self.name);
    }

    fn remove(io: Io, name: []const u8) void {
        var buffer: [64]u8 = undefined;
        const log = std.fmt.bufPrint(&buffer, "{s}-wal", .{name}) catch return;
        Io.Dir.cwd().deleteFile(io, name) catch {};
        Io.Dir.cwd().deleteTree(io, log) catch {};
    }
};

pub fn run(db: *Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(db.allocator);
}

/// Reads all rows, as a program would.
pub fn countRows(result: *silica.engine.QueryResult) !u64 {
    var count: u64 = 0;
    while (try result.rows.?.next()) |found| : (count += 1) {
        var row = found;
        row.deinit();
    }
    return count;
}
