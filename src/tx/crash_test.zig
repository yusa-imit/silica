//! What is left of a database when its process is killed.
//!
//! The operating system keeps what the process has written, whether it was flushed or not. So the
//! tests copy the files of a database while it is running, and open the copy. What a power cut
//! leaves is another matter: see `power_cut_test.zig`.

const std = @import("std");
const database_files = @import("../storage/database_files.zig");
const disk_fault_test = @import("disk_fault_test.zig");
const engine = @import("../sql/engine.zig");
const Database = engine.Database;
const Fixture = disk_fault_test.Fixture;
const contents = disk_fault_test.contents;
const exec = disk_fault_test.exec;
const allocator = std.testing.allocator;
const io = std.testing.io;

/// The small cache makes a transaction write its pages to the log before it ends.
const options: engine.OpenOptions = .{ .page_size = 1024, .cache_size = 16 };

const setup = [_][]const u8{
    "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
    "INSERT INTO t VALUES (1, 'one'), (2, 'two'), (3, 'three')",
};
const long_text = "'" ++ @as([2500]u8, @splat('x')) ++ "'";
const script = [_][]const u8{
    "INSERT INTO t " ++ disk_fault_test.many_rows,
    "CREATE UNIQUE INDEX by_id_and_v ON t (id, v)",
    "BEGIN",
    "INSERT INTO t VALUES (20, " ++ long_text ++ ")",
    "UPDATE t SET v = 'a longer text than there was before' WHERE id >= 100 AND id < 160",
    "CREATE TABLE u (id INTEGER)",
    "COMMIT",
    // The pages that it frees are still in use if the process ends here.
    "BEGIN",
    "DELETE FROM t WHERE id > 1",
    "INSERT INTO u VALUES (1)",
    "ROLLBACK",
    "UPDATE t SET v = 'short' WHERE id = 20",
    "DELETE FROM t WHERE id >= 130",
    "DROP TABLE u",
    "INSERT INTO t VALUES (10, 'ten')",
};

const Killed = struct {
    fixture: Fixture,
    path: []const u8,

    fn init() !Killed {
        var fixture = try Fixture.init();
        errdefer fixture.deinit();
        const path = try std.fs.path.join(allocator, &.{ fixture.directory, "killed.db" });
        return .{ .fixture = fixture, .path = path };
    }

    fn deinit(self: *Killed) void {
        allocator.free(self.path);
        self.fixture.deinit();
    }

    fn expect(self: *const Killed, expected: []const u8) !void {
        var db = try Database.open(io, allocator, self.path, options);
        defer db.close();
        const found = try contents(&db);
        defer allocator.free(found);
        try std.testing.expectEqualStrings(expected, found);
    }

    /// The last file of the log.
    fn lastSegment(self: *const Killed) !std.Io.File {
        const log_path = try database_files.logPath(self.path);
        defer allocator.free(log_path);
        const dir = try std.Io.Dir.cwd().openDir(io, log_path, .{ .iterate = true });
        defer dir.close(io);
        var last: [64]u8 = @splat(0);
        var last_length: usize = 0;
        var entries = dir.iterate();
        while (try entries.next(io)) |entry| {
            if (std.mem.lessThan(u8, entry.name, last[0..last_length])) continue;
            @memcpy(last[0..entry.name.len], entry.name);
            last_length = entry.name.len;
        }
        return dir.openFile(io, last[0..last_length], .{ .mode = .read_write });
    }
};

test "after every statement, what is committed is there and nothing else" {
    // With few pages in the log, commits copy them to the file.
    for ([_]u32{ 8, 1000 }) |write_back_pages| {
        var killed = try Killed.init();
        defer killed.deinit();
        var running = options;
        running.write_back_pages = write_back_pages;
        var db = try Database.open(io, allocator, killed.fixture.path, running);
        defer db.close();
        for (setup) |sql| try exec(&db, sql);
        var committed = try contents(&db);
        defer allocator.free(committed);
        for (script) |sql| {
            errdefer std.log.err("after {s}", .{sql});
            try exec(&db, sql);
            if (db.current_txn == null) {
                const now = try contents(&db);
                allocator.free(committed);
                committed = now;
            }
            try database_files.copy(killed.fixture.path, killed.path);
            try killed.expect(committed);
            // It was closed. What is in the file is all there is now.
            try killed.expect(committed);
        }
    }
}

test "a process that is killed right after open finds everything the next time" {
    var killed = try Killed.init();
    defer killed.deinit();
    var db = try Database.open(io, allocator, killed.fixture.path, options);
    defer db.close();
    for (setup ++ script) |sql| try exec(&db, sql);
    const committed = try contents(&db);
    defer allocator.free(committed);

    const middle = try std.mem.concat(allocator, u8, &.{ killed.path, "2" });
    defer allocator.free(middle);
    try database_files.copy(killed.fixture.path, middle);
    {
        var second = try Database.open(io, allocator, middle, options);
        defer second.close();
        try database_files.copy(middle, killed.path);
        try killed.expect(committed);
        try exec(&second, "BEGIN");
        try exec(&second, "DELETE FROM t");
        try database_files.copy(middle, killed.path);
        try killed.expect(committed);
    }
}

test "a commit that is cut short in the log is not there, and those before it are" {
    var killed = try Killed.init();
    defer killed.deinit();
    var db = try Database.open(io, allocator, killed.fixture.path, options);
    defer db.close();
    for (setup) |sql| try exec(&db, sql);
    const before = try contents(&db);
    defer allocator.free(before);
    try database_files.copy(killed.fixture.path, killed.path);
    const length_before = length: {
        const file = try killed.lastSegment();
        defer file.close(io);
        break :length try file.length(io);
    };
    try exec(&db, "INSERT INTO t VALUES (10, 'ten')");
    const after = try contents(&db);
    defer allocator.free(after);

    const missing = [_]u64{ 1, 8, 40, 600, 1500 };
    for (missing) |count| {
        try database_files.copy(killed.fixture.path, killed.path);
        const file = try killed.lastSegment();
        const length = try file.length(io);
        try std.testing.expect(length - count > length_before);
        try file.setLength(io, length - count);
        file.close(io);
        try killed.expect(before);
    }
    // Whatever follows the last commit was never one.
    for ([_]u8{ 0, 0xFF }) |byte| {
        try database_files.copy(killed.fixture.path, killed.path);
        const file = try killed.lastSegment();
        const rest: [100]u8 = @splat(byte);
        try file.writePositionalAll(io, &rest, try file.length(io));
        file.close(io);
        try killed.expect(after);
    }
}
