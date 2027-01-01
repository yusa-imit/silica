//! Which files belong to a database: the lock on the main file, a WAL file that another process
//! left, and the copy that `Database.backup` makes.

const std = @import("std");
const database_files = @import("../storage/database_files.zig");
const engine_mod = @import("engine.zig");
const Database = engine_mod.Database;
const OpenOptions = engine_mod.OpenOptions;
const allocator = std.testing.allocator;
const io = std.testing.io;
const Dir = std.Io.Dir;

const Fixture = struct {
    tmp: std.testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    directory: []const u8,

    fn init() !Fixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var arena: std.heap.ArenaAllocator = .init(allocator);
        errdefer arena.deinit();
        const directory = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
        return .{ .tmp = tmp, .arena = arena, .directory = directory };
    }

    fn deinit(self: *Fixture) void {
        self.arena.deinit();
        self.tmp.cleanup();
    }

    /// The path stays valid until `deinit`.
    fn path(self: *Fixture, name: []const u8) ![]const u8 {
        return std.fs.path.join(self.arena.allocator(), &.{ self.directory, name });
    }

    fn exists(self: *Fixture, name: []const u8) bool {
        self.tmp.dir.access(io, name, .{}) catch return false;
        return true;
    }

    /// Make `name` and its WAL file as a process leaves them that commits two rows and is killed.
    fn killedDatabase(self: *Fixture, name: []const u8) ![]const u8 {
        const running = try self.path("running.db");
        try database_files.delete(running);
        const killed = try self.path(name);
        var db = try Database.open(io, allocator, running, .{ .wal_mode = true });
        defer db.close();
        try exec(&db, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
        try exec(&db, "INSERT INTO t VALUES (1), (2)");
        try database_files.copy(running, killed);
        return killed;
    }
};

fn exec(db: *Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(allocator);
}

fn expectRowCount(expected: i64, db: *Database) !void {
    var result = try db.exec("SELECT count(*) FROM t");
    defer result.close(allocator);
    var row = (try result.rows.?.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(expected, row.values[0].integer);
}

test "a database file is open once at a time" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    const path = try fixture.path("test.db");
    {
        var db = try Database.open(io, allocator, path, .{});
        defer db.close();
        for ([_]bool{ false, true }) |wal_mode| try std.testing.expectError(
            error.FileLocked,
            Database.open(io, allocator, path, .{ .wal_mode = wal_mode }),
        );
        // The first one is not affected.
        try exec(&db, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
    }
    var db = try Database.open(io, allocator, path, .{});
    defer db.close();
    try expectRowCount(0, &db);
}

test "databases in memory do not lock each other out" {
    var first = try Database.open(io, allocator, ":memory:", .{});
    defer first.close();
    var second = try Database.open(io, allocator, ":memory:", .{ .wal_mode = true });
    defer second.close();
    try exec(&second, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
    try std.testing.expectError(error.FileNotFound, Dir.cwd().access(io, ":memory:-wal", .{}));
}

test "commits in a WAL file count without wal_mode too" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    const path = try fixture.killedDatabase("test.db");
    {
        var db = try Database.open(io, allocator, path, .{ .wal_mode = false });
        defer db.close();
        try std.testing.expect(!fixture.exists("test.db-wal"));
        try expectRowCount(2, &db);
        try exec(&db, "INSERT INTO t VALUES (3)");
    }
    for ([_]bool{ true, false }) |wal_mode| {
        var db = try Database.open(io, allocator, path, .{ .wal_mode = wal_mode });
        defer db.close();
        try expectRowCount(3, &db);
    }
}

test "the files of the log can be seen" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var db = try Database.open(io, allocator, try fixture.path("test.db"), .{});
    defer db.close();
    try exec(&db, "CREATE TABLE t (id INTEGER)");
    try exec(&db, "INSERT INTO t SELECT 1 FROM pg_ls_waldir() WHERE name <> '' AND size > 0 " ++
        "AND now() - modification < INTERVAL '1 h' LIMIT 1");
    try expectRowCount(1, &db);
    var other = try Database.open(io, allocator, ":memory:", .{});
    defer other.close();
    try exec(&other, "CREATE TABLE t AS SELECT * FROM pg_ls_waldir()");
    try expectRowCount(0, &other);
}

test "a symbolic link to a database finds its WAL file" {
    // Windows allows links only to administrators.
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var fixture = try Fixture.init();
    defer fixture.deinit();
    const path = try fixture.killedDatabase("test.db");
    try fixture.tmp.dir.symLink(io, "test.db", "link.db", .{});
    {
        var db = try Database.open(io, allocator, try fixture.path("link.db"), .{
            .wal_mode = true,
        });
        defer db.close();
        try expectRowCount(2, &db);
        try exec(&db, "INSERT INTO t VALUES (3)");
        try std.testing.expect(fixture.exists("test.db-wal"));
        try std.testing.expect(!fixture.exists("link.db-wal"));
    }
    var db = try Database.open(io, allocator, path, .{ .wal_mode = true });
    defer db.close();
    try expectRowCount(3, &db);
}

test "a symbolic link to a file that is not there makes the database where it points to" {
    // Windows allows links only to administrators.
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var fixture = try Fixture.init();
    defer fixture.deinit();
    try fixture.tmp.dir.symLink(io, "test.db", "link.db", .{});
    {
        var db = try Database.open(io, allocator, try fixture.path("link.db"), .{});
        defer db.close();
        try exec(&db, "CREATE TABLE t (id INTEGER)");
        try exec(&db, "INSERT INTO t VALUES (1)");
    }
    const link = try fixture.tmp.dir.statFile(io, "link.db", .{ .follow_symlinks = false });
    try std.testing.expectEqual(.sym_link, link.kind);
    var db = try Database.open(io, allocator, try fixture.path("test.db"), .{});
    defer db.close();
    try expectRowCount(1, &db);
}

test "the WAL file of a deleted database is kept, but not used" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // A log that is set aside is logged as a warning.
    defer std.testing.log_level = log_level;

    var fixture = try Fixture.init();
    defer fixture.deinit();
    for ([_]bool{ false, true }) |wal_mode| {
        const path = try fixture.killedDatabase("test.db");
        try Dir.cwd().deleteFile(io, path);
        {
            var db = try Database.open(io, allocator, path, .{ .wal_mode = wal_mode });
            defer db.close();
            try std.testing.expect(fixture.exists("test.db-wal-set-aside-1"));
            try exec(&db, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
            try exec(&db, "INSERT INTO t VALUES (7)");
        }
        var db = try Database.open(io, allocator, path, .{ .wal_mode = wal_mode });
        defer db.close();
        try expectRowCount(1, &db);
        try fixture.tmp.dir.deleteTree(io, "test.db-wal-set-aside-1");
        try Dir.cwd().deleteFile(io, path);
    }
}

test "backup copies what is committed, wherever it is" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    const Case = struct { path: []const u8, copy_name: []const u8, wal_mode: bool };
    for ([_]Case{
        .{ .path = ":memory:", .copy_name = "memory.db", .wal_mode = false },
        .{ .path = try fixture.path("a.db"), .copy_name = "a_copy.db", .wal_mode = false },
        .{ .path = try fixture.path("b.db"), .copy_name = "b_copy.db", .wal_mode = true },
    }) |case| {
        const copy_path = try fixture.path(case.copy_name);
        var db = try Database.open(io, allocator, case.path, .{ .wal_mode = case.wal_mode });
        defer db.close();
        try exec(&db, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
        try exec(&db, "INSERT INTO t VALUES (1), (2)");

        try exec(&db, "BEGIN");
        try exec(&db, "INSERT INTO t VALUES (3)");
        try std.testing.expectError(error.TransactionInProgress, db.backup(copy_path));
        try exec(&db, "ROLLBACK");
        try std.testing.expect(!fixture.exists(case.copy_name));

        try db.backup(copy_path);
        try exec(&db, "INSERT INTO t VALUES (4)");
        try std.testing.expectError(error.PathAlreadyExists, db.backup(copy_path));

        var copy = try Database.open(io, allocator, copy_path, .{});
        defer copy.close();
        try expectRowCount(2, &copy);
        try exec(&copy, "INSERT INTO t VALUES (3)");
        try expectRowCount(3, &db);
    }
}

test "backup does not make a file that an old WAL file would be applied to" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    const old = try fixture.killedDatabase("copy.db");
    try Dir.cwd().deleteFile(io, old);
    var db = try Database.open(io, allocator, try fixture.path("test.db"), .{});
    defer db.close();
    try std.testing.expectError(error.PathAlreadyExists, db.backup(old));
    try std.testing.expect(!fixture.exists("copy.db"));
}
