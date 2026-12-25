//! What a database with a WAL does when the disk fails.
//!
//! A statement that fails has to say so and change nothing, the database has to go on when the
//! disk works again, and what was reported as committed has to stay. Each test runs a script again
//! and again and lets another write or fsync fail each time. A second database, in memory and
//! without faults, runs the statements that have succeeded and tells what the first has to contain.

const std = @import("std");
const engine_mod = @import("../sql/engine.zig");
const FaultyDisk = @import("faulty_disk.zig").FaultyDisk;
const wal_mod = @import("wal.zig");
const Wal = wal_mod.Wal;
const Database = engine_mod.Database;
const Alignment = std.mem.Alignment;
const allocator = std.testing.allocator;
const real_io = std.testing.io;

/// The small cache makes the database write pages in the middle of a statement. The auto-vacuum
/// runs after several of them.
const options: engine_mod.OpenOptions = .{
    .wal_mode = true,
    .page_size = 512,
    .cache_size = 12,
    .auto_vacuum = .{ .threshold = 1, .scale_factor = 0, .min_commit_interval = 1 },
};

const setup = [_][]const u8{
    "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
    "INSERT INTO t VALUES (1, 'one'), (2, 'two'), (3, 'three')",
};

const script = [_][]const u8{
    "INSERT INTO t VALUES (10, 'ten')",
    "UPDATE t SET v = 'changed' WHERE id = 1",
    "INSERT INTO t " ++ many_rows,
    "INSERT INTO t VALUES (1, 'duplicate')",
    "CREATE INDEX by_v ON t (v)",
    "BEGIN",
    "INSERT INTO t VALUES (20, 'twenty')",
    "UPDATE t SET v = 'a longer text than there was before' WHERE id >= 100 AND id < 160",
    "DELETE FROM t WHERE id = 2",
    "COMMIT",
    "BEGIN",
    "DELETE FROM t WHERE id >= 120",
    "ROLLBACK",
    "DELETE FROM t WHERE id >= 130",
    "VACUUM",
    "INSERT INTO t VALUES (30, 'thirty')",
};

pub const many_rows = blk: {
    @setEvalBranchQuota(100_000);
    var text: []const u8 = "VALUES (100, 'row')";
    for (101..180) |i| text = text ++ std.fmt.comptimePrint(", ({d}, 'row')", .{i});
    break :blk text;
};

pub const Fixture = struct {
    tmp: std.testing.TmpDir,
    directory: [:0]u8,
    path: []u8,
    wal_path: []u8,

    pub fn init() !Fixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const directory = try tmp.dir.realPathFileAlloc(real_io, ".", allocator);
        errdefer allocator.free(directory);
        const path = try std.fs.path.join(allocator, &.{ directory, "test.db" });
        errdefer allocator.free(path);
        const wal_path = try std.mem.concat(allocator, u8, &.{ path, "-wal" });
        return .{ .tmp = tmp, .directory = directory, .path = path, .wal_path = wal_path };
    }

    pub fn deinit(self: *Fixture) void {
        allocator.free(self.wal_path);
        allocator.free(self.path);
        allocator.free(self.directory);
        self.tmp.cleanup();
    }

    fn open(self: *const Fixture, io: std.Io) !Database {
        return Database.open(io, allocator, self.path, options);
    }

    /// What a new process finds after this one was killed now. Caller frees it.
    fn contentsAfterKill(self: *const Fixture) ![]u8 {
        const cwd = std.Io.Dir.cwd();
        const path = try std.fs.path.join(allocator, &.{ self.directory, "killed.db" });
        defer allocator.free(path);
        const wal_path = try std.mem.concat(allocator, u8, &.{ path, "-wal" });
        defer allocator.free(wal_path);
        try cwd.copyFile(self.path, cwd, path, real_io, .{});
        try cwd.copyFile(self.wal_path, cwd, wal_path, real_io, .{});

        var db = try Database.open(real_io, allocator, path, options);
        defer db.close();
        return contents(&db);
    }
};

pub fn exec(db: *Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(allocator);
}

/// All rows, and what a lookup by the primary key finds for some of them. Caller frees it.
pub fn contents(db: *Database) ![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(allocator);
    try appendRows(db, "SELECT id, v FROM t ORDER BY id", &text);
    for ([_]u32{ 1, 2, 10, 20, 30, 100, 125, 159, 179 }) |id| {
        var buffer: [64]u8 = undefined;
        try appendRows(
            db,
            try std.fmt.bufPrint(&buffer, "SELECT id, v FROM t WHERE id = {d}", .{id}),
            &text,
        );
    }
    return text.toOwnedSlice(allocator);
}

fn appendRows(db: *Database, sql: []const u8, text: *std.ArrayList(u8)) !void {
    var result = try db.exec(sql);
    defer result.close(allocator);
    while (try result.rows.?.next()) |row_value| {
        var row = row_value;
        defer row.deinit();
        try text.print(allocator, "{d}={s} ", .{ row.values[0].integer, row.values[1].text });
    }
    try text.append(allocator, '\n');
}

fn expectSameContents(expected: *Database, db: *Database) !void {
    const expected_text = try contents(expected);
    defer allocator.free(expected_text);
    const text = try contents(db);
    defer allocator.free(text);
    try std.testing.expectEqualStrings(expected_text, text);
}

/// Run a statement in both databases. If it fails in `db`, the other one must not see it.
fn execBoth(db: *Database, model: *Database, sql: []const u8) !void {
    const was_in_transaction = db.current_txn != null;
    if (exec(db, sql)) {
        try exec(model, sql);
    } else |err| {
        if (was_in_transaction and db.current_txn == null) try exec(model, "ROLLBACK");
        if (err == error.UniqueConstraintViolation) {
            try std.testing.expectError(err, exec(model, sql));
        }
    }
    try std.testing.expectEqual(db.current_txn != null, model.current_txn != null);
}

/// Run the script with `fail_count` failures after `skip_count` calls. Returns false if the script
/// has ended before the first one.
fn runWithFailures(skip_count: usize, fail_count: usize) !bool {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var model = try Database.open(real_io, allocator, ":memory:", .{});
    defer model.close();
    var disk: FaultyDisk = .init();
    defer disk.deinit();

    var db = try fixture.open(disk.io());
    var is_open = true;
    defer if (is_open) db.close();
    for (setup) |sql| try execBoth(&db, &model, sql);

    disk.failNext(skip_count, fail_count);
    for (script, 0..) |sql, i| {
        // Let some of the commits copy the WAL to the main file.
        if (i % 3 == 2) db.next_checkpoint = 0;
        try execBoth(&db, &model, sql);
        // No statement can look into a transaction that has failed.
        if (db.current_txn) |txn| if (txn.is_failed) continue;
        disk.is_paused = true;
        defer disk.is_paused = false;
        expectSameContents(&model, &db) catch |err| {
            std.debug.print("{d} failures after {d} calls, {s}\n", .{
                fail_count, skip_count, sql,
            });
            return err;
        };
    }
    const has_failed = disk.hasFailed();

    disk.heal();
    try std.testing.expect(!db.is_unusable);
    try execBoth(&db, &model, "INSERT INTO t VALUES (1000, 'after the failure')");
    try expectSameContents(&model, &db);

    const expected = try contents(&model);
    defer allocator.free(expected);
    const after_kill = try fixture.contentsAfterKill();
    defer allocator.free(after_kill);
    try std.testing.expectEqualStrings(expected, after_kill);

    is_open = false;
    db.close();
    var reopened = try fixture.open(real_io);
    defer reopened.close();
    try expectSameContents(&model, &reopened);
    return has_failed;
}

/// The script writes a few hundred times. Letting each of them fail takes minutes: set this to 1
/// after a change to the commit.
const stride = 37;

test "a statement whose write or fsync fails changes nothing, and the next ones work" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // Errors of the disk are logged as warnings.
    defer std.testing.log_level = log_level;

    var skip_count: usize = 0;
    while (try runWithFailures(skip_count, 1)) skip_count += stride;
    try std.testing.expect(skip_count > script.len);
}

test "while the disk is full, statements fail and the committed rows stay" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // Errors of the disk are logged as warnings.
    defer std.testing.log_level = log_level;

    var skip_count: usize = 0;
    while (try runWithFailures(skip_count, std.math.maxInt(usize))) skip_count += stride;
    try std.testing.expect(skip_count > script.len);
}

test "close keeps the WAL file if the main file cannot be written" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // Errors of the disk are logged as warnings.
    defer std.testing.log_level = log_level;

    var skip_count: usize = 0;
    while (true) : (skip_count += 1) {
        var fixture = try Fixture.init();
        defer fixture.deinit();
        var disk: FaultyDisk = .init();
        defer disk.deinit();
        {
            var db = try fixture.open(disk.io());
            defer db.close();
            for (setup) |sql| try exec(&db, sql);
            disk.failNext(skip_count, std.math.maxInt(usize));
        }

        var db = try fixture.open(real_io);
        defer db.close();
        const text = try contents(&db);
        defer allocator.free(text);
        try std.testing.expect(std.mem.startsWith(u8, text, "1=one 2=two 3=three \n"));
        if (!disk.hasFailed()) break;
    }
    try std.testing.expect(skip_count > 3);
}

test "an I/O error while the WAL file is read does not delete it" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // Errors of the disk are logged as warnings.
    defer std.testing.log_level = log_level;

    var fixture = try Fixture.init();
    defer fixture.deinit();
    {
        var disk: FaultyDisk = .init();
        defer disk.deinit();
        var db = try fixture.open(disk.io());
        defer db.close();
        for (setup) |sql| try exec(&db, sql);
        disk.failNext(0, std.math.maxInt(usize)); // So that `close` leaves the WAL file.
    }

    var vtable = real_io.vtable.*;
    vtable.fileReadPositional = struct {
        fn read(
            userdata: ?*anyopaque,
            file: std.Io.File,
            data: []const []u8,
            offset: u64,
        ) std.Io.File.ReadPositionalError!usize {
            // Only the WAL file is read from its start with a buffer of the size of its header.
            if (data[0].len == 32) return error.InputOutput;
            return real_io.vtable.fileReadPositional(userdata, file, data, offset);
        }
    }.read;
    const broken_io: std.Io = .{ .userdata = real_io.userdata, .vtable = &vtable };
    try std.testing.expectError(error.InputOutput, fixture.open(broken_io));

    var db = try fixture.open(real_io);
    defer db.close();
    const text = try contents(&db);
    defer allocator.free(text);
    try std.testing.expect(std.mem.startsWith(u8, text, "1=one 2=two 3=three \n"));
}

test "frames of a commit that failed are not in the file when the next ones are written" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // Errors of the disk are logged as warnings.
    defer std.testing.log_level = log_level;

    var fixture = try Fixture.init();
    defer fixture.deinit();
    var disk: FaultyDisk = .init();
    defer disk.deinit();
    var wal = try Wal.init(disk.io(), allocator, fixture.path, 512);
    defer wal.deinit();
    const page: [512]u8 = @splat('p');
    try wal.writeFrame(1, &page);
    try wal.commit(2);

    // The last of these frames says that it is a commit. Only the fsync fails, and the file cannot
    // be shortened either.
    for (2..5) |id| try wal.writeFrame(@intCast(id), &page);
    disk.failNext(2, std.math.maxInt(usize));
    try std.testing.expectError(error.InputOutput, wal.commit(5));
    wal.rollback();

    // With the old frames after it, a new one could become part of a commit after a power cut.
    try std.testing.expectError(error.InputOutput, wal.writeFrame(6, &page));
    disk.heal();
    try wal.writeFrame(6, &page);
    const frame_size = wal_mod.WAL_FRAME_HEADER_SIZE + page.len;
    const stat = try std.Io.Dir.cwd().statFile(real_io, fixture.wal_path, .{});
    try std.testing.expectEqual(wal_mod.WAL_HEADER_SIZE + 2 * frame_size, stat.size);
}

test "a schema change in a transaction does not commit its rows" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var db = try fixture.open(real_io);
    defer db.close();
    for (setup) |sql| try exec(&db, sql);

    try exec(&db, "BEGIN");
    try exec(&db, "INSERT INTO t VALUES (4, 'not committed')");
    try exec(&db, "CREATE TABLE u (id INTEGER)");
    const text = try fixture.contentsAfterKill();
    defer allocator.free(text);
    try std.testing.expect(std.mem.startsWith(u8, text, "1=one 2=two 3=three \n"));
}

test "ROLLBACK takes back the rows of a table that has a new name" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var db = try fixture.open(real_io);
    defer db.close();
    for (setup) |sql| try exec(&db, sql);

    try exec(&db, "BEGIN");
    try exec(&db, "DELETE FROM t WHERE id = 1");
    try exec(&db, "SAVEPOINT s");
    try exec(&db, "INSERT INTO t VALUES (4, 'four')");
    try exec(&db, "ALTER TABLE t RENAME TO u");
    try exec(&db, "INSERT INTO u VALUES (5, 'five')");
    try exec(&db, "ROLLBACK TO s");
    try exec(&db, "ALTER TABLE u RENAME TO t");
    try exec(&db, "ROLLBACK");
    // In this process, the rows of a transaction that was aborted are hidden in any case.
    const text = try fixture.contentsAfterKill();
    defer allocator.free(text);
    try std.testing.expect(std.mem.startsWith(u8, text, "1=one 2=two 3=three \n"));
}

/// Fails one allocation. `std.testing.FailingAllocator` fails all that follow too.
const OneFailure = struct {
    child: std.mem.Allocator,
    /// Allocations until the one that fails.
    countdown: ?usize = null,

    fn allocator_(self: *OneFailure) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }

    fn alloc(context: *anyopaque, len: usize, alignment: Alignment, address: usize) ?[*]u8 {
        const self: *OneFailure = @ptrCast(@alignCast(context));
        if (self.countdown) |countdown| {
            self.countdown = if (countdown == 0) null else countdown - 1;
            if (countdown == 0) return null;
        }
        return self.child.rawAlloc(len, alignment, address);
    }

    fn resize(context: *anyopaque, m: []u8, a: Alignment, len: usize, address: usize) bool {
        const self: *OneFailure = @ptrCast(@alignCast(context));
        return self.child.rawResize(m, a, len, address);
    }

    fn remap(context: *anyopaque, m: []u8, a: Alignment, len: usize, address: usize) ?[*]u8 {
        const self: *OneFailure = @ptrCast(@alignCast(context));
        return self.child.rawRemap(m, a, len, address);
    }

    fn free(context: *anyopaque, m: []u8, alignment: Alignment, address: usize) void {
        const self: *OneFailure = @ptrCast(@alignCast(context));
        self.child.rawFree(m, alignment, address);
    }
};

/// Run a transaction with a schema change in which one allocation fails, and return how many it
/// made until then.
fn runWithoutMemory(schema_change: []const u8, countdown: usize) !usize {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit(); // This is not about leaks.
    var memory: OneFailure = .{ .child = arena.allocator() };
    var db = try Database.open(real_io, memory.allocator_(), fixture.path, options);
    defer db.close();
    for (setup) |sql| _ = try db.exec(sql);
    _ = try db.exec("CREATE INDEX by_v ON t (v)");
    _ = try db.exec("BEGIN");

    memory.countdown = countdown;
    const outcome = db.exec(schema_change);
    const count = countdown - (memory.countdown orelse 0);
    memory.countdown = null;
    // A COMMIT that succeeds after an error must not save half of the change.
    _ = db.exec("COMMIT") catch {};
    try std.testing.expectEqual(null, db.current_txn);

    const text = try fixture.contentsAfterKill();
    defer allocator.free(text);
    std.testing.expect(std.mem.startsWith(u8, text, "1=one 2=two 3=three \n")) catch |err| {
        std.debug.print("{s}, allocation {d}: {any}\n", .{ schema_change, countdown, outcome });
        return err;
    };
    return count;
}

test "a schema change that runs out of memory in a transaction does not damage the table" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // The commit that fails is logged as a warning.
    defer std.testing.log_level = log_level;

    const schema_changes = [_][]const u8{
        "CREATE INDEX second ON t (v)",
        "DROP INDEX by_v",
        "REINDEX TABLE t",
        "ALTER TABLE t ADD COLUMN w INTEGER",
        "CREATE TABLE u AS SELECT * FROM t",
    };
    for (schema_changes) |schema_change| {
        const count = try runWithoutMemory(schema_change, std.math.maxInt(usize));
        try std.testing.expect(count > 10);
        for (0..count) |countdown| _ = try runWithoutMemory(schema_change, countdown);
    }
}
