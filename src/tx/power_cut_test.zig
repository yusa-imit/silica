//! What a power cut leaves of a database.
//!
//! `strata.testing.power_cut` knows, for every file, what the last fsync has put on the disk and
//! what was written since. A power cut can leave any of the latter: some sectors and not others,
//! and a new file with or without its name.
//!
//! At the calls that change a file, the tests make files as a power cut can leave them at that
//! moment and open them. Every statement that has reported success has to be there, and the one
//! that is running as a whole or not at all.
//!
//! This is about disks that keep what an fsync has reported as written.

const std = @import("std");
const strata = @import("strata");
const database_files = @import("../storage/database_files.zig");
const engine = @import("../sql/engine.zig");
const disk_fault_test = @import("disk_fault_test.zig");
const Database = engine.Database;
const FaultIo = strata.testing.fault_io.FaultIo;
const Fixture = disk_fault_test.Fixture;
const Io = std.Io;
const contents = disk_fault_test.contents;
const exec = disk_fault_test.exec;
const power_cut = strata.testing.power_cut;
const allocator = std.testing.allocator;
const real_io = std.testing.io;

/// The small cache makes a transaction write its pages before it ends, and with few pages in the
/// log, commits copy them to the file.
const options: engine.OpenOptions = .{
    .page_size = 1024,
    .cache_size = 16,
    .write_back_pages = 24,
};

/// Which of the calls that change a file are looked at: the first ones, and then every `stride`-th.
/// After a change to how transactions are stored, set this to 1 and use ReleaseSafe.
const stride = 7;
const always_checked = 60;

const reopen = "reopen";
const script = [_][]const u8{
    "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
    "INSERT INTO t VALUES (1, 'one'), (2, 'two'), (3, 'three')",
    "INSERT INTO t " ++ disk_fault_test.many_rows,
    "CREATE INDEX by_v ON t (v)",
    reopen,
    "UPDATE t SET v = 'changed' WHERE id = 1",
    "BEGIN",
    "INSERT INTO t VALUES (20, 'twenty')",
    "UPDATE t SET v = 'a longer text than there was before' WHERE id >= 100 AND id < 160",
    "ALTER TABLE t RENAME TO other",
    "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
    "INSERT INTO t SELECT id, v FROM other WHERE id <> 2",
    "DROP TABLE other",
    "COMMIT",
    // This one fails when most of its rows are in the log.
    "INSERT INTO t " ++ disk_fault_test.many_rows ++ ", (1, 'duplicate')",
    "INSERT INTO t VALUES (10, 'ten')",
    "BEGIN",
    "DELETE FROM t WHERE id >= 120",
    "ROLLBACK",
    "DELETE FROM t WHERE id >= 130",
    reopen,
    "REINDEX TABLE t",
    "INSERT INTO t VALUES (30, 'thirty')",
    "UPDATE t SET v = 'short'",
};

/// A disk that is looked at before every change.
const Disk = struct {
    fixture: Fixture,
    directory: Io.Dir,
    model: power_cut.Disk,
    fault_io: FaultIo,
    /// The functions of `fault_io`, or the ones here, which go on to them.
    vtable: Io.VTable,
    random: std.Random.DefaultPrng,
    /// What a database may contain after a power cut: before or after the running statement.
    /// Null while there is none.
    expected: ?[2][]const u8 = null,
    call_count: usize = 0,
    image_count: usize = 0,
    /// The functions of an `Io` cannot return the errors of a test.
    failure: ?anyerror = null,

    /// In place, because its parts point to each other. What is in `fixture` is on the disk.
    fn init(self: *Disk, fixture: Fixture, seed: u64) !void {
        self.* = .{
            .fixture = fixture,
            .directory = try Io.Dir.cwd().openDir(real_io, fixture.directory, .{
                .iterate = true,
            }),
            .model = undefined,
            .fault_io = undefined,
            .vtable = undefined,
            .random = .init(seed),
        };
        self.model.init(allocator);
        try self.model.adopt_tree(real_io, self.directory, "after");
        self.fault_io.init(real_io, .{
            .write = .none,
            .read = .none,
            .after_calls = 0,
            .disk = &self.model,
        });
        self.vtable = self.fault_io.vtable;
        const vtable = &self.vtable;
        vtable.dirCreateDir = createDir;
        vtable.dirCreateFile = createFile;
        vtable.dirDeleteDir = deleteDir;
        vtable.dirDeleteFile = deleteFile;
        vtable.fileSetLength = setLength;
        vtable.fileSync = sync;
        vtable.fileWritePositional = writePositional;
        // Silica needs these too, and they change nothing.
        vtable.dirRealPathFile = realPathFile;
        vtable.dirStatFile = statFile;
        vtable.now = now;
        vtable.random = randomBytes;
    }

    fn deinit(self: *Disk) void {
        self.model.deinit();
        self.directory.close(real_io);
        self.fixture.deinit();
    }

    fn open(self: *Disk, open_options: engine.OpenOptions) !Database {
        const io: Io = .{ .userdata = &self.fault_io, .vtable = &self.vtable };
        return Database.open(io, allocator, self.fixture.path, open_options);
    }

    // ── Power cuts ─────────────────────────

    /// Called before every change of a file.
    fn cutPower(self: *Disk) void {
        defer self.call_count += 1;
        if (self.failure != null) return;
        if (self.call_count >= always_checked and self.call_count % stride != 0) return;
        const expected = self.expected orelse return;
        const random = self.random.random();
        const losses = [_]power_cut.Loss{
            .everything,
            .nothing,
            .{ .random = .{ .source = random, .stale = false, .only = null } },
            .{ .random = .{ .source = random, .stale = false, .only = null } },
            .{ .random = .{ .source = random, .stale = true, .only = null } },
            .{ .random = .{ .source = random, .stale = true, .only = "after" } },
            .{ .random = .{ .source = random, .stale = true, .only = "after/test.db-wal" } },
        };
        for (losses) |loss| {
            self.expectAfterPowerCut(expected, loss) catch |err| {
                std.debug.print("call {d}, {t}\n", .{ self.call_count, loss });
                self.failure = err;
                return;
            };
        }
    }

    fn expectAfterPowerCut(self: *Disk, expected: [2][]const u8, loss: power_cut.Loss) !void {
        defer self.directory.deleteTree(real_io, "after") catch {};
        try self.model.survive(real_io, self.directory, loss);
        self.image_count += 1;

        const path = try std.fs.path.join(allocator, &.{
            self.fixture.directory, "after", "test.db",
        });
        defer allocator.free(path);
        var db = try Database.open(real_io, allocator, path, options);
        defer db.close();
        const found = try contents(&db);
        defer allocator.free(found);
        for (expected) |text| if (std.mem.eql(u8, text, found)) return;
        std.debug.print("found:\n{s}\nexpected:\n{s}\n", .{ found, expected[0] });
        std.debug.print("or:\n{s}\n", .{expected[1]});
        return error.WrongContentsAfterPowerCut;
    }

    // ── Functions of the Io ───────────────────

    fn from(userdata: ?*anyopaque) *Disk {
        const fault_io: *FaultIo = @ptrCast(@alignCast(userdata.?));
        return @fieldParentPtr("fault_io", fault_io);
    }

    fn createDir(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        permissions: Io.Dir.Permissions,
    ) Io.Dir.CreateDirError!void {
        const self = from(userdata);
        self.cutPower();
        return self.fault_io.vtable.dirCreateDir(userdata, dir, path, permissions);
    }

    fn createFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        create_options: Io.Dir.CreateFileOptions,
    ) Io.File.OpenError!Io.File {
        const self = from(userdata);
        self.cutPower();
        if (!std.fs.path.isAbsolute(path)) {
            return self.fault_io.vtable.dirCreateFile(userdata, dir, path, create_options);
        }
        // The model knows a file by its directory and its name there.
        std.debug.assert(std.mem.eql(u8, path, self.fixture.path));
        const name = std.fs.path.basename(path);
        return self.fault_io.vtable.dirCreateFile(userdata, self.directory, name, create_options);
    }

    fn deleteDir(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
    ) Io.Dir.DeleteDirError!void {
        const self = from(userdata);
        self.cutPower();
        return self.fault_io.vtable.dirDeleteDir(userdata, dir, path);
    }

    fn deleteFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
    ) Io.Dir.DeleteFileError!void {
        const self = from(userdata);
        self.cutPower();
        return self.fault_io.vtable.dirDeleteFile(userdata, dir, path);
    }

    fn writePositional(
        userdata: ?*anyopaque,
        file: Io.File,
        header: []const u8,
        data: []const []const u8,
        splat: usize,
        offset: u64,
    ) Io.File.WritePositionalError!usize {
        const self = from(userdata);
        self.cutPower();
        const next = self.fault_io.vtable.fileWritePositional;
        return next(userdata, file, header, data, splat, offset);
    }

    fn setLength(
        userdata: ?*anyopaque,
        file: Io.File,
        length: u64,
    ) Io.File.SetLengthError!void {
        const self = from(userdata);
        self.cutPower();
        return self.fault_io.vtable.fileSetLength(userdata, file, length);
    }

    fn sync(userdata: ?*anyopaque, file: Io.File) Io.File.SyncError!void {
        const self = from(userdata);
        self.cutPower();
        return self.fault_io.vtable.fileSync(userdata, file);
    }

    fn realPathFile(
        _: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        buffer: []u8,
    ) Io.Dir.RealPathFileError!usize {
        return real_io.vtable.dirRealPathFile(real_io.userdata, dir, path, buffer);
    }

    fn statFile(
        _: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        stat_options: Io.Dir.StatFileOptions,
    ) Io.Dir.StatFileError!Io.File.Stat {
        return real_io.vtable.dirStatFile(real_io.userdata, dir, path, stat_options);
    }

    fn now(_: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
        return real_io.vtable.now(real_io.userdata, clock);
    }

    fn randomBytes(_: ?*anyopaque, buffer: []u8) void {
        real_io.vtable.random(real_io.userdata, buffer);
    }
};

fn execOrReject(db: *Database, sql: []const u8) !void {
    exec(db, sql) catch |err| if (err != error.UniqueConstraintViolation) return err;
}

/// What is committed after each statement of the script. The caller frees them.
fn committedContents() ![script.len][]u8 {
    var texts: [script.len][]u8 = undefined;
    var count: usize = 0;
    errdefer for (texts[0..count]) |text| allocator.free(text);

    var model = try Database.open(real_io, allocator, ":memory:", .{});
    defer model.close();
    for (script, &texts, 0..) |sql, *text, i| {
        if (!std.mem.eql(u8, sql, reopen)) try execOrReject(&model, sql);
        text.* = if (model.current_txn == null)
            try contents(&model)
        else
            try allocator.dupe(u8, texts[i - 1]);
        count += 1;
    }
    return texts;
}

test "committed statements are there after a power cut at any moment" {
    var disk: Disk = undefined;
    try disk.init(try Fixture.init(), 1);
    defer disk.deinit();
    const committed = try committedContents();
    defer for (committed) |text| allocator.free(text);

    var db = try disk.open(options);
    var is_open = true;
    defer if (is_open) db.close();
    for (script, 0..) |sql, i| {
        // Without the table, there is nothing to compare.
        if (i > 0) disk.expected = .{ committed[i - 1], committed[i] };
        if (std.mem.eql(u8, sql, reopen)) {
            db.close();
            is_open = false;
            db = try disk.open(options);
            is_open = true;
        } else try execOrReject(&db, sql);
        if (disk.failure) |err| {
            std.debug.print("while running: {s}\n", .{sql});
            return err;
        }
    }
    disk.expected = @splat(committed[script.len - 1]);
    db.close();
    is_open = false;
    if (disk.failure) |err| return err;
    try std.testing.expect(disk.image_count > 200);
}

test "a power cut while open reads the log of a killed process loses nothing" {
    var killed = try Fixture.init();
    defer killed.deinit();
    var disk: Disk = undefined;
    const committed = committed: {
        var fixture = try Fixture.init();
        errdefer fixture.deinit();
        var db = try Database.open(real_io, allocator, killed.path, options);
        defer db.close();
        for (script[0..4]) |sql| try exec(&db, sql);
        try database_files.copy(killed.path, fixture.path);
        const committed = try contents(&db);
        errdefer allocator.free(committed);
        try disk.init(fixture, 2);
        break :committed committed;
    };
    defer allocator.free(committed);
    defer disk.deinit();

    disk.expected = @splat(committed);
    for (0..2) |_| {
        var db = try disk.open(options);
        db.close();
        if (disk.failure) |err| return err;
    }
    try std.testing.expect(disk.image_count > 20);
}

test "a commit does not rely on what a process that did not wait for the disk has written" {
    var disk: Disk = undefined;
    try disk.init(try Fixture.init(), 3);
    defer disk.deinit();
    {
        var not_durable = options;
        not_durable.wal_mode = false;
        var db = try disk.open(not_durable);
        defer db.close();
        for (script[0..4]) |sql| try exec(&db, sql);
    }
    var db = try disk.open(options);
    defer db.close();
    try exec(&db, "INSERT INTO t VALUES (10, 'ten')");
    const after = try contents(&db);
    defer allocator.free(after);
    disk.expected = @splat(after);
    defer disk.expected = null;
    disk.call_count = 0;
    try exec(&db, "CREATE TABLE u (id INTEGER)");
    if (disk.failure) |err| return err;
    try std.testing.expect(disk.image_count > 5);
}
