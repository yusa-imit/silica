//! What a power cut leaves of a database.
//!
//! The disk of these tests knows, for every file, what the last fsync has put on the disk and what
//! was written since. A power cut can leave any of the latter: of each write, some sectors and not
//! others. The entry of a file in its directory can be missing until the directory is flushed.
//!
//! At the calls that change a file, the tests make files as a power cut can leave them at that
//! moment and open them. Every statement that has reported success has to be there, and the one
//! that is running as a whole or not at all.
//!
//! This is about disks that keep what an fsync has reported as written.

const std = @import("std");
const engine_mod = @import("../sql/engine.zig");
const disk_fault_test = @import("disk_fault_test.zig");
const Fixture = disk_fault_test.Fixture;
const contents = disk_fault_test.contents;
const exec = disk_fault_test.exec;
const Database = engine_mod.Database;
const Io = std.Io;
const allocator = std.testing.allocator;
const real_io = std.testing.io;

/// The small cache makes the database write pages in the middle of a statement.
const options: engine_mod.OpenOptions = .{ .page_size = 1024, .cache_size = 24 };

/// The most that a disk writes as a whole.
const sector_size = 512;

/// Which of the calls that change a file are looked at: the first ones, and then every `stride`-th.
/// After a change to the commit or the checkpoint, set this to 1 and use ReleaseSafe.
const stride = 13;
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
    "DELETE FROM t WHERE id = 2",
    "COMMIT",
    // This one fails when most of its rows are in the WAL.
    "INSERT INTO t " ++ disk_fault_test.many_rows ++ ", (1, 'duplicate')",
    "INSERT INTO t VALUES (10, 'ten')",
    "BEGIN",
    "DELETE FROM t WHERE id >= 120",
    "ROLLBACK",
    "DELETE FROM t WHERE id >= 130",
    reopen,
    "VACUUM",
    "INSERT INTO t VALUES (30, 'thirty')",
    "UPDATE t SET v = 'short'",
};

/// Which of the changes since the last fsync are there after a power cut.
const Survivors = enum {
    none,
    /// Any sectors of any write.
    half,
    most,
    /// All writes up to a random one, or from there.
    older,
    newer,
    all,

    fn share(self: Survivors) f32 {
        return switch (self) {
            .none => 0,
            .half => 0.5,
            .most => 0.9,
            .older, .newer, .all => 1,
        };
    }
};

const Inode = struct {
    durable: std.ArrayList(u8) = .empty,
    /// What was done since the last fsync, in order.
    pending: std.ArrayList(Change) = .empty,
    /// The contents that a running process sees.
    current: std.ArrayList(u8) = .empty,

    const Change = union(enum) {
        write: struct { offset: usize, data: []const u8 },
        set_length: usize,
    };

    fn change(self: *Inode, arena: std.mem.Allocator, new: Change) !void {
        try self.pending.append(arena, new);
        try apply(arena, &self.current, new);
    }

    fn sync(self: *Inode, arena: std.mem.Allocator) !void {
        self.pending.clearRetainingCapacity();
        self.durable.clearRetainingCapacity();
        try self.durable.appendSlice(arena, self.current.items);
    }

    fn apply(arena: std.mem.Allocator, data: *std.ArrayList(u8), new: Change) !void {
        switch (new) {
            .write => |write| {
                const end = write.offset + write.data.len;
                if (data.items.len < end) try data.appendNTimes(arena, 0, end - data.items.len);
                @memcpy(data.items[write.offset..end], write.data);
            },
            .set_length => |length| {
                if (data.items.len < length) {
                    try data.appendNTimes(arena, 0, length - data.items.len);
                } else data.shrinkRetainingCapacity(length);
            },
        }
    }

    /// The contents after a power cut.
    fn afterPowerCut(
        self: *const Inode,
        gpa: std.mem.Allocator,
        random: std.Random,
        survivors: Survivors,
    ) ![]const u8 {
        var data: std.ArrayList(u8) = .empty;
        try data.appendSlice(gpa, self.durable.items);
        const count = self.pending.items.len;
        const middle = random.uintAtMost(usize, count);
        const share = survivors.share();
        const pending = switch (survivors) {
            .older => self.pending.items[0..middle],
            .newer => self.pending.items[middle..],
            else => self.pending.items,
        };
        for (pending) |new| switch (new) {
            .set_length => if (random.float(f32) < share) try apply(gpa, &data, new),
            .write => |write| {
                var start: usize = 0;
                while (start < write.data.len) {
                    const offset = write.offset + start;
                    const sector_end = (offset / sector_size + 1) * sector_size;
                    const end = @min(write.data.len, sector_end - write.offset);
                    if (random.float(f32) < share) try apply(gpa, &data, .{
                        .write = .{ .offset = offset, .data = write.data[start..end] },
                    });
                    start = end;
                }
            },
        };
        return data.items;
    }
};

threadlocal var active: ?*Disk = null;

/// An `Io` that goes on to `std.testing.io` and records what is on the disk. See `FaultyDisk` for
/// why it is a thread-local variable.
const Disk = struct {
    vtable: Io.VTable,
    arena: std.heap.ArenaAllocator,
    fixture: *const Fixture,
    random: std.Random.DefaultPrng,
    /// The files in the directory by name, as processes see them and as they are on the disk.
    entries: Entries = .empty,
    durable_entries: Entries = .empty,
    /// Null stands for a directory.
    open_files: std.AutoHashMapUnmanaged(Io.File.Handle, ?*Inode) = .empty,
    /// What a database may contain after a power cut: before or after the running statement.
    /// Null while there is none.
    expected: ?[2][]const u8 = null,
    call_count: usize = 0,
    /// All calls before this one are looked at.
    checked_until: usize = always_checked,
    image_count: usize = 0,
    /// The functions of an `Io` cannot return the errors of a test.
    failure: ?anyerror = null,

    const Entries = std.StringArrayHashMapUnmanaged(*Inode);

    fn init(fixture: *const Fixture, seed: u64) Disk {
        var vtable = real_io.vtable.*;
        vtable.dirCreateFile = createFile;
        vtable.dirOpenFile = openFile;
        vtable.dirDeleteFile = deleteFile;
        vtable.dirRename = rename;
        vtable.fileWritePositional = writePositional;
        vtable.fileSetLength = setLength;
        vtable.fileSync = sync;
        return .{
            .vtable = vtable,
            .arena = .init(allocator),
            .fixture = fixture,
            .random = .init(seed),
        };
    }

    fn io(self: *Disk) Io {
        std.debug.assert(active == null or active == self);
        active = self;
        return .{ .userdata = real_io.userdata, .vtable = &self.vtable };
    }

    fn deinit(self: *Disk) void {
        if (active == self) active = null;
        self.arena.deinit();
    }

    // ── Power Cuts ─────────────────────────

    /// Called before every change of a file.
    fn cutPower(self: *Disk) void {
        defer self.call_count += 1;
        if (self.failure != null) return;
        if (self.call_count >= self.checked_until and self.call_count % stride != 0) return;
        const expected = self.expected orelse return;
        for (std.enums.values(Survivors)) |survivors| {
            self.expectAfterPowerCut(expected, survivors) catch |err| {
                std.debug.print("call {d}, {t}\n", .{ self.call_count, survivors });
                self.failure = err;
                return;
            };
        }
    }

    fn expectAfterPowerCut(
        self: *Disk,
        expected: [2][]const u8,
        survivors: Survivors,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const directory = try std.fs.path.join(arena.allocator(), &.{
            self.fixture.directory,
            "after",
        });
        const cwd = Io.Dir.cwd();
        try cwd.createDirPath(real_io, directory);
        defer cwd.deleteTree(real_io, directory) catch {};

        for ([_]*const Entries{ &self.entries, &self.durable_entries }) |entries| {
            for (entries.keys(), entries.values()) |path, inode| {
                // A name whose entry is not on the disk yet stands for one or the other.
                const is_certain = self.entries.get(path) == self.durable_entries.get(path);
                if (!is_certain and self.random.random().float(f32) >= survivors.share()) continue;
                try cwd.writeFile(real_io, .{
                    .sub_path = try std.fs.path.join(arena.allocator(), &.{
                        directory,
                        std.fs.path.basename(path),
                    }),
                    .data = try inode.afterPowerCut(
                        arena.allocator(),
                        self.random.random(),
                        survivors,
                    ),
                });
            }
        }
        self.image_count += 1;

        const path = try std.fs.path.join(arena.allocator(), &.{ directory, "test.db" });
        var new_options = options;
        new_options.wal_mode = self.random.random().boolean();
        var db = try Database.open(real_io, allocator, path, new_options);
        defer db.close();
        const found = try contents(&db);
        defer allocator.free(found);
        for (expected) |text| if (std.mem.eql(u8, text, found)) return;
        std.debug.print("found:\n{s}\nexpected:\n{s}\n", .{ found, expected[0] });
        std.debug.print("or:\n{s}\n", .{expected[1]});
        return error.WrongContentsAfterPowerCut;
    }

    // ── Functions of the Io ───────────────────

    fn keep(self: *Disk, file: Io.File, inode: ?*Inode) void {
        self.open_files.put(self.arena.allocator(), file.handle, inode) catch @panic("OOM");
    }

    fn createFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        create_options: Io.Dir.CreateFileOptions,
    ) Io.File.OpenError!Io.File {
        const self = active.?;
        self.cutPower();
        const file = try real_io.vtable.dirCreateFile(userdata, dir, path, create_options);
        const arena = self.arena.allocator();
        const inode = self.entries.get(path) orelse new: {
            const inode = arena.create(Inode) catch @panic("OOM");
            inode.* = .{};
            const name = arena.dupe(u8, path) catch @panic("OOM");
            self.entries.put(arena, name, inode) catch @panic("OOM");
            break :new inode;
        };
        std.debug.assert(!create_options.truncate or inode.current.items.len == 0);
        self.keep(file, inode);
        return file;
    }

    fn openFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        open_options: Io.Dir.OpenFileOptions,
    ) Io.File.OpenError!Io.File {
        const file = try real_io.vtable.dirOpenFile(userdata, dir, path, open_options);
        active.?.keep(file, active.?.entries.get(path));
        return file;
    }

    fn deleteFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
    ) Io.Dir.DeleteFileError!void {
        active.?.cutPower();
        try real_io.vtable.dirDeleteFile(userdata, dir, path);
        std.debug.assert(active.?.entries.swapRemove(path));
    }

    fn rename(
        _: ?*anyopaque,
        _: Io.Dir,
        _: []const u8,
        _: Io.Dir,
        _: []const u8,
    ) Io.Dir.RenameError!void {
        @panic("a WAL file was set aside");
    }

    fn writePositional(
        userdata: ?*anyopaque,
        file: Io.File,
        header: []const u8,
        data: []const []const u8,
        splat: usize,
        offset: u64,
    ) Io.File.WritePositionalError!usize {
        std.debug.assert(header.len == 0 and data.len == 1 and splat == 1);
        const self = active.?;
        self.cutPower();
        const arena = self.arena.allocator();
        self.open_files.get(file.handle).?.?.change(arena, .{ .write = .{
            .offset = @intCast(offset),
            .data = arena.dupe(u8, data[0]) catch @panic("OOM"),
        } }) catch @panic("OOM");
        file.writePositionalAll(real_io, data[0], offset) catch |err| return err;
        _ = userdata;
        return data[0].len;
    }

    fn setLength(
        userdata: ?*anyopaque,
        file: Io.File,
        length: u64,
    ) Io.File.SetLengthError!void {
        const self = active.?;
        self.cutPower();
        self.open_files.get(file.handle).?.?.change(
            self.arena.allocator(),
            .{ .set_length = @intCast(length) },
        ) catch @panic("OOM");
        return real_io.vtable.fileSetLength(userdata, file, length);
    }

    fn sync(_: ?*anyopaque, file: Io.File) Io.File.SyncError!void {
        const self = active.?;
        self.cutPower();
        const arena = self.arena.allocator();
        if (self.open_files.get(file.handle).?) |inode| {
            inode.sync(arena) catch @panic("OOM");
        } else {
            self.durable_entries = self.entries.clone(arena) catch @panic("OOM");
        }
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
    var fixture = try Fixture.init();
    defer fixture.deinit();
    const committed = try committedContents();
    defer for (committed) |text| allocator.free(text);

    var disk: Disk = .init(&fixture, 1);
    defer disk.deinit();
    var db = try Database.open(disk.io(), allocator, fixture.path, options);
    var is_open = true;
    defer if (is_open) db.close();

    for (script, 0..) |sql, i| {
        // Without the table, there is nothing to compare.
        if (i > 0) disk.expected = .{ committed[i - 1], committed[i] };
        if (std.mem.eql(u8, sql, reopen)) {
            db.close();
            is_open = false;
            db = try Database.open(disk.io(), allocator, fixture.path, options);
            is_open = true;
        } else {
            // With a WAL of any length, a commit can start a checkpoint.
            if (i % 3 == 2) db.next_checkpoint = 0;
            try execOrReject(&db, sql);
        }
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

test "a WAL file that open applies is there until the main file has everything" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var disk: Disk = .init(&fixture, 2);
    defer disk.deinit();
    const arena = disk.arena.allocator();

    // The files that a process has left which was killed after its last commit.
    const committed = committed: {
        var db = try Database.open(disk.io(), allocator, fixture.path, options);
        defer db.close();
        for (script[0..4]) |sql| try exec(&db, sql);
        for (disk.entries.keys(), disk.entries.values()) |path, inode| {
            const killed: *Inode = try arena.create(Inode);
            killed.* = .{};
            try killed.durable.appendSlice(arena, inode.current.items);
            try disk.durable_entries.put(arena, path, killed);
        }
        break :committed try contents(&db);
    };
    defer allocator.free(committed);

    disk.entries = try disk.durable_entries.clone(arena);
    for (disk.entries.keys(), disk.entries.values()) |path, inode| {
        try inode.current.appendSlice(arena, inode.durable.items);
        try Io.Dir.cwd().writeFile(real_io, .{ .sub_path = path, .data = inode.durable.items });
    }
    disk.expected = @splat(committed);
    disk.image_count = 0;
    var new_options = options;
    new_options.wal_mode = false;
    var db = try Database.open(disk.io(), allocator, fixture.path, new_options);
    if (disk.failure) |err| {
        db.close();
        return err;
    }
    disk.expected = null;
    db.close();
    try std.testing.expect(disk.image_count > 5);
}

test "a commit does not rely on what a process without a WAL has written" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var disk: Disk = .init(&fixture, 3);
    defer disk.deinit();
    {
        var no_wal = options;
        no_wal.wal_mode = false;
        var db = try Database.open(disk.io(), allocator, fixture.path, no_wal);
        defer db.close();
        for (script[0..4]) |sql| try exec(&db, sql);
    }

    var db = try Database.open(disk.io(), allocator, fixture.path, options);
    defer db.close();
    try exec(&db, "INSERT INTO t VALUES (10, 'ten')");
    const after = try contents(&db);
    defer allocator.free(after);
    disk.expected = @splat(after);
    // Any change of a file makes the disk look at what a power cut would leave.
    try exec(&db, "CREATE TABLE u (id INTEGER)");
    disk.expected = null;
    if (disk.failure) |err| return err;
    try std.testing.expect(disk.image_count > 5);
}

test "commits from before a checkpoint do not come back one by one" {
    var fixture = try Fixture.init();
    defer fixture.deinit();
    var disk: Disk = .init(&fixture, 4);
    defer disk.deinit();
    var db = try Database.open(disk.io(), allocator, fixture.path, options);
    defer db.close();
    try exec(&db, script[0]);
    try exec(&db, "INSERT INTO t VALUES (1, 'one')");
    try exec(&db, "UPDATE t SET v = 'two' WHERE id = 1");
    db.next_checkpoint = 0;
    try exec(&db, "UPDATE t SET v = 'three' WHERE id = 1");
    const before = try contents(&db);
    defer allocator.free(before);

    // The next transaction is written over the old frames. If the first of them are still valid
    // after a power cut, they put old pages into the main file.
    try exec(&db, "BEGIN");
    try exec(&db, "INSERT INTO t " ++ disk_fault_test.many_rows);
    const after = try contents(&db);
    defer allocator.free(after);
    disk.expected = .{ before, after };
    disk.checked_until = std.math.maxInt(usize);
    try exec(&db, "COMMIT");
    disk.expected = null;
    if (disk.failure) |err| return err;
    try std.testing.expect(disk.image_count > 50);
}
