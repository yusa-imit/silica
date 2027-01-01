//! A computer that loses its power, and does the same again for the same seed.
//!
//! A program that takes `std.Io` runs on it unchanged, with its database and its own files. When
//! the power goes, every call that would change a file fails. After `restart`, the files have what
//! a real disk can have then: all that was synced, and of the rest any part.
//!
//! `strata.testing.power_cut` says what a disk can have. A clock and random numbers come from here
//! too, so that nothing of a run depends on the computer that it really runs on.
//!
//! There are no threads and no network: `io.async` runs a function at once, and what needs more
//! gets an error. Use one machine from one thread.

const std = @import("std");
const strata = @import("strata");
const Allocator = std.mem.Allocator;
const FaultIo = strata.testing.fault_io.FaultIo;
const Io = std.Io;
const assert = std.debug.assert;
const power_cut = strata.testing.power_cut;

pub const Machine = struct {
    gpa: Allocator,
    inner: Io,
    /// Has the disk of the machine in `disk_name`.
    root: Io.Dir,
    /// The current directory of the program, and the root of its file system.
    files: Io.Dir,
    /// Where that really is. It can have the longest path there is.
    files_path: [:0]const u8,
    disk: power_cut.Disk,
    /// Tells `disk` of each change.
    fault_io: FaultIo,
    vtable: Io.VTable,
    /// What the disk loses, and apart from it what the program gets.
    losses: std.Random.DefaultPrng,
    numbers: std.Random.DefaultPrng,
    /// Since 1970. It goes on with each look at it.
    time: Io.Timestamp,

    /// 15 January 2027
    const time_first: Io.Timestamp = .{ .nanoseconds = 1_800_000_000 * 1_000_000_000 };
    /// How far the clock goes on when somebody looks at it.
    const time_step: Io.Duration = .fromMicroseconds(1);

    /// The program finds its files at the same path after each start.
    const disk_name = "disk";
    /// What is left of them after a power cut, until the machine starts again.
    const next_name = "next";

    pub const Error = error{ OutOfMemory, DiskOfMachine };

    /// Starts one with an empty disk. `root` is an empty directory for its files, opened with
    /// `iterate`. It has to stay until `destroy`.
    pub fn create(gpa: Allocator, inner: Io, root: Io.Dir, seed: u64) Error!*Machine {
        const self = try gpa.create(Machine);
        errdefer gpa.destroy(self);
        var seeds: std.Random.SplitMix64 = .init(seed);
        self.* = .{
            .gpa = gpa,
            .inner = inner,
            .root = root,
            .files = undefined, // SAFETY: `start` sets the rest.
            .files_path = undefined, // SAFETY: see above
            .disk = undefined, // SAFETY: see above
            .fault_io = undefined, // SAFETY: see above
            .vtable = undefined, // SAFETY: see above
            .losses = .init(seeds.next()),
            .numbers = .init(seeds.next()),
            .time = time_first,
        };
        root.createDir(inner, disk_name, .default_dir) catch return error.DiskOfMachine;
        try self.start();
        return self;
    }

    /// Everything that the program had open has to be closed.
    pub fn destroy(self: *Machine) void {
        self.turnOff();
        self.deleteFiles() catch {}; // They are only in the way.
        self.gpa.destroy(self);
    }

    /// For the program that runs on it.
    pub fn io(self: *Machine) Io {
        return .{ .userdata = &self.fault_io, .vtable = &self.vtable };
    }

    /// The power goes when this many more changes of files have been made. Each write, sync, new
    /// file and the like is one.
    pub fn cutPowerAfter(self: *Machine, changes: u32) void {
        assert(!self.isOff());
        self.disk.cut_after = self.disk.calls + changes;
    }

    /// If so, whatever error the program has had since does not matter.
    pub fn isOff(self: *const Machine) bool {
        return self.disk.is_off();
    }

    /// Starts it again, after a power cut that comes now if there was none yet. Everything that the
    /// program had open has to be closed.
    pub fn restart(self: *Machine) Error!void {
        const random = self.losses.random();
        const loss: power_cut.Loss = switch (random.uintLessThan(u8, 8)) {
            0 => .everything,
            1 => .nothing,
            else => .{ .random = .{
                .source = random,
                .stale = random.boolean(),
                .only = null,
            } },
        };
        self.disk.survive(self.inner, self.root, loss) catch |err| return diskError(err);
        self.turnOff();
        try self.deleteFiles();
        self.root.rename(next_name, self.root, disk_name, self.inner) catch
            return error.DiskOfMachine;
        try self.start();
    }

    fn start(self: *Machine) Error!void {
        self.files = self.root.openDir(self.inner, disk_name, .{ .iterate = true }) catch
            return error.DiskOfMachine;
        errdefer self.files.close(self.inner);
        self.files_path = self.files.realPathFileAlloc(self.inner, ".", self.gpa) catch |err|
            return diskError(err);
        errdefer self.gpa.free(self.files_path);
        self.disk.init(self.gpa);
        errdefer self.disk.deinit();
        self.disk.adopt_tree(self.inner, self.files, next_name) catch |err| return diskError(err);
        self.fault_io.init(self.inner, .{
            .write = .none,
            .read = .none,
            .after_calls = 0,
            .disk = &self.disk,
        });
        self.setFunctions();
    }

    fn turnOff(self: *Machine) void {
        self.disk.deinit();
        self.gpa.free(self.files_path);
        self.files.close(self.inner);
    }

    fn deleteFiles(self: *Machine) Error!void {
        self.root.deleteTree(self.inner, disk_name) catch return error.DiskOfMachine;
    }

    fn diskError(err: anyerror) Error {
        return if (err == error.OutOfMemory) error.OutOfMemory else error.DiskOfMachine;
    }

    // ── Functions of the Io ───────────────────

    fn setFunctions(self: *Machine) void {
        self.vtable = self.fault_io.vtable;
        const vtable = &self.vtable;
        vtable.dirCreateDir = createDir;
        vtable.dirCreateDirPath = createDirPath;
        vtable.dirCreateDirPathOpen = createDirPathOpen;
        vtable.dirOpenDir = openDir;
        vtable.dirStat = statDir;
        vtable.dirStatFile = statFile;
        vtable.dirAccess = access;
        vtable.dirCreateFile = createFile;
        vtable.dirOpenFile = openFile;
        vtable.dirRealPathFile = realPathFile;
        vtable.dirDeleteFile = deleteFile;
        vtable.dirDeleteDir = deleteDir;
        vtable.dirRename = rename;
        vtable.now = now;
        vtable.clockResolution = clockResolution;
        vtable.sleep = sleep;
        vtable.random = randomBytes;
        vtable.randomSecure = randomSecure;
    }

    fn from(userdata: ?*anyopaque) *Machine {
        const fault_io: *FaultIo = @ptrCast(@alignCast(userdata.?));
        return @alignCast(@fieldParentPtr("fault_io", fault_io));
    }

    /// A name in a directory that is open, which is all that the model of the disk knows.
    const Place = struct {
        dir: Io.Dir,
        name: []const u8,
        is_open: bool = false,

        fn close(self: Place, inner: Io) void {
            if (self.is_open) self.dir.close(inner);
        }
    };

    /// `path` as the program means it. The caller closes the place.
    fn find(self: *Machine, dir: Io.Dir, path: []const u8) Io.Dir.OpenError!Place {
        var start_dir = if (dir.handle == Io.Dir.cwd().handle) self.files else dir;
        var rest = std.mem.trimEnd(u8, path, "/");
        if (std.fs.path.isAbsolute(path)) {
            // Nothing else is on this computer.
            rest = std.mem.cutPrefix(u8, rest, self.files_path) orelse return error.FileNotFound;
            rest = std.mem.trimStart(u8, rest, "/");
            start_dir = self.files;
        }
        const name = std.fs.path.basename(rest);
        if (name.len == 0) return .{ .dir = start_dir, .name = "." };
        const parent = std.fs.path.dirname(rest) orelse return .{ .dir = start_dir, .name = name };
        const opened = try start_dir.openDir(self.inner, parent, .{});
        return .{ .dir = opened, .name = name, .is_open = true };
    }

    fn createDir(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        permissions: Io.Dir.Permissions,
    ) Io.Dir.CreateDirError!void {
        const self = from(userdata);
        const place = self.find(dir, path) catch |err| return createError(err);
        defer place.close(self.inner);
        const next = self.fault_io.vtable.dirCreateDir;
        return next(userdata, place.dir, place.name, permissions);
    }

    fn createError(err: Io.Dir.OpenError) Io.Dir.CreateDirError {
        return switch (err) {
            error.AccessDenied, error.PermissionDenied => error.AccessDenied,
            error.Canceled => error.Canceled,
            error.SymLinkLoop => error.SymLinkLoop,
            error.NameTooLong => error.NameTooLong,
            error.SystemResources => error.SystemResources,
            error.NotDir => error.NotDir,
            else => error.FileNotFound,
        };
    }

    fn createDirPath(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        permissions: Io.Dir.Permissions,
    ) Io.Dir.CreateDirPathError!Io.Dir.CreatePathStatus {
        var status: Io.Dir.CreatePathStatus = .existed;
        var end: usize = 0;
        while (end < path.len) {
            end = std.mem.findScalarPos(u8, path, end + 1, '/') orelse path.len;
            createDir(userdata, dir, path[0..end], permissions) catch |err| {
                if (err != error.PathAlreadyExists) return err;
                status = .existed;
                continue;
            };
            status = .created;
        }
        return status;
    }

    fn createDirPathOpen(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        permissions: Io.Dir.Permissions,
        options: Io.Dir.OpenOptions,
    ) Io.Dir.CreateDirPathOpenError!Io.Dir {
        _ = try createDirPath(userdata, dir, path, permissions);
        return openDir(userdata, dir, path, options);
    }

    fn openDir(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        options: Io.Dir.OpenOptions,
    ) Io.Dir.OpenError!Io.Dir {
        const self = from(userdata);
        const place = try self.find(dir, path);
        defer place.close(self.inner);
        return place.dir.openDir(self.inner, place.name, options);
    }

    fn statDir(userdata: ?*anyopaque, dir: Io.Dir) Io.Dir.StatError!Io.Dir.Stat {
        const self = from(userdata);
        return dir.stat(self.inner);
    }

    fn statFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        options: Io.Dir.StatFileOptions,
    ) Io.Dir.StatFileError!Io.File.Stat {
        const self = from(userdata);
        const place = try self.find(dir, path);
        defer place.close(self.inner);
        return place.dir.statFile(self.inner, place.name, options);
    }

    fn access(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        options: Io.Dir.AccessOptions,
    ) Io.Dir.AccessError!void {
        const self = from(userdata);
        const place = self.find(dir, path) catch |err|
            return if (err == error.Canceled) error.Canceled else error.FileNotFound;
        defer place.close(self.inner);
        return place.dir.access(self.inner, place.name, options);
    }

    fn createFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        options: Io.Dir.CreateFileOptions,
    ) Io.File.OpenError!Io.File {
        const self = from(userdata);
        const place = try self.find(dir, path);
        defer place.close(self.inner);
        const next = self.fault_io.vtable.dirCreateFile;
        return next(userdata, place.dir, place.name, options);
    }

    fn openFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        options: Io.Dir.OpenFileOptions,
    ) Io.File.OpenError!Io.File {
        const self = from(userdata);
        const place = try self.find(dir, path);
        defer place.close(self.inner);
        return place.dir.openFile(self.inner, place.name, options);
    }

    fn realPathFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        buffer: []u8,
    ) Io.Dir.RealPathFileError!usize {
        const self = from(userdata);
        const place = try self.find(dir, path);
        defer place.close(self.inner);
        return place.dir.realPathFile(self.inner, place.name, buffer);
    }

    fn deleteFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
    ) Io.Dir.DeleteFileError!void {
        const self = from(userdata);
        const place = self.find(dir, path) catch |err|
            return if (err == error.Canceled) error.Canceled else error.FileNotFound;
        defer place.close(self.inner);
        return self.fault_io.vtable.dirDeleteFile(userdata, place.dir, place.name);
    }

    fn deleteDir(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
    ) Io.Dir.DeleteDirError!void {
        const self = from(userdata);
        const place = self.find(dir, path) catch |err|
            return if (err == error.Canceled) error.Canceled else error.FileNotFound;
        defer place.close(self.inner);
        return self.fault_io.vtable.dirDeleteDir(userdata, place.dir, place.name);
    }

    fn rename(
        userdata: ?*anyopaque,
        old_dir: Io.Dir,
        old_path: []const u8,
        new_dir: Io.Dir,
        new_path: []const u8,
    ) Io.Dir.RenameError!void {
        const self = from(userdata);
        const old = self.find(old_dir, old_path) catch |err|
            return if (err == error.Canceled) error.Canceled else error.FileNotFound;
        defer old.close(self.inner);
        const new = self.find(new_dir, new_path) catch |err|
            return if (err == error.Canceled) error.Canceled else error.FileNotFound;
        defer new.close(self.inner);
        return self.fault_io.vtable.dirRename(userdata, old.dir, old.name, new.dir, new.name);
    }

    fn now(userdata: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
        const self = from(userdata);
        self.time.nanoseconds += time_step.nanoseconds;
        if (clock == .real) return self.time;
        return .{ .nanoseconds = self.time.nanoseconds - time_first.nanoseconds };
    }

    fn clockResolution(_: ?*anyopaque, _: Io.Clock) Io.Clock.ResolutionError!Io.Duration {
        return time_step;
    }

    /// Nobody has to wait for a clock that anybody can set.
    fn sleep(userdata: ?*anyopaque, timeout: Io.Timeout) Io.Cancelable!void {
        const self = from(userdata);
        const wait = timeout.toDurationFromNow(self.io()) orelse return;
        if (wait.raw.nanoseconds > 0) self.time.nanoseconds += wait.raw.nanoseconds;
    }

    fn randomBytes(userdata: ?*anyopaque, buffer: []u8) void {
        from(userdata).numbers.random().bytes(buffer);
    }

    fn randomSecure(userdata: ?*anyopaque, buffer: []u8) Io.RandomSecureError!void {
        randomBytes(userdata, buffer);
    }
};

// ── Tests ───────────────

const testing = std.testing;
const Database = @import("../sql/engine.zig").Database;

const TestMachine = struct {
    tmp: testing.TmpDir,
    machine: *Machine,

    fn init(seed: u64) !TestMachine {
        var tmp = testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        const machine = try Machine.create(testing.allocator, testing.io, tmp.dir, seed);
        return .{ .tmp = tmp, .machine = machine };
    }

    fn deinit(self: *TestMachine) void {
        self.machine.destroy();
        self.tmp.cleanup();
    }
};

/// Null if it is not there.
fn textOf(io: Io, path: []const u8, buffer: []u8) !?[]const u8 {
    return Io.Dir.cwd().readFile(io, path, buffer) catch |err|
        if (err == error.FileNotFound) null else err;
}

test "machine: a file survives when it and its directory were synced" {
    var buffer: [64]u8 = undefined; // SAFETY: `textOf` writes it.
    var is_lost_once = false;
    for (1..30) |seed| {
        var fixture: TestMachine = try .init(seed);
        defer fixture.deinit();
        const machine = fixture.machine;
        const io = machine.io();
        const cwd = Io.Dir.cwd();
        try cwd.createDirPath(io, "notes/2027");
        for ([_][]const u8{ "notes/2027/kept", "notes/2027/risky" }) |path| {
            const file = try cwd.createFile(io, path, .{});
            defer file.close(io);
            try file.writePositionalAll(io, "text", 0);
            if (std.mem.endsWith(u8, path, "risky")) continue;
            try file.sync(io);
            for ([_][]const u8{ "notes/2027", "notes", "." }) |directory| {
                const dir = try cwd.openDir(io, directory, .{ .iterate = true });
                defer dir.close(io);
                try asFile(dir).sync(io);
            }
        }
        try machine.restart();
        const kept = try textOf(io, "notes/2027/kept", &buffer) orelse return error.FileIsGone;
        try testing.expectEqualStrings("text", kept);
        const risky = try textOf(io, "notes/2027/risky", &buffer) orelse "";
        if (!std.mem.eql(u8, risky, "text")) is_lost_once = true;
    }
    try testing.expect(is_lost_once);
}

fn asFile(dir: Io.Dir) Io.File {
    return .{ .handle = dir.handle, .flags = .{ .nonblocking = false } };
}

test "machine: nothing changes a file while the power is off" {
    var fixture: TestMachine = try .init(1);
    defer fixture.deinit();
    const machine = fixture.machine;
    const io = machine.io();
    const file = try Io.Dir.cwd().createFile(io, "a", .{});
    try file.writePositionalAll(io, "1", 0);
    machine.cutPowerAfter(1);
    try file.writePositionalAll(io, "2", 0);
    try testing.expect(!machine.isOff());
    try testing.expectError(error.InputOutput, file.writePositionalAll(io, "3", 0));
    try testing.expect(machine.isOff());
    try testing.expectError(error.InputOutput, file.sync(io));
    if (Io.Dir.cwd().createFile(io, "b", .{})) |_| return error.PowerIsOn else |_| {}
    if (Io.Dir.cwd().deleteFile(io, "a")) |_| return error.PowerIsOn else |_| {}
    var buffer: [64]u8 = undefined; // SAFETY: `textOf` writes it.
    // Until it is started again, a program can still read.
    try testing.expectEqualStrings("2", (try textOf(io, "a", &buffer)).?);
    file.close(io);
    try machine.restart();
    try testing.expect(!machine.isOff());
    try testing.expectEqual(null, try textOf(io, "b", &buffer));
}

test "machine: the clock and the random numbers depend on the seed alone" {
    var seen: [2]u64 = undefined; // SAFETY: set below
    for (&seen) |*sum| {
        var fixture: TestMachine = try .init(7);
        defer fixture.deinit();
        const io = fixture.machine.io();
        const before = Io.Clock.real.now(io);
        try io.sleep(.fromSeconds(3600), .awake);
        const passed = before.durationTo(Io.Clock.real.now(io));
        try testing.expect(passed.nanoseconds >= Io.Duration.fromSeconds(3600).nanoseconds);
        try testing.expect(passed.nanoseconds < Io.Duration.fromSeconds(3601).nanoseconds);
        var bytes: [8]u8 = undefined; // SAFETY: `random` writes them.
        io.random(&bytes);
        sum.* = std.mem.readInt(u64, &bytes, .little) +% @as(u64, @intCast(before.nanoseconds));
    }
    try testing.expectEqual(seen[0], seen[1]);
}

test "machine: a database has every commit after a power cut" {
    testing.log_level = .err;
    for (1..12) |seed| {
        var fixture: TestMachine = try .init(seed);
        defer fixture.deinit();
        const machine = fixture.machine;
        const io = machine.io();
        var known: i64 = 0;
        machine.cutPowerAfter(@intCast(20 + seed * 7));
        for (0..4) |_| {
            fill(io, &known) catch |err| if (!machine.isOff()) return err;
            try machine.restart();
            const found = try count(io);
            try testing.expect(found >= known);
            try testing.expect(found <= known + 1); // The one on its way can be there.
            known = found;
            machine.cutPowerAfter(@intCast(30 + seed * 11));
        }
    }
}

test "machine: a database that was being made when the power went can be opened" {
    testing.log_level = .err;
    for (1..40) |changes| {
        for (0..6) |round| {
            errdefer std.log.err("cut after {d} changes, round {d}", .{ changes, round });
            var fixture: TestMachine = try .init(changes * 100 + round);
            defer fixture.deinit();
            const machine = fixture.machine;
            machine.cutPowerAfter(@intCast(changes));
            if (Database.open(machine.io(), testing.allocator, "data.db", .{})) |opened| {
                var db = opened;
                db.close();
            } else |err| if (!machine.isOff()) return err;
            try machine.restart();
            var db = try Database.open(machine.io(), testing.allocator, "data.db", .{});
            defer db.close();
            try run(&db, "CREATE TABLE t (a INTEGER)");
        }
    }
}

fn fill(io: Io, known: *i64) !void {
    var db = try Database.open(io, testing.allocator, "data.db", .{ .page_size = 512 });
    defer db.close();
    try run(&db, "CREATE TABLE IF NOT EXISTS t (a INTEGER)");
    for (0..20) |_| {
        try run(&db, "INSERT INTO t VALUES (1)");
        known.* += 1;
    }
}

fn count(io: Io) !i64 {
    var db = try Database.open(io, testing.allocator, "data.db", .{ .page_size = 512 });
    defer db.close();
    try run(&db, "CREATE TABLE IF NOT EXISTS t (a INTEGER)");
    var result = try db.exec("SELECT count(*) FROM t");
    defer result.close(testing.allocator);
    var row = (try result.rows.?.next()).?;
    defer row.deinit();
    return row.values[0].integer;
}

fn run(db: *Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(testing.allocator);
}
