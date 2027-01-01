//! Archives of databases that change, and databases that come out of them.

const std = @import("std");
const Io = std.Io;
const testing = std.testing;

const Archive = @import("archive.zig").Archive;
const Database = @import("../sql/engine.zig").Database;
const Dump = @import("../sql/dump.zig").Dump;
const files = @import("files.zig");
const Machine = @import("../testing/machine.zig").Machine;
const Note = @import("strata").store.Note;
const Options = @import("archive.zig").Options;
const restore = @import("restore.zig");
const Transaction = @import("strata").store.Transaction;

const io = testing.io;
const gpa = testing.allocator;

/// A database with an archive, in a directory of its own.
const Bench = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    db: Database,
    archive: ?*Archive,

    /// In place, for the sessions of the database refer to it.
    fn init(self: *Bench) !void {
        self.tmp = testing.tmpDir(.{ .iterate = true });
        self.arena = .init(gpa);
        try self.open(.{});
    }

    fn deinit(self: *Bench) void {
        self.db.close();
        self.arena.deinit();
        self.tmp.cleanup();
    }

    fn path(self: *Bench, name: []const u8) ![]const u8 {
        const arena = self.arena.allocator();
        return std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}/{s}", .{ &self.tmp.sub_path, name });
    }

    fn open(self: *Bench, options: Options) !void {
        self.db = try .open(io, gpa, try self.path("test.db"), .{});
        errdefer self.db.close();
        var own = options;
        own.path = try self.path("archive");
        self.archive = try .open(gpa, io, self.db.storage, own);
    }

    fn reopen(self: *Bench, options: Options) !void {
        self.db.close();
        try self.open(options);
    }

    fn run(self: *Bench, sql: []const u8) !void {
        try runIn(&self.db, sql);
    }

    /// Takes a step, and returns its moment.
    fn look(self: *Bench) !files.Moment {
        try self.archive.?.step();
        return self.archive.?.current.?.last_moment;
    }

    fn restoreTo(self: *Bench, name: []const u8, until: ?files.Moment) !restore.Restore {
        var work: restore.Restore = .{
            .io = io,
            .gpa = gpa,
            .archive_path = try self.path("archive"),
            .target_path = try self.path(name),
            .until = until,
        };
        try work.run();
        return work;
    }

    /// The database as SQL, as it was at that moment.
    fn dumpOf(self: *Bench, name: []const u8, until: ?files.Moment) ![]const u8 {
        _ = try self.restoreTo(name, until);
        var db: Database = try .open(io, gpa, try self.path(name), .{});
        defer db.close();
        return dumpIn(&db, self.arena.allocator());
    }

    fn setNote(self: *Bench, note: Note) !void {
        var tx: Transaction = undefined; // SAFETY: `begin_write` fills it in.
        try self.db.storage.store.begin_write(&tx, io, .none);
        errdefer tx.rollback(io);
        tx.note_set(note);
        try tx.commit(io);
    }

    fn copyCount(self: *Bench) !usize {
        return (try restore.spans(io, self.arena.allocator(), try self.path("archive"))).len;
    }
};

fn runIn(db: *Database, sql: []const u8) !void {
    var result = try db.execSQL(sql);
    defer result.close(gpa);
    if (result.rows) |*rows| while (try rows.next()) |row| {
        var own = row;
        own.deinit();
    };
}

fn dumpIn(db: *Database, arena: std.mem.Allocator) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var dump: Dump = .init(db, &out.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    return out.written();
}

test "a database comes back as it was at each look" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    const arena = bench.arena.allocator();
    try bench.run("CREATE TABLE item (id SERIAL PRIMARY KEY, name TEXT UNIQUE, n INTEGER)");
    var moments: [12]files.Moment = undefined;
    var dumps: [12][]const u8 = undefined;
    for (&moments, &dumps, 0..) |*moment, *dump, i| {
        const sql = switch (i % 4) {
            0 => "INSERT INTO item (name, n) SELECT 'item ' || g || clock_timestamp(), g " ++
                "FROM generate_series(1, 400) g",
            1 => "UPDATE item SET n = n + 1 WHERE id % 3 = 0",
            2 => "DELETE FROM item WHERE id % 2 = 0",
            else => "CREATE INDEX ON item (n)",
        };
        try bench.run(sql);
        moment.* = try bench.look();
        dump.* = try dumpIn(&bench.db, arena);
        if (i == 5) try bench.reopen(.{}); // It goes on with the same copy.
    }
    try testing.expectEqual(1, try bench.copyCount());
    for (moments, dumps, 0..) |moment, dump, i| {
        const name = try std.fmt.allocPrint(arena, "at{d}.db", .{i});
        try testing.expectEqualStrings(dump, try bench.dumpOf(name, moment));
        const between = try std.fmt.allocPrint(arena, "before{d}.db", .{i});
        if (i == 0) continue;
        try testing.expectEqualStrings(dumps[i - 1], try bench.dumpOf(between, moment - 1));
    }
    try testing.expectEqualStrings(dumps[11], try bench.dumpOf("last.db", null));
}

test "the statistics say how far the archive is" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    const usage = &bench.db.storage.usage;
    _ = try bench.look();
    const first = usage.read(io).archive;
    try testing.expectEqual(1, first.count);
    try testing.expect(first.reached_at != null);

    // There is nothing new, but the archive has looked.
    _ = try bench.look();
    const second = usage.read(io).archive;
    try testing.expectEqual(1, second.count);
    try testing.expectEqual(first.lsn, second.lsn);
    try testing.expect(second.reached_at.? >= first.reached_at.?);

    try bench.run("CREATE TABLE t (id INTEGER)");
    const current = &bench.archive.?.current.?;
    const file = current.file;
    current.file = try bench.tmp.dir.openFile(io, "test.db", .{}); // It cannot be written.
    const outcome = bench.archive.?.step();
    current.file.close(io);
    current.file = file;
    if (outcome) |_| return error.TestUnexpectedResult else |_| {}
    const failed = usage.read(io).archive;
    try testing.expectEqual(1, failed.failure_count);
    try testing.expect(failed.failed_at.? >= second.reached_at.?);
    try testing.expect(failed.failed_lsn.? > second.lsn.?);

    _ = try bench.look();
    const last = usage.read(io).archive;
    try testing.expectEqual(2, last.count);
    try testing.expectEqual(failed.failed_lsn, last.lsn);
}

test "what a clean end or a crash leaves of an archive" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    try bench.run("CREATE TABLE t (id INTEGER)");
    _ = try bench.look();
    try bench.run("INSERT INTO t VALUES (1)");
    try bench.reopen(.{}); // The end takes the last step.
    _ = try bench.look();
    try testing.expectEqual(1, try bench.copyCount());
    const wanted = try dumpIn(&bench.db, bench.arena.allocator());
    try testing.expectEqualStrings(wanted, try bench.dumpOf("one.db", null));

    // Without the archive, somebody else makes a commit.
    bench.db.close();
    bench.db = try .open(io, gpa, try bench.path("test.db"), .{});
    try bench.run("INSERT INTO t VALUES (2)");
    try bench.reopen(.{});
    _ = try bench.look();
    try testing.expectEqual(2, try bench.copyCount());
    const more = try dumpIn(&bench.db, bench.arena.allocator());
    try testing.expectEqualStrings(more, try bench.dumpOf("two.db", null));
}

test "new copies, and old ones that go" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    try bench.reopen(.{ .changes_bytes_min = 1, .copy_age_max_micros = 1 << 60 });
    try bench.run("CREATE TABLE t (id INTEGER, words TEXT)");
    _ = try bench.look();
    for (0..12) |_| {
        try bench.run("INSERT INTO t SELECT g, 'word' || g FROM generate_series(1, 200) g");
        _ = try bench.look();
    }
    const count = try bench.copyCount();
    try testing.expect(count >= 3);
    try testing.expect(count < 12); // Not before the changes are as long as the copy.
    try bench.reopen(.{ .copy_age_max_micros = 0, .keep_micros = 0 });
    try bench.run("DELETE FROM t WHERE id > 7");
    const last = try bench.look();
    try testing.expectEqual(1, try bench.copyCount());
    const wanted = try dumpIn(&bench.db, bench.arena.allocator());
    try testing.expectEqualStrings(wanted, try bench.dumpOf("one.db", null));
    try testing.expectError(error.BeforeArchive, bench.restoreTo("two.db", last - 1));
    try testing.expectError(error.PathAlreadyExists, bench.restoreTo("one.db", null));
}

test "an archive that is damaged says where" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    try bench.run("CREATE TABLE t (id INTEGER)");
    _ = try bench.look();
    var moments: [3]files.Moment = undefined;
    var ends: [3]u64 = undefined;
    for (&moments, &ends) |*moment, *end| {
        try bench.run("INSERT INTO t VALUES (1)");
        moment.* = try bench.look();
        end.* = bench.archive.?.current.?.end;
    }
    try bench.reopen(.{});
    const all = try restore.spans(io, bench.arena.allocator(), try bench.path("archive"));
    var dir = try bench.tmp.dir.openDir(io, "archive", .{});
    defer dir.close(io);
    const file = try dir.openFile(io, &all[0].names.changes, .{ .mode = .read_write });
    defer file.close(io);
    var byte: [1]u8 = undefined;
    const at = ends[0] + files.Record.size + 60; // In the first part of the second step.
    try testing.expectEqual(1, try file.readPositionalAll(io, &byte, at));
    byte[0] +%= 1;
    try file.writePositionalAll(io, &byte, at);

    var work: restore.Restore = .{
        .io = io,
        .gpa = gpa,
        .archive_path = try bench.path("archive"),
        .target_path = try bench.path("damaged.db"),
    };
    try testing.expectError(error.ChangesDamaged, work.run());
    try testing.expectEqual(moments[0], work.reached);
    try testing.expectError(error.FileNotFound, bench.tmp.dir.access(io, "damaged.db", .{}));
    work.until = work.reached;
    try work.run();
    // A step that is cut off does not count.
    byte[0] -%= 1;
    try file.writePositionalAll(io, &byte, at);
    try file.setLength(io, ends[2] - 1);
    var steps: files.Steps = try .init(io, file);
    try steps.goToEnd(gpa);
    try testing.expectEqual(ends[1], steps.end);
    try testing.expectEqual(moments[1], steps.moment);
}

test "an archive has one database, and one who writes" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    var other: Database = try .open(io, gpa, try bench.path("other.db"), .{});
    defer other.close();
    const options: Options = .{ .path = try bench.path("archive") };
    try testing.expectError(
        error.ArchiveInUse,
        Archive.open(gpa, io, other.storage, options),
    );
    bench.db.close();
    try testing.expectError(
        error.ArchiveOfOther,
        Archive.open(gpa, io, other.storage, options),
    );
    try bench.open(.{});
}

const Look = struct { moment: files.Moment, dump: []const u8 };

/// A program with an archive, from its start to its end or to that of the power.
fn live(
    machine: *Machine,
    arena: std.mem.Allocator,
    random: std.Random,
    looks: *std.ArrayList(Look),
) !void {
    var db: Database = try .open(machine.io(), gpa, "test.db", .{});
    defer db.close();
    const archive: *Archive = try .open(gpa, machine.io(), db.storage, .{
        .path = "archive",
        .changes_bytes_min = 60_000,
    });
    try runIn(&db, "CREATE TABLE IF NOT EXISTS t (id INTEGER, words TEXT)");
    for (0..random.intRangeAtMost(u8, 3, 20)) |_| {
        try runIn(&db, switch (random.uintLessThan(u8, 4)) {
            0, 1 => "INSERT INTO t SELECT g, 'word' || g FROM generate_series(1, 40) g",
            2 => "UPDATE t SET words = words || '.' WHERE id % 7 = 0",
            else => "DELETE FROM t WHERE id % 5 = 0",
        });
        if (random.boolean()) continue;
        try archive.step();
        const moment = archive.current.?.last_moment;
        try looks.append(arena, .{ .moment = moment, .dump = try dumpIn(&db, arena) });
    }
}

fn losePower(seed: u64) !void {
    errdefer std.debug.print("seed {d}\n", .{seed});
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const machine = try Machine.create(gpa, io, tmp.dir, seed);
    defer machine.destroy();
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var looks: std.ArrayList(Look) = .empty;
    for (0..4) |_| {
        machine.cutPowerAfter(random.intRangeAtMost(u32, 1, 300));
        live(machine, arena.allocator(), random, &looks) catch |err|
            if (!machine.isOff()) return err;
        try machine.restart();
    }
    try live(machine, arena.allocator(), random, &looks);
    for (looks.items, 0..) |look, i| {
        const name = try std.fmt.allocPrint(arena.allocator(), "{d}.db", .{i});
        var work: restore.Restore = .{
            .io = machine.io(),
            .gpa = gpa,
            .archive_path = "archive",
            .target_path = name,
            .until = look.moment,
        };
        try work.run();
        try testing.expectEqual(look.moment, work.reached);
        var db: Database = try .open(machine.io(), gpa, name, .{});
        defer db.close();
        try testing.expectEqualStrings(look.dump, try dumpIn(&db, arena.allocator()));
    }
}

test "what an archive has written stays when the power goes" {
    // The database says it when a commit fails, which here is no news.
    const level = testing.log_level;
    testing.log_level = .err;
    defer testing.log_level = level;
    for (1..12) |seed| try losePower(seed);
}

test "a server of a group has an archive too" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    try bench.run("CREATE TABLE t (id INTEGER)");
    bench.db.close();
    bench.db = try .open(io, gpa, try bench.path("test.db"), .{ .is_of_group = true });
    bench.archive = try .open(gpa, io, bench.db.storage, .{ .path = try bench.path("archive") });
    _ = try bench.look();
    var note: Note = @splat(0);
    for (1..4) |i| {
        try bench.run("INSERT INTO t VALUES (1)");
        note[0] = @intCast(i); // Where the database is in the log of the group.
        try bench.setNote(note);
        _ = try bench.look();
    }
    const wanted = try dumpIn(&bench.db, bench.arena.allocator());
    // The new database is on its own.
    try testing.expectEqualStrings(wanted, try bench.dumpOf("one.db", null));
    try bench.setNote(@splat(0));
}
