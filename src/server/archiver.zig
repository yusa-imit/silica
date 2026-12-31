//! Keeps the archive of the database of a server up to date, as long as it serves clients.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;
const log = std.log.scoped(.server);

const silica = @import("silica");
const Archive = silica.archive.Archive;
const Storage = silica.storage.Storage;

pub const Options = struct {
    archive: silica.archive.Options,
    /// How long after its commit a change can be missing in the archive.
    interval_ms: u32 = 1000,
};

pub const Archiver = struct {
    io: Io,
    /// The storage closes it.
    archive: *Archive,
    interval_ms: u32,
    future: ?Io.Future(void) = null,

    /// The caller owns the memory of the result, until the storage is closed.
    pub fn open(gpa: Allocator, io: Io, storage: *Storage, options: *const Options) !*Archiver {
        const self = try gpa.create(Archiver);
        errdefer gpa.destroy(self);
        self.* = .{
            .io = io,
            .archive = try .open(gpa, io, storage, options.archive),
            .interval_ms = options.interval_ms,
        };
        return self;
    }

    pub fn start(self: *Archiver) !void {
        assert(self.future == null);
        self.future = try self.io.concurrent(run, .{self});
    }

    /// A copy that is under way ends unfinished. The next server makes it again.
    pub fn stop(self: *Archiver) void {
        self.future.?.cancel(self.io);
        self.future = null;
    }

    fn run(self: *Archiver) void {
        const path = self.archive.options.path;
        var is_failing = false;
        while (true) {
            if (self.archive.step()) |_| {
                if (is_failing) log.info("the archive in {s} goes on", .{path});
                is_failing = false;
            } else |err| {
                if (err == error.Canceled) return;
                // Not each time.
                if (!is_failing) log.warn("the archive in {s} has to wait: {t}", .{ path, err });
                is_failing = true;
            }
            self.io.sleep(.fromMilliseconds(self.interval_ms), .awake) catch return;
        }
    }
};

test "a server writes its archive" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
    var paths: [3][]const u8 = undefined;
    for (&paths, [_][]const u8{ "test.db", "archive", "new.db" }) |*path, name|
        path.* = try std.fs.path.join(arena.allocator(), &.{ root, name });

    var db: silica.engine.Database = try .open(io, gpa, paths[0], .{});
    const options: Options = .{ .archive = .{ .path = paths[1] }, .interval_ms = 1 };
    const archiver: *Archiver = try .open(gpa, io, db.storage, &options);
    defer gpa.destroy(archiver);
    try archiver.start();
    _ = try db.execSQL("CREATE TABLE t (id INTEGER)");
    // It has the commit after a while, without an end of the database.
    var restoring: silica.restore.Restore = .{
        .io = io,
        .gpa = gpa,
        .archive_path = paths[1],
        .target_path = paths[2],
    };
    for (0..10_000) |_| {
        const spans = try silica.restore.spans(io, arena.allocator(), paths[1]);
        if (spans.len > 0 and spans[0].last > spans[0].first) break;
        try io.sleep(.fromMilliseconds(1), .awake);
    } else return error.TestNothingArchived;
    try restoring.run();
    archiver.stop();
    db.close();
    var restored: silica.engine.Database = try .open(io, gpa, paths[2], .{});
    defer restored.close();
    _ = try restored.execSQL("INSERT INTO t VALUES (1)");
}
