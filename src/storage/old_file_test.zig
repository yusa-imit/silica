//! Reading files of Silica 1 that these tests make, with every kind of damage in their logs. What
//! real old files hold is in `sql/upgrade_test.zig`.

const std = @import("std");
const crc32c = @import("strata").codec.crc32c;
const old_file = @import("old_file.zig");
const page_mod = @import("page.zig");

const Io = std.Io;
const OldFile = old_file.OldFile;
const gpa = std.testing.allocator;
const io = std.testing.io;
const page_size = 512;

/// The contents of a page: its header, and one byte again and again.
fn pageOf(id: u32, byte: u8) [page_size]u8 {
    var page: [page_size]u8 = @splat(byte);
    const header: page_mod.PageHeader = .{
        .page_type = .leaf,
        .page_id = id,
        .checksum_value = crc32c.checksum(page[page_mod.PAGE_HEADER_SIZE..]),
    };
    header.serialize(page[0..page_mod.PAGE_HEADER_SIZE]);
    return page;
}

fn headerPage(page_count: u32, version: u32) [page_size]u8 {
    var page: [page_size]u8 = @splat(0);
    page[0..4].* = "SLCA".*;
    std.mem.writeInt(u32, page[4..8], version, .little);
    std.mem.writeInt(u32, page[8..12], page_size, .little);
    std.mem.writeInt(u32, page[12..16], page_count, .little);
    return page;
}

/// Makes the bytes of a log.
const LogWriter = struct {
    bytes: std.ArrayList(u8) = .empty,

    const salts = [8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const header_size = 32;
    const frame_size = 24 + page_size;

    fn begin(self: *LogWriter) !void {
        var header: [header_size]u8 = @splat(0);
        header[0..4].* = "SLCW".*;
        std.mem.writeInt(u32, header[4..8], 1, .little);
        std.mem.writeInt(u32, header[8..12], page_size, .little);
        header[16..24].* = salts;
        std.mem.writeInt(u32, header[28..32], crc32c.checksum(header[0..28]), .little);
        try self.bytes.appendSlice(gpa, &header);
    }

    /// `page_count` is not 0 for the last page of a transaction.
    fn add(self: *LogWriter, id: u32, page: *const [page_size]u8, page_count: u32) !void {
        var frame: [24]u8 = @splat(0);
        std.mem.writeInt(u32, frame[0..4], id, .little);
        frame[8..16].* = salts;
        var own: crc32c.Hasher = .init();
        own.update(frame[0..16]);
        own.update(page);
        std.mem.writeInt(u32, frame[4..8], page_count, .little);
        std.mem.writeInt(u32, frame[16..20], own.final(), .little);
        try self.bytes.appendSlice(gpa, &frame);
        try self.bytes.appendSlice(gpa, page);
    }

    fn deinit(self: *LogWriter) void {
        self.bytes.deinit(gpa);
    }
};

const Fixture = struct {
    tmp: std.testing.TmpDir,
    path: []const u8,

    fn init() !Fixture {
        std.testing.log_level = .err; // A log that is set aside is a warning.
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        const directory = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(directory);
        return .{ .tmp = tmp, .path = try std.fs.path.join(gpa, &.{ directory, "old.db" }) };
    }

    fn deinit(self: *Fixture) void {
        gpa.free(self.path);
        self.tmp.cleanup();
    }

    /// Pages 1 and 2 are full of the letters a and b.
    fn write(self: *const Fixture, log: ?[]const u8) !void {
        const pages = headerPage(3, 1) ++ pageOf(1, 'a') ++ pageOf(2, 'b');
        try self.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = &pages });
        const bytes = log orelse return;
        try self.tmp.dir.writeFile(io, .{ .sub_path = "old.db-wal", .data = bytes });
    }

    fn has(self: *const Fixture, name: []const u8) !bool {
        self.tmp.dir.access(io, name, .{}) catch |err| {
            return if (err == error.FileNotFound) false else err;
        };
        return true;
    }

    /// One letter for each page after the first.
    fn letters(self: *const Fixture, buffer: []u8) ![]const u8 {
        var file: OldFile = try .open(io, gpa, self.path);
        defer file.close();
        for (1..file.header.page_count) |id| {
            const page = try file.hold(@intCast(id));
            defer file.release(@intCast(id));
            buffer[id - 1] = page[page_size - 1];
        }
        return buffer[0 .. file.header.page_count - 1];
    }

    fn expectLetters(self: *const Fixture, wanted: []const u8) !void {
        var buffer: [16]u8 = undefined;
        // The second time, there is no log any more.
        for (0..2) |_| {
            try std.testing.expectEqualStrings(wanted, try self.letters(&buffer));
            try std.testing.expect(!try self.has("old.db-wal"));
        }
    }
};

/// Three transactions, and one without an end. After them, the letters are those of `states`.
fn writeLog(log: *LogWriter) !void {
    try log.begin();
    try log.add(1, &pageOf(1, 'c'), 0);
    try log.add(1, &pageOf(1, 'd'), 3);
    try log.add(0, &headerPage(4, 2), 0);
    try log.add(3, &pageOf(3, 'e'), 4);
    var with_old_checksum = pageOf(2, 'f');
    with_old_checksum[12] ^= 1;
    try log.add(2, &with_old_checksum, 0);
    try log.add(3, &pageOf(3, 'g'), 4);
    try log.add(1, &pageOf(1, 'h'), 0);
}
const states = [_][]const u8{ "ab", "db", "dbe", "dfg" };
/// How many frames there are until each state.
const frame_counts = [_]usize{ 0, 2, 4, 6 };

/// The state after the transactions that are complete in the first `frame_count` frames.
fn stateAfter(frame_count: usize) []const u8 {
    var state = states[0];
    for (states, frame_counts) |next, count| {
        if (count <= frame_count) state = next;
    }
    return state;
}

test "the pages are those of the last commit, whether it is in the log or not" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    try fixture.write(null);
    try fixture.expectLetters("ab");

    var log: LogWriter = .{};
    defer log.deinit();
    try writeLog(&log);
    try fixture.write(log.bytes.items);
    try fixture.expectLetters("dfg");
    var file: OldFile = try .open(io, gpa, fixture.path);
    defer file.close();
    try std.testing.expectEqual(2, file.header.version);
}

test "a log that ends anywhere has the transactions that are complete in it" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    var log: LogWriter = .{};
    defer log.deinit();
    try writeLog(&log);
    var length: usize = 0;
    while (length < log.bytes.items.len) : (length += 61) {
        errdefer std.log.err("{d} bytes", .{length});
        try fixture.write(log.bytes.items[0..length]);
        try fixture.expectLetters(stateAfter((length -| LogWriter.header_size) /
            LogWriter.frame_size));
    }
}

test "a damaged byte ends the log there" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    var log: LogWriter = .{};
    defer log.deinit();
    try writeLog(&log);
    var place: usize = LogWriter.header_size;
    while (place < log.bytes.items.len) : (place += 7) {
        const place_in_frame = (place - LogWriter.header_size) % LogWriter.frame_size;
        // The checksum leaves out where a transaction ends, and the last number means nothing.
        if (place_in_frame / 4 == 1 or place_in_frame / 4 == 5) continue;
        errdefer std.log.err("byte {d}", .{place});
        log.bytes.items[place] ^= 0x10;
        defer log.bytes.items[place] ^= 0x10;
        try fixture.write(log.bytes.items);
        try fixture.expectLetters(stateAfter((place - LogWriter.header_size) /
            LogWriter.frame_size));
    }
}

test "a log of something else is kept under another name" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    var log: LogWriter = .{};
    defer log.deinit();
    try writeLog(&log);
    // The magic, the version, the page size, a salt and the checksum.
    for ([_]usize{ 0, 4, 9, 17, 28 }, 1..) |place, number| {
        log.bytes.items[place] ^= 1;
        defer log.bytes.items[place] ^= 1;
        try fixture.write(log.bytes.items);
        try fixture.expectLetters("ab");
        var buffer: [32]u8 = undefined;
        const name = if (number == 1)
            "old.db-wal.bak"
        else
            try std.fmt.bufPrint(&buffer, "old.db-wal.bak{d}", .{number});
        const kept = try fixture.tmp.dir.readFileAlloc(io, name, gpa, .unlimited);
        defer gpa.free(kept);
        try std.testing.expectEqualSlices(u8, log.bytes.items, kept);
    }
    // Nothing was ever written to these.
    for ([_]usize{ 0, 20, LogWriter.header_size }) |length| {
        const zeros: [LogWriter.header_size]u8 = @splat(0);
        try fixture.write(zeros[0..length]);
        try fixture.expectLetters("ab");
    }
    try std.testing.expect(!try fixture.has("old.db-wal.bak6"));
}

test "a page that is damaged or not there is an error" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    var damaged = pageOf(1, 'a');
    damaged[page_size - 1] = 'b';
    const empty: [page_size]u8 = @splat(0);
    const pages = headerPage(5, 1) ++ damaged ++ pageOf(2, 'b') ++ empty;
    try fixture.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = &pages });
    var file: OldFile = try .open(io, gpa, fixture.path);
    defer file.close();
    try std.testing.expectError(error.FileLocked, OldFile.open(io, gpa, fixture.path));
    for ([_]struct { u32, anyerror }{
        .{ 0, error.PageOutOfBounds },
        .{ 1, error.ChecksumMismatch },
        .{ 3, error.InvalidPageType },
        .{ 4, error.IncompleteRead },
        .{ 5, error.PageOutOfBounds },
    }) |case| try std.testing.expectError(case[1], file.hold(case[0]));
    _ = try file.hold(2);
    file.release(2);
}

test "the first bytes say whether the file can be read" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    const good = headerPage(2, 2);
    for ([_]struct { usize, u8, anyerror }{
        .{ 0, 'X', error.InvalidMagic },
        .{ 4, 0, error.UnsupportedVersion },
        .{ 4, 3, error.UnsupportedVersion },
        .{ 8, 1, error.InvalidPageSize },
    }) |case| {
        var bytes = good;
        bytes[case[0]] = case[1];
        try fixture.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = &bytes });
        try std.testing.expectError(case[2], OldFile.open(io, gpa, fixture.path));
    }
    try fixture.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = good[0..63] });
    try std.testing.expectError(error.CorruptDatabase, OldFile.open(io, gpa, fixture.path));

    // Killed before it had its second page, so there is nothing in it.
    try fixture.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = &good });
    var file: OldFile = try .open(io, gpa, fixture.path);
    defer file.close();
    const page = try file.hold(1);
    defer file.release(1);
    const header: page_mod.PageHeader = try .deserialize(page);
    try std.testing.expectEqual(page_mod.PageType.leaf, header.page_type);
    try std.testing.expectEqual(0, header.cell_count);
}

test "a page that somebody holds stays, however many others are read" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    const page_count = 300;
    var pages: std.ArrayList(u8) = .empty;
    defer pages.deinit(gpa);
    try pages.appendSlice(gpa, &headerPage(page_count, 1));
    for (1..page_count) |id| try pages.appendSlice(gpa, &pageOf(@intCast(id), @truncate(id)));
    try fixture.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = pages.items });

    var file: OldFile = try .open(io, gpa, fixture.path);
    defer file.close();
    var held: [100][]const u8 = undefined;
    for (&held, 1..) |*page, id| page.* = try file.hold(@intCast(id));
    try std.testing.expectEqual(held[4].ptr, (try file.hold(5)).ptr);
    file.release(5);
    for (0..2) |_| for (1..page_count) |id| {
        const page = try file.hold(@intCast(id));
        defer file.release(@intCast(id));
        try std.testing.expectEqual(@as(u8, @truncate(id)), page[page_size - 1]);
    };
    for (held, 1..) |page, id| {
        try std.testing.expectEqual(@as(u8, @truncate(id)), page[page_size - 1]);
        file.release(@intCast(id));
    }
    try std.testing.expect(file.pages.count() < 200);
}
