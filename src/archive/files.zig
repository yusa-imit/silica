//! The files of an archive, from which a database can be brought back as it was at some moment.
//! `archive.zig` writes them, `restore.zig` reads them.
//!
//! An archive is a directory. For each copy of the database it has two files, named after the
//! moment of the copy in UTC:
//!
//! - `20270102T030405.000006Z.db` is the copy, a database as any other.
//! - `20270102T030405.000006Z.changes` has what has changed since. Without it, the copy is not
//!   complete.
//!
//! The file of changes, little-endian: a `Head`, then records, each a `Record` and as many bytes as
//! that says. One step is what has changed between two looks at the database: records of the kind
//! `part`, which have bytes for `Transaction.apply_changes` of strata, and an `end`, which has the
//! moment of the look. A step without its `end` does not count. `closed` says that the database was
//! closed right after the last step, and with which commit the next one to open it begins.
//!
//! A commit is named by its LSN, a place in the log of this one database. So whoever goes on with
//! an archive can tell whether it has all commits: its last LSN is the one of the database.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

const cast = @import("../sql/cast.zig");
const crc32c = @import("strata").codec.crc32c;

pub const Lsn = @import("strata").store.store.Lsn;

/// Microseconds since 1970, as the clock of the system had it.
pub const Moment = i64;

pub fn now(io: Io) Moment {
    return @intCast(@divFloor(Io.Clock.real.now(io).nanoseconds, 1000));
}

// ── Names ────────────────────────────

const changes_suffix = ".changes";
const copy_suffix = ".db";
const stamp_length = "20270102T030405.000006Z".len;

/// The names of the two files for a copy.
pub const Names = struct {
    changes: [stamp_length + changes_suffix.len]u8,
    copy: [stamp_length + copy_suffix.len]u8,

    pub fn of(moment: Moment) Names {
        const micros_per_second = 1_000_000;
        const second: u32 = @intCast(@mod(@divFloor(moment, micros_per_second), 24 * 60 * 60));
        const date = cast.daysToDate(cast.daysOf(moment));
        var stamp: [stamp_length]u8 = undefined;
        const form = "{d:0>4}{d:0>2}{d:0>2}T{d:0>2}{d:0>2}{d:0>2}.{d:0>6}Z";
        const text = std.fmt.bufPrint(&stamp, form, .{
            @as(u32, @intCast(date.year)),
            date.month,
            date.day,
            second / 3600,
            second / 60 % 60,
            second % 60,
            @as(u32, @intCast(@mod(moment, micros_per_second))),
        }) catch unreachable; // SAFETY: no clock shows a year with five digits.
        assert(text.len == stamp_length);
        return .ofStamp(&stamp);
    }

    fn ofStamp(stamp: *const [stamp_length]u8) Names {
        return .{ .changes = stamp.* ++ changes_suffix.*, .copy = stamp.* ++ copy_suffix.* };
    }

    const Kind = enum { changes, copy };

    /// Null for a file that is none of an archive.
    pub fn ofFile(name: []const u8) ?struct { Names, Names.Kind } {
        const kind: Names.Kind =
            if (std.mem.endsWith(u8, name, changes_suffix)) .changes else .copy;
        const suffix = switch (kind) {
            .changes => changes_suffix,
            .copy => copy_suffix,
        };
        const stamp = std.mem.cutSuffix(u8, name, suffix) orelse return null;
        if (stamp.len != stamp_length) return null;
        for (stamp, "00000000T000000.000000Z") |found, wanted| {
            const fits = if (wanted == '0') std.ascii.isDigit(found) else found == wanted;
            if (!fits) return null;
        }
        return .{ .ofStamp(stamp[0..stamp_length]), kind };
    }

    /// From the oldest one to the newest.
    pub fn isBefore(_: void, a: Names, b: Names) bool {
        return std.mem.lessThan(u8, &a.copy, &b.copy);
    }
};

/// The complete copies in an archive, from the oldest one to the newest. `others` gets the names
/// of files that belong to none, such as a copy that was not finished.
pub fn list(io: Io, arena: Allocator, dir: Io.Dir, others: ?*std.ArrayList([]const u8)) ![]Names {
    var copies: std.StringArrayHashMapUnmanaged(void) = .empty;
    var found: std.ArrayList(Names) = .empty;
    var entries = dir.iterate();
    while (try entries.next(io)) |entry| {
        const names, const kind = Names.ofFile(entry.name) orelse continue;
        switch (kind) {
            .changes => try found.append(arena, names),
            .copy => try copies.put(arena, try arena.dupe(u8, entry.name), {}),
        }
    }
    var complete: std.ArrayList(Names) = .empty;
    for (found.items) |names| {
        if (copies.swapRemove(&names.copy)) {
            try complete.append(arena, names);
        } else if (others) |some| try some.append(arena, try arena.dupe(u8, &names.changes));
    }
    if (others) |some| try some.appendSlice(arena, copies.keys());
    std.mem.sort(Names, complete.items, {}, Names.isBefore);
    return complete.items;
}

// ── The file of changes ──────────────

pub const Head = struct {
    page_size: u32,
    /// The commit that the copy has.
    lsn: Lsn,
    moment: Moment,

    const magic = "silica archive 1";
    pub const size = magic.len + 4 + 8 + 8 + 4;

    pub fn encode(self: *const Head) [size]u8 {
        var bytes: [size]u8 = undefined;
        var out: Io.Writer = .fixed(&bytes);
        writeAll(&out, magic, .{ self.page_size, self.lsn, self.moment });
        std.mem.writeInt(u32, bytes[size - 4 ..], crc32c.checksum(bytes[0 .. size - 4]), .little);
        return bytes;
    }

    pub fn decode(bytes: *const [size]u8) error{Corrupted}!Head {
        if (!std.mem.startsWith(u8, bytes, magic)) return error.Corrupted;
        const crc = std.mem.readInt(u32, bytes[size - 4 ..], .little);
        if (crc != crc32c.checksum(bytes[0 .. size - 4])) return error.Corrupted;
        const rest = bytes[magic.len..];
        return .{
            .page_size = std.mem.readInt(u32, rest[0..4], .little),
            .lsn = std.mem.readInt(u64, rest[4..12], .little),
            .moment = std.mem.readInt(i64, rest[12..20], .little),
        };
    }
};

pub const RecordKind = enum(u32) { part = 1, end = 2, closed = 3, _ };

/// What stands before the bytes of a record.
pub const Record = struct {
    kind: RecordKind,
    /// How many bytes follow, and their checksum.
    length: u32,
    checksum: u32,
    /// Of an `end`: the commit that the step leads to. Of `closed`: the one that the next `open`
    /// finds.
    lsn: Lsn = 0,
    /// When that was the last commit.
    moment: Moment = 0,

    pub const size = 4 + 4 + 4 + 4 + 8 + 8;

    pub fn encode(self: *const Record) [size]u8 {
        var bytes: [size]u8 = undefined;
        var out: Io.Writer = .fixed(bytes[4..]);
        const kind = @backingInt(self.kind);
        writeAll(&out, "", .{ kind, self.length, self.checksum, self.lsn, self.moment });
        std.mem.writeInt(u32, bytes[0..4], crc32c.checksum(bytes[4..]), .little);
        return bytes;
    }

    /// Null if this is no record: the end of the file, or what a power cut has left there.
    pub fn decode(bytes: *const [size]u8) ?Record {
        const crc = std.mem.readInt(u32, bytes[0..4], .little);
        if (crc != crc32c.checksum(bytes[4..])) return null;
        const self: Record = .{
            .kind = @fromBackingInt(std.mem.readInt(u32, bytes[4..8], .little)),
            .length = std.mem.readInt(u32, bytes[8..12], .little),
            .checksum = std.mem.readInt(u32, bytes[12..16], .little),
            .lsn = std.mem.readInt(u64, bytes[16..24], .little),
            .moment = std.mem.readInt(i64, bytes[24..32], .little),
        };
        return switch (self.kind) {
            .part, .end, .closed => self,
            _ => null,
        };
    }
};

fn writeAll(out: *Io.Writer, text: []const u8, numbers: anytype) void {
    out.writeAll(text) catch unreachable; // SAFETY: the buffer has the size of all of it.
    inline for (numbers) |number| {
        // SAFETY: as above.
        out.writeInt(@TypeOf(number), number, .little) catch unreachable;
    }
    assert(out.end == out.buffer.len or out.end + 4 == out.buffer.len);
}

/// Goes through the steps of a file of changes.
pub const Steps = struct {
    io: Io,
    file: Io.File,
    head: Head,
    /// Where the next record begins.
    at: u64 = Head.size,
    /// Behind the last step that `next` has found.
    end: u64 = Head.size,
    /// What the database is after that step.
    lsn: Lsn,
    moment: Moment,

    pub const Step = struct { begin: u64, end: u64, lsn: Lsn, moment: Moment };

    pub fn init(io: Io, file: Io.File) !Steps {
        var bytes: [Head.size]u8 = undefined;
        if (try file.readPositionalAll(io, &bytes, 0) < bytes.len) return error.Corrupted;
        const head: Head = try .decode(&bytes);
        return .{ .io = io, .file = file, .head = head, .lsn = head.lsn, .moment = head.moment };
    }

    /// The next whole step, or null. Only the heads of the records are read, so there can still be
    /// a mistake in the bytes behind them.
    pub fn next(self: *Steps) !?Step {
        const begin = self.end;
        while (try self.nextRecord()) |record| {
            if (record.kind == .part) continue;
            self.end = self.at;
            self.lsn = record.lsn;
            if (record.kind == .end) self.moment = record.moment;
            return .{ .begin = begin, .end = self.end, .lsn = self.lsn, .moment = self.moment };
        }
        return null;
    }

    fn nextRecord(self: *Steps) !?Record {
        var bytes: [Record.size]u8 = undefined;
        if (try self.file.readPositionalAll(self.io, &bytes, self.at) < bytes.len) return null;
        const record = Record.decode(&bytes) orelse return null;
        self.at += Record.size + record.length;
        return record;
    }

    /// Goes behind the last step that is whole, bytes included. A power cut can only have damaged
    /// the last one, because each is on the disk before the next one begins.
    pub fn goToEnd(self: *Steps, gpa: Allocator) !void {
        var before = self.*;
        var last: ?Step = null;
        while (true) {
            const here = self.*;
            last = try self.next() orelse break;
            before = here;
        }
        self.at = self.end; // Not in the middle of a step without an end.
        const step = last orelse return;
        var parts: Parts = .of(self, &step);
        defer parts.deinit(gpa);
        while (parts.next(gpa)) |bytes| {
            if (bytes == null) return;
        } else |err| if (err != error.Corrupted) return err;
        self.* = before;
    }
};

/// The bytes of the parts of a step, one after the other.
pub const Parts = struct {
    io: Io,
    file: Io.File,
    at: u64,
    end: u64,
    bytes: std.ArrayList(u8) = .empty,

    pub fn of(steps: *const Steps, step: *const Steps.Step) Parts {
        return .{ .io = steps.io, .file = steps.file, .at = step.begin, .end = step.end };
    }

    pub fn deinit(self: *Parts, gpa: Allocator) void {
        self.bytes.deinit(gpa);
    }

    /// They are good until the next call.
    pub fn next(self: *Parts, gpa: Allocator) !?[]const u8 {
        while (self.at < self.end) {
            var head: [Record.size]u8 = undefined;
            const length = try self.file.readPositionalAll(self.io, &head, self.at);
            if (length < head.len) return error.Corrupted;
            const record = Record.decode(&head) orelse return error.Corrupted;
            if (record.length > self.end - self.at - Record.size) return error.Corrupted;
            try self.bytes.resize(gpa, record.length);
            const from = self.at + Record.size;
            const found = try self.file.readPositionalAll(self.io, self.bytes.items, from);
            if (found < record.length) return error.Corrupted;
            if (crc32c.checksum(self.bytes.items) != record.checksum) return error.Corrupted;
            self.at = from + record.length;
            if (record.kind == .part) return self.bytes.items;
        }
        return null;
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;

test "the names of the files, and other files beside them" {
    const names: Names = .of(1_799_291_045_000_006);
    try testing.expectEqualStrings("20270107T030405.000006Z.changes", &names.changes);
    try testing.expectEqualStrings("20270107T030405.000006Z.db", &names.copy);
    try testing.expectEqualStrings("19700101T000000.000000Z.db", &Names.of(0).copy);
    const found, const kind = Names.ofFile(&names.changes).?;
    try testing.expectEqual(names, found);
    try testing.expectEqual(.changes, kind);
    try testing.expectEqual(.copy, Names.ofFile(&names.copy).?[1]);
    for ([_][]const u8{
        "",                            "my.db",
        "20270107T030405.000006Z",     "20270107T030405.000006Z.db-wal",
        "2027-107T030405.000006Z.db",  "20270107 030405.000006Z.db",
        "120270107T030405.000006Z.db", "20270107T030405.000006Z.changes~",
    }) |name| try testing.expectEqual(null, Names.ofFile(name));
}

test "heads that somebody has damaged" {
    const head: Head = .{ .page_size = 4096, .lsn = 77, .moment = -5 };
    try testing.expectEqual(head, try Head.decode(&head.encode()));
    const record: Record =
        .{ .kind = .end, .length = 9, .checksum = 3, .lsn = 1 << 50, .moment = 12 };
    try testing.expectEqual(record, Record.decode(&record.encode()).?);
    for (0..Head.size) |at| {
        var bytes = head.encode();
        bytes[at] +%= 1;
        try testing.expectError(error.Corrupted, Head.decode(&bytes));
    }
    for (0..Record.size) |at| {
        var bytes = record.encode();
        bytes[at] +%= 1;
        try testing.expectEqual(null, Record.decode(&bytes));
    }
}
