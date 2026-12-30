//! The parts of a commit that has changed more than one record of the log can hold (`group.zig`).
//!
//! The leader puts one part after the other into the log, and the commit is there with the last
//! one. Until then each server keeps the others in a file, so that the log can drop them. If the
//! leader goes before the last one is in the log, that one never comes. What does come instead
//! begins something new, and all servers forget the parts at the same place in the log.
//!
//! A file has the parts of one commit, and says which commit the database had before it. After a
//! crash it counts only if the database has just that one. The parts of the next commit get another
//! file, and the older one stays until the disk has what came after it: the log may have been cut
//! up to its last part, and without it this server could not say any more what it has.
//!
//! Layout of a file, little-endian: `magic`, the `Position` of the commit before it, and the
//! checksum of these. Then, for each part, the `Position` of its record, its length, and a
//! checksum of these and its bytes, for which the one of the part before it is the seed. The bytes
//! come after that.
//!
//! Allocation: a part at a time, while they are read back.

const std = @import("std");
const strata = @import("strata");
const synod = @import("synod");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Position = synod.host.Position;
const Transaction = strata.store.Transaction;
const XxHash64 = std.hash.XxHash64;
const assert = std.debug.assert;

/// What a record begins with that is one of the parts of a commit.
pub const Head = struct {
    /// How many come before it.
    index: u32,
    is_last: bool,

    pub const size = mark.len + 8;
    /// A record with a whole commit begins with a small number, the version of its layout.
    const mark = "PART";

    /// Null if `record` is a whole commit.
    pub fn of(record: []const u8) ?Head {
        if (record.len < size or !std.mem.startsWith(u8, record, mark)) return null;
        return .{
            .index = std.mem.readInt(u32, record[mark.len..][0..4], .little),
            .is_last = std.mem.readInt(u32, record[mark.len + 4 ..][0..4], .little) != 0,
        };
    }

    pub fn write(self: Head, bytes: *[size]u8) void {
        bytes[0..mark.len].* = mark.*;
        std.mem.writeInt(u32, bytes[mark.len..][0..4], self.index, .little);
        std.mem.writeInt(u32, bytes[mark.len + 4 ..][0..4], @intFromBool(self.is_last), .little);
    }
};

const magic = "silparts";
/// The magic, a position and a checksum.
const file_head_size = magic.len + position_size + 8;
/// A position, a length and a checksum.
const part_head_size = position_size + 8 + 8;
const position_size = 16;

fn writePosition(bytes: *[position_size]u8, position: Position) void {
    std.mem.writeInt(u64, bytes[0..8], @backingInt(position.term), .little);
    std.mem.writeInt(u64, bytes[8..16], position.end, .little);
}

fn readPosition(bytes: *const [position_size]u8) Position {
    return .{
        .term = @fromBackingInt(std.mem.readInt(u64, bytes[0..8], .little)),
        .end = std.mem.readInt(u64, bytes[8..16], .little),
    };
}

/// The parts of one commit.
const File = struct {
    /// Its name is this number. The files that come later have greater ones.
    number: u64,
    file: Io.File,
    /// The commit that the database had before.
    before: Position,
    /// Of the last part.
    at: Position,
    count: u32 = 0,
    size: u64 = file_head_size,
    /// Of the last part.
    sum: u64 = 0,

    const NameBuffer = [20]u8;

    fn name(number: u64, buffer: *NameBuffer) []const u8 {
        return std.fmt.bufPrint(buffer, "{d}", .{number}) catch unreachable; // SAFETY: 20 digits
    }

    fn create(io: Io, dir: Io.Dir, number: u64, before: Position) !File {
        var buffer: NameBuffer = undefined; // SAFETY: `name` fills what it returns.
        const file = try dir.createFile(io, name(number, &buffer), .{ .read = true });
        errdefer file.close(io);
        var head: [file_head_size]u8 = undefined; // SAFETY: filled below
        head[0..magic.len].* = magic.*;
        writePosition(head[magic.len..][0..position_size], before);
        const sum = XxHash64.hash(0, head[0 .. file_head_size - 8]);
        std.mem.writeInt(u64, head[file_head_size - 8 ..][0..8], sum, .little);
        try file.writePositionalAll(io, &head, 0);
        return .{ .number = number, .file = file, .before = before, .at = before };
    }

    /// Null if it has not come to the disk. The parts count up to the first that has not.
    fn open(gpa: Allocator, io: Io, dir: Io.Dir, number: u64) !?File {
        var buffer: NameBuffer = undefined; // SAFETY: `name` fills what it returns.
        const file = try dir.openFile(io, name(number, &buffer), .{ .mode = .read_write });
        errdefer file.close(io);
        var self: File = .{ .number = number, .file = file, .before = .zero, .at = .zero };
        var head: [file_head_size]u8 = undefined; // SAFETY: read as far as it is used
        const is_whole = try file.readPositionalAll(io, &head, 0) == head.len and
            std.mem.startsWith(u8, &head, magic) and
            std.mem.readInt(u64, head[file_head_size - 8 ..][0..8], .little) ==
                XxHash64.hash(0, head[0 .. file_head_size - 8]);
        if (!is_whole) {
            file.close(io);
            return null;
        }
        self.before = readPosition(head[magic.len..][0..position_size]);
        self.at = self.before;
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(gpa);
        while (try self.next(gpa, io, &bytes)) {}
        return self;
    }

    /// Goes on by one part, which is in `bytes` then. False if no whole one comes after this.
    fn next(self: *File, gpa: Allocator, io: Io, bytes: *std.ArrayList(u8)) !bool {
        var head: [part_head_size]u8 = undefined; // SAFETY: read as far as it is used
        if (try self.file.readPositionalAll(io, &head, self.size) < head.len) return false;
        const len = std.mem.readInt(u64, head[position_size..][0..8], .little);
        const start = self.size + part_head_size;
        if (len > try self.file.length(io) - start) return false;
        try bytes.resize(gpa, @intCast(len));
        if (try self.file.readPositionalAll(io, bytes.items, start) < len) return false;
        const sum = sumOf(self.sum, &head, bytes.items);
        if (std.mem.readInt(u64, head[position_size + 8 ..][0..8], .little) != sum) return false;
        self.advance(readPosition(head[0..position_size]), len, sum);
        return true;
    }

    fn advance(self: *File, at: Position, len: u64, sum: u64) void {
        self.at = at;
        self.count += 1;
        self.size += part_head_size + len;
        self.sum = sum;
    }

    fn sumOf(seed: u64, head: *const [part_head_size]u8, bytes: []const u8) u64 {
        var hash: XxHash64 = .init(seed);
        hash.update(head[0 .. part_head_size - 8]);
        hash.update(bytes);
        return hash.final();
    }

    fn append(self: *File, io: Io, bytes: []const u8, at: Position) !void {
        var head: [part_head_size]u8 = undefined; // SAFETY: filled below
        writePosition(head[0..position_size], at);
        std.mem.writeInt(u64, head[position_size..][0..8], bytes.len, .little);
        const sum = sumOf(self.sum, &head, bytes);
        std.mem.writeInt(u64, head[position_size + 8 ..][0..8], sum, .little);
        try self.file.writePositionalAll(io, &head, self.size);
        try self.file.writePositionalAll(io, bytes, self.size + part_head_size);
        self.advance(at, bytes.len, sum);
    }
};

/// Whoever uses this has the lock of the group, unless it says otherwise.
pub const Parts = struct {
    gpa: Allocator,
    io: Io,
    dir: Io.Dir,
    has_sync: bool,
    /// Of the commit after the last one in the database, or of one that never got its last part.
    current: ?File = null,
    /// Came with a database from another server, and becomes the current one when that is
    /// committed.
    received: ?File = null,
    /// They can go when the disk has all that this server has now. There is always room for the
    /// two above.
    old: std.ArrayList(File) = .empty,
    number_next: u64 = 0,

    /// `committed` is the last commit in the database.
    pub fn open(
        gpa: Allocator,
        io: Io,
        dir: Io.Dir,
        has_sync: bool,
        committed: Position,
    ) !Parts {
        var self: Parts = .{ .gpa = gpa, .io = io, .dir = dir, .has_sync = has_sync };
        errdefer self.close();
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            const number = std.fmt.parseInt(u64, entry.name, 10) catch continue;
            self.number_next = @max(self.number_next, number + 1);
            try self.old.ensureUnusedCapacity(gpa, 2);
            const file = try File.open(gpa, io, dir, number) orelse {
                try dir.deleteFile(io, entry.name);
                continue;
            };
            // Those that came with the database end where that does, as a file without any does.
            const is_next = file.count > 0 and std.meta.eql(file.before, committed) and
                (self.current == null or file.at.order(self.current.?.at) == .gt);
            if (!is_next) {
                self.old.appendAssumeCapacity(file);
                continue;
            }
            self.retire();
            self.current = file;
        }
        return self;
    }

    pub fn close(self: *Parts) void {
        self.retire();
        if (self.received) |*file| file.file.close(self.io);
        for (self.old.items) |*file| file.file.close(self.io);
        self.old.deinit(self.gpa);
        self.* = undefined;
    }

    fn retire(self: *Parts) void {
        if (self.current) |file| self.old.appendAssumeCapacity(file);
        self.current = null;
    }

    /// The last part that is here, if that is all that has come since the last commit.
    pub fn position(self: *const Parts) ?Position {
        return if (self.current) |*file| file.at else null;
    }

    pub fn count(self: *const Parts) u32 {
        return if (self.current) |*file| file.count else 0;
    }

    /// The database has a commit more, so those that were for the next one are of no use.
    pub fn noteCommit(self: *Parts) void {
        self.retire();
        self.current = self.received;
        self.received = null;
    }

    /// The database that the received ones came with does not come after all.
    pub fn dropReceived(self: *Parts) void {
        if (self.received) |file| self.old.appendAssumeCapacity(file);
        self.received = null;
    }

    /// Keeps the part of a record at `at`. The database has `committed`.
    pub fn add(
        self: *Parts,
        head: Head,
        bytes: []const u8,
        committed: Position,
        at: Position,
    ) !void {
        assert(!head.is_last);
        if (head.index == 0) {
            const file = try self.create(committed);
            self.retire();
            self.current = file;
        }
        const file = if (self.current) |*file| file else return error.PartMissing;
        if (file.count != head.index) return error.PartMissing;
        try file.append(self.io, bytes, at);
    }

    fn create(self: *Parts, before: Position) !File {
        try self.old.ensureUnusedCapacity(self.gpa, 2);
        const file: File = try .create(self.io, self.dir, self.number_next, before);
        self.number_next += 1;
        return file;
    }

    /// Makes the changes of the parts before the one with this index, which have to be the ones
    /// that are here. No lock, but no more parts come meanwhile.
    pub fn applyTo(self: *const Parts, transaction: *Transaction, index: u32) !void {
        if (index == 0) return;
        if (index != self.count()) return error.PartMissing;
        const current = &self.current.?;
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(self.gpa);
        var file: File = .{
            .number = current.number,
            .file = current.file,
            .before = current.before,
            .at = current.before,
        };
        while (file.count < current.count) {
            if (!try file.next(self.gpa, self.io, &bytes)) return error.PartMissing;
            try transaction.apply_changes(self.io, bytes.items);
        }
        assert(file.size == current.size);
    }

    // ── For good on the disk ───────────────

    /// What there is to do for all that this server has at some moment.
    pub const Sync = struct { file: ?Io.File, old_count: usize };

    pub fn beginSync(self: *const Parts) Sync {
        const file = if (self.current) |*current| current.file else null;
        return .{ .file = file, .old_count = self.old.items.len };
    }

    /// Without the lock. The database is on the disk already.
    pub fn sync(self: *const Parts, what: Sync) !void {
        const file = what.file orelse return;
        if (!self.has_sync) return;
        try file.sync(self.io);
        try syncDirectory(self.io, self.dir);
    }

    pub fn endSync(self: *Parts, what: Sync) !void {
        for (self.old.items[0..what.old_count]) |*file| {
            file.file.close(self.io);
            var buffer: File.NameBuffer = undefined; // SAFETY: `name` fills what it returns.
            try self.dir.deleteFile(self.io, File.name(file.number, &buffer));
        }
        self.old.replaceRangeAssumeCapacity(0, what.old_count, &.{});
    }

    // ── For another server ───────────────

    /// The parts that are here at some moment. To be closed.
    pub const Copy = struct {
        file: Io.File,
        end: u64,

        const magic_copy = "silcopy1";

        /// They come before the database.
        pub fn write(self: *const Copy, io: Io, writer: *Io.Writer) !void {
            try writer.writeAll(magic_copy);
            try writer.writeInt(u64, self.end - file_head_size, .little);
            var buffer: [64 * 1024]u8 = undefined; // SAFETY: written before it is read
            var offset: u64 = file_head_size;
            while (offset < self.end) {
                const len: usize = @intCast(@min(self.end - offset, buffer.len));
                if (try self.file.readPositionalAll(io, buffer[0..len], offset) < len)
                    return error.PartMissing;
                try writer.writeAll(buffer[0..len]);
                offset += len;
            }
        }
    };

    pub fn copy(self: *const Parts) !?Copy {
        const current = if (self.current) |*file| file else return null;
        var buffer: File.NameBuffer = undefined; // SAFETY: `name` fills what it returns.
        const file = try self.dir.openFile(self.io, File.name(current.number, &buffer), .{});
        return .{ .file = file, .end = current.size };
    }

    /// Reads what `Copy.write` has written, if that comes first. The database that comes after it
    /// will be committed as `at`. No lock, but nobody else changes anything meanwhile.
    pub fn receive(self: *Parts, reader: *Io.Reader, at: Position) !void {
        assert(self.received == null);
        const start = reader.peek(Copy.magic_copy.len) catch |err| switch (err) {
            error.EndOfStream => return,
            error.ReadFailed => return error.ReadFailed,
        };
        if (!std.mem.eql(u8, start, Copy.magic_copy)) return;
        reader.toss(Copy.magic_copy.len);
        const len = try reader.takeInt(u64, .little);
        const written = try self.create(at);
        self.received = written;
        var buffer: [64 * 1024]u8 = undefined; // SAFETY: written before it is read
        var writer = written.file.writer(self.io, &buffer);
        try writer.seekTo(file_head_size);
        reader.streamExact64(&writer.interface, len) catch |err| switch (err) {
            error.WriteFailed => return writer.err orelse error.WriteFailed,
            else => |e| return e,
        };
        writer.interface.flush() catch return writer.err orelse error.WriteFailed;
        written.file.close(self.io);
        self.received = null;
        const file = try File.open(self.gpa, self.io, self.dir, written.number) orelse
            return error.PartMissing;
        self.received = file;
        if (file.size != file_head_size + len) return error.PartMissing;
        // The database will say that this server has them.
        if (!self.has_sync) return;
        try file.file.sync(self.io);
        try syncDirectory(self.io, self.dir);
    }
};

/// The names in a directory survive a power failure only after this.
pub fn syncDirectory(io: Io, dir: Io.Dir) !void {
    if (@import("builtin").os.tag == .windows) return;
    const file: Io.File = .{ .handle = dir.handle, .flags = .{ .nonblocking = false } };
    try file.sync(io);
}
