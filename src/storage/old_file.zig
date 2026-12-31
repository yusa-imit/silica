//! The files of Silica 1. `sql/upgrade.zig` reads one to make a new file of what is in it, and
//! nothing else needs this.
//!
//! A file is a row of pages, numbered from 0. Page 0 says what is in the file, see `Header`. Page 1
//! is the root of the tree with the schema. The trees and the headers of their pages are those of
//! today, with a checksum of the rest of the page in the header.
//!
//! What the last commits have changed is in the log `<path>-wal`, all numbers as u32 LE:
//!   - "SLCW", the version 1, the page size, the number of the checkpoint, two salts, the count of
//!     frames, and the checksum of these 28 bytes
//!   - frames: the page ID, how many pages the file has if a transaction ends here or else 0, the
//!     two salts, a checksum, 0, and the page
//! A frame counts if its salts are those of the log, its checksum is right, and a transaction ends
//! with it or after it. The first one that is not right is the end of the log.

const std = @import("std");
const builtin = @import("builtin");
const crc32c = @import("strata").codec.crc32c;
const page_mod = @import("page.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Places = std.AutoArrayHashMapUnmanaged(u32, u64);
const assert = std.debug.assert;
const log = std.log.scoped(.old_file);
const page_header_size = page_mod.PAGE_HEADER_SIZE;
const page_checksum_offset = page_header_size - 4;

pub const magic = "SLCA";
/// The format of the releases was 1. Only commits between them wrote 2.
pub const version_max = 2;
pub const schema_root_id = 1;

pub const Header = struct {
    version: u32,
    page_size: u32,
    page_count: u32,
    /// Every value in the file has the type of its column, or has none that fits. v1.0.x stored
    /// what a statement gave.
    has_typed_values: bool,

    const size = 64;
    const page_count_offset = 12;

    fn parse(bytes: *const [size]u8) !Header {
        if (!std.mem.eql(u8, bytes[0..4], magic)) return error.InvalidMagic;
        const version = readNumber(bytes[4..8]);
        if (version < 1 or version > version_max) return error.UnsupportedVersion;
        const page_size = readNumber(bytes[8..12]);
        if (!page_mod.isValidPageSize(page_size)) return error.InvalidPageSize;
        return .{
            .version = version,
            .page_size = page_size,
            .page_count = readNumber(bytes[page_count_offset..][0..4]),
            // 1 stands for the files of a time when a value in a JSON column was a text.
            .has_typed_values = bytes[60] == 2,
        };
    }
};

pub const OldFile = struct {
    io: Io,
    gpa: Allocator,
    file: Io.File,
    header: Header,
    /// The pages in memory: those that somebody holds, and others that may be wanted again.
    pages: std.AutoArrayHashMapUnmanaged(u32, Page) = .empty,

    const Page = struct { bytes: []u8, user_count: u32 };
    const kept_max = 64;

    /// Fails with `error.FileLocked` while another process or somebody else in this one has it.
    pub fn open(io: Io, gpa: Allocator, path: []const u8) !OldFile {
        const file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
        errdefer file.close(io);
        const is_locked = file.tryLock(io, .exclusive) catch |err| locked: {
            // Some network file systems have no locks.
            if (err != error.FileLocksUnsupported) return err;
            log.warn("{s} cannot be locked: only one process may open it", .{path});
            break :locked true;
        };
        if (!is_locked) return error.FileLocked;

        var bytes: [Header.size]u8 = undefined;
        const length = try file.readPositionalAll(io, &bytes, 0);
        if (length < bytes.len) return error.CorruptDatabase;
        var self: OldFile = .{ .io = io, .gpa = gpa, .file = file, .header = try .parse(&bytes) };
        try self.takeLog(path);
        return self;
    }

    /// Nobody holds a page.
    pub fn close(self: *OldFile) void {
        self.forgetUnusedPages();
        assert(self.pages.count() == 0);
        self.pages.deinit(self.gpa);
        self.file.close(self.io);
        self.* = undefined;
    }

    /// The bytes stay as they are until `release`.
    pub fn hold(self: *OldFile, id: u32) ![]const u8 {
        if (self.pages.getPtr(id)) |page| {
            page.user_count += 1;
            return page.bytes;
        }
        if (self.pages.count() >= kept_max) self.forgetUnusedPages();
        const bytes = try self.gpa.alloc(u8, self.header.page_size);
        errdefer self.gpa.free(bytes);
        try self.read(id, bytes);
        try self.pages.put(self.gpa, id, .{ .bytes = bytes, .user_count = 1 });
        return bytes;
    }

    pub fn release(self: *OldFile, id: u32) void {
        const page = self.pages.getPtr(id).?;
        page.user_count -= 1;
    }

    fn forgetUnusedPages(self: *OldFile) void {
        var i = self.pages.count();
        while (i > 0) {
            i -= 1;
            const page = self.pages.values()[i];
            if (page.user_count > 0) continue;
            self.gpa.free(page.bytes);
            self.pages.swapRemoveAt(i);
        }
    }

    fn read(self: *OldFile, id: u32, bytes: []u8) !void {
        if (id == 0 or id >= self.header.page_count) return error.PageOutOfBounds;
        const offset = @as(u64, id) * bytes.len;
        const length = try self.file.readPositionalAll(self.io, bytes, offset);
        if (length < bytes.len) {
            // Whoever made the file was killed before it had its second page.
            if (id != schema_root_id or self.header.page_count > 2) return error.IncompleteRead;
            @memset(bytes, 0);
            const empty: page_mod.PageHeader = .{
                .page_type = .leaf,
                .page_id = id,
                .free_offset = page_header_size,
            };
            return empty.serialize(bytes[0..page_header_size]);
        }
        const header: page_mod.PageHeader = try .deserialize(bytes[0..page_header_size]);
        const content = bytes[page_header_size..];
        if (crc32c.checksum(content) != header.checksum_value) return error.ChecksumMismatch;
    }

    /// Writes what is only in the log into the file, and deletes the log: a process that was killed
    /// has left it. After an error or a power cut in the middle of it, it can be done again.
    fn takeLog(self: *OldFile, path: []const u8) !void {
        const cwd = Io.Dir.cwd();
        const log_path = try std.fmt.allocPrint(self.gpa, "{s}-wal", .{path});
        defer self.gpa.free(log_path);
        const is_ours = done: {
            const file = cwd.openFile(self.io, log_path, .{ .mode = .read_write }) catch |err| {
                return if (err == error.FileNotFound) {} else err;
            };
            defer file.close(self.io);
            const salts = Log.readSalts(self.io, file, self.header.page_size) catch |err| {
                switch (err) {
                    error.EmptyLog => break :done true,
                    error.InvalidLog => break :done false,
                    else => return err,
                }
            };
            var frames: Log = .{ .io = self.io, .file = file, .salts = salts };
            defer frames.deinit(self.gpa);
            try frames.findPages(self.gpa, self.header.page_size);
            if (frames.places.count() == 0) break :done true;
            // Whoever wrote the log can have ended before it was on the disk. From here on it is
            // the only good copy of the pages that are written.
            try file.sync(self.io);
            try syncDirectoryOf(self.io, log_path);
            try self.write(&frames);
            break :done true;
        };
        if (is_ours) return cwd.deleteFile(self.io, log_path);
        try setAside(self.io, self.gpa, log_path);
    }

    fn write(self: *OldFile, frames: *const Log) !void {
        const bytes = try self.gpa.alloc(u8, self.header.page_size);
        defer self.gpa.free(bytes);
        for (frames.places.keys(), frames.places.values()) |id, place| {
            const length = try frames.file.readPositionalAll(self.io, bytes, place);
            if (length < bytes.len) return error.CorruptDatabase;
            if (id == 0) {
                self.header = try .parse(bytes[0..Header.size]);
                if (self.header.page_size != bytes.len) return error.InvalidPageSize;
            } else {
                // The log had a checksum of its own, and the one in the page may be an old one.
                const own = crc32c.checksum(bytes[page_header_size..]);
                std.mem.writeInt(u32, bytes[page_checksum_offset..][0..4], own, .little);
            }
            try self.file.writePositionalAll(self.io, bytes, @as(u64, id) * bytes.len);
        }
        self.header.page_count = @max(self.header.page_count, frames.page_count);
        var page_count: [4]u8 = undefined;
        std.mem.writeInt(u32, &page_count, self.header.page_count, .little);
        try self.file.writePositionalAll(self.io, &page_count, Header.page_count_offset);
        try self.file.sync(self.io);
    }
};

const Log = struct {
    io: Io,
    file: Io.File,
    /// The bytes of both.
    salts: [8]u8,
    /// Where the last commit that changed a page has left it, by the ID of the page.
    places: Places = .empty,
    /// How many pages the file has at least.
    page_count: u32 = 0,

    const header_size = 32;
    const frame_header_size = 24;

    fn deinit(self: *Log, gpa: Allocator) void {
        self.places.deinit(gpa);
        self.* = undefined;
    }

    fn readSalts(io: Io, file: Io.File, page_size: u32) ![8]u8 {
        var bytes: [header_size]u8 = undefined;
        const length = try file.readPositionalAll(io, &bytes, 0);
        // A commit waited until the header was on the disk, so there was none.
        if (length < bytes.len or std.mem.allEqual(u8, &bytes, 0)) return error.EmptyLog;
        const is_ours = std.mem.eql(u8, bytes[0..4], "SLCW") and
            readNumber(bytes[4..8]) == 1 and
            readNumber(bytes[8..12]) == page_size and
            crc32c.checksum(bytes[0..28]) == readNumber(bytes[28..32]);
        return if (is_ours) bytes[16..24].* else error.InvalidLog;
    }

    fn findPages(self: *Log, gpa: Allocator, page_size: u32) !void {
        const frame = try gpa.alloc(u8, frame_header_size + page_size);
        defer gpa.free(frame);
        // Of the transaction whose end has not come yet.
        var places: Places = .empty;
        defer places.deinit(gpa);
        var offset: u64 = header_size;
        while (true) : (offset += frame.len) {
            const length = try self.file.readPositionalAll(self.io, frame, offset);
            if (length < frame.len or !self.isRight(frame)) return;
            const id = readNumber(frame[0..4]);
            try places.put(gpa, id, offset + frame_header_size);
            self.page_count = @max(self.page_count, id +| 1);
            const page_count = readNumber(frame[4..8]);
            if (page_count == 0) continue;
            self.page_count = @max(self.page_count, page_count);
            try self.places.ensureUnusedCapacity(gpa, places.count());
            for (places.keys(), places.values()) |page, place| {
                self.places.putAssumeCapacity(page, place);
            }
            places.clearRetainingCapacity();
        }
    }

    fn isRight(self: *const Log, frame: []const u8) bool {
        if (!std.mem.eql(u8, frame[8..16], &self.salts)) return false;
        // The one of the frame without the count of pages.
        var head: [16]u8 = frame[0..16].*;
        @memset(head[4..8], 0);
        var wanted: crc32c.Hasher = .init();
        wanted.update(&head);
        wanted.update(frame[frame_header_size..]);
        return readNumber(frame[16..20]) == wanted.final();
    }
};

fn readNumber(bytes: *const [4]u8) u32 {
    return std.mem.readInt(u32, bytes, .little);
}

/// Renames a log that is not of this file. It may have the only copy of a transaction, so it is not
/// deleted, and neither is one that was renamed before.
fn setAside(io: Io, gpa: Allocator, log_path: []const u8) !void {
    const cwd = Io.Dir.cwd();
    var number: u32 = 1;
    while (true) : (number += 1) {
        const new_path = try if (number == 1)
            std.fmt.allocPrint(gpa, "{s}.bak", .{log_path})
        else
            std.fmt.allocPrint(gpa, "{s}.bak{d}", .{ log_path, number });
        defer gpa.free(new_path);
        if (cwd.access(io, new_path, .{})) continue else |err| {
            if (err != error.FileNotFound) return err;
        }
        try cwd.rename(log_path, cwd, new_path, io);
        log.warn("{s} is no log of this database: it is {s} now", .{ log_path, new_path });
        return;
    }
}

/// Waits until the name of a new file is on the disk. A sync of the file does not do that.
pub fn syncDirectoryOf(io: Io, path: []const u8) !void {
    // Windows cannot open a directory for this, and does not need it.
    if (builtin.os.tag == .windows) return;
    const name = std.fs.path.dirname(path) orelse ".";
    const directory = Io.Dir.cwd().openFile(io, name, .{}) catch |err| switch (err) {
        // A directory can allow new files and not allow to be read. SQLite goes on as well.
        error.AccessDenied, error.PermissionDenied => return,
        else => return err,
    };
    defer directory.close(io);
    try directory.sync(io);
}
