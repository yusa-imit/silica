//! Page Manager (Pager) — manages fixed-size pages on disk.
//!
//! The database file is a sequence of fixed-size pages. Page 0 contains the
//! database header. Each page has a type tag and a CRC32C checksum for
//! integrity verification. Free pages are managed as a linked list.
//!
//! File layout:
//!   Page 0:    Database header (magic "SLCA", version, page size, etc.)
//!   Page 1:    Schema table root (reserved for future B+Tree)
//!   Page 2..N: Data, index, overflow, and freelist pages

const std = @import("std");
const Io = std.Io;
const checksum = @import("../util/checksum.zig");
const Uncancelable = @import("../util/uncancelable.zig").Uncancelable;
const assert = std.debug.assert;
const log = std.log.scoped(.pager);

// ── Constants ──────────────────────────

pub const MAGIC = [4]u8{ 'S', 'L', 'C', 'A' };
/// 1 is the format of v1.0.x. Files of 2 have other keys in their indexes, and v1.0.x refuses them.
pub const FORMAT_VERSION: u32 = 2;
pub const DEFAULT_PAGE_SIZE: u32 = 4096;
pub const MIN_PAGE_SIZE: u32 = 512;
pub const MAX_PAGE_SIZE: u32 = 65536;
pub const HEADER_PAGE_ID: u32 = 0;
pub const SCHEMA_ROOT_PAGE_ID: u32 = 1;

// ── Page Types ──────────────────────────

pub const PageType = enum(u8) {
    /// Database header page (page 0 only)
    header = 0x01,
    /// Internal B+Tree node
    internal = 0x02,
    /// Leaf B+Tree node
    leaf = 0x03,
    /// Overflow page for large values
    overflow = 0x04,
    /// Free page (part of freelist)
    free = 0x05,
    /// Free Space Map page
    fsm = 0x06,
};

// ── Page Header ──────────────────────────
// Every page starts with this 16-byte header.

pub const PAGE_HEADER_SIZE: u32 = 16;

/// Per-page header at the start of every page.
pub const PageHeader = struct {
    /// Type of this page
    page_type: PageType,
    /// Reserved byte for flags
    flags: u8 = 0,
    /// Number of cells/entries in this page (meaning varies by page type)
    cell_count: u16 = 0,
    /// Page number
    page_id: u32,
    /// Offset to first free byte within the page (for space management)
    free_offset: u32 = 0,
    /// CRC32C checksum of the page content (header excluded from checksum)
    checksum_value: u32 = 0,

    pub fn serialize(self: PageHeader, buf: []u8) void {
        std.debug.assert(buf.len >= PAGE_HEADER_SIZE);
        buf[0] = @backingInt(self.page_type);
        buf[1] = self.flags;
        std.mem.writeInt(u16, buf[2..4], self.cell_count, .little);
        std.mem.writeInt(u32, buf[4..8], self.page_id, .little);
        std.mem.writeInt(u32, buf[8..12], self.free_offset, .little);
        std.mem.writeInt(u32, buf[12..16], self.checksum_value, .little);
    }

    pub fn deserialize(buf: []const u8) !PageHeader {
        std.debug.assert(buf.len >= PAGE_HEADER_SIZE);
        const page_type_raw = buf[0];
        const page_type = std.enums.fromInt(PageType, page_type_raw) orelse
            return error.InvalidPageType;
        return .{
            .page_type = page_type,
            .flags = buf[1],
            .cell_count = std.mem.readInt(u16, buf[2..4], .little),
            .page_id = std.mem.readInt(u32, buf[4..8], .little),
            .free_offset = std.mem.readInt(u32, buf[8..12], .little),
            .checksum_value = std.mem.readInt(u32, buf[12..16], .little),
        };
    }
};

// ── Database Header (Page 0) ─────────────────────
// Stored in the first page. Contains metadata about the entire database.

pub const DB_HEADER_SIZE: u32 = 64;

pub const DatabaseHeader = struct {
    magic: [4]u8 = MAGIC,
    format_version: u32 = FORMAT_VERSION,
    page_size: u32 = DEFAULT_PAGE_SIZE,
    page_count: u32 = 0,
    freelist_head: u32 = 0, // 0 = no free pages
    schema_version: u32 = 0,
    wal_mode: u8 = 0,
    reserved: [31]u8 = @splat(0),
    /// No row in the file has this transaction ID or a higher one.
    /// 0 = unknown: v1.0.x and older write zeros here.
    next_xid: u32 = 0,
    /// Every value in the file has the type of its column, or has none that fits. v1.0.x and older
    /// write zero here, and stored what a statement gave. One stands for the files of a time when
    /// a value in a JSON or JSONB column was a text.
    has_typed_values: bool = false,

    const typed_values: u8 = 2;

    pub fn serialize(self: DatabaseHeader, buf: []u8) void {
        std.debug.assert(buf.len >= DB_HEADER_SIZE);
        @memcpy(buf[0..4], &self.magic);
        std.mem.writeInt(u32, buf[4..8], self.format_version, .little);
        std.mem.writeInt(u32, buf[8..12], self.page_size, .little);
        std.mem.writeInt(u32, buf[12..16], self.page_count, .little);
        std.mem.writeInt(u32, buf[16..20], self.freelist_head, .little);
        std.mem.writeInt(u32, buf[20..24], self.schema_version, .little);
        buf[24] = self.wal_mode;
        @memcpy(buf[25..56], &self.reserved);
        std.mem.writeInt(u32, buf[56..60], self.next_xid, .little);
        buf[60] = if (self.has_typed_values) typed_values else 0;
        // Bytes 61-63 reserved for future use, zero-filled
        @memset(buf[61..64], 0);
    }

    pub fn deserialize(buf: []const u8) !DatabaseHeader {
        std.debug.assert(buf.len >= DB_HEADER_SIZE);
        if (!std.mem.eql(u8, buf[0..4], &MAGIC)) return error.InvalidMagic;
        const version = std.mem.readInt(u32, buf[4..8], .little);
        if (version < 1 or version > FORMAT_VERSION) return error.UnsupportedVersion;
        const page_size = std.mem.readInt(u32, buf[8..12], .little);
        if (!isValidPageSize(page_size)) return error.InvalidPageSize;

        var reserved: [31]u8 = undefined;
        @memcpy(&reserved, buf[25..56]);

        return .{
            .magic = MAGIC,
            .format_version = version,
            .page_size = page_size,
            .page_count = std.mem.readInt(u32, buf[12..16], .little),
            .freelist_head = std.mem.readInt(u32, buf[16..20], .little),
            .schema_version = std.mem.readInt(u32, buf[20..24], .little),
            .wal_mode = buf[24],
            .reserved = reserved,
            .next_xid = std.mem.readInt(u32, buf[56..60], .little),
            .has_typed_values = buf[60] == typed_values,
        };
    }
};

// ── Pager ────────────────────────────

/// Backing store for pager — either file-based or in-memory.
pub const Backing = union(enum) {
    file: Io.File,
    memory: std.ArrayList(u8),
};

pub const Pager = struct {
    /// Used for every file operation. Must outlive the pager.
    io: Io,
    backing: Backing,
    page_size: u32,
    page_count: u32,
    freelist_head: u32,
    schema_version: u32,
    format_version: u32 = FORMAT_VERSION,
    /// See `DatabaseHeader.next_xid`.
    next_xid: u32 = 0,
    /// See `DatabaseHeader.has_typed_values`.
    has_typed_values: bool = false,
    allocator: std.mem.Allocator,
    /// With a WAL, the header page takes effect together with the pages of the same transaction:
    /// `BufferPool.flushAll` adds it to the WAL. Written in place, it could name a page as free
    /// that is still in use after a crash.
    is_header_in_wal: bool = false,
    /// The header has changes that are not in the WAL yet.
    is_header_changed: bool = false,
    /// With a WAL, the header of the last commit, to go back to if the next one fails.
    committed_header: DatabaseHeader = .{},
    /// `init` made the file.
    is_new: bool = false,

    pub const InitOptions = struct {
        page_size: u32 = DEFAULT_PAGE_SIZE,
        /// Fail with `error.FileLocked` while another pager with this option has the file open,
        /// in this process or in another. The lock ends with the pager or its process.
        is_exclusive: bool = false,
    };

    /// Open or create a database file. If the file is empty, initialize it.
    /// Special case: path == ":memory:" creates an in-memory database.
    pub fn init(
        io: Io,
        allocator: std.mem.Allocator,
        path: []const u8,
        opts: InitOptions,
    ) !Pager {
        const guard: Uncancelable = .begin(io);
        defer guard.end();
        if (!isValidPageSize(opts.page_size)) return error.InvalidPageSize;

        // Check if this is an in-memory database
        if (std.mem.eql(u8, path, ":memory:")) {
            return try initMemory(io, allocator, opts);
        }

        const file = try std.Io.Dir.cwd().createFile(io, path, .{
            .read = true,
            .truncate = false,
        });
        errdefer file.close(io);
        if (opts.is_exclusive) try lockFile(io, file, path);

        const stat = try file.stat(io);

        if (stat.size == 0) {
            // New database — write header page
            var self = Pager{
                .io = io,
                .backing = .{ .file = file },
                .page_size = opts.page_size,
                .page_count = 2, // page 0 (header) + page 1 (schema root)
                .freelist_head = 0,
                .schema_version = 0,
                .allocator = allocator,
                .is_new = true,
            };
            try self.writeHeaderPage();
            try self.writeEmptyPage(SCHEMA_ROOT_PAGE_ID, .leaf);
            return self;
        }

        // Existing database — read and validate header
        if (stat.size < DB_HEADER_SIZE) return error.CorruptDatabase;

        var header_buf: [DB_HEADER_SIZE]u8 = undefined;
        const bytes_read = try file.readPositionalAll(io, &header_buf, 0);
        if (bytes_read < DB_HEADER_SIZE) return error.CorruptDatabase;

        const db_header = try DatabaseHeader.deserialize(&header_buf);

        var self = Pager{
            .io = io,
            .backing = .{ .file = file },
            .format_version = db_header.format_version,
            .page_size = db_header.page_size,
            .page_count = db_header.page_count,
            .freelist_head = db_header.freelist_head,
            .schema_version = db_header.schema_version,
            .next_xid = db_header.next_xid,
            .has_typed_values = db_header.has_typed_values,
            .allocator = allocator,
        };
        if (self.page_count == 2 and stat.size < 2 * @as(u64, self.page_size)) {
            // The process that made the file was killed before it wrote the second page.
            try self.writeEmptyPage(SCHEMA_ROOT_PAGE_ID, .leaf);
        }
        return self;
    }

    fn lockFile(io: Io, file: Io.File, path: []const u8) !void {
        const is_locked = file.tryLock(io, .exclusive) catch |err| switch (err) {
            // Some network file systems. It worked without a lock before there was one.
            error.FileLocksUnsupported => {
                log.warn("{s} cannot be locked: only one process may open it", .{path});
                return;
            },
            else => return err,
        };
        if (!is_locked) return error.FileLocked;
    }

    /// Take over the header page of a WAL, which is newer than the one in the file.
    pub fn loadHeaderPage(self: *Pager, page: []const u8) !void {
        assert(page.len == self.page_size);
        const db_header = try DatabaseHeader.deserialize(page[0..DB_HEADER_SIZE]);
        if (db_header.page_size != self.page_size) return error.InvalidPageSize;
        self.setHeader(db_header);
    }

    fn setHeader(self: *Pager, db_header: DatabaseHeader) void {
        self.format_version = db_header.format_version;
        self.page_count = db_header.page_count;
        self.freelist_head = db_header.freelist_head;
        self.schema_version = db_header.schema_version;
        self.next_xid = db_header.next_xid;
        self.has_typed_values = db_header.has_typed_values;
        self.is_header_changed = false;
    }

    fn currentHeader(self: *const Pager) DatabaseHeader {
        return .{
            .format_version = self.format_version,
            .page_size = self.page_size,
            .page_count = self.page_count,
            .freelist_head = self.freelist_head,
            .schema_version = self.schema_version,
            .next_xid = self.next_xid,
            .has_typed_values = self.has_typed_values,
        };
    }

    /// The header as it is now is the one that `restoreHeader` goes back to.
    pub fn rememberHeader(self: *Pager) void {
        self.committed_header = self.currentHeader();
    }

    /// Go back to the header of the last commit.
    pub fn restoreHeader(self: *Pager) void {
        self.setHeader(self.committed_header);
    }

    /// The current contents of the header page.
    pub fn fillHeaderPage(self: *const Pager, page: []u8) void {
        assert(page.len == self.page_size);
        @memset(page, 0);
        self.currentHeader().serialize(page[0..DB_HEADER_SIZE]);
    }

    /// Initialize an in-memory database.
    fn initMemory(io: Io, allocator: std.mem.Allocator, opts: InitOptions) !Pager {
        var data = try std.ArrayList(u8).initCapacity(allocator, opts.page_size * 2);
        try data.resize(allocator, opts.page_size * 2);
        @memset(data.items, 0);

        var self = Pager{
            .io = io,
            .backing = .{ .memory = data },
            .page_size = opts.page_size,
            .page_count = 2,
            .freelist_head = 0,
            .schema_version = 0,
            .allocator = allocator,
        };

        try self.writeHeaderPage();
        try self.writeEmptyPage(SCHEMA_ROOT_PAGE_ID, .leaf);
        return self;
    }

    pub fn deinit(self: *Pager) void {
        switch (self.backing) {
            .file => |f| f.close(self.io),
            .memory => |*m| m.deinit(self.allocator),
        }
    }

    /// Allocate a page buffer. Caller must free with `freePage`.
    pub fn allocPageBuf(self: *Pager) ![]u8 {
        return try self.allocator.alloc(u8, self.page_size);
    }

    pub fn freePageBuf(self: *Pager, buf: []u8) void {
        self.allocator.free(buf);
    }

    /// Read a page from disk into the provided buffer.
    /// Verifies the checksum before returning.
    pub fn readPage(self: *Pager, page_id: u32, buf: []u8) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        if (page_id >= self.page_count) return error.PageOutOfBounds;
        if (buf.len < self.page_size) return error.BufferTooSmall;

        const offset: u64 = @as(u64, page_id) * @as(u64, self.page_size);

        switch (self.backing) {
            .file => |f| {
                const bytes_read = try f.readPositionalAll(self.io, buf[0..self.page_size], offset);
                if (bytes_read < self.page_size) return error.IncompleteRead;
            },
            .memory => |*m| {
                const start = @as(usize, @intCast(offset));
                const end = start + self.page_size;
                if (end > m.items.len) return error.IncompleteRead;
                @memcpy(buf[0..self.page_size], m.items[start..end]);
            },
        }

        // Skip checksum verification for header page (it uses DB header format)
        if (page_id == HEADER_PAGE_ID) return;

        // Verify checksum: computed over content after the page header
        const header = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
        const content = buf[PAGE_HEADER_SIZE..self.page_size];
        if (!checksum.verify(content, header.checksum_value)) {
            return error.ChecksumMismatch;
        }
    }

    /// Write a page to disk. Computes and stores the checksum.
    pub fn writePage(self: *Pager, page_id: u32, buf: []u8) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        if (page_id >= self.page_count) return error.PageOutOfBounds;
        if (buf.len < self.page_size) return error.BufferTooSmall;

        // Skip checksum for header page
        if (page_id != HEADER_PAGE_ID) {
            // Compute checksum over content after page header
            const content = buf[PAGE_HEADER_SIZE..self.page_size];
            const crc = checksum.crc32c(content);
            // Write checksum into header's checksum field (bytes 12-16)
            std.mem.writeInt(u32, buf[12..16], crc, .little);
        }

        const offset: u64 = @as(u64, page_id) * @as(u64, self.page_size);

        switch (self.backing) {
            .file => |f| try f.writePositionalAll(self.io, buf[0..self.page_size], offset),
            .memory => |*m| {
                const start = @as(usize, @intCast(offset));
                const end = start + self.page_size;
                if (end > m.items.len) {
                    const old_len = m.items.len;
                    try m.resize(self.allocator, end);
                    @memset(m.items[old_len..end], 0);
                }
                @memcpy(m.items[start..end], buf[0..self.page_size]);
            },
        }
    }

    /// Allocate a new page, reusing a freelist page if available.
    /// Returns the page ID of the newly allocated page.
    ///
    /// Only for a pager without a `BufferPool` on top. The pool may hold newer contents of a free
    /// page than the file: use `BufferPool.allocPage` there.
    pub fn allocPage(self: *Pager) !u32 {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        if (self.freelist_head == 0) return self.extend();

        // Reuse a page from the freelist
        const page_id = self.freelist_head;
        const buf = try self.allocPageBuf();
        defer self.freePageBuf(buf);

        try self.readPage(page_id, buf);
        try self.setFreelistHead(nextFreePage(buf));
        return page_id;
    }

    /// Add a page to the end of the file and return its page ID.
    pub fn extend(self: *Pager) !u32 {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        const page_id = self.page_count;
        self.page_count += 1;
        try self.updateHeaderPage();

        // Initialize the new page on disk
        const buf = try self.allocPageBuf();
        defer self.freePageBuf(buf);
        @memset(buf, 0);
        const offset: u64 = @as(u64, page_id) * @as(u64, self.page_size);

        switch (self.backing) {
            .file => |f| try f.writePositionalAll(self.io, buf[0..self.page_size], offset),
            .memory => |*m| {
                const start = @as(usize, @intCast(offset));
                const end = start + self.page_size;
                if (end > m.items.len) {
                    const old_len = m.items.len;
                    try m.resize(self.allocator, end);
                    @memset(m.items[old_len..end], 0);
                }
                @memcpy(m.items[start..end], buf[0..self.page_size]);
            },
        }

        return page_id;
    }

    /// Free a page and add it to the freelist.
    ///
    /// Only for a pager without a `BufferPool` on top. The pool may still hold the page and
    /// write its old contents over the freelist link later: use `BufferPool.freePage` there.
    pub fn freePage(self: *Pager, page_id: u32) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        try self.checkFreeable(page_id);

        const buf = try self.allocPageBuf();
        defer self.freePageBuf(buf);
        initFreePage(buf[0..self.page_size], page_id, self.freelist_head);

        try self.writePage(page_id, buf);
        try self.setFreelistHead(page_id);
    }

    /// Return an error for a page that can never be on the freelist.
    pub fn checkFreeable(self: *const Pager, page_id: u32) !void {
        if (page_id == HEADER_PAGE_ID or page_id == SCHEMA_ROOT_PAGE_ID) {
            return error.CannotFreeReservedPage;
        }
        if (page_id >= self.page_count) return error.PageOutOfBounds;
    }

    /// Store which page the freelist starts with (0 = no free pages).
    pub fn setFreelistHead(self: *Pager, page_id: u32) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        assert(page_id < self.page_count);
        self.freelist_head = page_id;
        try self.updateHeaderPage();
    }

    /// Get the usable content size per page (total - header).
    pub fn contentSize(self: *Pager) u32 {
        return self.page_size - PAGE_HEADER_SIZE;
    }

    // ── Internal helpers ───────────────────────

    pub fn flushHeader(self: *Pager) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        try self.writeHeaderPage();
    }

    /// Store in the file that all transaction IDs below `next_xid` may be in use.
    pub fn setNextXid(self: *Pager, next_xid: u32) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        assert(next_xid > 0);
        self.next_xid = next_xid;
        try self.updateHeaderPage();
    }

    /// Store in the file that it has the format of today.
    pub fn setFormatVersion(self: *Pager) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        self.format_version = FORMAT_VERSION;
        try self.updateHeaderPage();
    }

    /// Store in the file that every value has the type of its column.
    pub fn setTypedValues(self: *Pager) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        self.has_typed_values = true;
        try self.updateHeaderPage();
    }

    /// Synchronize the pager's backing store to disk (no-op for memory backing).
    pub fn sync(self: *Pager) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        switch (self.backing) {
            .file => |f| try f.sync(self.io),
            .memory => {}, // No-op for in-memory backing
        }
    }

    /// Get the end position (size) of the backing store.
    pub fn getEndPos(self: *Pager) !u64 {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        switch (self.backing) {
            .file => |f| return f.length(self.io),
            .memory => |*m| return @as(u64, m.items.len),
        }
    }

    /// Append everything in the backing store to an empty file. It has to be up to date.
    pub fn copyTo(self: *Pager, target: Io.File) !void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        const source = switch (self.backing) {
            .file => |f| f,
            .memory => |*m| return target.writePositionalAll(self.io, m.items, 0),
        };
        const buffer = try self.allocator.alloc(u8, 1024 * 1024);
        defer self.allocator.free(buffer);
        var offset: u64 = 0;
        while (true) {
            const read_len = try source.readPositionalAll(self.io, buffer, offset);
            try target.writePositionalAll(self.io, buffer[0..read_len], offset);
            offset += read_len;
            if (read_len < buffer.len) return;
        }
    }

    fn writeHeaderPage(self: *Pager) !void {
        const buf = try self.allocPageBuf();
        defer self.freePageBuf(buf);
        self.fillHeaderPage(buf);

        switch (self.backing) {
            .file => |f| try f.writePositionalAll(self.io, buf[0..self.page_size], 0),
            .memory => |*m| {
                if (self.page_size > m.items.len) {
                    const old_len = m.items.len;
                    try m.resize(self.allocator, self.page_size);
                    @memset(m.items[old_len..], 0);
                }
                @memcpy(m.items[0..self.page_size], buf[0..self.page_size]);
            },
        }
    }

    fn updateHeaderPage(self: *Pager) !void {
        if (self.is_header_in_wal) {
            self.is_header_changed = true;
        } else {
            try self.writeHeaderPage();
        }
    }

    fn writeEmptyPage(self: *Pager, page_id: u32, page_type: PageType) !void {
        const buf = try self.allocPageBuf();
        defer self.freePageBuf(buf);
        @memset(buf, 0);

        const header = PageHeader{
            .page_type = page_type,
            .page_id = page_id,
            .free_offset = PAGE_HEADER_SIZE,
        };
        header.serialize(buf[0..PAGE_HEADER_SIZE]);

        try self.writePage(page_id, buf);
    }
};

// ── Free Pages ─────────────────────────

/// Initialize a page buffer as a link of the freelist. `next` is the free page after this one
/// (0 = none).
pub fn initFreePage(data: []u8, page_id: u32, next: u32) void {
    assert(page_id != HEADER_PAGE_ID);
    assert(page_id != next);
    @memset(data, 0);
    const header = PageHeader{ .page_type = .free, .page_id = page_id };
    header.serialize(data[0..PAGE_HEADER_SIZE]);
    std.mem.writeInt(u32, data[PAGE_HEADER_SIZE..][0..4], next, .little);
}

/// The free page after this one on the freelist (0 = none).
pub fn nextFreePage(data: []const u8) u32 {
    return std.mem.readInt(u32, data[PAGE_HEADER_SIZE..][0..4], .little);
}

// ── Utility ───────────────────────────

pub fn isValidPageSize(size: u32) bool {
    if (size < MIN_PAGE_SIZE or size > MAX_PAGE_SIZE) return false;
    // Must be a power of 2
    return (size & (size - 1)) == 0;
}

// ── Tests ────────────────────────────

test "PageHeader serialize/deserialize roundtrip" {
    const header = PageHeader{
        .page_type = .leaf,
        .flags = 0x42,
        .cell_count = 100,
        .page_id = 7,
        .free_offset = 256,
        .checksum_value = 0xDEADBEEF,
    };
    var buf: [PAGE_HEADER_SIZE]u8 = undefined;
    header.serialize(&buf);

    const restored = try PageHeader.deserialize(&buf);
    try std.testing.expectEqual(header.page_type, restored.page_type);
    try std.testing.expectEqual(header.flags, restored.flags);
    try std.testing.expectEqual(header.cell_count, restored.cell_count);
    try std.testing.expectEqual(header.page_id, restored.page_id);
    try std.testing.expectEqual(header.free_offset, restored.free_offset);
    try std.testing.expectEqual(header.checksum_value, restored.checksum_value);
}

test "DatabaseHeader serialize/deserialize roundtrip" {
    const header = DatabaseHeader{
        .page_size = 4096,
        .page_count = 10,
        .freelist_head = 5,
        .schema_version = 3,
        .wal_mode = 1,
        .next_xid = 1025,
        .has_typed_values = true,
    };
    var buf: [DB_HEADER_SIZE]u8 = undefined;
    header.serialize(&buf);

    const restored = try DatabaseHeader.deserialize(&buf);
    try std.testing.expectEqual(header.page_size, restored.page_size);
    try std.testing.expectEqual(header.page_count, restored.page_count);
    try std.testing.expectEqual(header.freelist_head, restored.freelist_head);
    try std.testing.expectEqual(header.schema_version, restored.schema_version);
    try std.testing.expectEqual(header.wal_mode, restored.wal_mode);
    try std.testing.expectEqual(header.next_xid, restored.next_xid);
    try std.testing.expect(restored.has_typed_values);
}

test "DatabaseHeader rejects invalid magic" {
    var buf: [DB_HEADER_SIZE]u8 = undefined;
    const header = DatabaseHeader{};
    header.serialize(&buf);
    buf[0] = 'X'; // corrupt magic
    try std.testing.expectError(error.InvalidMagic, DatabaseHeader.deserialize(&buf));
}

test "DatabaseHeader rejects invalid page size" {
    var buf: [DB_HEADER_SIZE]u8 = undefined;
    const header = DatabaseHeader{ .page_size = 1000 }; // not power of 2
    header.serialize(&buf);
    try std.testing.expectError(error.InvalidPageSize, DatabaseHeader.deserialize(&buf));
}

test "isValidPageSize" {
    try std.testing.expect(isValidPageSize(512));
    try std.testing.expect(isValidPageSize(1024));
    try std.testing.expect(isValidPageSize(4096));
    try std.testing.expect(isValidPageSize(8192));
    try std.testing.expect(isValidPageSize(16384));
    try std.testing.expect(isValidPageSize(32768));
    try std.testing.expect(isValidPageSize(65536));

    try std.testing.expect(!isValidPageSize(0));
    try std.testing.expect(!isValidPageSize(256)); // too small
    try std.testing.expect(!isValidPageSize(1000)); // not power of 2
    try std.testing.expect(!isValidPageSize(5000)); // not power of 2
    try std.testing.expect(!isValidPageSize(131072)); // too large
}

test "Pager create new database" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_create.db", .{dir_path});

    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        try std.testing.expectEqual(@as(u32, 4096), pager.page_size);
        try std.testing.expectEqual(@as(u32, 2), pager.page_count); // header + schema root
        try std.testing.expectEqual(@as(u32, 0), pager.freelist_head);
    }

    // Reopen and verify
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        try std.testing.expectEqual(@as(u32, 4096), pager.page_size);
        try std.testing.expectEqual(@as(u32, 2), pager.page_count);
    }
}

test "Pager create with custom page size" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_custom_size.db", .{dir_path});

    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 8192 });
        defer pager.deinit();
        try std.testing.expectEqual(@as(u32, 8192), pager.page_size);
    }

    // Reopen — page size read from header, opts.page_size ignored
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();
        try std.testing.expectEqual(@as(u32, 8192), pager.page_size);
    }
}

test "Pager reject invalid page size" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_invalid.db", .{dir_path});

    const result = Pager.init(std.testing.io, allocator, path, .{ .page_size = 1000 });
    try std.testing.expectError(error.InvalidPageSize, result);
}

test "Pager allocPage extends file" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_alloc.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    try std.testing.expectEqual(@as(u32, 2), pager.page_count);

    const id1 = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 2), id1);
    try std.testing.expectEqual(@as(u32, 3), pager.page_count);

    const id2 = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 3), id2);
    try std.testing.expectEqual(@as(u32, 4), pager.page_count);
}

test "Pager write and read page with checksum" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_rw.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const page_id = try pager.allocPage();
    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);

    // Prepare a leaf page with some data
    @memset(buf, 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
        .cell_count = 1,
    };
    header.serialize(buf[0..PAGE_HEADER_SIZE]);

    // Write some payload
    const payload = "Hello, Silica!";
    @memcpy(buf[PAGE_HEADER_SIZE..][0..payload.len], payload);

    // Write page (checksum will be computed automatically)
    try pager.writePage(page_id, buf);

    // Read it back — checksum verified automatically
    var read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);
    try pager.readPage(page_id, read_buf);

    // Verify payload matches
    try std.testing.expectEqualStrings(payload, read_buf[PAGE_HEADER_SIZE..][0..payload.len]);
}

test "Pager detects checksum corruption" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_corrupt.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const page_id = try pager.allocPage();
    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);

    @memset(buf, 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
    };
    header.serialize(buf[0..PAGE_HEADER_SIZE]);
    try pager.writePage(page_id, buf);

    // Corrupt a byte in the content area directly on disk
    const offset: u64 = @as(u64, page_id) * @as(u64, pager.page_size) + PAGE_HEADER_SIZE + 10;
    switch (pager.backing) {
        .file => |f| try f.writePositionalAll(std.testing.io, &[_]u8{0xFF}, offset),
        .memory => |*m| {
            const start = @as(usize, @intCast(offset));
            if (start < m.items.len) {
                m.items[start] = 0xFF;
            }
        },
    }

    // Read should detect corruption
    const read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);
    try std.testing.expectError(error.ChecksumMismatch, pager.readPage(page_id, read_buf));
}

test "Pager freelist: free and reuse pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_freelist.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate 3 pages
    const id1 = try pager.allocPage();
    const id2 = try pager.allocPage();
    const id3 = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 5), pager.page_count);

    // Free pages in order: id2, id1 (id3 stays allocated)
    try pager.freePage(id2);
    try std.testing.expectEqual(id2, pager.freelist_head);

    try pager.freePage(id1);
    try std.testing.expectEqual(id1, pager.freelist_head);

    // Allocating should reuse freed pages (LIFO: id1 first, then id2)
    const reused1 = try pager.allocPage();
    try std.testing.expectEqual(id1, reused1);

    const reused2 = try pager.allocPage();
    try std.testing.expectEqual(id2, reused2);

    // Next alloc should extend the file
    const new_id = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 5), new_id);
    try std.testing.expectEqual(@as(u32, 6), pager.page_count);

    _ = id3;
}

test "Pager cannot free reserved pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_reserved.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    try std.testing.expectError(error.CannotFreeReservedPage, pager.freePage(HEADER_PAGE_ID));
    try std.testing.expectError(error.CannotFreeReservedPage, pager.freePage(SCHEMA_ROOT_PAGE_ID));
}

test "Pager readPage out of bounds" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_oob.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);
    try std.testing.expectError(error.PageOutOfBounds, pager.readPage(99, buf));
}

test "Pager persistence across reopen" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_persist.db", .{dir_path});

    const payload = "persistent data test";

    // Create, write, close
    var page_id: u32 = undefined;
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        page_id = try pager.allocPage();
        const buf = try pager.allocPageBuf();
        defer pager.freePageBuf(buf);

        @memset(buf, 0);
        const header = PageHeader{
            .page_type = .leaf,
            .page_id = page_id,
            .cell_count = 1,
        };
        header.serialize(buf[0..PAGE_HEADER_SIZE]);
        @memcpy(buf[PAGE_HEADER_SIZE..][0..payload.len], payload);
        try pager.writePage(page_id, buf);
    }

    // Reopen and verify
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        try std.testing.expectEqual(@as(u32, 3), pager.page_count);

        var buf = try pager.allocPageBuf();
        defer pager.freePageBuf(buf);
        try pager.readPage(page_id, buf);

        try std.testing.expectEqualStrings(payload, buf[PAGE_HEADER_SIZE..][0..payload.len]);
    }
}

test "Pager freelist persists across reopen" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_freelist_persist.db", .{dir_path});

    // Create pages, free one, close
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        _ = try pager.allocPage(); // id 2
        _ = try pager.allocPage(); // id 3
        try pager.freePage(2);
        try std.testing.expectEqual(@as(u32, 2), pager.freelist_head);
    }

    // Reopen — freelist head should be restored
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        try std.testing.expectEqual(@as(u32, 2), pager.freelist_head);

        // Allocating should reuse the freed page
        const reused = try pager.allocPage();
        try std.testing.expectEqual(@as(u32, 2), reused);
    }
}

test "Pager with 512 byte page size" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_512.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    try std.testing.expectEqual(@as(u32, 512), pager.page_size);
    try std.testing.expectEqual(@as(u32, 512 - PAGE_HEADER_SIZE), pager.contentSize());

    const page_id = try pager.allocPage();
    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);

    @memset(buf, 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
    };
    header.serialize(buf[0..PAGE_HEADER_SIZE]);
    try pager.writePage(page_id, buf);

    const read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);
    try pager.readPage(page_id, read_buf);
}

test "Pager freelist chain with 10 pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_freelist_chain_10.db", .{
        dir_path,
    });

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate 10 pages (ids 2-11)
    var page_ids: [10]u32 = undefined;
    for (&page_ids, 0..) |*id, i| {
        id.* = try pager.allocPage();
        try std.testing.expectEqual(@as(u32, @intCast(i + 2)), id.*);
    }

    // Free all 10 pages
    for (page_ids) |id| {
        try pager.freePage(id);
    }

    // Allocate all 10 back - should get LIFO order (last freed = first allocated)
    var reallocated: [10]u32 = undefined;
    for (&reallocated, 0..) |*id, i| {
        id.* = try pager.allocPage();
        // LIFO: last freed (11) should be first allocated
        try std.testing.expectEqual(@as(u32, @intCast(11 - i)), id.*);
    }

    // Freelist should be empty now
    try std.testing.expectEqual(@as(u32, 0), pager.freelist_head);
}

test "Pager max page size 65536" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_max_page_size.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 65536 });
    defer pager.deinit();

    try std.testing.expectEqual(@as(u32, 65536), pager.page_size);

    const page_id = try pager.allocPage();
    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);

    @memset(buf, 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
    };
    header.serialize(buf[0..PAGE_HEADER_SIZE]);

    // Write data near the end of the page (at offset page_size - 20)
    const test_data = "END_OF_PAGE_DATA";
    const offset = pager.page_size - 20;
    @memcpy(buf[offset .. offset + test_data.len], test_data);

    try pager.writePage(page_id, buf);

    const read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);
    try pager.readPage(page_id, read_buf);

    // Verify data at the end
    try std.testing.expectEqualSlices(u8, test_data, read_buf[offset .. offset + test_data.len]);
}

test "Pager min page size 512 data integrity" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_min_page_size_integrity.db", .{
        dir_path,
    });

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    try std.testing.expectEqual(@as(u32, 512), pager.page_size);
    const content_size = pager.contentSize();
    try std.testing.expectEqual(@as(u32, 496), content_size);

    const page_id = try pager.allocPage();
    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);

    @memset(buf, 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
    };
    header.serialize(buf[0..PAGE_HEADER_SIZE]);

    // Fill the entire content area (496 bytes) with a pattern
    const pattern: u8 = 0xAB;
    @memset(buf[PAGE_HEADER_SIZE..], pattern);

    try pager.writePage(page_id, buf);

    const read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);
    try pager.readPage(page_id, read_buf);

    // Verify the full content area matches
    for (read_buf[PAGE_HEADER_SIZE..]) |byte| {
        try std.testing.expectEqual(pattern, byte);
    }
}

test "Pager multiple sequential allocations" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_sequential_alloc.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate 20 pages in sequence
    for (0..20) |i| {
        const page_id = try pager.allocPage();
        try std.testing.expectEqual(@as(u32, @intCast(i + 2)), page_id);
    }

    // Verify page_count is 22 (header=0, schema_root=1, plus 20 allocated)
    try std.testing.expectEqual(@as(u32, 22), pager.page_count);
}

test "Pager write and reopen preserves multiple pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_reopen_multiple.db", .{dir_path});

    var page_ids: [5]u32 = undefined;
    const test_patterns = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55 };

    // Create pager, allocate 5 pages, write different data to each
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        for (&page_ids, test_patterns) |*id, pattern| {
            id.* = try pager.allocPage();
            const buf = try pager.allocPageBuf();
            defer pager.freePageBuf(buf);

            @memset(buf, 0);
            const header = PageHeader{
                .page_type = .leaf,
                .page_id = id.*,
            };
            header.serialize(buf[0..PAGE_HEADER_SIZE]);
            @memset(buf[PAGE_HEADER_SIZE..], pattern);

            try pager.writePage(id.*, buf);
        }
    }

    // Reopen and verify all 5 pages
    {
        var pager = try Pager.init(std.testing.io, allocator, path, .{});
        defer pager.deinit();

        for (page_ids, test_patterns) |id, pattern| {
            const buf = try pager.allocPageBuf();
            defer pager.freePageBuf(buf);

            try pager.readPage(id, buf);

            // Verify pattern in content area
            for (buf[PAGE_HEADER_SIZE..]) |byte| {
                try std.testing.expectEqual(pattern, byte);
            }
        }
    }
}

test "Pager checksum over all-zero content" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_zero_content_checksum.db", .{
        dir_path,
    });

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const page_id = try pager.allocPage();
    const buf = try pager.allocPageBuf();
    defer pager.freePageBuf(buf);

    // All-zero content (just header)
    @memset(buf, 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
    };
    header.serialize(buf[0..PAGE_HEADER_SIZE]);

    try pager.writePage(page_id, buf);

    const read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);

    // Should succeed - all-zero content has valid checksum
    try pager.readPage(page_id, read_buf);

    // Verify it's still all zeros in content area
    for (read_buf[PAGE_HEADER_SIZE..]) |byte| {
        try std.testing.expectEqual(@as(u8, 0), byte);
    }
}

test "Pager freePage then allocPage reuses before extending" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_pager_reuse_before_extend.db", .{
        dir_path,
    });

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate 3 pages (ids 2, 3, 4)
    const id1 = try pager.allocPage();
    const id2 = try pager.allocPage();
    const id3 = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 2), id1);
    try std.testing.expectEqual(@as(u32, 3), id2);
    try std.testing.expectEqual(@as(u32, 4), id3);

    // Free page 3
    try pager.freePage(3);

    // Allocate new page - should get id 3 (from freelist)
    const id4 = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 3), id4);

    // Allocate another - should get id 5 (extends file)
    const id5 = try pager.allocPage();
    try std.testing.expectEqual(@as(u32, 5), id5);

    // Verify page_count = 6 (header=0, schema_root=1, plus 2,3,4,5)
    try std.testing.expectEqual(@as(u32, 6), pager.page_count);
}
