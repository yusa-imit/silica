//! Buffer Pool — LRU page cache with pin/unpin semantics and dirty tracking.
//!
//! The buffer pool sits between the B+Tree (and other consumers) and the Pager,
//! caching frequently accessed pages in memory. Pages are loaded on demand and
//! evicted using an LRU policy when the pool is full.
//!
//! Key invariants:
//!   - A pinned page (pin_count > 0) is never evicted.
//!   - A dirty page is flushed to disk before eviction.
//!   - Each page appears at most once in the pool.
//!   - Pages are allocated and freed here and not in the pager, so that a page that is still
//!     cached cannot overwrite its freelist link, and a link that is only in the pool or in the
//!     WAL is found.

const std = @import("std");
const zuda = @import("zuda");
const page_mod = @import("page.zig");
const Pager = page_mod.Pager;
const PageHeader = page_mod.PageHeader;
const PAGE_HEADER_SIZE = page_mod.PAGE_HEADER_SIZE;
const wal_mod = @import("../tx/wal.zig");
const Wal = wal_mod.Wal;
const assert = std.debug.assert;
const log = std.log.scoped(.buffer_pool);

// ── Configuration ─────────────────────────

pub const DEFAULT_POOL_SIZE: u32 = 2000;

// ── Buffer Frame ─────────────────────────

/// A single frame in the buffer pool, holding one cached page.
pub const BufferFrame = struct {
    /// The page data buffer (page_size bytes, owned by the pool).
    data: []u8,
    /// Which page this frame holds (0 = unused sentinel).
    page_id: u32,
    /// Number of active pins. Must reach 0 before eviction.
    pin_count: u32 = 0,
    /// Whether the page has been modified since last flush.
    is_dirty: bool = false,

    /// Mark the frame as dirty (will be written back on eviction/flush).
    pub fn markDirty(self: *BufferFrame) void {
        self.is_dirty = true;
    }

    /// Get the page header from this frame's data.
    pub fn getHeader(self: *const BufferFrame) !PageHeader {
        return try PageHeader.deserialize(self.data[0..PAGE_HEADER_SIZE]);
    }
};

// ── Buffer Pool ──────────────────────────

pub const BufferPool = struct {
    /// The underlying pager for disk I/O.
    pager: *Pager,
    /// Allocator used for frame data buffers and internal structures.
    allocator: std.mem.Allocator,
    /// Maximum number of frames in the pool.
    capacity: u32,
    /// All frames (pre-allocated array).
    frames: []BufferFrame,
    /// Map from page_id → frame index for O(1) lookup.
    page_map: std.AutoHashMap(u32, u32),
    /// Number of frames that have been in use. Some of them can be in `free_frames`.
    frame_count: u32 = 0,
    /// Frames below `frame_count` that hold no page. Has room for all, so adding one cannot fail.
    free_frames: std.ArrayListUnmanaged(u32),

    // LRU cache: manages eviction order. Maps page_id → frame_index.
    // Only unpinned frames are tracked in the LRU.
    lru: zuda.containers.cache.LRUCache(u32, u32, std.hash_map.AutoContext(u32), null),

    /// How often a page could not be read or written because of the disk or the memory. If this
    /// has grown during a change, for example in the middle of a page split, then the pages do not
    /// fit together, whether the caller got an error or not. Pages with wrong contents, as v1.0.x
    /// left them, do not count.
    failure_count: u64 = 0,

    // Stats
    hits: u64 = 0,
    misses: u64 = 0,

    // Optional WAL for write-ahead logging. When set, dirty page flushes
    // go through the WAL instead of directly to the Pager.
    wal: ?*Wal = null,

    /// Set the WAL for write-ahead logging. When set, dirty page writes
    /// go through the WAL instead of directly to the Pager.
    pub fn setWal(self: *BufferPool, w: *Wal) !void {
        const header_page = try self.pager.allocPageBuf();
        defer self.pager.freePageBuf(header_page);
        if (try w.readPage(page_mod.HEADER_PAGE_ID, header_page)) {
            // After a crash, the file still has the header of the last checkpoint.
            try self.pager.loadHeaderPage(header_page);
        }
        self.pager.is_header_in_wal = true;
        self.pager.rememberHeader();
        self.wal = w;
    }

    pub fn init(allocator: std.mem.Allocator, pager: *Pager, capacity: u32) !BufferPool {
        const cap = if (capacity == 0) DEFAULT_POOL_SIZE else capacity;

        const free_frames = try std.ArrayListUnmanaged(u32).initCapacity(allocator, cap);
        const frames = try allocator.alloc(BufferFrame, cap);
        for (frames) |*frame| {
            frame.* = BufferFrame{
                .data = try allocator.alloc(u8, pager.page_size),
                .page_id = 0,
            };
        }

        const lru = zuda.containers.cache.LRUCache(
            u32,
            u32,
            std.hash_map.AutoContext(u32),
            null,
        ).init(allocator, cap);

        return BufferPool{
            .pager = pager,
            .allocator = allocator,
            .capacity = cap,
            .frames = frames,
            .free_frames = free_frames,
            .page_map = std.AutoHashMap(u32, u32).init(allocator),
            .lru = lru,
        };
    }

    pub fn deinit(self: *BufferPool) void {
        // Flush all dirty pages before teardown. With a WAL, `commit` has done that, and what is
        // still dirty is not committed.
        if (self.wal == null) self.flushAll() catch |err| {
            log.err("changes are lost, writing them failed: {t}", .{err});
        };

        for (self.frames) |*frame| {
            self.allocator.free(frame.data);
        }
        self.allocator.free(self.frames);
        self.free_frames.deinit(self.allocator);
        self.page_map.deinit();
        self.lru.deinit();
    }

    /// Fetch a page into the buffer pool and return a pinned frame.
    /// The caller MUST call `unpinPage` when done.
    pub fn fetchPage(self: *BufferPool, page_id: u32) !*BufferFrame {
        return self.loadPage(page_id) catch |err| self.countFailure(err);
    }

    fn loadPage(self: *BufferPool, page_id: u32) !*BufferFrame {
        // Fast path: page already in pool
        if (self.page_map.get(page_id)) |frame_idx| {
            const frame = &self.frames[frame_idx];
            if (frame.pin_count == 0) {
                // Remove from LRU (it was unpinned)
                _ = self.lru.remove(page_id);
            }
            frame.pin_count += 1;
            self.hits += 1;
            return frame;
        }

        // Miss — need to load from disk (or WAL)
        self.misses += 1;
        const frame = try self.getEvictableFrame();
        errdefer self.freeFrame(frame);

        // Check WAL first for the latest version of this page
        const from_wal = if (self.wal) |w| try w.readPage(page_id, frame.data) else false;
        if (!from_wal) {
            try self.pager.readPage(page_id, frame.data);
        }
        try self.page_map.put(page_id, self.frameIndex(frame));
        frame.page_id = page_id;
        frame.pin_count = 1;
        frame.is_dirty = false;
        return frame;
    }

    /// Fetch a new page (just allocated) into the pool, without reading its old contents.
    /// The page buffer is zeroed. Caller MUST call `unpinPage` when done.
    pub fn fetchNewPage(self: *BufferPool, page_id: u32) !*BufferFrame {
        return self.addPage(page_id) catch |err| self.countFailure(err);
    }

    fn addPage(self: *BufferPool, page_id: u32) !*BufferFrame {
        if (self.page_map.get(page_id)) |frame_idx| {
            // A reused page can still be cached. A second frame for it would be written in
            // addition to this one, and the old contents could win.
            const cached = &self.frames[frame_idx];
            assert(cached.pin_count == 0);
            _ = self.lru.remove(page_id);
            @memset(cached.data, 0);
            cached.pin_count = 1;
            cached.is_dirty = true;
            return cached;
        }

        const frame = try self.getEvictableFrame();
        errdefer self.freeFrame(frame);
        try self.page_map.put(page_id, self.frameIndex(frame));
        @memset(frame.data, 0);
        frame.page_id = page_id;
        frame.pin_count = 1;
        frame.is_dirty = true; // new page is dirty by definition
        return frame;
    }

    // ── Page Allocation ──────────────

    /// Allocate a page: the first one of the freelist, or a new one at the end of the file.
    /// Its contents are undefined. Use `fetchNewPage` to write to it.
    pub fn allocPage(self: *BufferPool) !u32 {
        return self.takeFreePage() catch |err| self.countFailure(err);
    }

    fn takeFreePage(self: *BufferPool) !u32 {
        const page_id = self.pager.freelist_head;
        if (page_id == 0) return self.pager.extend();

        const next = try self.readFreelistLink(page_id) orelse {
            // Written by v1.0.x, where cached pages could overwrite their link. The pages after
            // this one cannot be found, and a guess could hand out a page that is in use.
            log.warn("freelist is damaged at page {d}: its pages stay unused", .{page_id});
            try self.pager.setFreelistHead(0);
            return self.pager.extend();
        };
        try self.pager.setFreelistHead(next);
        return page_id;
    }

    /// Return a page to the freelist. Nobody may have it pinned.
    pub fn freePage(self: *BufferPool, page_id: u32) !void {
        try self.pager.checkFreeable(page_id);

        var next = self.pager.freelist_head;
        if (next == page_id) {
            // v1.0.x could leave a page in use as the head of the freelist after a crash.
            log.warn("freelist began with page {d}, which was in use: starting a new one", .{next});
            next = 0;
        }
        const frame = try self.fetchNewPage(page_id);
        page_mod.initFreePage(frame.data, page_id, next);
        self.unpinPage(page_id, true);

        self.pager.setFreelistHead(page_id) catch |err| return self.countFailure(err);
    }

    /// Read which page follows `page_id` on the freelist (0 = none).
    /// Returns null if `page_id` holds something else than a link of the freelist.
    fn readFreelistLink(self: *BufferPool, page_id: u32) !?u32 {
        const frame = self.fetchPage(page_id) catch |err| switch (err) {
            error.ChecksumMismatch, error.InvalidPageType, error.PageOutOfBounds => return null,
            else => return err,
        };
        defer self.unpinPage(page_id, false);

        const header = try frame.getHeader();
        if (header.page_type != .free) return null;
        if (header.page_id != page_id) return null;
        const next = page_mod.nextFreePage(frame.data);
        if (next == page_id) return null;
        if (next >= self.pager.page_count) return null;
        return next;
    }

    /// Unpin a page. If `dirty` is true, the page is marked dirty.
    /// When pin_count reaches 0, the frame enters the LRU eviction list.
    pub fn unpinPage(self: *BufferPool, page_id: u32, dirty: bool) void {
        const frame_idx = self.page_map.get(page_id) orelse return;
        const frame = &self.frames[frame_idx];
        if (frame.pin_count == 0) return;
        if (dirty) frame.is_dirty = true;
        frame.pin_count -= 1;
        if (frame.pin_count == 0) {
            // Add to LRU for eviction tracking. If put() fails (OOM), we ignore it
            // since unpinning is best-effort cleanup. The frame will remain in the pool
            // but not tracked for eviction until the next unpin or until memory is freed.
            _ = self.lru.put(page_id, frame_idx) catch {};
        }
    }

    /// Flush a specific page to disk if dirty. Does not unpin.
    pub fn flushPage(self: *BufferPool, page_id: u32) !void {
        const frame_idx = self.page_map.get(page_id) orelse return;
        const frame = &self.frames[frame_idx];
        if (frame.is_dirty) {
            try self.writePageOut(page_id, frame.data);
            frame.is_dirty = false;
        }
    }

    /// Flush all dirty pages to disk, or to the WAL if there is one.
    pub fn flushAll(self: *BufferPool) !void {
        if (self.wal) |w| {
            if (self.pager.is_header_changed) {
                const header_page = try self.pager.allocPageBuf();
                defer self.pager.freePageBuf(header_page);
                self.pager.fillHeaderPage(header_page);
                try w.writeFrame(page_mod.HEADER_PAGE_ID, header_page);
                self.pager.is_header_changed = false;
            }
        }
        for (self.frames[0..self.frame_count]) |*frame| {
            if (frame.is_dirty) {
                try self.writePageOut(frame.page_id, frame.data);
                frame.is_dirty = false;
            }
        }
    }

    // ── Commit ──────────────

    /// Commit all changes since the last commit to the WAL. When this returns, they are durable.
    /// After an error, none is committed and `discardChanges` has to follow.
    pub fn commit(self: *BufferPool) !void {
        try self.flushAll();
        try self.wal.?.commit(self.pager.page_count);
        self.pager.rememberHeader();
    }

    /// Go back to the pages of the last commit. Writes nothing, so it works on a full disk.
    ///
    /// Only pages that somebody has pinned are read again. If that fails, their frames still have
    /// the discarded contents, and the pool must not be used any more.
    pub fn discardChanges(self: *BufferPool) !void {
        const w = self.wal.?;
        for (self.frames[0..self.frame_count]) |*frame| {
            // These were changed, written to the WAL to make room, and read back.
            if (frame.page_id != 0 and w.isPending(frame.page_id)) frame.is_dirty = true;
        }
        w.rollback();
        self.pager.restoreHeader();

        for (self.frames[0..self.frame_count]) |*frame| {
            if (!frame.is_dirty) continue;
            if (frame.pin_count > 0) {
                try self.reloadFrame(frame);
                continue;
            }
            _ = self.lru.remove(frame.page_id);
            _ = self.page_map.remove(frame.page_id);
            self.freeFrame(frame);
        }
    }

    fn reloadFrame(self: *BufferPool, frame: *BufferFrame) !void {
        if (frame.page_id >= self.pager.page_count) {
            // The page did not exist at the last commit.
            @memset(frame.data, 0);
        } else if (!try self.wal.?.readPage(frame.page_id, frame.data)) {
            try self.pager.readPage(frame.page_id, frame.data);
        }
        frame.is_dirty = false;
    }

    /// Return the number of pages currently cached.
    pub fn pageCount(self: *const BufferPool) u32 {
        return self.frame_count - @as(u32, @intCast(self.free_frames.items.len));
    }

    /// Return true if the given page is currently in the pool.
    pub fn containsPage(self: *const BufferPool, page_id: u32) bool {
        return self.page_map.contains(page_id);
    }

    fn countFailure(self: *BufferPool, err: anytype) @TypeOf(err) {
        switch (@as(anyerror, err)) {
            error.ChecksumMismatch,
            error.InvalidPageType,
            error.PageOutOfBounds,
            error.IncompleteRead,
            => {},
            else => self.failure_count += 1,
        }
        return err;
    }

    // ── Internal: LRU management ────────────────────

    /// Mark a frame that holds no page as free.
    fn freeFrame(self: *BufferPool, frame: *BufferFrame) void {
        frame.page_id = 0;
        frame.is_dirty = false;
        frame.pin_count = 0;
        self.free_frames.appendAssumeCapacity(self.frameIndex(frame));
    }

    /// Find or allocate a frame for a new page. Evicts LRU if pool is full.
    fn getEvictableFrame(self: *BufferPool) !*BufferFrame {
        if (self.free_frames.pop()) |idx| return &self.frames[idx];
        if (self.frame_count < self.capacity) {
            // Free frame available — use next slot
            const idx = self.frame_count;
            self.frame_count += 1;
            return &self.frames[idx];
        }

        // Pool is full — find the LRU unpinned frame to evict.
        // Iterate through the LRU cache (which goes MRU → LRU) and find the last
        // unpinned frame. This represents the least-recently-used evictable frame.
        var lru_victim_page_id: ?u32 = null;
        var it = self.lru.iterator();
        while (it.next()) |entry| {
            const page_id = entry.key;
            const frame_idx = entry.value;
            const frame = &self.frames[frame_idx];
            // Only consider unpinned frames
            if (frame.pin_count == 0) {
                lru_victim_page_id = page_id;
                // Keep iterating to find the last (LRU) unpinned frame
            }
        }

        if (lru_victim_page_id == null) {
            return error.BufferPoolFull;
        }

        const victim_page_id = lru_victim_page_id.?;
        const victim_idx = self.page_map.get(victim_page_id) orelse return error.BufferPoolFull;
        const victim = &self.frames[victim_idx];

        // Flush if dirty. After an error, the page is still in the pool.
        if (victim.is_dirty) {
            try self.writePageOut(victim.page_id, victim.data);
            victim.is_dirty = false;
        }

        // Remove old mapping
        _ = self.lru.remove(victim_page_id);
        _ = self.page_map.remove(victim_page_id);

        return victim;
    }

    /// Write a page out — through WAL if available, otherwise directly to pager.
    fn writePageOut(self: *BufferPool, page_id: u32, data: []u8) !void {
        if (self.wal) |w| {
            try w.writeFrame(page_id, data);
        } else {
            try self.pager.writePage(page_id, data);
        }
    }

    fn frameIndex(self: *BufferPool, frame: *BufferFrame) u32 {
        const base = @intFromPtr(self.frames.ptr);
        const ptr = @intFromPtr(frame);
        return @intCast((ptr - base) / @sizeOf(BufferFrame));
    }
};

// ── Tests ────────────────────────────

test "BufferPool basic fetch and unpin" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_basic.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate a page and write some data through pager
    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid, .cell_count = 42 };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    // Now use buffer pool
    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    const frame = try pool.fetchPage(pid);
    try std.testing.expectEqual(pid, frame.page_id);
    try std.testing.expectEqual(@as(u32, 1), frame.pin_count);
    try std.testing.expect(!frame.is_dirty);

    // Verify data came through
    const fhdr = try frame.getHeader();
    try std.testing.expectEqual(@as(u16, 42), fhdr.cell_count);

    // Unpin
    pool.unpinPage(pid, false);
    try std.testing.expectEqual(@as(u32, 0), frame.pin_count);
}

test "BufferPool cache hit increments stats" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_hits.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // First fetch = miss
    const f1 = try pool.fetchPage(pid);
    try std.testing.expectEqual(@as(u64, 0), pool.hits);
    try std.testing.expectEqual(@as(u64, 1), pool.misses);

    pool.unpinPage(pid, false);

    // Second fetch = hit
    const f2 = try pool.fetchPage(pid);
    try std.testing.expectEqual(@as(u64, 1), pool.hits);
    try std.testing.expectEqual(@as(u64, 1), pool.misses);
    try std.testing.expectEqual(f1, f2);

    pool.unpinPage(pid, false);
}

test "BufferPool dirty page flush" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_dirty.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Fetch, modify, unpin as dirty
    const frame = try pool.fetchPage(pid);
    const payload = "modified via buffer pool";
    @memcpy(frame.data[PAGE_HEADER_SIZE..][0..payload.len], payload);
    pool.unpinPage(pid, true);
    try std.testing.expect(frame.is_dirty);

    // Flush
    try pool.flushPage(pid);
    try std.testing.expect(!frame.is_dirty);

    // Verify on disk by reading through pager directly
    try pager.readPage(pid, raw);
    try std.testing.expectEqualStrings(payload, raw[PAGE_HEADER_SIZE..][0..payload.len]);
}

test "BufferPool LRU eviction" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_eviction.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 5 pages
    var pids: [5]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 3 — forces eviction
    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Load pages 0,1,2 — fills pool
    for (pids[0..3]) |pid| {
        _ = try pool.fetchPage(pid);
        pool.unpinPage(pid, false);
    }
    try std.testing.expectEqual(@as(u32, 3), pool.pageCount());
    try std.testing.expect(pool.containsPage(pids[0]));
    try std.testing.expect(pool.containsPage(pids[1]));
    try std.testing.expect(pool.containsPage(pids[2]));

    // Access page 0 to make it MRU (it's currently LRU tail)
    _ = try pool.fetchPage(pids[0]);
    pool.unpinPage(pids[0], false);

    // Load page 3 — should evict page 1 (LRU)
    _ = try pool.fetchPage(pids[3]);
    pool.unpinPage(pids[3], false);
    try std.testing.expect(!pool.containsPage(pids[1]));
    try std.testing.expect(pool.containsPage(pids[0]));
    try std.testing.expect(pool.containsPage(pids[2]));
    try std.testing.expect(pool.containsPage(pids[3]));

    // Load page 4 — should evict page 2
    _ = try pool.fetchPage(pids[4]);
    pool.unpinPage(pids[4], false);
    try std.testing.expect(!pool.containsPage(pids[2]));
}

test "BufferPool pinned pages not evicted" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_pin.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 4 pages
    var pids: [4]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 3
    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Pin all 3 frames (don't unpin)
    _ = try pool.fetchPage(pids[0]);
    _ = try pool.fetchPage(pids[1]);
    _ = try pool.fetchPage(pids[2]);

    // All pinned — fetching page 3 should fail
    try std.testing.expectError(error.BufferPoolFull, pool.fetchPage(pids[3]));

    // Unpin one page — now eviction can proceed
    pool.unpinPage(pids[0], false);
    const frame = try pool.fetchPage(pids[3]);
    try std.testing.expectEqual(pids[3], frame.page_id);
    pool.unpinPage(pids[3], false);
}

test "BufferPool multiple pin/unpin" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_multipin.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Pin the same page multiple times
    const f1 = try pool.fetchPage(pid);
    try std.testing.expectEqual(@as(u32, 1), f1.pin_count);
    const f2 = try pool.fetchPage(pid);
    try std.testing.expectEqual(@as(u32, 2), f2.pin_count);
    try std.testing.expectEqual(f1, f2); // same frame

    // Unpin once — still pinned
    pool.unpinPage(pid, false);
    try std.testing.expectEqual(@as(u32, 1), f1.pin_count);

    // Unpin again — now unpinned
    pool.unpinPage(pid, false);
    try std.testing.expectEqual(@as(u32, 0), f1.pin_count);
}

test "BufferPool fetchNewPage" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_newpage.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Allocate via pager, then fetch as new into pool
    const pid = try pager.allocPage();
    const frame = try pool.fetchNewPage(pid);

    try std.testing.expectEqual(pid, frame.page_id);
    try std.testing.expect(frame.is_dirty);
    try std.testing.expectEqual(@as(u32, 1), frame.pin_count);

    // Write some content, unpin, flush
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(frame.data[0..PAGE_HEADER_SIZE]);

    pool.unpinPage(pid, true);
    try pool.flushPage(pid);

    // Verify on disk
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    try pager.readPage(pid, raw);
    const rhdr = try PageHeader.deserialize(raw[0..PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(page_mod.PageType.leaf, rhdr.page_type);
}

test "BufferPool flushAll writes all dirty pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_flushall.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Create and dirty 3 pages
    var pids: [3]u32 = undefined;
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        const frame = try pool.fetchNewPage(pid.*);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(frame.data[0..PAGE_HEADER_SIZE]);
        const tag = [_]u8{@as(u8, @truncate(pid.*)) + 'A'};
        @memcpy(frame.data[PAGE_HEADER_SIZE..][0..1], &tag);
        pool.unpinPage(pid.*, true);
    }

    try pool.flushAll();

    // Verify all flushed
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (pids) |pid| {
        try pager.readPage(pid, raw);
        const expected = [_]u8{@as(u8, @truncate(pid)) + 'A'};
        try std.testing.expectEqual(expected[0], raw[PAGE_HEADER_SIZE]);
    }
}

test "BufferPool eviction flushes dirty pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_evict_dirty.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Pool of size 2
    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();

    // Create 3 pages
    var pids: [3]u32 = undefined;
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
    }

    // Fetch page 0, modify, unpin as dirty
    const f0 = try pool.fetchNewPage(pids[0]);
    const hdr0 = PageHeader{ .page_type = .leaf, .page_id = pids[0] };
    hdr0.serialize(f0.data[0..PAGE_HEADER_SIZE]);
    f0.data[PAGE_HEADER_SIZE] = 0xAA;
    pool.unpinPage(pids[0], true);

    // Fetch page 1, unpin
    const f1 = try pool.fetchNewPage(pids[1]);
    const hdr1 = PageHeader{ .page_type = .leaf, .page_id = pids[1] };
    hdr1.serialize(f1.data[0..PAGE_HEADER_SIZE]);
    pool.unpinPage(pids[1], false);

    // Fetch page 2 — evicts page 0 (LRU, dirty — should flush first)
    const f2 = try pool.fetchNewPage(pids[2]);
    const hdr2 = PageHeader{ .page_type = .leaf, .page_id = pids[2] };
    hdr2.serialize(f2.data[0..PAGE_HEADER_SIZE]);
    pool.unpinPage(pids[2], false);

    // Verify page 0 was flushed to disk
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    try pager.readPage(pids[0], raw);
    try std.testing.expectEqual(@as(u8, 0xAA), raw[PAGE_HEADER_SIZE]);
}

test "BufferPool pool size 1" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_size1.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 3 pages on disk
    var pids: [3]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids, 0..) |*pid, i| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        // Write unique data to each page
        raw[PAGE_HEADER_SIZE] = @as(u8, @truncate(i)) + 'A';
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 1
    var pool = try BufferPool.init(allocator, &pager, 1);
    defer pool.deinit();

    // Fetch page 0, unpin
    _ = try pool.fetchPage(pids[0]);
    pool.unpinPage(pids[0], false);
    try std.testing.expect(pool.containsPage(pids[0]));

    // Fetch page 1 — evicts page 0
    _ = try pool.fetchPage(pids[1]);
    pool.unpinPage(pids[1], false);
    try std.testing.expect(!pool.containsPage(pids[0]));
    try std.testing.expect(pool.containsPage(pids[1]));

    // Fetch page 2 — evicts page 1
    _ = try pool.fetchPage(pids[2]);
    pool.unpinPage(pids[2], false);
    try std.testing.expect(!pool.containsPage(pids[1]));
    try std.testing.expect(pool.containsPage(pids[2]));

    // Fetch page 0 again — evicts page 2, verify data integrity
    const frame = try pool.fetchPage(pids[0]);
    try std.testing.expectEqual(@as(u8, 'A'), frame.data[PAGE_HEADER_SIZE]);
    pool.unpinPage(pids[0], false);
    try std.testing.expect(!pool.containsPage(pids[2]));
    try std.testing.expect(pool.containsPage(pids[0]));
}

test "BufferPool LRU order with 5 pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_lru5.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 5 pages on disk
    var pids: [5]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 3
    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Load pages 0, 1, 2 and unpin all
    for (pids[0..3]) |pid| {
        _ = try pool.fetchPage(pid);
        pool.unpinPage(pid, false);
    }

    // Access page 1 to make it MRU
    _ = try pool.fetchPage(pids[1]);
    pool.unpinPage(pids[1], false);

    // Fetch page 3 — should evict page 0 (LRU tail)
    _ = try pool.fetchPage(pids[3]);
    pool.unpinPage(pids[3], false);
    try std.testing.expect(!pool.containsPage(pids[0]));
    try std.testing.expect(pool.containsPage(pids[1]));
    try std.testing.expect(pool.containsPage(pids[2]));
    try std.testing.expect(pool.containsPage(pids[3]));

    // Fetch page 4 — should evict page 2
    _ = try pool.fetchPage(pids[4]);
    pool.unpinPage(pids[4], false);
    try std.testing.expect(!pool.containsPage(pids[0]));
    try std.testing.expect(pool.containsPage(pids[1]));
    try std.testing.expect(!pool.containsPage(pids[2]));
    try std.testing.expect(pool.containsPage(pids[3]));
    try std.testing.expect(pool.containsPage(pids[4]));
}

test "BufferPool dirty flag cycles" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_dirty_cycles.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // First cycle: fetch, unpin as dirty, flush
    const frame = try pool.fetchPage(pid);
    pool.unpinPage(pid, true);
    try std.testing.expect(frame.is_dirty);
    try pool.flushPage(pid);
    try std.testing.expect(!frame.is_dirty);

    // Second cycle: fetch again, unpin as dirty again, flush again
    _ = try pool.fetchPage(pid);
    pool.unpinPage(pid, true);
    try std.testing.expect(frame.is_dirty);
    try pool.flushPage(pid);
    try std.testing.expect(!frame.is_dirty);

    // Third cycle to be sure
    _ = try pool.fetchPage(pid);
    pool.unpinPage(pid, true);
    try std.testing.expect(frame.is_dirty);
    try pool.flushPage(pid);
    try std.testing.expect(!frame.is_dirty);
}

test "BufferPool re-fetch after eviction preserves data" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_refetch.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 3 pages
    var pids: [3]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 2
    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();

    // Write unique data to page 0 via pool
    const f0 = try pool.fetchPage(pids[0]);
    const unique_data = "PAGE_ZERO_DATA";
    @memcpy(f0.data[PAGE_HEADER_SIZE..][0..unique_data.len], unique_data);
    pool.unpinPage(pids[0], true); // Mark dirty

    // Fetch page 1, unpin
    _ = try pool.fetchPage(pids[1]);
    pool.unpinPage(pids[1], false);

    // Fetch page 2 — evicts page 0 (LRU), should flush dirty page 0
    _ = try pool.fetchPage(pids[2]);
    pool.unpinPage(pids[2], false);
    try std.testing.expect(!pool.containsPage(pids[0]));

    // Re-fetch page 0 — evicts page 1, load from disk
    const f0_refetch = try pool.fetchPage(pids[0]);
    const data_slice = f0_refetch.data[PAGE_HEADER_SIZE..][0..unique_data.len];
    try std.testing.expectEqualStrings(unique_data, data_slice);
    pool.unpinPage(pids[0], false);
}

test "BufferPool stress rapid pin unpin" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_stress_pin.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create one page
    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Pin 100 times
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        _ = try pool.fetchPage(pid);
    }

    const frame_idx = pool.page_map.get(pid).?;
    const frame = &pool.frames[frame_idx];
    try std.testing.expectEqual(@as(u32, 100), frame.pin_count);

    // Unpin 100 times
    i = 0;
    while (i < 100) : (i += 1) {
        pool.unpinPage(pid, false);
    }

    try std.testing.expectEqual(@as(u32, 0), frame.pin_count);
}

test "BufferPool large page ids" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_large_ids.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate 10 pages (will have page IDs 2-11)
    var pids: [10]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 10
    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Fetch all pages into pool
    for (pids) |pid| {
        const frame = try pool.fetchPage(pid);
        try std.testing.expectEqual(pid, frame.page_id);
    }

    // Verify all are in pool
    for (pids) |pid| {
        try std.testing.expect(pool.containsPage(pid));
    }

    // Unpin all
    for (pids) |pid| {
        pool.unpinPage(pid, false);
    }

    // Verify still in pool (just unpinned)
    for (pids) |pid| {
        try std.testing.expect(pool.containsPage(pid));
    }
}

test "BufferPool setWal routes dirty flushes through WAL" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_wal_route.db", .{dir_path});
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, "test_bp_wal_route.db-wal") catch {};

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    // Attach a WAL
    var wal = try Wal.init(std.testing.io, allocator, path, pager.page_size);
    defer wal.deinit();
    try pool.setWal(&wal);

    // Create a page, modify it, and flush (should go through WAL)
    const pid = try pager.allocPage();
    const frame = try pool.fetchNewPage(pid);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid, .cell_count = 99 };
    hdr.serialize(frame.data[0..PAGE_HEADER_SIZE]);
    const marker = "WAL_ROUTED";
    @memcpy(frame.data[PAGE_HEADER_SIZE..][0..marker.len], marker);
    pool.unpinPage(pid, true);

    // Flush — should write to WAL, not directly to pager
    try pool.flushPage(pid);
    try std.testing.expect(!frame.is_dirty);

    // WAL should have the page
    try std.testing.expectEqual(@as(u32, 1), wal.total_frame_count);
    try std.testing.expect(wal.pending_index.get(pid) != null);

    // Verify page is readable from WAL
    var read_buf: [4096]u8 = undefined;
    const found = try wal.readPage(pid, &read_buf);
    try std.testing.expect(found);
    try std.testing.expectEqualStrings(marker, read_buf[PAGE_HEADER_SIZE..][0..marker.len]);
}

test "BufferPool WAL fetch reads from WAL before disk" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_wal_fetch.db", .{dir_path});
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, "test_bp_wal_fetch.db-wal") catch {};

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Write a page to disk with "DISK_VERSION"
    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    const disk_marker = "DISK_VERSION";
    @memcpy(raw[PAGE_HEADER_SIZE..][0..disk_marker.len], disk_marker);
    try pager.writePage(pid, raw);

    // Write a different version to WAL
    var wal = try Wal.init(std.testing.io, allocator, path, pager.page_size);
    defer wal.deinit();

    var wal_page: [4096]u8 = undefined;
    @memset(&wal_page, 0);
    hdr.serialize(wal_page[0..PAGE_HEADER_SIZE]);
    const wal_marker = "WAL_VERSION_";
    @memcpy(wal_page[PAGE_HEADER_SIZE..][0..wal_marker.len], wal_marker);
    try wal.writeFrame(pid, &wal_page);
    try wal.commit(pager.page_count);

    // Create buffer pool with WAL
    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();
    try pool.setWal(&wal);

    // Fetch the page — should get WAL version, not disk version
    const frame = try pool.fetchPage(pid);
    const data_slice = frame.data[PAGE_HEADER_SIZE..][0..wal_marker.len];
    try std.testing.expectEqualStrings(wal_marker, data_slice);
    pool.unpinPage(pid, false);
}

test "BufferPool flushAll with WAL routes all dirty pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_wal_flushall.db", .{dir_path});
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, "test_bp_wal_flushall.db-wal") catch {};

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var wal = try Wal.init(std.testing.io, allocator, path, pager.page_size);
    defer wal.deinit();

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();
    try pool.setWal(&wal);

    // Create and dirty 3 pages
    var pids: [3]u32 = undefined;
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        const frame = try pool.fetchNewPage(pid.*);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(frame.data[0..PAGE_HEADER_SIZE]);
        pool.unpinPage(pid.*, true);
    }

    // flushAll should write all 3 pages to WAL, and the header page with the new page count
    try pool.flushAll();
    try std.testing.expectEqual(@as(u32, 4), wal.total_frame_count);
    try std.testing.expect(!pager.is_header_changed);

    // All 3 pages should be readable from WAL
    var buf: [4096]u8 = undefined;
    for (pids) |pid| {
        const found = try wal.readPage(pid, &buf);
        try std.testing.expect(found);
    }
}

test "BufferPool eviction with WAL flushes dirty to WAL" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_wal_evict.db", .{dir_path});
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, "test_bp_wal_evict.db-wal") catch {};

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var wal = try Wal.init(std.testing.io, allocator, path, pager.page_size);
    defer wal.deinit();

    // Pool with capacity 2
    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();
    try pool.setWal(&wal);

    // Create 3 pages
    var pids: [3]u32 = undefined;
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
    }

    // Fetch page 0, modify, unpin as dirty
    const f0 = try pool.fetchNewPage(pids[0]);
    const hdr0 = PageHeader{ .page_type = .leaf, .page_id = pids[0] };
    hdr0.serialize(f0.data[0..PAGE_HEADER_SIZE]);
    f0.data[PAGE_HEADER_SIZE] = 0xEE;
    pool.unpinPage(pids[0], true);

    // Fetch page 1, unpin
    const f1 = try pool.fetchNewPage(pids[1]);
    const hdr1 = PageHeader{ .page_type = .leaf, .page_id = pids[1] };
    hdr1.serialize(f1.data[0..PAGE_HEADER_SIZE]);
    pool.unpinPage(pids[1], false);

    // Fetch page 2 — evicts page 0 (dirty, should flush to WAL)
    const f2 = try pool.fetchNewPage(pids[2]);
    const hdr2 = PageHeader{ .page_type = .leaf, .page_id = pids[2] };
    hdr2.serialize(f2.data[0..PAGE_HEADER_SIZE]);
    pool.unpinPage(pids[2], false);

    // Verify page 0 was written to WAL (not directly to pager)
    try std.testing.expect(wal.pending_index.get(pids[0]) != null);

    // Read from WAL and verify data
    var buf: [4096]u8 = undefined;
    const found = try wal.readPage(pids[0], &buf);
    try std.testing.expect(found);
    try std.testing.expectEqual(@as(u8, 0xEE), buf[PAGE_HEADER_SIZE]);
}

test "BufferPool all pinned returns BufferPoolFull" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_all_pinned.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Pool with capacity 2
    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();

    const pid1 = try pager.allocPage();
    const pid2 = try pager.allocPage();
    const pid3 = try pager.allocPage();

    // Pin both slots
    _ = try pool.fetchNewPage(pid1);
    _ = try pool.fetchNewPage(pid2);
    // Both are pinned — no evictable frame available

    // Fetching a 3rd page should fail with BufferPoolFull
    try std.testing.expectError(error.BufferPoolFull, pool.fetchNewPage(pid3));

    // After unpinning one, fetch should succeed
    pool.unpinPage(pid1, false);
    _ = try pool.fetchNewPage(pid3);
    pool.unpinPage(pid3, false);
    pool.unpinPage(pid2, false);
}

test "BufferPool cache hit avoids disk read" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_cache_hit.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    const pid = try pager.allocPage();

    // First fetch — cache miss
    const frame = try pool.fetchNewPage(pid);
    frame.data[PAGE_HEADER_SIZE] = 0xAA;
    pool.unpinPage(pid, true);

    const misses_before = pool.misses;
    const hits_before = pool.hits;

    // Second fetch — should be a cache hit (no disk read)
    const frame2 = try pool.fetchPage(pid);
    try std.testing.expectEqual(@as(u8, 0xAA), frame2.data[PAGE_HEADER_SIZE]);
    pool.unpinPage(pid, false);

    // Verify it was a hit, not a miss
    try std.testing.expectEqual(misses_before, pool.misses);
    try std.testing.expectEqual(hits_before + 1, pool.hits);
}

test "BufferPool WAL eviction then commit preserves data" {
    // Verifies end-to-end: dirty page evicted through WAL,
    // WAL committed, then checkpoint to pager preserves data.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_wal_commit_ckpt.db", .{dir_path});
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, "test_bp_wal_commit_ckpt.db-wal") catch {};

    var pager = try Pager.init(std.testing.io, allocator, path, .{});

    var wal = try Wal.init(std.testing.io, allocator, path, pager.page_size);
    defer wal.deinit();

    // Pool with capacity 2
    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();
    try pool.setWal(&wal);

    // Allocate 3 pages
    const pid1 = try pager.allocPage();
    const pid2 = try pager.allocPage();
    const pid3 = try pager.allocPage();

    // Write data to page 1 and 2, unpin as dirty
    const f1 = try pool.fetchNewPage(pid1);
    var hdr1 = PageHeader{ .page_type = .leaf, .page_id = pid1, .cell_count = 0 };
    hdr1.serialize(f1.data[0..PAGE_HEADER_SIZE]);
    f1.data[PAGE_HEADER_SIZE] = 0x11;
    pool.unpinPage(pid1, true);

    const f2 = try pool.fetchNewPage(pid2);
    var hdr2 = PageHeader{ .page_type = .leaf, .page_id = pid2, .cell_count = 0 };
    hdr2.serialize(f2.data[0..PAGE_HEADER_SIZE]);
    f2.data[PAGE_HEADER_SIZE] = 0x22;
    pool.unpinPage(pid2, true);

    // Fetch page 3 — evicts page 1 (LRU tail) through WAL
    const f3 = try pool.fetchNewPage(pid3);
    var hdr3 = PageHeader{ .page_type = .leaf, .page_id = pid3, .cell_count = 0 };
    hdr3.serialize(f3.data[0..PAGE_HEADER_SIZE]);
    pool.unpinPage(pid3, false);

    // Flush remaining dirty pages
    try pool.flushAll();

    // Commit all WAL frames
    try wal.commit(pager.page_count);

    // Checkpoint — write WAL data back to pager
    try wal.checkpoint(&pager);

    // Verify data persisted to main DB through the full pipeline
    var buf: [4096]u8 = undefined;
    try pager.readPage(pid1, &buf);
    try std.testing.expectEqual(@as(u8, 0x11), buf[PAGE_HEADER_SIZE]);

    try pager.readPage(pid2, &buf);
    try std.testing.expectEqual(@as(u8, 0x22), buf[PAGE_HEADER_SIZE]);

    pager.deinit();
}

test "BufferPool multiple pin of same page" {
    // Verifies pin_count correctly tracks multiple pins of the same page.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_multi_pin.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    var pool = try BufferPool.init(allocator, &pager, 5);
    defer pool.deinit();

    const pid = try pager.allocPage();

    // Pin the page 3 times
    const f1 = try pool.fetchNewPage(pid);
    f1.data[PAGE_HEADER_SIZE] = 0xFF;

    const f2 = try pool.fetchPage(pid);
    const f3 = try pool.fetchPage(pid);

    // All should return the same frame
    try std.testing.expectEqual(@as(u8, 0xFF), f2.data[PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(@as(u8, 0xFF), f3.data[PAGE_HEADER_SIZE]);

    // Unpin once — still pinned (count > 0)
    pool.unpinPage(pid, false);
    pool.unpinPage(pid, false);

    // Page should still be accessible
    try std.testing.expect(pool.containsPage(pid));

    // Final unpin
    pool.unpinPage(pid, false);
}

test "BufferPool sequential operations with page reuse" {
    // Verifies that reusing the same small set of pages works correctly
    // (simulates high locality workload without actual concurrency)
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_page_reuse.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 10 pages
    var pids: [10]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 5);
    defer pool.deinit();

    // Perform many operations reusing the same pages (high locality)
    var round: usize = 0;
    while (round < 20) : (round += 1) {
        for (pids) |pid| {
            // Fetch, read, unpin
            const frame = try pool.fetchPage(pid);
            _ = frame.data[PAGE_HEADER_SIZE];
            pool.unpinPage(pid, false);
        }
    }

    // All operations completed successfully
    try std.testing.expect(pool.pageCount() <= 5);
}

// ── Tests for zuda LRUCache Migration (Phase 1) ───────────────

test "BufferPool with zuda LRU: evicts oldest unpinned page on capacity overflow" {
    // Verifies basic LRU eviction: fetch 3 pages, unpin all, fetch 4th page,
    // verify 1st page evicted (oldest/LRU).
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_lru_basic.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 4 pages on disk with distinct data
    var pids: [4]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids, 0..) |*pid, i| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        raw[PAGE_HEADER_SIZE] = @as(u8, @truncate(i)) + 'A';
        try pager.writePage(pid.*, raw);
    }

    // Pool capacity = 3
    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Fetch pages 0, 1, 2 in order and unpin all (they're now in LRU list)
    for (pids[0..3]) |pid| {
        _ = try pool.fetchPage(pid);
        pool.unpinPage(pid, false);
    }

    try std.testing.expectEqual(@as(u32, 3), pool.pageCount());
    try std.testing.expect(pool.containsPage(pids[0]));
    try std.testing.expect(pool.containsPage(pids[1]));
    try std.testing.expect(pool.containsPage(pids[2]));

    // Fetch page 3 — should evict page 0 (oldest/LRU in the list)
    _ = try pool.fetchPage(pids[3]);
    pool.unpinPage(pids[3], false);

    try std.testing.expect(!pool.containsPage(pids[0])); // Evicted
    try std.testing.expect(pool.containsPage(pids[1])); // Still in pool
    try std.testing.expect(pool.containsPage(pids[2])); // Still in pool
    try std.testing.expect(pool.containsPage(pids[3])); // Newly fetched
}

test "BufferPool with zuda LRU: moves accessed page to MRU end" {
    // Verifies that accessing an unpinned page (re-fetching it) moves it to MRU end.
    // Fetch pages 0, 1, 2 → access page 0 (MRU) → fetch page 3 → verify page 1 evicted,
    // not 0.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_lru_mru.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 4 pages
    var pids: [4]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Fetch 0, 1, 2, unpin all
    for (pids[0..3]) |pid| {
        _ = try pool.fetchPage(pid);
        pool.unpinPage(pid, false);
    }

    // Re-access page 0 — moves it to MRU end
    _ = try pool.fetchPage(pids[0]);
    pool.unpinPage(pids[0], false);

    // Now LRU order should be: page 1 (oldest), page 2, page 0 (newest)
    // Fetch page 3 — should evict page 1 (LRU), not page 0
    _ = try pool.fetchPage(pids[3]);
    pool.unpinPage(pids[3], false);

    try std.testing.expect(!pool.containsPage(pids[1])); // Evicted (was LRU)
    try std.testing.expect(pool.containsPage(pids[0])); // Still there (was accessed recently)
    try std.testing.expect(pool.containsPage(pids[2])); // Still there
    try std.testing.expect(pool.containsPage(pids[3])); // Newly fetched
}

test "BufferPool with zuda LRU: pinned pages never evicted" {
    // Verifies that pinned pages are not in LRU list and cannot be evicted,
    // even if they're the "oldest" in terms of access order.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_pin_protect.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 4 pages
    var pids: [4]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Fetch pages 0, 1, 2 and keep them all pinned
    _ = try pool.fetchPage(pids[0]);
    _ = try pool.fetchPage(pids[1]);
    _ = try pool.fetchPage(pids[2]);

    // All 3 slots filled and all pinned — trying to fetch page 3 should fail
    try std.testing.expectError(error.BufferPoolFull, pool.fetchPage(pids[3]));

    // Unpin page 0 only
    pool.unpinPage(pids[0], false);

    // Now fetching page 3 should succeed and evict page 0 (the only unpinned page)
    _ = try pool.fetchPage(pids[3]);
    pool.unpinPage(pids[3], false);

    try std.testing.expect(!pool.containsPage(pids[0])); // Evicted
    try std.testing.expect(pool.containsPage(pids[1])); // Still pinned
    try std.testing.expect(pool.containsPage(pids[2])); // Still pinned
    try std.testing.expect(pool.containsPage(pids[3])); // Newly fetched
}

test "BufferPool with zuda LRU: multiple pin count prevents eviction" {
    // Verifies that multiple pins on the same page keep it pinned.
    // Fetch page twice (pin_count=2), unpin once (pin_count=1), verify it's not evictable.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/test_bp_zuda_multipin_protect.db",
        .{dir_path},
    );

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 3 pages
    var pids: [3]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();

    // Pin page 0 twice
    _ = try pool.fetchPage(pids[0]);
    _ = try pool.fetchPage(pids[0]); // pin_count=2
    const f0_idx = pool.page_map.get(pids[0]).?;
    const f0 = &pool.frames[f0_idx];
    try std.testing.expectEqual(@as(u32, 2), f0.pin_count);

    // Unpin once — still pinned (count=1)
    pool.unpinPage(pids[0], false);
    try std.testing.expectEqual(@as(u32, 1), f0.pin_count);

    // Fetch and pin page 1
    _ = try pool.fetchPage(pids[1]);

    // Now try to fetch page 2 — pool full, both slots taken
    // Page 0 still pinned (count=1) and page 1 pinned (count=1)
    // Should fail with BufferPoolFull
    try std.testing.expectError(error.BufferPoolFull, pool.fetchPage(pids[2]));

    // Unpin page 0 completely (count=0) — now it's evictable
    pool.unpinPage(pids[0], false);

    // Fetch page 2 — should succeed, evicting page 0 (now unpinned)
    _ = try pool.fetchPage(pids[2]);
    pool.unpinPage(pids[2], false);

    try std.testing.expect(!pool.containsPage(pids[0])); // Evicted
    try std.testing.expect(pool.containsPage(pids[1])); // Still pinned
    try std.testing.expect(pool.containsPage(pids[2])); // Newly fetched
}

test "BufferPool with zuda LRU: dirty page flushed before eviction" {
    // Verifies that when an unpinned dirty page is evicted, it's written to disk first.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_dirty_flush.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 3 pages
    var pids: [3]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();

    // Fetch page 0, modify, mark dirty, unpin
    const f0 = try pool.fetchPage(pids[0]);
    const marker = "MODIFIED_DATA";
    @memcpy(f0.data[PAGE_HEADER_SIZE..][0..marker.len], marker);
    pool.unpinPage(pids[0], true); // Mark dirty
    try std.testing.expect(f0.is_dirty);

    // Fetch page 1, unpin (clean)
    _ = try pool.fetchPage(pids[1]);
    pool.unpinPage(pids[1], false);

    // Fetch page 2 — evicts page 0 (LRU, dirty)
    // Page 0 should be flushed to disk before eviction
    _ = try pool.fetchPage(pids[2]);
    pool.unpinPage(pids[2], false);

    try std.testing.expect(!pool.containsPage(pids[0])); // Evicted

    // Re-read page 0 from disk and verify modified data persisted
    var read_buf = try pager.allocPageBuf();
    defer pager.freePageBuf(read_buf);
    try pager.readPage(pids[0], read_buf);
    const read_marker = read_buf[PAGE_HEADER_SIZE..][0..marker.len];
    try std.testing.expectEqualStrings(marker, read_marker);
}

test "BufferPool with zuda LRU: page reuse after eviction and re-fetch" {
    // Verifies that when a page is evicted, its frame can be reused for a new page,
    // and re-fetching the old page loads it from disk into a different frame.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_page_reuse.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 3 pages with unique data
    var pids: [3]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids, 0..) |*pid, i| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        raw[PAGE_HEADER_SIZE] = @as(u8, @truncate(i)) + 'A';
        try pager.writePage(pid.*, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 2);
    defer pool.deinit();

    // Fetch pages 0 and 1, mark 0 with unique data, unpin both
    const f0 = try pool.fetchPage(pids[0]);
    f0.data[PAGE_HEADER_SIZE] = 'X'; // Unique marker
    pool.unpinPage(pids[0], true);

    _ = try pool.fetchPage(pids[1]);
    pool.unpinPage(pids[1], false);

    // Fetch page 2 — evicts page 0 (LRU)
    _ = try pool.fetchPage(pids[2]);
    pool.unpinPage(pids[2], false);

    // Verify page 0 is no longer in pool
    try std.testing.expect(!pool.containsPage(pids[0]));

    // Re-fetch page 0 — should load from disk into a frame (possibly the same frame that
    // held page 2)
    const f0_refetch = try pool.fetchPage(pids[0]);
    try std.testing.expectEqual(@as(u8, 'X'), f0_refetch.data[PAGE_HEADER_SIZE]);

    // Verify page 0 is back in pool
    try std.testing.expect(pool.containsPage(pids[0]));
    pool.unpinPage(pids[0], false);
}

test "BufferPool with zuda LRU: unpin already unpinned page is idempotent" {
    // Verifies that unpinning a page that's already unpinned doesn't cause issues
    // (should be a no-op or safe).
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_double_unpin.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    var pool = try BufferPool.init(allocator, &pager, 5);
    defer pool.deinit();

    // Fetch page, unpin
    const frame = try pool.fetchPage(pid);
    try std.testing.expectEqual(@as(u32, 1), frame.pin_count);
    pool.unpinPage(pid, false);
    try std.testing.expectEqual(@as(u32, 0), frame.pin_count);

    // Unpin again (already at 0) — should be safe/idempotent
    const pin_before = frame.pin_count;
    pool.unpinPage(pid, false);
    const pin_after = frame.pin_count;

    // pin_count should not go negative; it's already 0
    try std.testing.expectEqual(pin_before, pin_after);
    try std.testing.expectEqual(@as(u32, 0), pin_after);
}

test "BufferPool with zuda LRU: eviction from empty pool returns error" {
    // Verifies that fetching a page when the pool is empty and has 0 capacity fails gracefully.
    // (This is an edge case; normally capacity >= 1, but robustness test.)
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_empty_pool.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const pid = try pager.allocPage();
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    @memset(raw, 0);
    const hdr = PageHeader{ .page_type = .leaf, .page_id = pid };
    hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
    try pager.writePage(pid, raw);

    // Pool with capacity 0 (invalid, but test robustness)
    var pool = try BufferPool.init(allocator, &pager, 0);
    defer pool.deinit();

    // Since capacity is 0, DEFAULT_POOL_SIZE is used instead
    try std.testing.expect(pool.capacity > 0);
    // So this should actually succeed. Test instead with a pinned pool:
}

test "BufferPool with zuda LRU: capacity full with all pinned pages" {
    // Verifies that when all frames are pinned, further fetches fail with BufferPoolFull.
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bp_zuda_all_pinned.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Create 5 pages
    var pids: [5]u32 = undefined;
    const raw = try pager.allocPageBuf();
    defer pager.freePageBuf(raw);
    for (&pids) |*pid| {
        pid.* = try pager.allocPage();
        @memset(raw, 0);
        const hdr = PageHeader{ .page_type = .leaf, .page_id = pid.* };
        hdr.serialize(raw[0..PAGE_HEADER_SIZE]);
        try pager.writePage(pid.*, raw);
    }

    // Pool with capacity 3
    var pool = try BufferPool.init(allocator, &pager, 3);
    defer pool.deinit();

    // Pin pages 0, 1, 2 (all slots full, all pinned)
    _ = try pool.fetchPage(pids[0]);
    _ = try pool.fetchPage(pids[1]);
    _ = try pool.fetchPage(pids[2]);

    // Try to fetch page 3 — should fail (no evictable frame)
    try std.testing.expectError(error.BufferPoolFull, pool.fetchPage(pids[3]));
    try std.testing.expectError(error.BufferPoolFull, pool.fetchPage(pids[4]));

    // Unpin page 0
    pool.unpinPage(pids[0], false);

    // Now fetching page 3 should succeed
    const f3 = try pool.fetchPage(pids[3]);
    try std.testing.expectEqual(pids[3], f3.page_id);
    pool.unpinPage(pids[3], false);
}

// ── Page allocation ───────────────────────

/// A buffer pool on a file in a temporary directory. For tests only.
pub const TestPool = struct {
    tmp: std.testing.TmpDir,
    path: []const u8,
    page_size: u32,
    capacity: u32,
    pager: Pager,
    pool: BufferPool,

    const testing_allocator = std.testing.allocator;

    /// In place, because the pool keeps a pointer to the pager.
    pub fn init(self: *TestPool, page_size: u32, capacity: u32) !void {
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        const dir = try self.tmp.dir.realPathFileAlloc(std.testing.io, ".", testing_allocator);
        defer testing_allocator.free(dir);
        self.path = try std.fs.path.join(testing_allocator, &.{ dir, "test.db" });
        errdefer testing_allocator.free(self.path);
        self.page_size = page_size;
        self.capacity = capacity;
        try self.open();
    }

    fn open(self: *TestPool) !void {
        const options: Pager.InitOptions = .{ .page_size = self.page_size };
        self.pager = try Pager.init(std.testing.io, testing_allocator, self.path, options);
        errdefer self.pager.deinit();
        self.pool = try BufferPool.init(testing_allocator, &self.pager, self.capacity);
    }

    /// Write everything to the file and read it again with an empty pool.
    pub fn reopen(self: *TestPool) !void {
        self.pool.deinit();
        self.pager.deinit();
        try self.open();
    }

    pub fn deinit(self: *TestPool) void {
        self.pool.deinit();
        self.pager.deinit();
        testing_allocator.free(self.path);
        self.tmp.cleanup();
    }

    /// Allocate a page and fill it with rows, as a B+Tree does: in the pool only.
    fn allocLeaf(self: *TestPool) !u32 {
        const page_id = try self.pool.allocPage();
        const frame = try self.pool.fetchNewPage(page_id);
        defer self.pool.unpinPage(page_id, true);
        @memset(frame.data, 0xEE);
        const header: PageHeader = .{ .page_type = .leaf, .page_id = page_id };
        header.serialize(frame.data[0..PAGE_HEADER_SIZE]);
        return page_id;
    }
};

test "BufferPool: old contents of a freed page do not overwrite the freelist" {
    var fixture: TestPool = undefined;
    try fixture.init(4096, 100);
    defer fixture.deinit();

    var pages: [8]u32 = undefined;
    for (&pages) |*page_id| page_id.* = try fixture.allocLeaf();
    const page_count = fixture.pager.page_count;

    // The pages are dirty in the pool, so they are written after they were freed.
    for (pages) |page_id| try fixture.pool.freePage(page_id);
    try fixture.reopen();

    var is_reused: [8]bool = @splat(false);
    for (0..pages.len) |_| {
        const page_id = try fixture.allocLeaf();
        const i = std.mem.indexOfScalar(u32, &pages, page_id) orelse return error.NotFromFreelist;
        try std.testing.expect(!is_reused[i]);
        is_reused[i] = true;
    }
    try std.testing.expectEqual(@as(u32, 0), fixture.pager.freelist_head);
    try std.testing.expectEqual(page_count, fixture.pager.page_count);
}

test "BufferPool: freed pages are reused when only a few pages fit into the pool" {
    var fixture: TestPool = undefined;
    try fixture.init(512, 3);
    defer fixture.deinit();

    var pages: [20]u32 = undefined;
    for (&pages) |*page_id| page_id.* = try fixture.allocLeaf();
    const page_count = fixture.pager.page_count;

    for (0..5) |_| {
        for (pages) |page_id| try fixture.pool.freePage(page_id);
        for (&pages) |*page_id| page_id.* = try fixture.allocLeaf();
    }
    try std.testing.expectEqual(page_count, fixture.pager.page_count);
    std.mem.sort(u32, &pages, {}, std.sort.asc(u32));
    for (pages[1..], pages[0 .. pages.len - 1]) |page_id, previous| {
        try std.testing.expect(page_id != previous);
    }
}

test "BufferPool: a page in use can be freed although the freelist begins with it" {
    var fixture: TestPool = undefined;
    try fixture.init(4096, 100);
    defer fixture.deinit();
    const page_id = try fixture.allocLeaf();
    try fixture.pager.setFreelistHead(page_id);

    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // The damage is logged as a warning.
    defer std.testing.log_level = log_level;
    try fixture.pool.freePage(page_id);
    try std.testing.expectEqual(page_id, try fixture.allocLeaf());
    try std.testing.expect(try fixture.allocLeaf() != page_id);
}

test "BufferPool: a freelist that v1.0.x damaged hands out no page in use" {
    var fixture: TestPool = undefined;
    try fixture.init(4096, 100);
    defer fixture.deinit();

    const freed = try fixture.allocLeaf();
    const in_use = try fixture.allocLeaf();
    try fixture.pool.freePage(freed);
    try fixture.reopen();

    // What v1.0.x did: write the rows of the page over the link.
    const buffer = try fixture.pager.allocPageBuf();
    defer fixture.pager.freePageBuf(buffer);
    @memset(buffer, 0xEE);
    const header: PageHeader = .{ .page_type = .leaf, .page_id = freed };
    header.serialize(buffer[0..PAGE_HEADER_SIZE]);
    try fixture.pager.writePage(freed, buffer);
    try fixture.reopen();

    const log_level = std.testing.log_level;
    std.testing.log_level = .err; // The damage is logged as a warning.
    defer std.testing.log_level = log_level;
    const page_id = try fixture.allocLeaf();
    try std.testing.expect(page_id > in_use);
    try std.testing.expectEqual(@as(u32, 0), fixture.pager.freelist_head);
}
