//! Pages — how trees, indexes and the catalog read, change, add and free the pages of a database.
//!
//! What a page is read from is a matter of this module alone. The two ways to hold a page have a
//! type each, so that a change of a page that was only asked for to read does not compile:
//!   - `PageView` is for reading. Its bytes stay as they are until `release`, whoever changes the
//!     page meanwhile through another `PageEdit` or not. So after `edit` of the same page, a view
//!     may have the old contents.
//!   - `PageEdit` is for changing the page. Whatever is in it at `releaseEdit` is the new content.
//!     Taking one costs a copy of the page and a place in the log, so a path to a leaf is read with
//!     views, and only what really changes is taken with `edit` or `editView`.
//!
//! Every page that is held has to be released, after an error too.

const std = @import("std");
const buffer_pool_mod = @import("buffer_pool.zig");
const page_mod = @import("page.zig");

const Allocator = std.mem.Allocator;
const BufferPool = buffer_pool_mod.BufferPool;
const PageHeader = page_mod.PageHeader;
const assert = std.debug.assert;

/// A page that is held for reading.
pub const PageView = struct {
    id: u32,
    data: []const u8,

    pub fn header(self: PageView) !PageHeader {
        return PageHeader.deserialize(self.data[0..page_mod.PAGE_HEADER_SIZE]);
    }
};

/// A page that is held for changing it.
pub const PageEdit = struct {
    id: u32,
    data: []u8,

    pub fn header(self: PageEdit) !PageHeader {
        return self.view().header();
    }

    pub fn setHeader(self: PageEdit, new: PageHeader) void {
        assert(new.page_id == self.id);
        new.serialize(self.data[0..page_mod.PAGE_HEADER_SIZE]);
    }

    /// The same page for a function that only reads it. Must not be released.
    pub fn view(self: PageEdit) PageView {
        return .{ .id = self.id, .data = self.data };
    }
};

pub const Pages = struct {
    /// For what the caller builds while it changes pages.
    allocator: Allocator,
    /// How many bytes of a page belong to the caller.
    page_size: u32,
    pool: *BufferPool,

    pub fn ofPool(pool: *BufferPool) Pages {
        return .{
            .allocator = pool.allocator,
            .page_size = pool.pager.page_size,
            .pool = pool,
        };
    }

    /// How many pages there are. No page has an ID as high as this.
    pub fn pageCount(self: *const Pages) u32 {
        return self.pool.pager.page_count;
    }

    // ── Reading ───────────────

    pub fn view(self: *Pages, id: u32) !PageView {
        const frame = try self.pool.fetchPage(id);
        return .{ .id = id, .data = frame.data };
    }

    pub fn release(self: *Pages, page: PageView) void {
        self.pool.unpinPage(page.id, false);
    }

    // ── Changing ───────────────

    pub fn edit(self: *Pages, id: u32) !PageEdit {
        const frame = try self.pool.fetchPage(id);
        return .{ .id = id, .data = frame.data };
    }

    pub fn releaseEdit(self: *Pages, page: PageEdit) void {
        self.pool.unpinPage(page.id, true);
    }

    /// Hold a page for changing it that was held for reading. Gives `page` back, after an error
    /// too: what the caller has read from it must not be used any more.
    pub fn editView(self: *Pages, page: PageView) !PageEdit {
        defer self.release(page);
        return self.edit(page.id);
    }

    // ── Adding and freeing ───────────────

    /// A page that nobody uses, all zero, held for changing it.
    pub fn create(self: *Pages) !PageEdit {
        const id = try self.pool.allocPage();
        const frame = try self.pool.fetchNewPage(id);
        assert(frame.data.len >= self.page_size);
        return .{ .id = id, .data = frame.data };
    }

    /// Nobody uses page `id` any more, and nobody holds it.
    pub fn free(self: *Pages, id: u32) !void {
        assert(id > page_mod.HEADER_PAGE_ID);
        try self.pool.freePage(id);
    }
};

/// Pages in a temporary file. For tests only.
pub const TestPages = struct {
    file: buffer_pool_mod.TestPool,
    pages: Pages,

    /// In place, because the pages keep a pointer to the pool.
    pub fn init(self: *TestPages, page_size: u32, capacity: u32) !void {
        try self.file.init(page_size, capacity);
        self.pages = .ofPool(&self.file.pool);
    }

    /// Write everything to the file and read it again with nothing in memory.
    pub fn reopen(self: *TestPages) !void {
        try self.file.reopen();
        self.pages = .ofPool(&self.file.pool);
    }

    pub fn deinit(self: *TestPages) void {
        self.file.deinit();
    }
};

// ── Tests ────────────────────────────

test "Pages: what is written into an edit is there for the next view" {
    var fixture: TestPages = undefined;
    try fixture.init(512, 8);
    defer fixture.deinit();
    const pages = &fixture.pages;

    const page_count = pages.pageCount();
    const id = new: {
        const page = try pages.create();
        defer pages.releaseEdit(page);
        for (page.data) |byte| try std.testing.expectEqual(0, byte);
        page.setHeader(.{ .page_type = .leaf, .page_id = page.id });
        page.data[100] = 1;
        break :new page.id;
    };
    try std.testing.expect(id >= page_count);
    try std.testing.expect(id < pages.pageCount());

    {
        const view = try pages.view(id);
        try std.testing.expectEqual(1, view.data[100]);
        const page = try pages.editView(view);
        defer pages.releaseEdit(page);
        page.data[100] += 1;
        try std.testing.expectEqual(2, page.view().data[100]);
    }
    try fixture.reopen();
    const view = try pages.view(id);
    defer pages.release(view);
    try std.testing.expectEqual(2, view.data[100]);
}

test "Pages: a page that was freed is the next one that is added, all zero" {
    var fixture: TestPages = undefined;
    try fixture.init(512, 8);
    defer fixture.deinit();
    const pages = &fixture.pages;

    var ids: [3]u32 = undefined;
    for (&ids) |*id| {
        const page = try pages.create();
        defer pages.releaseEdit(page);
        @memset(page.data, 0xEE);
        page.setHeader(.{ .page_type = .leaf, .page_id = page.id });
        id.* = page.id;
    }
    const page_count = pages.pageCount();
    try pages.free(ids[1]);
    const page = try pages.create();
    defer pages.releaseEdit(page);
    try std.testing.expectEqual(ids[1], page.id);
    for (page.data) |byte| try std.testing.expectEqual(0, byte);
    try std.testing.expectEqual(page_count, pages.pageCount());
}
