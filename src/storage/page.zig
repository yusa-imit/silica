//! The header of a page. The rest of it belongs to the tree or the overflow chain that the page is
//! of. Which pages there are, and what of them is on the disk, is up to strata: see `pages.zig`.

const std = @import("std");

// ── Constants ──────────────────────────

pub const MIN_PAGE_SIZE: u32 = 512;
pub const MAX_PAGE_SIZE: u32 = 65536;

// ── Page Types ──────────────────────────

pub const PageType = enum(u8) {
    /// Internal B+Tree node
    internal = 0x02,
    /// Leaf B+Tree node
    leaf = 0x03,
    /// Overflow page for large values
    overflow = 0x04,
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
    /// Of the rest of the page, in the files of Silica 1. strata has a checksum of its own.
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
