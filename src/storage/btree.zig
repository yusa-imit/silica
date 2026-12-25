//! B+Tree — Primary index structure for Silica.
//!
//! Uses a slotted-page layout where cell pointers grow from the front of the
//! content area and cell data grows from the back. Keys are variable-length
//! byte strings compared lexicographically. Values are opaque byte strings.
//!
//! The root of a tree keeps its page ID for the life of the tree: the catalog stores it, and the
//! catalog itself is found by it. A tree that gets a level more or less moves the other pages.
//!
//! Page layouts:
//!   Leaf:     [PageHeader 16B][prev_leaf 4B][next_leaf 4B][cell_ptrs...] ... [cells←]
//!   Internal: [PageHeader 16B][right_child 4B][cell_ptrs...] ... [cells←]
//!
//! Leaf cell:     [key_len varint][key_data][value_len varint][encoded_value]
//!   where encoded_value is either:
//!     Inline:   [0x00][actual_value_bytes]
//!     Overflow: [0x01][total_len u32 LE][inline_prefix][overflow_page_id u32 LE]
//! Internal cell: [left_child u32 LE][key_len varint][key_data]

const std = @import("std");
const page_mod = @import("page.zig");
const buffer_pool_mod = @import("buffer_pool.zig");
const varint = @import("../util/varint.zig");
const overflow_mod = @import("overflow.zig");

const Pager = page_mod.Pager;
const BufferPool = buffer_pool_mod.BufferPool;
const BufferFrame = buffer_pool_mod.BufferFrame;
const PageHeader = page_mod.PageHeader;
const PAGE_HEADER_SIZE = page_mod.PAGE_HEADER_SIZE;
const PageType = page_mod.PageType;
const assert = std.debug.assert;

// ── Constants ──────────────────────────

/// Size of the cell pointer (offset within page, u16).
const CELL_PTR_SIZE: u16 = 2;

/// Leaf page: bytes after page header reserved for sibling pointers.
/// [prev_leaf: u32][next_leaf: u32] = 8 bytes.
const LEAF_HEADER_SIZE: u16 = 8;

/// Internal page: bytes after page header reserved for right-most child pointer.
/// [right_child: u32] = 4 bytes.
const INTERNAL_HEADER_SIZE: u16 = 4;

/// Bytes of a leaf cell besides its key, at most: the cell pointer, two length prefixes and an
/// overflow-encoded value without an inline prefix.
const KEY_CELL_OVERHEAD: u32 = 16;

/// The longest key a tree can store. A cell takes half a page at most, which a split needs to
/// divide any set of cells between two pages.
pub fn maxKeySize(page_size: u32) u32 {
    return (page_size - PAGE_HEADER_SIZE - LEAF_HEADER_SIZE) / 2 - KEY_CELL_OVERHEAD;
}

/// More levels than a real tree can have: a node has at least two children, except for a few that
/// are about to be merged, and page IDs have 32 bits. Only a damaged tree is deeper, if a page is
/// its own descendant.
const DEPTH_MAX: u32 = 64;

// ── Overflow Value Encoding ──────────────────────
//
// Values stored in leaf cells are prefixed with a 1-byte flag:
//   0x00: Inline value. Remaining bytes are the actual value.
//   0x01: Overflow value. Layout: [0x01][total_len u32 LE][inline_prefix][overflow_page_id u32 LE]
//
// This encoding is transparent to the leaf cell layout functions (leafCellSize,
// readLeafCell, insertLeafCell) which just see opaque byte slices.

const OVERFLOW_FLAG_INLINE: u8 = 0x00;
const OVERFLOW_FLAG_OVERFLOW: u8 = 0x01;

/// Size of the overflow page pointer stored at the end of the encoded value.
const OVERFLOW_PAGE_PTR_SIZE: u32 = 4;

/// Size of the total-length field stored after the flag in overflow values.
const OVERFLOW_TOTAL_LEN_SIZE: u32 = 4;

/// Overhead bytes in an overflow-encoded value: flag(1) + total_len(4) + overflow_ptr(4) = 9.
const OVERFLOW_ENCODING_OVERHEAD: u32 = 1 + OVERFLOW_TOTAL_LEN_SIZE + OVERFLOW_PAGE_PTR_SIZE;

/// Encode a value for inline storage (prepend 0x00 flag).
/// Caller must free the returned slice.
fn encodeInlineValue(allocator: std.mem.Allocator, value: []const u8) ![]u8 {
    const encoded = try allocator.alloc(u8, 1 + value.len);
    encoded[0] = OVERFLOW_FLAG_INLINE;
    @memcpy(encoded[1..], value);
    return encoded;
}

/// Encode a value for overflow storage. Writes the inline prefix + overflow pointer
/// into a compact encoded slice. Returns the encoded value to store in the leaf cell.
/// Caller must free the returned slice.
fn encodeOverflowValue(
    allocator: std.mem.Allocator,
    value: []const u8,
    inline_prefix_len: u32,
    overflow_page_id: u32,
) ![]u8 {
    const encoded_len = OVERFLOW_ENCODING_OVERHEAD + inline_prefix_len;
    const encoded = try allocator.alloc(u8, encoded_len);
    encoded[0] = OVERFLOW_FLAG_OVERFLOW;
    std.mem.writeInt(u32, encoded[1..5], @intCast(value.len), .little);
    @memcpy(encoded[5..][0..inline_prefix_len], value[0..inline_prefix_len]);
    std.mem.writeInt(u32, encoded[5 + inline_prefix_len ..][0..4], overflow_page_id, .little);
    return encoded;
}

/// Check if an encoded value stored in a leaf cell is an overflow value.
fn isOverflowValue(encoded: []const u8) bool {
    return encoded.len > 0 and encoded[0] == OVERFLOW_FLAG_OVERFLOW;
}

/// Decode an encoded value from a leaf cell. For inline values, returns a copy
/// of the actual value. For overflow values, reads the overflow chain and returns
/// the full reassembled value. Caller must free the returned slice.
fn decodeValue(
    allocator: std.mem.Allocator,
    pool: *BufferPool,
    page_size: u32,
    encoded: []const u8,
) ![]u8 {
    if (encoded.len == 0) {
        return try allocator.alloc(u8, 0);
    }

    if (encoded[0] == OVERFLOW_FLAG_INLINE) {
        // Inline value: strip the flag byte
        const result = try allocator.alloc(u8, encoded.len - 1);
        @memcpy(result, encoded[1..]);
        return result;
    } else if (encoded[0] == OVERFLOW_FLAG_OVERFLOW) {
        // Overflow value
        if (encoded.len < OVERFLOW_ENCODING_OVERHEAD) {
            return error.PageCorrupt;
        }
        const total_len: usize = std.mem.readInt(u32, encoded[1..5], .little);
        const inline_prefix_len = encoded.len - OVERFLOW_ENCODING_OVERHEAD;
        const inline_prefix = encoded[5..][0..inline_prefix_len];
        const overflow_page_id = std.mem.readInt(
            u32,
            encoded[5 + inline_prefix_len ..][0..4],
            .little,
        );

        return overflow_mod.readOverflowValue(
            allocator,
            pool,
            page_size,
            overflow_page_id,
            inline_prefix,
            total_len,
        );
    } else {
        // Unknown flag — treat as corrupt
        return error.PageCorrupt;
    }
}

/// Extract the overflow page ID from an encoded overflow value, or return 0 for inline.
fn getOverflowPageId(encoded: []const u8) u32 {
    if (encoded.len == 0 or encoded[0] != OVERFLOW_FLAG_OVERFLOW) return 0;
    if (encoded.len < OVERFLOW_ENCODING_OVERHEAD) return 0;
    const inline_prefix_len = encoded.len - OVERFLOW_ENCODING_OVERHEAD;
    return std.mem.readInt(u32, encoded[5 + inline_prefix_len ..][0..4], .little);
}

// ── Error Types ──────────────────────────

pub const BTreeError = error{
    KeyNotFound,
    DuplicateKey,
    PageCorrupt,
    NodeFull,
    InvalidNodeType,
    KeyTooLarge,
    ValueTooLarge,
    MergeError,
};

/// Error type for insert operations — uses anyerror to support recursive calls
/// with the complex error set from Pager + BufferPool + BTree.
const InsertError = anyerror;

// ── B+Tree ───────────────────────────

pub const BTree = struct {
    pool: *BufferPool,
    pager: *Pager,
    root_page_id: u32,

    pub fn init(pool: *BufferPool, root_page_id: u32) BTree {
        return .{
            .pool = pool,
            .pager = pool.pager,
            .root_page_id = root_page_id,
        };
    }

    // ── Point Lookup ────────────────────────

    /// Allocate the root page of a new, empty tree and return its page ID.
    pub fn create(pool: *BufferPool) !u32 {
        const root_id = try pool.allocPage();
        const frame = try pool.fetchNewPage(root_id);
        initLeafPage(frame.data, pool.pager.page_size, root_id);
        pool.unpinPage(root_id, true);
        return root_id;
    }

    /// Look up a key and return its value. Caller must free the returned slice.
    /// Transparently handles overflow values by reading overflow page chains.
    pub fn get(self: *BTree, allocator: std.mem.Allocator, key: []const u8) !?[]u8 {
        var page_id = self.root_page_id;

        for (0..DEPTH_MAX) |_| {
            const frame = try self.pool.fetchPage(page_id);
            defer self.pool.unpinPage(frame.page_id, false);

            const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

            switch (header.page_type) {
                .internal => {
                    page_id = findChildInInternal(
                        frame.data,
                        self.pager.page_size,
                        header.cell_count,
                        key,
                    );
                },
                .leaf => {
                    return findInLeafDecoded(
                        allocator,
                        self.pool,
                        frame.data,
                        self.pager.page_size,
                        header.cell_count,
                        key,
                    );
                },
                else => return BTreeError.InvalidNodeType,
            }
        }
        return BTreeError.PageCorrupt;
    }

    // ── Insert ──────────────────────────

    /// Insert a key-value pair. Returns error.DuplicateKey if key already exists, and
    /// error.KeyTooLarge if key is longer than `maxKeySize`.
    /// Transparently handles overflow: large values are split into inline prefix
    /// + overflow page chain.
    pub fn insert(self: *BTree, key: []const u8, value: []const u8) InsertError!void {
        if (key.len > maxKeySize(self.pager.page_size)) return BTreeError.KeyTooLarge;

        // Encode the value with overflow support
        const encoded_value = try self.encodeValueForInsert(key, value);
        defer self.pager.allocator.free(encoded_value);

        const result = try self.insertIntoNode(self.root_page_id, 0, key, encoded_value);
        if (result.split) |split| {
            defer self.pager.allocator.free(split.promoted_key);
            try self.growRoot(split);
        }
    }

    /// Add a level to the tree after its root page was split. The left half moves to a new
    /// page, and the root page becomes the parent of both halves.
    fn growRoot(self: *BTree, split: SplitInfo) !void {
        const root_id = self.root_page_id;
        const left_id = try self.pool.allocPage();
        const left_frame = try self.pool.fetchNewPage(left_id);
        defer self.pool.unpinPage(left_id, true);
        const right_frame = try self.pool.fetchPage(split.new_page_id);
        defer self.pool.unpinPage(split.new_page_id, true);
        const root_frame = try self.pool.fetchPage(root_id);
        defer self.pool.unpinPage(root_id, true);

        copyNode(left_frame.data, left_id, root_frame.data);
        const header = try PageHeader.deserialize(left_frame.data[0..PAGE_HEADER_SIZE]);
        if (header.page_type == .leaf) setPrevLeaf(right_frame.data, left_id);

        initInternalPage(root_frame.data, self.pager.page_size, root_id);
        setRightChild(root_frame.data, split.new_page_id);
        const page_size = self.pager.page_size;
        // SAFETY: the page is empty, and `maxKeySize` keeps a cell under half a page.
        insertInternalCell(root_frame.data, page_size, 0, 0, left_id, split.promoted_key) catch
            unreachable;
    }

    /// Encode a value for storage in a leaf cell. If the value is small enough,
    /// it's stored inline with a 0x00 flag prefix. If it's too large, an overflow
    /// chain is written and the encoded value contains the inline prefix + overflow pointer.
    fn encodeValueForInsert(self: *BTree, key: []const u8, value: []const u8) ![]u8 {
        const page_size = self.pager.page_size;

        if (!overflow_mod.needsOverflow(page_size, key, value)) {
            // Inline: [0x00][value_data]
            return encodeInlineValue(self.pager.allocator, value);
        }

        // Overflow: compute inline prefix size
        const inline_prefix_len = overflow_mod.inlineValueSize(page_size, key);

        // Write overflow chain for the portion that doesn't fit inline
        const overflow_page_id = try overflow_mod.writeOverflowChain(
            self.pool,
            self.pager,
            value[inline_prefix_len..],
        );

        // Encode: [0x01][total_len u32][inline_prefix][overflow_page_id u32]
        return encodeOverflowValue(
            self.pager.allocator,
            value,
            inline_prefix_len,
            overflow_page_id,
        );
    }

    /// Recursive insert. Returns split info if the node was split.
    fn insertIntoNode(
        self: *BTree,
        page_id: u32,
        depth: u32,
        key: []const u8,
        value: []const u8,
    ) InsertError!InsertResult {
        if (depth >= DEPTH_MAX) return BTreeError.PageCorrupt;
        const frame = try self.pool.fetchPage(page_id);
        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

        switch (header.page_type) {
            .leaf => {
                return self.insertIntoLeaf(frame, page_id, key, value);
            },
            .internal => {
                return self.insertIntoInternal(frame, page_id, depth, key, value);
            },
            else => {
                self.pool.unpinPage(page_id, false);
                return BTreeError.InvalidNodeType;
            },
        }
    }

    fn insertIntoLeaf(
        self: *BTree,
        frame: *BufferFrame,
        page_id: u32,
        key: []const u8,
        value: []const u8,
    ) InsertError!InsertResult {
        const page_size = self.pager.page_size;
        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
        const cell_count = header.cell_count;

        // Find insertion position via binary search
        const pos = leafSearchPosition(frame.data, page_size, cell_count, key);

        // Check for duplicate key
        if (pos.found) {
            self.pool.unpinPage(page_id, false);
            return BTreeError.DuplicateKey;
        }

        // Try to insert into this leaf
        const cell_size = leafCellSize(key, value);
        const free_space = leafFreeSpace(frame.data, page_size, cell_count);

        if (free_space >= cell_size + CELL_PTR_SIZE) {
            // Fits — insert directly
            insertLeafCell(frame.data, page_size, cell_count, pos.index, key, value) catch {
                self.pool.unpinPage(page_id, false);
                return BTreeError.PageCorrupt;
            };
            self.pool.unpinPage(page_id, true);
            return .{ .split = null };
        }

        // The space of deleted cells may be enough, or the page has to be split
        return .{ .split = try self.splitLeaf(frame, page_id, pos.index, key, value) };
    }

    fn insertIntoInternal(
        self: *BTree,
        frame: *BufferFrame,
        page_id: u32,
        depth: u32,
        key: []const u8,
        value: []const u8,
    ) InsertError!InsertResult {
        const page_size = self.pager.page_size;
        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
        const cell_count = header.cell_count;

        // Find which child to descend into
        const child_page_id = findChildInInternal(frame.data, page_size, cell_count, key);
        self.pool.unpinPage(page_id, false);

        // Recurse
        const child_result = try self.insertIntoNode(child_page_id, depth + 1, key, value);

        if (child_result.split) |split| {
            defer self.pager.allocator.free(split.promoted_key);
            // Child was split — insert promoted key into this internal node
            const re_frame = try self.pool.fetchPage(page_id);
            const re_header = try PageHeader.deserialize(re_frame.data[0..PAGE_HEADER_SIZE]);
            const re_count = re_header.cell_count;

            const insert_pos = internalSearchPosition(
                re_frame.data,
                page_size,
                re_count,
                split.promoted_key,
            );

            const cell_size = internalCellSize(split.promoted_key);
            const free = internalFreeSpace(re_frame.data, page_size, re_count);

            if (free >= cell_size + CELL_PTR_SIZE) {
                updateChildPointer(
                    re_frame.data,
                    page_size,
                    re_count,
                    insert_pos,
                    split.new_page_id,
                );
                insertInternalCell(
                    re_frame.data,
                    page_size,
                    re_count,
                    insert_pos,
                    child_page_id,
                    split.promoted_key,
                ) catch {
                    self.pool.unpinPage(page_id, false);
                    return BTreeError.PageCorrupt;
                };
                self.pool.unpinPage(page_id, true);
                return .{ .split = null };
            }

            // Need to split internal node. splitInternal reads cells from a
            // snapshot of the page, so the child pointer at insert_pos must be
            // repointed to the new right-hand child before snapshotting —
            // otherwise the new page ends up unreferenced and its keys are lost.
            updateChildPointer(re_frame.data, page_size, re_count, insert_pos, split.new_page_id);
            return .{ .split = try self.splitInternal(
                re_frame,
                page_id,
                insert_pos,
                child_page_id,
                split.promoted_key,
            ) };
        }

        return .{ .split = null };
    }

    // ── Delete ──────────────────────────

    /// Delete a key. Returns error.KeyNotFound if key does not exist.
    /// Performs leaf and internal node merging/redistribution on underflow.
    pub fn delete(self: *BTree, key: []const u8) anyerror!void {
        _ = try self.deleteFromNode(self.root_page_id, 0, key);
        while (try self.shrinkRoot()) {}
    }

    /// Remove a level from the tree when its root has a single child: the contents of the child
    /// move into the root page. Returns whether there was a level to remove.
    fn shrinkRoot(self: *BTree) !bool {
        const root_id = self.root_page_id;
        const child_id = blk: {
            const root_frame = try self.pool.fetchPage(root_id);
            defer self.pool.unpinPage(root_id, false);
            const header = try PageHeader.deserialize(root_frame.data[0..PAGE_HEADER_SIZE]);
            if (header.page_type != .internal) return false;
            if (header.cell_count > 0) return false;
            break :blk getRightChild(root_frame.data);
        };
        if (child_id == 0) return false;

        {
            const child_frame = try self.pool.fetchPage(child_id);
            defer self.pool.unpinPage(child_id, false);
            const root_frame = try self.pool.fetchPage(root_id);
            defer self.pool.unpinPage(root_id, true);
            copyNode(root_frame.data, root_id, child_frame.data);
        }
        try self.pool.freePage(child_id);
        return true;
    }

    const DeleteResult = struct {
        underflow: bool,
    };

    fn deleteFromNode(
        self: *BTree,
        page_id: u32,
        depth: u32,
        key: []const u8,
    ) anyerror!DeleteResult {
        if (depth >= DEPTH_MAX) return BTreeError.PageCorrupt;
        const frame = try self.pool.fetchPage(page_id);
        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

        switch (header.page_type) {
            .leaf => {
                const pos = leafSearchPosition(
                    frame.data,
                    self.pager.page_size,
                    header.cell_count,
                    key,
                );
                if (!pos.found) {
                    self.pool.unpinPage(page_id, false);
                    return BTreeError.KeyNotFound;
                }
                // Free overflow chain if the cell has one
                const cell = readLeafCell(frame.data, self.pager.page_size, pos.index);
                const overflow_page = getOverflowPageId(cell.value);
                if (overflow_page != 0) {
                    // Must unpin before freeing overflow pages to avoid deadlock
                    self.pool.unpinPage(page_id, false);
                    try overflow_mod.freeOverflowChain(self.pool, overflow_page);
                    // Re-fetch page after overflow free
                    const re_frame = try self.pool.fetchPage(page_id);
                    const re_header = try PageHeader.deserialize(
                        re_frame.data[0..PAGE_HEADER_SIZE],
                    );
                    deleteLeafCell(
                        re_frame.data,
                        self.pager.page_size,
                        re_header.cell_count,
                        pos.index,
                    );
                    const new_count = re_header.cell_count - 1;
                    const underflow = isLeafUnderflow(
                        re_frame.data,
                        self.pager.page_size,
                        new_count,
                    );
                    self.pool.unpinPage(page_id, true);
                    return .{ .underflow = underflow };
                }
                deleteLeafCell(frame.data, self.pager.page_size, header.cell_count, pos.index);
                const new_count = header.cell_count - 1;
                const underflow = isLeafUnderflow(frame.data, self.pager.page_size, new_count);
                self.pool.unpinPage(page_id, true);
                return .{ .underflow = underflow };
            },
            .internal => {
                return self.deleteFromInternal(frame, page_id, depth, key);
            },
            else => {
                self.pool.unpinPage(page_id, false);
                return BTreeError.InvalidNodeType;
            },
        }
    }

    fn deleteFromInternal(
        self: *BTree,
        frame: *BufferFrame,
        page_id: u32,
        depth: u32,
        key: []const u8,
    ) anyerror!DeleteResult {
        const page_size = self.pager.page_size;
        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
        const cell_count = header.cell_count;

        // Find which child to descend into and remember the child index
        const child_info = findChildWithIndex(frame.data, page_size, cell_count, key);
        self.pool.unpinPage(page_id, false);

        // Recurse into child
        const child_result = try self.deleteFromNode(child_info.child_page_id, depth + 1, key);

        if (!child_result.underflow) {
            return .{ .underflow = false };
        }

        // Child is underflowing — try to fix it
        try self.handleChildUnderflow(page_id, child_info.child_page_id, child_info.child_index);

        // Re-check if this internal node itself is underflowing
        const re_frame = try self.pool.fetchPage(page_id);
        const re_header = try PageHeader.deserialize(re_frame.data[0..PAGE_HEADER_SIZE]);
        const internal_underflow = isInternalUnderflow(
            re_frame.data,
            page_size,
            re_header.cell_count,
        );
        self.pool.unpinPage(page_id, false);

        return .{ .underflow = internal_underflow };
    }

    /// Information about which child was found during internal node traversal.
    const ChildInfo = struct {
        child_page_id: u32,
        /// Index into the internal node's children (0..cell_count for left children, cell_count for
        /// right_child)
        child_index: u16,
    };

    /// Check if a leaf node is underflowing (less than 1/4 of usable space is used).
    /// Root leaves never underflow (nothing to merge with at root level).
    fn isLeafUnderflow(data: []const u8, page_size: u32, cell_count: u16) bool {
        if (cell_count == 0) return true;
        const usable = page_size - PAGE_HEADER_SIZE - LEAF_HEADER_SIZE;
        const free = leafFreeSpace(data, page_size, cell_count);
        // Underflow if more than 3/4 of the usable space is free
        return free > (usable * 3) / 4;
    }

    /// Check if an internal node is underflowing.
    fn isInternalUnderflow(data: []const u8, page_size: u32, cell_count: u16) bool {
        if (cell_count == 0) return true;
        const usable = page_size - PAGE_HEADER_SIZE - INTERNAL_HEADER_SIZE;
        const free = internalFreeSpace(data, page_size, cell_count);
        return free > (usable * 3) / 4;
    }

    /// Handle underflow in a child of an internal node.
    /// `parent_page_id` is the internal node, `child_page_id` is the underflowing child,
    /// `child_index` is the child's position (0..cell_count = left children, cell_count =
    /// right_child).
    fn handleChildUnderflow(
        self: *BTree,
        parent_page_id: u32,
        child_page_id: u32,
        child_index: u16,
    ) anyerror!void {
        const page_size = self.pager.page_size;

        // Re-fetch parent to get current state
        const parent_frame = try self.pool.fetchPage(parent_page_id);
        const parent_header = try PageHeader.deserialize(parent_frame.data[0..PAGE_HEADER_SIZE]);
        const parent_count = parent_header.cell_count;

        if (parent_count == 0) {
            // Only right_child remains — nothing to merge/redistribute
            self.pool.unpinPage(parent_page_id, false);
            return;
        }

        // Determine the child's page type
        const child_frame = try self.pool.fetchPage(child_page_id);
        const child_header = try PageHeader.deserialize(child_frame.data[0..PAGE_HEADER_SIZE]);
        const child_type = child_header.page_type;
        self.pool.unpinPage(child_page_id, false);

        // Find left and right siblings
        var left_sibling_id: u32 = 0;
        var right_sibling_id: u32 = 0;
        var separator_index: u16 = 0; // index of the separator key in parent

        if (child_index > 0) {
            // There is a left sibling
            separator_index = child_index - 1;
            if (child_index - 1 == 0 and child_index > 1) {
                const cell_data = readInternalCell(parent_frame.data, page_size, child_index - 2);
                _ = cell_data;
            }
            // Get left sibling page ID
            if (child_index == 1) {
                const cell0 = readInternalCell(parent_frame.data, page_size, 0);
                left_sibling_id = cell0.left_child;
            } else {
                // child_index-1 is the separator, child at child_index-1's left_child is the left
                // sibling
                // Actually: in our internal node layout, cell[i].left_child is the child to the
                // left of key[i].
                // If child_index == i, the child is cell[i].left_child.
                // The left sibling would be at child_index-1.
                // For child_index == parent_count (right_child), left sibling is
                // cell[parent_count-1].left_child... no.

                // Let me think about this more carefully:
                // Internal node children: cell[0].left_child, cell[1].left_child, ...,
                // cell[n-1].left_child, right_child
                // These are n+1 children for n keys.
                // child_index 0 → cell[0].left_child
                // child_index 1 → cell[1].left_child
                // child_index i → cell[i].left_child (for i < n)
                // child_index n → right_child
                //
                // Left sibling of child_index i:
                //   i == 0 → no left sibling
                //   i == 1 → cell[0].left_child
                //   i > 1  → child at index i-1 → cell[i-1].left_child
                //   i == n → child at index n-1 → cell[n-1].left_child... wait, wrong.
                //
                // Let me reconsider. The child at position `child_index` is:
                //   getChildAtIndex(data, page_size, cell_count, child_index)
                // The separator between child i and child i+1 is key[i].

                left_sibling_id = getChildAtIndex(
                    parent_frame.data,
                    page_size,
                    parent_count,
                    child_index - 1,
                );
            }
            separator_index = child_index - 1;
        }
        if (child_index < parent_count) {
            // There is a right sibling
            right_sibling_id = getChildAtIndex(
                parent_frame.data,
                page_size,
                parent_count,
                child_index + 1,
            );
        }

        self.pool.unpinPage(parent_page_id, false);

        if (child_type == .leaf) {
            // Try right sibling first, then left
            if (right_sibling_id != 0) {
                // child is left, sibling is right: the separator is at child_index
                return self.mergeOrRedistributeLeaves(
                    parent_page_id,
                    child_page_id,
                    right_sibling_id,
                    child_index,
                );
            }
            if (left_sibling_id != 0) {
                return self.mergeOrRedistributeLeaves(
                    parent_page_id,
                    left_sibling_id,
                    child_page_id,
                    separator_index,
                );
            }
        } else if (child_type == .internal) {
            if (right_sibling_id != 0) {
                const merged = try self.tryMergeOrRedistributeInternal(
                    parent_page_id,
                    child_page_id,
                    right_sibling_id,
                    child_index,
                    true,
                );
                if (merged) return;
            }
            if (left_sibling_id != 0) {
                _ = try self.tryMergeOrRedistributeInternal(
                    parent_page_id,
                    left_sibling_id,
                    child_page_id,
                    separator_index,
                    false,
                );
            }
        }
    }

    /// Get the child page ID at a given index (0..cell_count = cell[i].left_child, cell_count =
    /// right_child).
    fn getChildAtIndex(data: []const u8, page_size: u32, cell_count: u16, index: u16) u32 {
        if (index == cell_count) {
            return getRightChild(data);
        }
        const cell = readInternalCell(data, page_size, index);
        return cell.left_child;
    }

    /// Merge two adjacent leaf pages, or divide their cells evenly if one page cannot hold them.
    /// `sep_index` is the index of the separator key between them in the parent.
    fn mergeOrRedistributeLeaves(
        self: *BTree,
        parent_page_id: u32,
        left_id: u32,
        right_id: u32,
        sep_index: u16,
    ) anyerror!void {
        const page_size = self.pager.page_size;
        const allocator = self.pager.allocator;

        // The cells are written back to the pages they come from, so read them from copies.
        const saved = try allocator.alloc(u8, 2 * page_size);
        defer allocator.free(saved);
        const saved_left = saved[0..page_size];
        const saved_right = saved[page_size..];
        const left_count = try self.savePage(left_id, saved_left);
        const right_count = try self.savePage(right_id, saved_right);

        const cells = try allocator.alloc(CellRef, @as(u32, left_count) + right_count);
        defer allocator.free(cells);
        readLeafCells(saved_left, page_size, cells[0..left_count]);
        readLeafCells(saved_right, page_size, cells[left_count..]);

        const siblings: LeafSiblings = .{
            .prev = getPrevLeaf(saved_left),
            .next = getNextLeaf(saved_right),
        };
        if (leafCellsSize(cells) <= page_size - leafContentStart()) {
            try self.mergeLeaves(parent_page_id, left_id, right_id, sep_index, cells, siblings);
        } else {
            try self.redistributeLeaves(
                parent_page_id,
                left_id,
                right_id,
                sep_index,
                cells,
                siblings,
            );
        }
    }

    /// Copy a page into `buf` and return its cell count.
    fn savePage(self: *BTree, page_id: u32, buf: []u8) !u16 {
        const frame = try self.pool.fetchPage(page_id);
        defer self.pool.unpinPage(page_id, false);
        @memcpy(buf, frame.data[0..self.pager.page_size]);
        const header = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
        return header.cell_count;
    }

    /// Write `cells`, the ones of both leaves, to the left leaf, free the right one and remove
    /// the separator from the parent.
    fn mergeLeaves(
        self: *BTree,
        parent_page_id: u32,
        left_id: u32,
        right_id: u32,
        sep_index: u16,
        cells: []const CellRef,
        siblings: LeafSiblings,
    ) anyerror!void {
        const page_size = self.pager.page_size;
        {
            const left_frame = try self.pool.fetchPage(left_id);
            defer self.pool.unpinPage(left_id, true);
            writeLeafPage(left_frame.data, page_size, left_id, cells, siblings);
        }

        if (siblings.next != 0) {
            const next_frame = try self.pool.fetchPage(siblings.next);
            defer self.pool.unpinPage(siblings.next, true);
            setPrevLeaf(next_frame.data, left_id);
        }

        try self.pool.freePage(right_id);

        const parent_frame = try self.pool.fetchPage(parent_page_id);
        defer self.pool.unpinPage(parent_page_id, true);
        const parent_header = try PageHeader.deserialize(parent_frame.data[0..PAGE_HEADER_SIZE]);

        // The child to the right of the separator is gone: left_id takes over its position.
        deleteInternalCell(parent_frame.data, page_size, parent_header.cell_count, sep_index);
        const new_count = parent_header.cell_count - 1;
        updateChildPointer(parent_frame.data, page_size, new_count, sep_index, left_id);
    }

    /// Divide `cells`, the ones of both leaves, evenly between the two and update the separator
    /// in the parent. Changes nothing if the parent has no room for the new separator: the
    /// leaves are correct as they are, only unbalanced.
    fn redistributeLeaves(
        self: *BTree,
        parent_page_id: u32,
        left_id: u32,
        right_id: u32,
        sep_index: u16,
        cells: []const CellRef,
        siblings: LeafSiblings,
    ) anyerror!void {
        const page_size = self.pager.page_size;
        const split_point = leafSplitPoint(cells);

        const left_frame = try self.pool.fetchPage(left_id);
        defer self.pool.unpinPage(left_id, true);
        const right_frame = try self.pool.fetchPage(right_id);
        defer self.pool.unpinPage(right_id, true);
        const separator = cells[split_point].key;
        if (!try self.replaceSeparator(parent_page_id, sep_index, separator)) return;

        writeLeafPage(left_frame.data, page_size, left_id, cells[0..split_point], .{
            .prev = siblings.prev,
            .next = right_id,
        });
        writeLeafPage(right_frame.data, page_size, right_id, cells[split_point..], .{
            .prev = left_id,
            .next = siblings.next,
        });
    }

    /// Replace the key at `index` of an internal node. The key can be longer than the old one,
    /// and deleted cells leave holes, so the page is written anew.
    /// Returns false, without a change, if the key does not fit.
    fn replaceSeparator(self: *BTree, page_id: u32, index: u16, key: []const u8) !bool {
        const page_size = self.pager.page_size;
        const allocator = self.pager.allocator;

        const saved = try allocator.alloc(u8, page_size);
        defer allocator.free(saved);
        const cell_count = try self.savePage(page_id, saved);
        assert(index < cell_count);

        const cells = try allocator.alloc(InternalCellRef, cell_count);
        defer allocator.free(cells);
        readInternalCells(saved, page_size, cells);
        cells[index].key = key;
        if (internalCellsSize(cells) > page_size - internalContentStart()) return false;

        const frame = try self.pool.fetchPage(page_id);
        defer self.pool.unpinPage(page_id, true);
        writeInternalPage(frame.data, page_size, page_id, cells, getRightChild(saved));
        return true;
    }

    /// Try to merge or redistribute two adjacent internal nodes.
    fn tryMergeOrRedistributeInternal(
        self: *BTree,
        parent_page_id: u32,
        left_id: u32,
        right_id: u32,
        sep_index: u16,
        child_is_left: bool,
    ) anyerror!bool {
        _ = child_is_left;
        const page_size = self.pager.page_size;

        var is_merging = false; // `mergeInternal` unpins both pages.
        const left_frame = try self.pool.fetchPage(left_id);
        errdefer if (!is_merging) self.pool.unpinPage(left_id, false);
        const left_header = try PageHeader.deserialize(left_frame.data[0..PAGE_HEADER_SIZE]);
        const left_count = left_header.cell_count;

        const right_frame = try self.pool.fetchPage(right_id);
        errdefer if (!is_merging) self.pool.unpinPage(right_id, false);
        const right_header = try PageHeader.deserialize(right_frame.data[0..PAGE_HEADER_SIZE]);
        const right_count = right_header.cell_count;

        // Read separator key from parent
        const sep_key_copy = copy: {
            const parent_frame = try self.pool.fetchPage(parent_page_id);
            defer self.pool.unpinPage(parent_page_id, false);
            const sep_cell = readInternalCell(parent_frame.data, page_size, sep_index);
            // We need to copy the separator key since it references parent frame data
            break :copy try self.pager.allocator.dupe(u8, sep_cell.key);
        };
        defer self.pager.allocator.free(sep_key_copy);

        // Total cells = left_count + 1 (separator) + right_count
        const total: u32 = @as(u32, left_count) + 1 + @as(u32, right_count);

        // Check if they fit in one page
        // We need to calculate total space needed
        var total_size: u32 = 0;
        for (0..left_count) |i| {
            const cell = readInternalCell(left_frame.data, page_size, @intCast(i));
            total_size += internalCellSize(cell.key) + CELL_PTR_SIZE;
        }
        total_size += internalCellSize(sep_key_copy) + CELL_PTR_SIZE;
        for (0..right_count) |i| {
            const cell = readInternalCell(right_frame.data, page_size, @intCast(i));
            total_size += internalCellSize(cell.key) + CELL_PTR_SIZE;
        }

        const usable = page_size - PAGE_HEADER_SIZE - INTERNAL_HEADER_SIZE;

        if (total_size <= usable) {
            // Can merge
            is_merging = true;
            try self.mergeInternal(
                left_frame,
                right_frame,
                left_id,
                right_id,
                left_count,
                right_count,
                parent_page_id,
                sep_index,
                sep_key_copy,
            );
            return true;
        }

        // Cannot merge — redistribute
        self.pool.unpinPage(left_id, false);
        self.pool.unpinPage(right_id, false);

        // For simplicity, skip redistribution of internal nodes in this first implementation.
        // Internal node underflow from redistribution is rare in practice.
        _ = total;
        return false;
    }

    /// Merge right internal node into left internal node with separator from parent.
    fn mergeInternal(
        self: *BTree,
        left_frame: *BufferFrame,
        right_frame: *BufferFrame,
        left_id: u32,
        right_id: u32,
        left_count: u16,
        right_count: u16,
        parent_page_id: u32,
        sep_index: u16,
        sep_key: []const u8,
    ) anyerror!void {
        const page_size = self.pager.page_size;
        var is_pinned = true;
        errdefer if (is_pinned) {
            self.pool.unpinPage(left_id, false);
            self.pool.unpinPage(right_id, false);
        };

        // Save both frames' data since cells reference frame data
        const saved_left = try self.pager.allocator.alloc(u8, page_size);
        defer self.pager.allocator.free(saved_left);
        @memcpy(saved_left, left_frame.data[0..page_size]);

        const saved_right = try self.pager.allocator.alloc(u8, page_size);
        defer self.pager.allocator.free(saved_right);
        @memcpy(saved_right, right_frame.data[0..page_size]);

        // Collect all cells: left cells + separator (with left's right_child as left_child) + right
        // cells
        const total: u32 = @as(u32, left_count) + 1 + @as(u32, right_count);
        var cells = try self.pager.allocator.alloc(InternalCellRef, total);
        defer self.pager.allocator.free(cells);

        for (0..left_count) |i| {
            const cell = readInternalCell(saved_left, page_size, @intCast(i));
            cells[i] = .{ .left_child = cell.left_child, .key = cell.key };
        }

        // Separator key: its left_child is the old left node's right_child
        const left_right_child = getRightChild(saved_left);
        cells[left_count] = .{ .left_child = left_right_child, .key = sep_key };

        for (0..right_count) |i| {
            const cell = readInternalCell(saved_right, page_size, @intCast(i));
            cells[left_count + 1 + i] = .{ .left_child = cell.left_child, .key = cell.key };
        }

        // The merged node's right_child is the right node's right_child
        const new_right_child = getRightChild(saved_right);

        // Reinitialize left page and write all cells
        initInternalPage(left_frame.data, page_size, left_id);
        for (0..total) |i| {
            insertInternalCell(
                left_frame.data,
                page_size,
                @intCast(i),
                @intCast(i),
                cells[i].left_child,
                cells[i].key,
            ) catch return BTreeError.MergeError;
        }
        setRightChild(left_frame.data, new_right_child);

        is_pinned = false;
        self.pool.unpinPage(left_id, true);
        self.pool.unpinPage(right_id, false);

        // Free the right page
        try self.pool.freePage(right_id);

        // Remove separator from parent
        const parent_frame = try self.pool.fetchPage(parent_page_id);
        const parent_header = try PageHeader.deserialize(parent_frame.data[0..PAGE_HEADER_SIZE]);

        deleteInternalCell(parent_frame.data, page_size, parent_header.cell_count, sep_index);

        // Update child pointer: after removing separator, left_id should be in the right place
        const new_parent_count = parent_header.cell_count - 1;
        if (sep_index < new_parent_count) {
            const ptr_off = internalCellPtrOffset(sep_index);
            const cell_off = readCellPtr(parent_frame.data, ptr_off);
            std.mem.writeInt(u32, parent_frame.data[cell_off..][0..4], left_id, .little);
        } else {
            setRightChild(parent_frame.data, left_id);
        }

        self.pool.unpinPage(parent_page_id, true);
    }

    // ── Split Operations ───────────────────────

    /// Insert a cell into a leaf that has no room for it behind its other cells. Returns the new
    /// right-hand page, or null if the cell fits after all, into the space of deleted cells.
    /// Unpins `frame`.
    fn splitLeaf(
        self: *BTree,
        frame: *BufferFrame,
        page_id: u32,
        insert_pos: u16,
        key: []const u8,
        value: []const u8,
    ) InsertError!?SplitInfo {
        defer self.pool.unpinPage(page_id, true);
        const page_size = self.pager.page_size;
        const allocator = self.pager.allocator;

        // The cells are written back to the page they come from, so read them from a copy.
        const saved = try allocator.alloc(u8, page_size);
        defer allocator.free(saved);
        const old_count = try self.savePage(page_id, saved);
        assert(insert_pos <= old_count);

        const cells = try allocator.alloc(CellRef, @as(u32, old_count) + 1);
        defer allocator.free(cells);
        readLeafCells(saved, page_size, cells[0..old_count]);
        @memmove(cells[insert_pos + 1 ..], cells[insert_pos..old_count]);
        cells[insert_pos] = .{ .key = key, .value = value };

        const siblings: LeafSiblings = .{ .prev = getPrevLeaf(saved), .next = getNextLeaf(saved) };
        if (leafCellsSize(cells) <= page_size - leafContentStart()) {
            writeLeafPage(frame.data, page_size, page_id, cells, siblings);
            return null;
        }

        const split_point = leafSplitPoint(cells);
        // The promoted key is the first key of the new (right) page.
        const promoted_key = try allocator.dupe(u8, cells[split_point].key);
        errdefer allocator.free(promoted_key);

        const new_page_id = try self.pool.allocPage();
        const new_frame = try self.pool.fetchNewPage(new_page_id);
        defer self.pool.unpinPage(new_page_id, true);

        // If there was a next leaf, update its prev pointer
        if (siblings.next != 0) {
            const next_frame = try self.pool.fetchPage(siblings.next);
            defer self.pool.unpinPage(siblings.next, true);
            setPrevLeaf(next_frame.data, new_page_id);
        }

        // prev <-> old page <-> new page <-> next
        writeLeafPage(frame.data, page_size, page_id, cells[0..split_point], .{
            .prev = siblings.prev,
            .next = new_page_id,
        });
        writeLeafPage(new_frame.data, page_size, new_page_id, cells[split_point..], .{
            .prev = page_id,
            .next = siblings.next,
        });
        return .{ .promoted_key = promoted_key, .new_page_id = new_page_id };
    }

    /// Insert a cell into an internal node that has no room for it behind its other cells.
    /// The child to the right of `key` is already in place. Returns the new right-hand page, or
    /// null if the cell fits after all, into the space of deleted cells. Unpins `frame`.
    fn splitInternal(
        self: *BTree,
        frame: *BufferFrame,
        page_id: u32,
        insert_pos: u16,
        left_child: u32,
        key: []const u8,
    ) InsertError!?SplitInfo {
        defer self.pool.unpinPage(page_id, true);
        const page_size = self.pager.page_size;
        const allocator = self.pager.allocator;

        // The cells are written back to the page they come from, so read them from a copy.
        const saved = try allocator.alloc(u8, page_size);
        defer allocator.free(saved);
        const old_count = try self.savePage(page_id, saved);
        assert(insert_pos <= old_count);

        const cells = try allocator.alloc(InternalCellRef, @as(u32, old_count) + 1);
        defer allocator.free(cells);
        readInternalCells(saved, page_size, cells[0..old_count]);
        @memmove(cells[insert_pos + 1 ..], cells[insert_pos..old_count]);
        cells[insert_pos] = .{ .left_child = left_child, .key = key };

        const right_child = getRightChild(saved);
        if (internalCellsSize(cells) <= page_size - internalContentStart()) {
            writeInternalPage(frame.data, page_size, page_id, cells, right_child);
            return null;
        }

        // The cell in the middle moves up: its key separates the two pages.
        const split_point = internalSplitPoint(cells);
        const middle = cells[split_point];
        const promoted_key = try allocator.dupe(u8, middle.key);
        errdefer allocator.free(promoted_key);

        const new_page_id = try self.pool.allocPage();
        const new_frame = try self.pool.fetchNewPage(new_page_id);
        defer self.pool.unpinPage(new_page_id, true);

        const left_cells = cells[0..split_point];
        const right_cells = cells[split_point + 1 ..];
        writeInternalPage(frame.data, page_size, page_id, left_cells, middle.left_child);
        writeInternalPage(new_frame.data, page_size, new_page_id, right_cells, right_child);
        return .{ .promoted_key = promoted_key, .new_page_id = new_page_id };
    }
};

// ── Range Scan Cursor ────────────────────────

/// A cursor for iterating over B+Tree entries in key order.
/// Supports forward and backward traversal using the leaf sibling chain.
///
/// Usage:
///   var cursor = try Cursor.init(allocator, &tree);
///   defer cursor.deinit();
///   try cursor.seekFirst();
///   while (try cursor.next()) |entry| {
///       // use entry.key, entry.value
///       allocator.free(entry.key);
///       allocator.free(entry.value);
///   }
pub const Cursor = struct {
    tree: *BTree,
    allocator: std.mem.Allocator,
    /// Current leaf page ID (0 = invalid/exhausted).
    page_id: u32 = 0,
    /// Current cell index within the leaf page.
    cell_index: u16 = 0,
    /// Number of cells in the current leaf page.
    cell_count: u16 = 0,
    /// Whether the cursor has been positioned.
    valid: bool = false,
    /// How many leaves the cursor has moved to the right since it was positioned, less those to
    /// the left. More than the file has pages means that the leaves of a damaged tree form a ring.
    leaf_offset: i64 = 0,

    pub const Entry = struct {
        key: []u8,
        value: []u8,
    };

    pub fn init(allocator: std.mem.Allocator, tree: *BTree) Cursor {
        return .{
            .tree = tree,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Cursor) void {
        _ = self;
    }

    /// Position the cursor at the first (smallest) key in the tree.
    pub fn seekFirst(self: *Cursor) !void {
        var page_id = self.tree.root_page_id;

        self.leaf_offset = 0;
        for (0..DEPTH_MAX) |_| {
            const frame = try self.tree.pool.fetchPage(page_id);
            defer self.tree.pool.unpinPage(frame.page_id, false);
            const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

            if (header.page_type == .leaf) {
                return self.moveForward(page_id, 0);
            } else if (header.page_type == .internal) {
                if (header.cell_count == 0) {
                    // Only right_child
                    page_id = getRightChild(frame.data);
                } else {
                    // Go to leftmost child
                    const cell = readInternalCell(frame.data, self.tree.pager.page_size, 0);
                    page_id = cell.left_child;
                }
            } else {
                return BTreeError.InvalidNodeType;
            }
        }
        return BTreeError.PageCorrupt;
    }

    /// Position the cursor at the last (largest) key in the tree.
    pub fn seekLast(self: *Cursor) !void {
        var page_id = self.tree.root_page_id;

        self.leaf_offset = 0;
        for (0..DEPTH_MAX) |_| {
            const frame = try self.tree.pool.fetchPage(page_id);
            defer self.tree.pool.unpinPage(frame.page_id, false);
            const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

            if (header.page_type == .leaf) {
                return self.moveBackward(page_id);
            } else if (header.page_type == .internal) {
                // Always go to rightmost child
                page_id = getRightChild(frame.data);
            } else {
                return BTreeError.InvalidNodeType;
            }
        }
        return BTreeError.PageCorrupt;
    }

    /// Position the cursor at the first key >= the given key.
    /// If no such key exists, the cursor is invalidated.
    pub fn seek(self: *Cursor, key: []const u8) !void {
        var page_id = self.tree.root_page_id;
        const page_size = self.tree.pager.page_size;

        self.leaf_offset = 0;
        for (0..DEPTH_MAX) |_| {
            const frame = try self.tree.pool.fetchPage(page_id);
            defer self.tree.pool.unpinPage(frame.page_id, false);
            const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

            if (header.page_type == .leaf) {
                const pos = leafSearchPosition(frame.data, page_size, header.cell_count, key);
                return self.moveForward(page_id, pos.index);
            } else if (header.page_type == .internal) {
                page_id = findChildInInternal(frame.data, page_size, header.cell_count, key);
            } else {
                return BTreeError.InvalidNodeType;
            }
        }
        return BTreeError.PageCorrupt;
    }

    /// Return the current entry and advance the cursor forward.
    /// Returns null when the cursor is exhausted.
    /// Caller owns the returned key and value slices and must free them.
    pub fn next(self: *Cursor) !?Entry {
        if (!self.valid) return null;

        const page_size = self.tree.pager.page_size;

        // Read current entry
        const frame = try self.tree.pool.fetchPage(self.page_id);
        defer self.tree.pool.unpinPage(frame.page_id, false);

        const entry = try self.copyEntry(frame, page_size);
        errdefer self.freeEntry(entry);

        self.cell_index += 1;
        if (self.cell_index >= self.cell_count) {
            try self.countLeaf(1);
            try self.moveForward(getNextLeaf(frame.data), 0);
        }
        return entry;
    }

    /// Return the current entry and move the cursor backward.
    /// Returns null when the cursor is exhausted.
    /// Caller owns the returned key and value slices and must free them.
    pub fn prev(self: *Cursor) !?Entry {
        if (!self.valid) return null;

        const page_size = self.tree.pager.page_size;

        // Read current entry
        const frame = try self.tree.pool.fetchPage(self.page_id);
        defer self.tree.pool.unpinPage(frame.page_id, false);

        const entry = try self.copyEntry(frame, page_size);
        errdefer self.freeEntry(entry);

        if (self.cell_index > 0) {
            self.cell_index -= 1;
        } else {
            try self.countLeaf(-1);
            try self.moveBackward(getPrevLeaf(frame.data));
        }
        return entry;
    }

    /// Peek at the current entry without advancing.
    /// Returns null when the cursor is invalid.
    /// Caller owns the returned key and value slices and must free them.
    pub fn current(self: *Cursor) !?Entry {
        if (!self.valid) return null;

        const page_size = self.tree.pager.page_size;

        const frame = try self.tree.pool.fetchPage(self.page_id);
        defer self.tree.pool.unpinPage(frame.page_id, false);
        return try self.copyEntry(frame, page_size);
    }

    /// Copy the entry under the cursor out of its page. Handles overflow values transparently.
    fn copyEntry(self: *Cursor, frame: *const BufferFrame, page_size: u32) !Entry {
        const cell = readLeafCell(frame.data, page_size, self.cell_index);
        const key = try self.allocator.dupe(u8, cell.key);
        errdefer self.allocator.free(key);
        const value = try decodeValue(self.allocator, self.tree.pool, page_size, cell.value);
        return .{ .key = key, .value = value };
    }

    fn freeEntry(self: *Cursor, entry: Entry) void {
        self.allocator.free(entry.key);
        self.allocator.free(entry.value);
    }

    /// Stand on the cell at `first_index` of leaf `first_page`, or on the next one in key order.
    /// Leaves can be empty: a delete leaves one behind when it has no sibling to merge with.
    fn moveForward(self: *Cursor, first_page: u32, first_index: u16) !void {
        var page_id = first_page;
        var cell_index = first_index;
        while (page_id != 0) {
            const frame = try self.tree.pool.fetchPage(page_id);
            defer self.tree.pool.unpinPage(frame.page_id, false);
            const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
            if (header.page_type != .leaf) return BTreeError.InvalidNodeType;

            if (cell_index < header.cell_count) {
                self.page_id = page_id;
                self.cell_index = cell_index;
                self.cell_count = header.cell_count;
                self.valid = true;
                return;
            }
            page_id = getNextLeaf(frame.data);
            cell_index = 0;
            try self.countLeaf(1);
        }
        self.valid = false;
    }

    /// Stand on the last cell of leaf `last_page`, or on the one before it in key order.
    fn moveBackward(self: *Cursor, last_page: u32) !void {
        var page_id = last_page;
        while (page_id != 0) {
            const frame = try self.tree.pool.fetchPage(page_id);
            defer self.tree.pool.unpinPage(frame.page_id, false);
            const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
            if (header.page_type != .leaf) return BTreeError.InvalidNodeType;

            if (header.cell_count > 0) {
                self.page_id = page_id;
                self.cell_index = header.cell_count - 1;
                self.cell_count = header.cell_count;
                self.valid = true;
                return;
            }
            page_id = getPrevLeaf(frame.data);
            try self.countLeaf(-1);
        }
        self.valid = false;
    }

    fn countLeaf(self: *Cursor, step: i2) !void {
        self.leaf_offset += step;
        if (@abs(self.leaf_offset) <= self.tree.pager.page_count) return;
        self.valid = false;
        return BTreeError.PageCorrupt;
    }
};

// ── Result Types ─────────────────────────

const SplitInfo = struct {
    promoted_key: []const u8,
    new_page_id: u32,
};

const InsertResult = struct {
    split: ?SplitInfo,
};

const CellRef = struct {
    key: []const u8,
    value: []const u8,
};

/// The leaves next to a leaf in key order (0 = none).
const LeafSiblings = struct {
    prev: u32,
    next: u32,
};

const InternalCellRef = struct {
    left_child: u32,
    key: []const u8,
};

const SearchResult = struct {
    index: u16,
    found: bool,
};

// ── Page Initialization ───────────────────────

/// Initialize a page buffer as an empty leaf node.
pub fn initLeafPage(data: []u8, page_size: u32, page_id: u32) void {
    @memset(data[0..page_size], 0);
    const header = PageHeader{
        .page_type = .leaf,
        .page_id = page_id,
        .cell_count = 0,
        .free_offset = 0,
    };
    header.serialize(data[0..PAGE_HEADER_SIZE]);
    // prev_leaf = 0, next_leaf = 0 (already zeroed)
}

/// Initialize a page buffer as an empty internal node.
pub fn initInternalPage(data: []u8, page_size: u32, page_id: u32) void {
    @memset(data[0..page_size], 0);
    const header = PageHeader{
        .page_type = .internal,
        .page_id = page_id,
        .cell_count = 0,
        .free_offset = 0,
    };
    header.serialize(data[0..PAGE_HEADER_SIZE]);
    // right_child = 0 (already zeroed)
}

/// Copy the contents of a node to another page. Its overflow chains go with it.
fn copyNode(target: []u8, target_id: u32, source: []const u8) void {
    @memcpy(target, source);
    std.mem.writeInt(u32, target[4..8], target_id, .little);
}

// ── Whole Pages ──────────────────────────

/// Read all cells of a leaf page. They point into `data`.
fn readLeafCells(data: []const u8, page_size: u32, cells: []CellRef) void {
    for (cells, 0..) |*cell, i| {
        const leaf_cell = readLeafCell(data, page_size, @intCast(i));
        cell.* = .{ .key = leaf_cell.key, .value = leaf_cell.value };
    }
}

/// Bytes that `cells` take in a leaf page, with their cell pointers.
fn leafCellsSize(cells: []const CellRef) u32 {
    var size: u32 = 0;
    for (cells) |cell| size += leafCellSize(cell.key, cell.value) + CELL_PTR_SIZE;
    return size;
}

/// Write a leaf page with exactly `cells`, which have to fit and must not point into `data`.
fn writeLeafPage(
    data: []u8,
    page_size: u32,
    page_id: u32,
    cells: []const CellRef,
    siblings: LeafSiblings,
) void {
    assert(leafCellsSize(cells) <= page_size - leafContentStart());
    initLeafPage(data, page_size, page_id);
    setPrevLeaf(data, siblings.prev);
    setNextLeaf(data, siblings.next);
    for (cells, 0..) |cell, i| {
        const index: u16 = @intCast(i);
        // SAFETY: the page was empty and has room for all cells, as asserted above.
        insertLeafCell(data, page_size, index, index, cell.key, cell.value) catch unreachable;
    }
}

/// Which cell to start the right-hand page with when `cells` are divided between two leaves,
/// so that both get about the same number of bytes.
///
/// By bytes and not by number: cells have different sizes, and one half of them can be more
/// than a page. As no cell takes over half a page (`maxKeySize`), an even split always fits.
fn leafSplitPoint(cells: []const CellRef) u32 {
    assert(cells.len >= 2);
    const total = leafCellsSize(cells);
    var left: u32 = 0;
    for (cells[0 .. cells.len - 1], 0..) |*cell, i| {
        const size = leafCellsSize(cell[0..1]);
        if (i > 0 and left + size / 2 >= total / 2) return @intCast(i);
        left += size;
    }
    return @intCast(cells.len - 1);
}

/// Read all cells of an internal page. Their keys point into `data`.
fn readInternalCells(data: []const u8, page_size: u32, cells: []InternalCellRef) void {
    for (cells, 0..) |*cell, i| {
        const internal_cell = readInternalCell(data, page_size, @intCast(i));
        cell.* = .{ .left_child = internal_cell.left_child, .key = internal_cell.key };
    }
}

/// Bytes that `cells` take in an internal page, with their cell pointers.
fn internalCellsSize(cells: []const InternalCellRef) u32 {
    var size: u32 = 0;
    for (cells) |cell| size += internalCellSize(cell.key) + CELL_PTR_SIZE;
    return size;
}

/// Write an internal page with exactly `cells`, which have to fit and must not point into
/// `data`.
fn writeInternalPage(
    data: []u8,
    page_size: u32,
    page_id: u32,
    cells: []const InternalCellRef,
    right_child: u32,
) void {
    assert(internalCellsSize(cells) <= page_size - internalContentStart());
    initInternalPage(data, page_size, page_id);
    setRightChild(data, right_child);
    for (cells, 0..) |cell, i| {
        const index: u16 = @intCast(i);
        // SAFETY: the page was empty and has room for all cells, as asserted above.
        insertInternalCell(data, page_size, index, index, cell.left_child, cell.key) catch
            unreachable;
    }
}

/// Which cell to move up when `cells` are divided between two internal pages, so that both get
/// about the same number of bytes. See `leafSplitPoint`.
///
/// Two cells do not fit into one page if one has a key from v1.0.x, which had no `maxKeySize`.
/// Then one of the pages gets no cell and has only its right child.
fn internalSplitPoint(cells: []const InternalCellRef) u32 {
    assert(cells.len >= 2);
    const total = internalCellsSize(cells);
    var left: u32 = 0;
    for (cells[0 .. cells.len - 2], 0..) |*cell, i| {
        const size = internalCellsSize(cell[0..1]);
        if (i > 0 and left + size / 2 >= total / 2) return @intCast(i);
        left += size;
    }
    return @intCast(cells.len - 2);
}

// ── Leaf Page Operations ───────────────────────

/// Content area start offset for leaf pages.
fn leafContentStart() u16 {
    return PAGE_HEADER_SIZE + LEAF_HEADER_SIZE;
}

/// Get the offset where cell pointers begin for a leaf page.
fn leafCellPtrOffset(index: u16) u16 {
    return leafContentStart() + index * CELL_PTR_SIZE;
}

/// Get the cell data offset from a cell pointer.
fn readCellPtr(data: []const u8, ptr_offset: u16) u16 {
    return std.mem.readInt(u16, data[ptr_offset..][0..2], .little);
}

/// Write a cell pointer.
fn writeCellPtr(data: []u8, ptr_offset: u16, cell_offset: u16) void {
    std.mem.writeInt(u16, data[ptr_offset..][0..2], cell_offset, .little);
}

/// Calculate the size of a leaf cell (without cell pointer).
fn leafCellSize(key: []const u8, value: []const u8) u16 {
    const key_len_size: u16 = @intCast(varint.encodedLen(key.len));
    const val_len_size: u16 = @intCast(varint.encodedLen(value.len));
    return key_len_size + @as(u16, @intCast(key.len)) + val_len_size + @as(
        u16,
        @intCast(value.len),
    );
}

/// Calculate free space in a leaf page.
pub fn leafFreeSpace(data: []const u8, page_size: u32, cell_count: u16) u16 {
    const ptrs_end = leafCellPtrOffset(cell_count);
    const cells_start = if (cell_count == 0) @as(u16, @intCast(page_size)) else lowestCellOffset(
        data,
        cell_count,
        true,
    );
    if (cells_start <= ptrs_end) return 0;
    return cells_start - ptrs_end;
}

/// Find the lowest cell offset (first cell data byte) among all cells.
fn lowestCellOffset(data: []const u8, cell_count: u16, is_leaf: bool) u16 {
    var lowest: u16 = std.math.maxInt(u16);
    const base = if (is_leaf) leafContentStart() else internalContentStart();
    for (0..cell_count) |i| {
        const ptr_off = base + @as(u16, @intCast(i)) * CELL_PTR_SIZE;
        const cell_off = readCellPtr(data, ptr_off);
        if (cell_off < lowest) lowest = cell_off;
    }
    return lowest;
}

/// Read a leaf cell at the given index.
const LeafCell = struct {
    key: []const u8,
    value: []const u8,
};

fn readLeafCell(data: []const u8, page_size: u32, index: u16) LeafCell {
    _ = page_size;
    const ptr_off = leafCellPtrOffset(index);
    const cell_off = readCellPtr(data, ptr_off);

    var offset: usize = cell_off;

    // Read key
    const key_dec = varint.decode(data[offset..]) catch return .{ .key = &.{}, .value = &.{} };
    offset += key_dec.bytes_read;
    const key_len: usize = @intCast(key_dec.value);
    const key_data = data[offset..][0..key_len];
    offset += key_len;

    // Read value
    const val_dec = varint.decode(data[offset..]) catch return .{ .key = key_data, .value = &.{} };
    offset += val_dec.bytes_read;
    const val_len: usize = @intCast(val_dec.value);
    const val_data = data[offset..][0..val_len];

    return .{ .key = key_data, .value = val_data };
}

/// Binary search for a key in a leaf page. Returns position and whether found.
fn leafSearchPosition(
    data: []const u8,
    page_size: u32,
    cell_count: u16,
    key: []const u8,
) SearchResult {
    if (cell_count == 0) return .{ .index = 0, .found = false };

    var low: u16 = 0;
    var high: u16 = cell_count;

    while (low < high) {
        const mid = low + (high - low) / 2;
        const cell = readLeafCell(data, page_size, mid);

        switch (std.mem.order(u8, cell.key, key)) {
            .lt => low = mid + 1,
            .gt => high = mid,
            .eq => return .{ .index = mid, .found = true },
        }
    }

    return .{ .index = low, .found = false };
}

/// Find a key's value in a leaf page. Returns owned copy or null.
fn findInLeaf(
    allocator: std.mem.Allocator,
    data: []const u8,
    page_size: u32,
    cell_count: u16,
    key: []const u8,
) !?[]u8 {
    const pos = leafSearchPosition(data, page_size, cell_count, key);
    if (!pos.found) return null;

    const cell = readLeafCell(data, page_size, pos.index);
    const result = try allocator.alloc(u8, cell.value.len);
    @memcpy(result, cell.value);
    return result;
}

/// Like findInLeaf but decodes overflow values. Returns the actual user value.
fn findInLeafDecoded(
    allocator: std.mem.Allocator,
    pool: *BufferPool,
    data: []const u8,
    page_size: u32,
    cell_count: u16,
    key: []const u8,
) !?[]u8 {
    const pos = leafSearchPosition(data, page_size, cell_count, key);
    if (!pos.found) return null;

    const cell = readLeafCell(data, page_size, pos.index);
    const decoded = try decodeValue(allocator, pool, page_size, cell.value);
    return decoded;
}

/// Insert a cell into a leaf page at the given position.
/// Shifts existing cell pointers right. Returns error.NodeFull if there is no room for the cell
/// behind the others.
fn insertLeafCell(
    data: []u8,
    page_size: u32,
    cell_count: u16,
    pos: u16,
    key: []const u8,
    value: []const u8,
) !void {
    // Calculate where to write cell data (grow from the end)
    const cell_size = leafCellSize(key, value);
    const cells_bottom = if (cell_count == 0)
        @as(u16, @intCast(page_size))
    else
        lowestCellOffset(data, cell_count, true);
    if (cells_bottom < @as(u32, leafCellPtrOffset(cell_count + 1)) + cell_size) {
        return error.NodeFull;
    }
    const cell_off = cells_bottom - cell_size;

    // Write cell data
    var offset: usize = cell_off;
    var vbuf: [varint.max_encoded_len]u8 = undefined;

    var n = varint.encode(key.len, &vbuf) catch return error.PageCorrupt;
    @memcpy(data[offset..][0..n], vbuf[0..n]);
    offset += n;
    @memcpy(data[offset..][0..key.len], key);
    offset += key.len;

    n = varint.encode(value.len, &vbuf) catch return error.PageCorrupt;
    @memcpy(data[offset..][0..n], vbuf[0..n]);
    offset += n;
    @memcpy(data[offset..][0..value.len], value);

    // Shift cell pointers right to make room at pos
    if (pos < cell_count) {
        const src_start = leafCellPtrOffset(pos);
        const src_end = leafCellPtrOffset(cell_count);
        const dst_start = leafCellPtrOffset(pos + 1);
        std.mem.copyBackwards(
            u8,
            data[dst_start..][0..(src_end - src_start)],
            data[src_start..][0..(src_end - src_start)],
        );
    }

    // Write the new cell pointer
    writeCellPtr(data, leafCellPtrOffset(pos), cell_off);

    // Update cell_count in page header
    std.mem.writeInt(u16, data[2..4], cell_count + 1, .little);
}

/// Delete a cell from a leaf page at the given position.
/// Shifts cell pointers left. Does NOT reclaim cell data space.
fn deleteLeafCell(data: []u8, page_size: u32, cell_count: u16, pos: u16) void {
    _ = page_size;
    // Shift cell pointers left to close the gap (dst < src, may overlap)
    if (pos + 1 < cell_count) {
        const src_start = leafCellPtrOffset(pos + 1);
        const src_end = leafCellPtrOffset(cell_count);
        const dst_start = leafCellPtrOffset(pos);
        const len = src_end - src_start;
        std.mem.copyForwards(u8, data[dst_start..][0..len], data[src_start..][0..len]);
    }

    // Update cell_count in page header
    std.mem.writeInt(u16, data[2..4], cell_count - 1, .little);
}

// ── Leaf Sibling Pointers ──────────────────────

fn getPrevLeaf(data: []const u8) u32 {
    return std.mem.readInt(u32, data[PAGE_HEADER_SIZE..][0..4], .little);
}

pub fn getNextLeaf(data: []const u8) u32 {
    return std.mem.readInt(u32, data[PAGE_HEADER_SIZE + 4 ..][0..4], .little);
}

fn setPrevLeaf(data: []u8, page_id: u32) void {
    std.mem.writeInt(u32, data[PAGE_HEADER_SIZE..][0..4], page_id, .little);
}

fn setNextLeaf(data: []u8, page_id: u32) void {
    std.mem.writeInt(u32, data[PAGE_HEADER_SIZE + 4 ..][0..4], page_id, .little);
}

// ── Internal Page Operations ─────────────────────

fn internalContentStart() u16 {
    return PAGE_HEADER_SIZE + INTERNAL_HEADER_SIZE;
}

fn internalCellPtrOffset(index: u16) u16 {
    return internalContentStart() + index * CELL_PTR_SIZE;
}

pub fn getRightChild(data: []const u8) u32 {
    return std.mem.readInt(u32, data[PAGE_HEADER_SIZE..][0..4], .little);
}

fn setRightChild(data: []u8, child_id: u32) void {
    std.mem.writeInt(u32, data[PAGE_HEADER_SIZE..][0..4], child_id, .little);
}

pub const InternalCell = struct {
    left_child: u32,
    key: []const u8,
};

pub fn readInternalCell(data: []const u8, page_size: u32, index: u16) InternalCell {
    _ = page_size;
    const ptr_off = internalCellPtrOffset(index);
    const cell_off = readCellPtr(data, ptr_off);

    var offset: usize = cell_off;

    // Read left_child (4 bytes LE)
    const left_child = std.mem.readInt(u32, data[offset..][0..4], .little);
    offset += 4;

    // Read key
    const key_dec = varint.decode(data[offset..]) catch return .{
        .left_child = left_child,
        .key = &.{},
    };
    offset += key_dec.bytes_read;
    const key_len: usize = @intCast(key_dec.value);
    const key_data = data[offset..][0..key_len];

    return .{ .left_child = left_child, .key = key_data };
}

fn internalCellSize(key: []const u8) u16 {
    const key_len_size: u16 = @intCast(varint.encodedLen(key.len));
    return 4 + key_len_size + @as(u16, @intCast(key.len)); // child_id + key_len + key_data
}

fn internalFreeSpace(data: []const u8, page_size: u32, cell_count: u16) u16 {
    const ptrs_end = internalCellPtrOffset(cell_count);
    const cells_start = if (cell_count == 0) @as(u16, @intCast(page_size)) else lowestCellOffset(
        data,
        cell_count,
        false,
    );
    if (cells_start <= ptrs_end) return 0;
    return cells_start - ptrs_end;
}

/// Binary search in internal node. Returns position where key would be inserted.
fn internalSearchPosition(data: []const u8, page_size: u32, cell_count: u16, key: []const u8) u16 {
    if (cell_count == 0) return 0;

    var low: u16 = 0;
    var high: u16 = cell_count;

    while (low < high) {
        const mid = low + (high - low) / 2;
        const cell = readInternalCell(data, page_size, mid);

        switch (std.mem.order(u8, cell.key, key)) {
            .lt => low = mid + 1,
            .gt => high = mid,
            .eq => return mid,
        }
    }

    return low;
}

/// Find which child to descend into and return both the child page ID and its index.
fn findChildWithIndex(
    data: []const u8,
    page_size: u32,
    cell_count: u16,
    key: []const u8,
) struct { child_page_id: u32, child_index: u16 } {
    var low: u16 = 0;
    var high: u16 = cell_count;

    while (low < high) {
        const mid = low + (high - low) / 2;
        const cell = readInternalCell(data, page_size, mid);

        switch (std.mem.order(u8, cell.key, key)) {
            .lt, .eq => low = mid + 1,
            .gt => high = mid,
        }
    }

    if (low == cell_count) {
        return .{ .child_page_id = getRightChild(data), .child_index = cell_count };
    }

    const cell = readInternalCell(data, page_size, low);
    return .{ .child_page_id = cell.left_child, .child_index = low };
}

/// Find which child page to descend into for a given key.
fn findChildInInternal(data: []const u8, page_size: u32, cell_count: u16, key: []const u8) u32 {
    // Binary search: find the first key > search_key
    var low: u16 = 0;
    var high: u16 = cell_count;

    while (low < high) {
        const mid = low + (high - low) / 2;
        const cell = readInternalCell(data, page_size, mid);

        switch (std.mem.order(u8, cell.key, key)) {
            .lt, .eq => low = mid + 1,
            .gt => high = mid,
        }
    }

    // low is now the index of the first key > search_key
    if (low == cell_count) {
        // Key >= all keys → go to right_child
        return getRightChild(data);
    }

    // Go to cell[low].left_child
    const cell = readInternalCell(data, page_size, low);
    return cell.left_child;
}

/// Insert a cell into an internal page at the given position. Returns error.NodeFull if there is
/// no room for the cell behind the others.
fn insertInternalCell(
    data: []u8,
    page_size: u32,
    cell_count: u16,
    pos: u16,
    left_child: u32,
    key: []const u8,
) !void {
    const cell_size = internalCellSize(key);
    const cells_bottom = if (cell_count == 0)
        @as(u16, @intCast(page_size))
    else
        lowestCellOffset(data, cell_count, false);
    if (cells_bottom < @as(u32, internalCellPtrOffset(cell_count + 1)) + cell_size) {
        return error.NodeFull;
    }
    const cell_off = cells_bottom - cell_size;

    // Write cell data: [left_child u32 LE][key_len varint][key_data]
    var offset: usize = cell_off;
    std.mem.writeInt(u32, data[offset..][0..4], left_child, .little);
    offset += 4;

    var vbuf: [varint.max_encoded_len]u8 = undefined;
    const n = varint.encode(key.len, &vbuf) catch return error.PageCorrupt;
    @memcpy(data[offset..][0..n], vbuf[0..n]);
    offset += n;
    @memcpy(data[offset..][0..key.len], key);

    // Shift cell pointers right
    if (pos < cell_count) {
        const src_start = internalCellPtrOffset(pos);
        const src_end = internalCellPtrOffset(cell_count);
        const dst_start = internalCellPtrOffset(pos + 1);
        std.mem.copyBackwards(
            u8,
            data[dst_start..][0..(src_end - src_start)],
            data[src_start..][0..(src_end - src_start)],
        );
    }

    // Write cell pointer
    writeCellPtr(data, internalCellPtrOffset(pos), cell_off);

    // Update cell_count
    std.mem.writeInt(u16, data[2..4], cell_count + 1, .little);
}

/// Delete a cell from an internal page at the given position.
/// Shifts cell pointers left. Does NOT reclaim cell data space.
fn deleteInternalCell(data: []u8, page_size: u32, cell_count: u16, pos: u16) void {
    _ = page_size;
    if (pos + 1 < cell_count) {
        const src_start = internalCellPtrOffset(pos + 1);
        const src_end = internalCellPtrOffset(cell_count);
        const dst_start = internalCellPtrOffset(pos);
        const len = src_end - src_start;
        std.mem.copyForwards(u8, data[dst_start..][0..len], data[src_start..][0..len]);
    }
    // Update cell_count
    std.mem.writeInt(u16, data[2..4], cell_count - 1, .little);
}

/// Update the child pointer at a given position in an internal node.
/// If pos < cell_count, updates cell[pos].left_child.
/// If pos == cell_count, updates right_child.
fn updateChildPointer(data: []u8, page_size: u32, cell_count: u16, pos: u16, new_child: u32) void {
    if (pos == cell_count) {
        setRightChild(data, new_child);
        return;
    }
    _ = page_size;
    const ptr_off = internalCellPtrOffset(pos);
    const cell_off = readCellPtr(data, ptr_off);
    std.mem.writeInt(u32, data[cell_off..][0..4], new_child, .little);
}

// ── Tests ────────────────────────────

test "leaf page init and basic cell operations" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 5);

    const header = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(PageType.leaf, header.page_type);
    try std.testing.expectEqual(@as(u32, 5), header.page_id);
    try std.testing.expectEqual(@as(u16, 0), header.cell_count);

    // Insert a key-value pair
    try insertLeafCell(&buf, 4096, 0, 0, "hello", "world");
    const h2 = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(@as(u16, 1), h2.cell_count);

    const cell = readLeafCell(&buf, 4096, 0);
    try std.testing.expectEqualStrings("hello", cell.key);
    try std.testing.expectEqualStrings("world", cell.value);
}

test "leaf page multiple inserts in sorted order" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 1);

    // Insert keys in sorted order
    try insertLeafCell(&buf, 4096, 0, 0, "apple", "1");
    try insertLeafCell(&buf, 4096, 1, 1, "banana", "2");
    try insertLeafCell(&buf, 4096, 2, 2, "cherry", "3");

    const c0 = readLeafCell(&buf, 4096, 0);
    const c1 = readLeafCell(&buf, 4096, 1);
    const c2 = readLeafCell(&buf, 4096, 2);

    try std.testing.expectEqualStrings("apple", c0.key);
    try std.testing.expectEqualStrings("banana", c1.key);
    try std.testing.expectEqualStrings("cherry", c2.key);
    try std.testing.expectEqualStrings("1", c0.value);
    try std.testing.expectEqualStrings("2", c1.value);
    try std.testing.expectEqualStrings("3", c2.value);
}

test "leaf page insert in middle" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 1);

    try insertLeafCell(&buf, 4096, 0, 0, "apple", "1");
    try insertLeafCell(&buf, 4096, 1, 1, "cherry", "3");
    // Insert "banana" at position 1 (between apple and cherry)
    try insertLeafCell(&buf, 4096, 2, 1, "banana", "2");

    const c0 = readLeafCell(&buf, 4096, 0);
    const c1 = readLeafCell(&buf, 4096, 1);
    const c2 = readLeafCell(&buf, 4096, 2);

    try std.testing.expectEqualStrings("apple", c0.key);
    try std.testing.expectEqualStrings("banana", c1.key);
    try std.testing.expectEqualStrings("cherry", c2.key);
}

test "leaf page binary search" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 1);

    try insertLeafCell(&buf, 4096, 0, 0, "apple", "1");
    try insertLeafCell(&buf, 4096, 1, 1, "banana", "2");
    try insertLeafCell(&buf, 4096, 2, 2, "cherry", "3");
    try insertLeafCell(&buf, 4096, 3, 3, "date", "4");

    // Exact match
    const r1 = leafSearchPosition(&buf, 4096, 4, "banana");
    try std.testing.expect(r1.found);
    try std.testing.expectEqual(@as(u16, 1), r1.index);

    // Not found — would insert before "banana"
    const r2 = leafSearchPosition(&buf, 4096, 4, "avocado");
    try std.testing.expect(!r2.found);
    try std.testing.expectEqual(@as(u16, 1), r2.index);

    // Not found — would insert at end
    const r3 = leafSearchPosition(&buf, 4096, 4, "elderberry");
    try std.testing.expect(!r3.found);
    try std.testing.expectEqual(@as(u16, 4), r3.index);

    // Not found — would insert at start
    const r4 = leafSearchPosition(&buf, 4096, 4, "aardvark");
    try std.testing.expect(!r4.found);
    try std.testing.expectEqual(@as(u16, 0), r4.index);
}

test "leaf page delete cell" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 1);

    try insertLeafCell(&buf, 4096, 0, 0, "apple", "1");
    try insertLeafCell(&buf, 4096, 1, 1, "banana", "2");
    try insertLeafCell(&buf, 4096, 2, 2, "cherry", "3");

    // Delete "banana" at position 1
    deleteLeafCell(&buf, 4096, 3, 1);

    const h = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(@as(u16, 2), h.cell_count);

    const c0 = readLeafCell(&buf, 4096, 0);
    const c1 = readLeafCell(&buf, 4096, 1);
    try std.testing.expectEqualStrings("apple", c0.key);
    try std.testing.expectEqualStrings("cherry", c1.key);
}

test "leaf page sibling pointers" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 5);

    try std.testing.expectEqual(@as(u32, 0), getPrevLeaf(&buf));
    try std.testing.expectEqual(@as(u32, 0), getNextLeaf(&buf));

    setPrevLeaf(&buf, 4);
    setNextLeaf(&buf, 6);
    try std.testing.expectEqual(@as(u32, 4), getPrevLeaf(&buf));
    try std.testing.expectEqual(@as(u32, 6), getNextLeaf(&buf));
}

test "internal page init and cell operations" {
    var buf: [4096]u8 = undefined;
    initInternalPage(&buf, 4096, 10);

    const header = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(PageType.internal, header.page_type);
    try std.testing.expectEqual(@as(u32, 10), header.page_id);
    try std.testing.expectEqual(@as(u16, 0), header.cell_count);

    setRightChild(&buf, 99);
    try std.testing.expectEqual(@as(u32, 99), getRightChild(&buf));

    // Insert a cell: left_child=5, key="middle"
    try insertInternalCell(&buf, 4096, 0, 0, 5, "middle");
    const h2 = try PageHeader.deserialize(buf[0..PAGE_HEADER_SIZE]);
    try std.testing.expectEqual(@as(u16, 1), h2.cell_count);

    const cell = readInternalCell(&buf, 4096, 0);
    try std.testing.expectEqual(@as(u32, 5), cell.left_child);
    try std.testing.expectEqualStrings("middle", cell.key);
}

test "internal page child lookup" {
    var buf: [4096]u8 = undefined;
    initInternalPage(&buf, 4096, 10);
    setRightChild(&buf, 30);

    // Internal node: [child=10, key="dog"] [child=20, key="mouse"] right_child=30
    try insertInternalCell(&buf, 4096, 0, 0, 10, "dog");
    try insertInternalCell(&buf, 4096, 1, 1, 20, "mouse");

    // "cat" < "dog" → go to cell[0].left_child = 10
    try std.testing.expectEqual(@as(u32, 10), findChildInInternal(&buf, 4096, 2, "cat"));
    // "dog" <= "dog" → go past cell[0], cell[1].left_child = 20
    try std.testing.expectEqual(@as(u32, 20), findChildInInternal(&buf, 4096, 2, "dog"));
    // "fish" between "dog" and "mouse" → cell[1].left_child = 20
    try std.testing.expectEqual(@as(u32, 20), findChildInInternal(&buf, 4096, 2, "fish"));
    // "mouse" <= "mouse" → go past cell[1], right_child = 30
    try std.testing.expectEqual(@as(u32, 30), findChildInInternal(&buf, 4096, 2, "mouse"));
    // "zebra" > "mouse" → right_child = 30
    try std.testing.expectEqual(@as(u32, 30), findChildInInternal(&buf, 4096, 2, "zebra"));
}

test "leaf free space calculation" {
    var buf: [4096]u8 = undefined;
    initLeafPage(&buf, 4096, 1);

    // Empty leaf: all content area is free
    // Content starts at PAGE_HEADER_SIZE + LEAF_HEADER_SIZE = 16 + 8 = 24
    // Page size = 4096, so free = 4096 - 24 = 4072
    const initial_free = leafFreeSpace(&buf, 4096, 0);
    try std.testing.expectEqual(@as(u16, 4096 - 24), initial_free);

    // Insert a cell and verify free space decreases
    try insertLeafCell(&buf, 4096, 0, 0, "test", "value");
    const after_insert = leafFreeSpace(&buf, 4096, 1);
    // Cell: 1 (key_len varint) + 4 (key) + 1 (val_len varint) + 5 (value) = 11
    // Cell pointer: 2
    // So free should decrease by 11 + 2 = 13
    try std.testing.expectEqual(initial_free - 11 - 2, after_insert);
}

test "BTree insert and get single key" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_single.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    // Allocate a root leaf page
    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    try tree.insert("hello", "world");
    const val = try tree.get(allocator, "hello");
    try std.testing.expect(val != null);
    try std.testing.expectEqualStrings("world", val.?);
    allocator.free(val.?);

    // Non-existent key
    const missing = try tree.get(allocator, "missing");
    try std.testing.expect(missing == null);
}

test "BTree insert multiple keys and get" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_multi.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert several keys
    try tree.insert("banana", "yellow");
    try tree.insert("apple", "red");
    try tree.insert("cherry", "red");
    try tree.insert("date", "brown");
    try tree.insert("elderberry", "purple");

    // Verify all keys
    const pairs = [_]struct { k: []const u8, v: []const u8 }{
        .{ .k = "apple", .v = "red" },
        .{ .k = "banana", .v = "yellow" },
        .{ .k = "cherry", .v = "red" },
        .{ .k = "date", .v = "brown" },
        .{ .k = "elderberry", .v = "purple" },
    };

    for (pairs) |pair| {
        const val = try tree.get(allocator, pair.k);
        try std.testing.expect(val != null);
        try std.testing.expectEqualStrings(pair.v, val.?);
        allocator.free(val.?);
    }
}

test "BTree duplicate key rejected" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_dup.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    try tree.insert("key1", "val1");
    const result = tree.insert("key1", "val2");
    try std.testing.expectError(BTreeError.DuplicateKey, result);
}

test "BTree delete key" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_delete.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    try tree.insert("a", "1");
    try tree.insert("b", "2");
    try tree.insert("c", "3");

    // Delete "b"
    try tree.delete("b");

    // "b" should be gone
    const val = try tree.get(allocator, "b");
    try std.testing.expect(val == null);

    // "a" and "c" should still exist
    const a = try tree.get(allocator, "a");
    try std.testing.expect(a != null);
    try std.testing.expectEqualStrings("1", a.?);
    allocator.free(a.?);

    const c = try tree.get(allocator, "c");
    try std.testing.expect(c != null);
    try std.testing.expectEqualStrings("3", c.?);
    allocator.free(c.?);
}

test "BTree delete non-existent key" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_del_missing.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    try tree.insert("exists", "yes");
    const result = tree.delete("missing");
    try std.testing.expectError(BTreeError.KeyNotFound, result);
}

test "BTree leaf split creates valid tree" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_split.db", .{dir_path});

    // Use small page size to force splits quickly
    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert enough keys to force a leaf split
    // With 512 byte pages: content = 512 - 16 - 8 = 488 bytes
    // Each cell ≈ 1 + key_len + 1 + val_len + 2 (ptr) bytes
    // With 8-byte keys and 8-byte values: ~20 bytes each → ~24 keys per page
    var key_buf: [8]u8 = undefined;
    var val_buf: [8]u8 = undefined;

    const num_keys: u32 = 40; // should definitely cause at least one split
    for (0..num_keys) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>4}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>4}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Verify all keys are still retrievable
    for (0..num_keys) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>4}", .{i}) catch unreachable;
        const expected = std.fmt.bufPrint(&val_buf, "val{d:0>4}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        try std.testing.expectEqualStrings(expected, val.?);
        allocator.free(val.?);
    }
}

test "BTree many inserts with splits then deletes" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_many.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 100;

    // Insert N keys
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Verify all present
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        allocator.free(val.?);
    }

    // Delete even-numbered keys
    for (0..N) |i| {
        if (i % 2 == 0) {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
            try tree.delete(k);
        }
    }

    // Verify: even keys gone, odd keys present
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        if (i % 2 == 0) {
            try std.testing.expect(val == null);
        } else {
            try std.testing.expect(val != null);
            allocator.free(val.?);
        }
    }
}

test "BTree internal node split with many keys" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_deep.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 300);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [16]u8 = undefined;
    var val_buf: [16]u8 = undefined;

    const N: u32 = 200;

    // Insert 500 keys with 512-byte pages to force multiple levels
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>8}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Verify all keys retrievable
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        const expected = std.fmt.bufPrint(&val_buf, "val{d:0>8}", .{i}) catch unreachable;
        try std.testing.expectEqualStrings(expected, val.?);
        allocator.free(val.?);
    }
}

test "BTree leaf sibling chain after splits" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_chain.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 60;

    // Insert 60 keys to force leaf splits
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Walk the leaf chain from leftmost to rightmost
    // First, find the leftmost leaf by descending from root
    var page_id = root_id;
    while (true) {
        const frame = try pool.fetchPage(page_id);
        defer pool.unpinPage(page_id, false);

        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
        if (header.page_type == .leaf) {
            break;
        } else if (header.page_type == .internal) {
            // Go to leftmost child
            if (header.cell_count == 0) {
                // Empty internal node shouldn't happen, but handle gracefully
                break;
            }
            const ptr_off = internalCellPtrOffset(0);
            const cell_off = readCellPtr(frame.data, ptr_off);
            page_id = std.mem.readInt(u32, frame.data[cell_off..][0..4], .little);
        } else {
            return error.InvalidNodeType;
        }
    }

    // Now walk the chain and collect all keys
    var collected_keys = std.ArrayList([]const u8).empty;
    defer {
        for (collected_keys.items) |k| {
            allocator.free(k);
        }
        collected_keys.deinit(allocator);
    }

    var current_page_id = page_id;
    while (current_page_id != 0) {
        const frame = try pool.fetchPage(current_page_id);
        defer pool.unpinPage(current_page_id, false);

        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
        try std.testing.expect(header.page_type == .leaf);

        // Collect keys from this leaf
        for (0..header.cell_count) |i| {
            const cell = readLeafCell(frame.data, pager.page_size, @intCast(i));
            const key_copy = try allocator.alloc(u8, cell.key.len);
            @memcpy(key_copy, cell.key);
            try collected_keys.append(allocator, key_copy);
        }

        // Move to next leaf
        current_page_id = getNextLeaf(frame.data);
    }

    // Verify all keys present and sorted
    try std.testing.expectEqual(N, collected_keys.items.len);
    for (0..N) |i| {
        const expected = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        try std.testing.expectEqualStrings(expected, collected_keys.items[i]);
    }
}

test "BTree insert and delete all keys" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_delete_all.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 50;

    // Insert 50 keys
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>5}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete all keys
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    // Verify all keys are gone
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val == null);
    }
}

test "BTree reverse order inserts" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_reverse.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 80;

    // Insert in reverse order
    var i: u32 = N;
    while (i > 0) {
        i -= 1;
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>4}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>4}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Verify all keys retrievable
    for (0..N) |idx| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>4}", .{idx}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        const expected = std.fmt.bufPrint(&val_buf, "val{d:0>4}", .{idx}) catch unreachable;
        try std.testing.expectEqualStrings(expected, val.?);
        allocator.free(val.?);
    }
}

test "BTree empty key and value" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_empty.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert empty key and empty value
    try tree.insert("", "");

    // Insert key "a" with empty value
    try tree.insert("a", "");

    // Verify both retrievable
    const val1 = try tree.get(allocator, "");
    try std.testing.expect(val1 != null);
    try std.testing.expectEqualStrings("", val1.?);
    allocator.free(val1.?);

    const val2 = try tree.get(allocator, "a");
    try std.testing.expect(val2 != null);
    try std.testing.expectEqualStrings("", val2.?);
    allocator.free(val2.?);
}

test "BTree single byte keys" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_single_byte.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert all 26 lowercase letters
    var i: u8 = 0;
    while (i < 26) : (i += 1) {
        const key = [_]u8{'a' + i};
        const value = [_]u8{'A' + i};
        try tree.insert(&key, &value);
    }

    // Verify all retrievable
    i = 0;
    while (i < 26) : (i += 1) {
        const key = [_]u8{'a' + i};
        const val = try tree.get(allocator, &key);
        try std.testing.expect(val != null);
        try std.testing.expectEqual(@as(usize, 1), val.?.len);
        try std.testing.expectEqual('A' + i, val.?[0]);
        allocator.free(val.?);
    }
}

test "BTree delete first and last keys" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_delete_edges.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert keys a through z
    var i: u8 = 0;
    while (i < 26) : (i += 1) {
        const key = [_]u8{'a' + i};
        const value = [_]u8{'A' + i};
        try tree.insert(&key, &value);
    }

    // Delete first (a) and last (z)
    try tree.delete("a");
    try tree.delete("z");

    // Verify a and z are gone
    const val_a = try tree.get(allocator, "a");
    try std.testing.expect(val_a == null);

    const val_z = try tree.get(allocator, "z");
    try std.testing.expect(val_z == null);

    // Verify rest are present
    i = 1;
    while (i < 25) : (i += 1) {
        const key = [_]u8{'a' + i};
        const val = try tree.get(allocator, &key);
        try std.testing.expect(val != null);
        try std.testing.expectEqual('A' + i, val.?[0]);
        allocator.free(val.?);
    }
}

test "BTree insert after deletes reuses correct positions" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_reuse_positions.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert a, b, c, d
    try tree.insert("a", "value_a");
    try tree.insert("b", "value_b");
    try tree.insert("c", "value_c");
    try tree.insert("d", "value_d");

    // Delete b and c
    try tree.delete("b");
    try tree.delete("c");

    // Insert bb and cc (which should go in their sorted positions)
    try tree.insert("bb", "value_bb");
    try tree.insert("cc", "value_cc");

    // Verify all 4 keys present with correct values
    const val_a = try tree.get(allocator, "a");
    try std.testing.expect(val_a != null);
    try std.testing.expectEqualStrings("value_a", val_a.?);
    allocator.free(val_a.?);

    const val_bb = try tree.get(allocator, "bb");
    try std.testing.expect(val_bb != null);
    try std.testing.expectEqualStrings("value_bb", val_bb.?);
    allocator.free(val_bb.?);

    const val_cc = try tree.get(allocator, "cc");
    try std.testing.expect(val_cc != null);
    try std.testing.expectEqualStrings("value_cc", val_cc.?);
    allocator.free(val_cc.?);

    const val_d = try tree.get(allocator, "d");
    try std.testing.expect(val_d != null);
    try std.testing.expectEqualStrings("value_d", val_d.?);
    allocator.free(val_d.?);

    // Verify deleted keys are gone
    const val_b = try tree.get(allocator, "b");
    try std.testing.expect(val_b == null);

    const val_c = try tree.get(allocator, "c");
    try std.testing.expect(val_c == null);
}

// ── Merge / Underflow Tests (Milestone 2C) ─────────────────

test "BTree leaf merge on heavy deletion with small pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_merge_heavy.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 80;

    // Insert N keys to create a multi-level tree
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete 90% of keys — should trigger multiple merges
    for (0..N) |i| {
        if (i % 10 != 0) {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
            try tree.delete(k);
        }
    }

    // Verify remaining keys (every 10th) are still present
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        if (i % 10 == 0) {
            try std.testing.expect(val != null);
            allocator.free(val.?);
        } else {
            try std.testing.expect(val == null);
        }
    }
}

test "BTree delete all keys from split tree triggers full merge" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_merge_all.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 60;

    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>5}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete all keys
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    // Verify tree is empty
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val == null);
    }

    // Should be able to re-insert keys after full deletion
    for (0..10) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "new{d:0>3}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    for (0..10) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>5}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        allocator.free(val.?);
    }
}

test "BTree interleaved insert and delete" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_interleaved.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [12]u8 = undefined;
    var val_buf: [12]u8 = undefined;

    // Phase 1: Insert 50 keys
    for (0..50) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>5}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Phase 2: Delete first 25
    for (0..25) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    // Phase 3: Insert 25 more with different prefix
    for (50..75) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>5}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Phase 4: Delete some from the middle
    for (30..40) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    // Verify: keys 0-24 deleted, 25-29 present, 30-39 deleted, 40-74 present
    for (0..75) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        const should_exist = (i >= 25 and i < 30) or (i >= 40 and i < 75);
        if (should_exist) {
            try std.testing.expect(val != null);
            allocator.free(val.?);
        } else {
            try std.testing.expect(val == null);
        }
    }
}

test "BTree delete reverse order with merges" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_merge_reverse.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 60;

    // Insert in forward order
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete in reverse order — stresses right-side merges
    var i: u32 = N;
    while (i > 0) {
        i -= 1;
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    // Verify all keys are gone
    for (0..N) |idx| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{idx}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val == null);
    }
}

test "BTree leaf sibling chain intact after merges" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_chain_merge.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 60;

    // Insert keys
    for (0..N) |j| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{j}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{j}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete half the keys to trigger some merges
    for (0..N) |j| {
        if (j % 2 == 0) {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{j}) catch unreachable;
            try tree.delete(k);
        }
    }

    // Walk the leaf chain and verify all remaining keys are in sorted order
    // Find leftmost leaf
    var page_id = tree.root_page_id;
    while (true) {
        const frame = try pool.fetchPage(page_id);
        defer pool.unpinPage(page_id, false);

        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);
        if (header.page_type == .leaf) break;
        if (header.page_type == .internal) {
            if (header.cell_count == 0) {
                page_id = getRightChild(frame.data);
            } else {
                const cell = readInternalCell(frame.data, pager.page_size, 0);
                page_id = cell.left_child;
            }
        }
    }

    // Walk chain, collect keys
    var collected = std.ArrayList([]const u8).empty;
    defer {
        for (collected.items) |k| allocator.free(k);
        collected.deinit(allocator);
    }

    var current_id = page_id;
    while (current_id != 0) {
        const frame = try pool.fetchPage(current_id);
        defer pool.unpinPage(current_id, false);
        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

        for (0..header.cell_count) |j| {
            const cell = readLeafCell(frame.data, pager.page_size, @intCast(j));
            const copy = try allocator.alloc(u8, cell.key.len);
            @memcpy(copy, cell.key);
            try collected.append(allocator, copy);
        }
        current_id = getNextLeaf(frame.data);
    }

    // Verify count matches (N/2 odd keys remain)
    try std.testing.expectEqual(N / 2, collected.items.len);

    // Verify sorted order
    for (0..collected.items.len - 1) |j| {
        try std.testing.expect(
            std.mem.order(u8, collected.items[j], collected.items[j + 1]) == .lt,
        );
    }
}

test "BTree insert-delete-reinsert cycle" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_cycle.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    // 3 cycles of insert-all / delete-all
    for (0..3) |cycle| {
        const N: u32 = 40;

        // Insert
        for (0..N) |j| {
            const k = std.fmt.bufPrint(&key_buf, "c{d}k{d:0>4}", .{ cycle, j }) catch unreachable;
            const v = std.fmt.bufPrint(&val_buf, "c{d}v{d:0>4}", .{ cycle, j }) catch unreachable;
            try tree.insert(k, v);
        }

        // Verify all present
        for (0..N) |j| {
            const k = std.fmt.bufPrint(&key_buf, "c{d}k{d:0>4}", .{ cycle, j }) catch unreachable;
            const val = try tree.get(allocator, k);
            try std.testing.expect(val != null);
            allocator.free(val.?);
        }

        // Delete all
        for (0..N) |j| {
            const k = std.fmt.bufPrint(&key_buf, "c{d}k{d:0>4}", .{ cycle, j }) catch unreachable;
            try tree.delete(k);
        }

        // Verify all gone
        for (0..N) |j| {
            const k = std.fmt.bufPrint(&key_buf, "c{d}k{d:0>4}", .{ cycle, j }) catch unreachable;
            const val = try tree.get(allocator, k);
            try std.testing.expect(val == null);
        }
    }
}

test "BTree delete from middle of leaf chain" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_merge_middle.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    const N: u32 = 60;

    for (0..N) |j| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{j}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{j}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete keys 20-39 (middle range) to force middle-of-chain merges
    for (20..40) |j| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{j}) catch unreachable;
        try tree.delete(k);
    }

    // Verify remaining keys
    for (0..N) |j| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{j}) catch unreachable;
        const val = try tree.get(allocator, k);
        if (j >= 20 and j < 40) {
            try std.testing.expect(val == null);
        } else {
            try std.testing.expect(val != null);
            allocator.free(val.?);
        }
    }
}

// ── Cursor Tests (Milestone 2D) ────────────────────

test "Cursor forward scan all keys" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_forward.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;
    const N: u32 = 60;

    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Forward scan
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();

    var count: u32 = 0;
    var prev_key: ?[]u8 = null;
    while (try cursor.next()) |entry| {
        defer allocator.free(entry.key);
        defer allocator.free(entry.value);

        // Verify sorted order
        if (prev_key) |pk| {
            try std.testing.expect(std.mem.order(u8, pk, entry.key) == .lt);
            allocator.free(pk);
        }
        prev_key = try allocator.alloc(u8, entry.key.len);
        @memcpy(prev_key.?, entry.key);
        count += 1;
    }
    if (prev_key) |pk| allocator.free(pk);

    try std.testing.expectEqual(N, count);
}

test "Cursor backward scan all keys" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_backward.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;
    const N: u32 = 60;

    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Backward scan
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekLast();

    var count: u32 = 0;
    var prev_key: ?[]u8 = null;
    while (try cursor.prev()) |entry| {
        defer allocator.free(entry.key);
        defer allocator.free(entry.value);

        // Verify reverse sorted order (each key should be less than previous)
        if (prev_key) |pk| {
            try std.testing.expect(std.mem.order(u8, entry.key, pk) == .lt);
            allocator.free(pk);
        }
        prev_key = try allocator.alloc(u8, entry.key.len);
        @memcpy(prev_key.?, entry.key);
        count += 1;
    }
    if (prev_key) |pk| allocator.free(pk);

    try std.testing.expectEqual(N, count);
}

test "Cursor seek to specific key" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_seek.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert even numbers only: k000000, k000002, k000004, ...
    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    for (0..30) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i * 2}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i * 2}) catch unreachable;
        try tree.insert(k, v);
    }

    // Seek to an existing key (k000010)
    {
        var cursor = Cursor.init(allocator, &tree);
        defer cursor.deinit();
        try cursor.seek("k000010");
        const entry = try cursor.next();
        try std.testing.expect(entry != null);
        try std.testing.expectEqualStrings("k000010", entry.?.key);
        allocator.free(entry.?.key);
        allocator.free(entry.?.value);
    }

    // Seek to a non-existing key (k000011) — should position at k000012
    {
        var cursor = Cursor.init(allocator, &tree);
        defer cursor.deinit();
        try cursor.seek("k000011");
        const entry = try cursor.next();
        try std.testing.expect(entry != null);
        try std.testing.expectEqualStrings("k000012", entry.?.key);
        allocator.free(entry.?.key);
        allocator.free(entry.?.value);
    }

    // Seek past all keys
    {
        var cursor = Cursor.init(allocator, &tree);
        defer cursor.deinit();
        try cursor.seek("z999999");
        const entry = try cursor.next();
        try std.testing.expect(entry == null);
    }

    // Seek to before all keys — should get first key
    {
        var cursor = Cursor.init(allocator, &tree);
        defer cursor.deinit();
        try cursor.seek("a000000");
        const entry = try cursor.next();
        try std.testing.expect(entry != null);
        try std.testing.expectEqualStrings("k000000", entry.?.key);
        allocator.free(entry.?.key);
        allocator.free(entry.?.value);
    }
}

test "Cursor range scan with seek" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_range.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;
    const N: u32 = 100;

    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Range scan: keys from k000020 to k000029
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seek("k000020");

    var count: u32 = 0;
    while (try cursor.next()) |entry| {
        defer allocator.free(entry.key);
        defer allocator.free(entry.value);

        // Stop at k000030
        if (std.mem.order(u8, entry.key, "k000030") != .lt) break;
        count += 1;
    }

    try std.testing.expectEqual(@as(u32, 10), count);
}

test "Cursor on empty tree" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_empty.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Forward scan on empty tree
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();
    const entry = try cursor.next();
    try std.testing.expect(entry == null);

    // Backward scan on empty tree
    try cursor.seekLast();
    const entry2 = try cursor.prev();
    try std.testing.expect(entry2 == null);
}

test "Cursor current without advancing" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_current.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    try tree.insert("alpha", "1");
    try tree.insert("beta", "2");
    try tree.insert("gamma", "3");

    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();

    // Current should return first key without advancing
    const e1 = try cursor.current();
    try std.testing.expect(e1 != null);
    try std.testing.expectEqualStrings("alpha", e1.?.key);
    allocator.free(e1.?.key);
    allocator.free(e1.?.value);

    // Calling current again should return the same key
    const e2 = try cursor.current();
    try std.testing.expect(e2 != null);
    try std.testing.expectEqualStrings("alpha", e2.?.key);
    allocator.free(e2.?.key);
    allocator.free(e2.?.value);

    // Now advance with next
    const e3 = try cursor.next();
    try std.testing.expect(e3 != null);
    try std.testing.expectEqualStrings("alpha", e3.?.key);
    allocator.free(e3.?.key);
    allocator.free(e3.?.value);

    // Current should now be "beta"
    const e4 = try cursor.current();
    try std.testing.expect(e4 != null);
    try std.testing.expectEqualStrings("beta", e4.?.key);
    allocator.free(e4.?.key);
    allocator.free(e4.?.value);
}

test "Cursor single key tree" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cursor_single.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    try tree.insert("only", "one");

    // Forward: should get exactly one entry
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();

    const e1 = try cursor.next();
    try std.testing.expect(e1 != null);
    try std.testing.expectEqualStrings("only", e1.?.key);
    try std.testing.expectEqualStrings("one", e1.?.value);
    allocator.free(e1.?.key);
    allocator.free(e1.?.value);

    const e2 = try cursor.next();
    try std.testing.expect(e2 == null);

    // Backward: should get exactly one entry
    try cursor.seekLast();
    const e3 = try cursor.prev();
    try std.testing.expect(e3 != null);
    try std.testing.expectEqualStrings("only", e3.?.key);
    allocator.free(e3.?.key);
    allocator.free(e3.?.value);

    const e4 = try cursor.prev();
    try std.testing.expect(e4 == null);
}

// ── Overflow Integration Tests ─────────────────────

test "BTree insert and get large value (overflow)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_basic.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Create a value larger than max inline size (1018 for 4096 pages)
    const large_value = try allocator.alloc(u8, 2000);
    defer allocator.free(large_value);
    for (0..2000) |i| {
        large_value[i] = @intCast(i % 251);
    }

    // Insert
    try tree.insert("large_key", large_value);

    // Retrieve and verify
    const result = try tree.get(allocator, "large_key");
    try std.testing.expect(result != null);
    defer allocator.free(result.?);
    try std.testing.expectEqualSlices(u8, large_value, result.?);
}

test "BTree insert and get very large value (multi-page overflow)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_multi.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // 20KB value → multiple overflow pages
    const large_value = try allocator.alloc(u8, 20000);
    defer allocator.free(large_value);
    for (0..20000) |i| {
        large_value[i] = @intCast((i * 7 + 13) % 256);
    }

    try tree.insert("big_key", large_value);

    const result = try tree.get(allocator, "big_key");
    try std.testing.expect(result != null);
    defer allocator.free(result.?);
    try std.testing.expectEqualSlices(u8, large_value, result.?);
}

test "BTree mix of small and large values" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_mixed.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert small values
    try tree.insert("small1", "hello");
    try tree.insert("small2", "world");

    // Insert a large value
    const large_value = try allocator.alloc(u8, 5000);
    defer allocator.free(large_value);
    @memset(large_value, 0xAB);
    try tree.insert("large1", large_value);

    // Insert more small values
    try tree.insert("small3", "foo");
    try tree.insert("small4", "bar");

    // Verify all values
    {
        const v = try tree.get(allocator, "small1");
        try std.testing.expect(v != null);
        try std.testing.expectEqualStrings("hello", v.?);
        allocator.free(v.?);
    }
    {
        const v = try tree.get(allocator, "small2");
        try std.testing.expect(v != null);
        try std.testing.expectEqualStrings("world", v.?);
        allocator.free(v.?);
    }
    {
        const v = try tree.get(allocator, "large1");
        try std.testing.expect(v != null);
        try std.testing.expectEqualSlices(u8, large_value, v.?);
        allocator.free(v.?);
    }
    {
        const v = try tree.get(allocator, "small3");
        try std.testing.expect(v != null);
        try std.testing.expectEqualStrings("foo", v.?);
        allocator.free(v.?);
    }
    {
        const v = try tree.get(allocator, "small4");
        try std.testing.expect(v != null);
        try std.testing.expectEqualStrings("bar", v.?);
        allocator.free(v.?);
    }
}

test "BTree delete large value frees overflow pages" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_delete.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert a large value
    const large_value = &@as([5000]u8, @splat('X'));
    try tree.insert("delete_me", large_value);

    // Verify it's there
    const v1 = try tree.get(allocator, "delete_me");
    try std.testing.expect(v1 != null);
    try std.testing.expectEqualSlices(u8, large_value, v1.?);
    allocator.free(v1.?);

    // Record page count before delete
    const pages_before = pager.page_count;

    // Delete should free overflow pages
    try tree.delete("delete_me");

    // Should not be found anymore
    const v2 = try tree.get(allocator, "delete_me");
    try std.testing.expect(v2 == null);

    // Re-inserting should reuse freed overflow pages
    try tree.insert("new_key", large_value);
    try std.testing.expect(pager.page_count <= pages_before);

    const v3 = try tree.get(allocator, "new_key");
    try std.testing.expect(v3 != null);
    try std.testing.expectEqualSlices(u8, large_value, v3.?);
    allocator.free(v3.?);
}

test "BTree cursor with overflow values" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_cursor.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert mix of small and large values in sorted order
    try tree.insert("aaa", "small_a");

    const large_b = try allocator.alloc(u8, 3000);
    defer allocator.free(large_b);
    @memset(large_b, 'B');
    try tree.insert("bbb", large_b);

    try tree.insert("ccc", "small_c");

    // Cursor forward scan
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();

    try cursor.seekFirst();

    // First: "aaa" → "small_a"
    const e1 = try cursor.next();
    try std.testing.expect(e1 != null);
    try std.testing.expectEqualStrings("aaa", e1.?.key);
    try std.testing.expectEqualStrings("small_a", e1.?.value);
    allocator.free(e1.?.key);
    allocator.free(e1.?.value);

    // Second: "bbb" → large overflow value
    const e2 = try cursor.next();
    try std.testing.expect(e2 != null);
    try std.testing.expectEqualStrings("bbb", e2.?.key);
    try std.testing.expectEqual(@as(usize, 3000), e2.?.value.len);
    for (e2.?.value) |b| {
        try std.testing.expectEqual(@as(u8, 'B'), b);
    }
    allocator.free(e2.?.key);
    allocator.free(e2.?.value);

    // Third: "ccc" → "small_c"
    const e3 = try cursor.next();
    try std.testing.expect(e3 != null);
    try std.testing.expectEqualStrings("ccc", e3.?.key);
    try std.testing.expectEqualStrings("small_c", e3.?.value);
    allocator.free(e3.?.key);
    allocator.free(e3.?.value);

    // Exhausted
    const e4 = try cursor.next();
    try std.testing.expect(e4 == null);
}

test "BTree multiple large values with splits" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_splits.db", .{dir_path});

    // Use smaller page size to trigger more splits
    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // With 512-byte pages, max_inline is ~122 bytes
    // Insert 10 values of 200 bytes each (all overflow)
    var key_buf: [12]u8 = undefined;
    var values: [10][]u8 = undefined;
    for (0..10) |i| {
        values[i] = try allocator.alloc(u8, 200);
        @memset(values[i], @intCast(i + 65)); // 'A', 'B', 'C', ...
    }
    defer for (0..10) |i| allocator.free(values[i]);

    for (0..10) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        try tree.insert(k, values[i]);
    }

    // Verify all 10 values
    for (0..10) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>5}", .{i}) catch unreachable;
        const result = try tree.get(allocator, k);
        try std.testing.expect(result != null);
        try std.testing.expectEqual(@as(usize, 200), result.?.len);
        try std.testing.expectEqual(@as(u8, @intCast(i + 65)), result.?[0]);
        allocator.free(result.?);
    }
}

test "BTree overflow value encoding roundtrip" {
    // Test that needsOverflow correctly identifies large values
    try std.testing.expect(!overflow_mod.needsOverflow(4096, "key", "small"));
    try std.testing.expect(overflow_mod.needsOverflow(4096, "key", &@as([2000]u8, @splat('x'))));
    try std.testing.expect(overflow_mod.needsOverflow(512, "key", &@as([200]u8, @splat('x'))));
}

test "BTree empty value with overflow encoding" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_overflow_empty.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Empty value should work fine (stored inline with 0x00 flag)
    try tree.insert("empty", "");

    const v = try tree.get(allocator, "empty");
    try std.testing.expect(v != null);
    try std.testing.expectEqual(@as(usize, 0), v.?.len);
    allocator.free(v.?);
}

// ── Stabilization: Additional Edge Case Tests ────────────────

test "BTree delete single key from root leaf" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/test_btree_delete_root_single.db",
        .{dir_path},
    );

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 100);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Insert single key
    try tree.insert("solo", "value");
    const v1 = try tree.get(allocator, "solo");
    try std.testing.expect(v1 != null);
    try std.testing.expectEqualStrings("value", v1.?);
    allocator.free(v1.?);

    // Delete it — root leaf with 0 cells, no merge possible
    try tree.delete("solo");

    const v2 = try tree.get(allocator, "solo");
    try std.testing.expect(v2 == null);

    // Tree should still be functional — can re-insert
    try tree.insert("new_solo", "new_value");
    const v3 = try tree.get(allocator, "new_solo");
    try std.testing.expect(v3 != null);
    try std.testing.expectEqualStrings("new_value", v3.?);
    allocator.free(v3.?);
}

test "BTree cursor forward scan after partial deletion" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/test_btree_cursor_after_delete.db",
        .{dir_path},
    );

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;
    const N: u32 = 60;

    // Insert N keys
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete every 3rd key
    for (0..N) |i| {
        if (i % 3 == 0) {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
            try tree.delete(k);
        }
    }

    // Cursor scan should produce exactly the remaining keys in order
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();

    var count: u32 = 0;
    var prev_key: ?[]u8 = null;
    while (try cursor.next()) |entry| {
        defer allocator.free(entry.key);
        defer allocator.free(entry.value);

        // Verify sorted
        if (prev_key) |pk| {
            try std.testing.expect(std.mem.order(u8, pk, entry.key) == .lt);
            allocator.free(pk);
        }
        prev_key = try allocator.alloc(u8, entry.key.len);
        @memcpy(prev_key.?, entry.key);
        count += 1;
    }
    if (prev_key) |pk| allocator.free(pk);

    // N - ceil(N/3) keys should remain
    const expected = N - (N + 2) / 3;
    try std.testing.expectEqual(expected, count);
}

test "BTree persistence across reopen with splits" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_persist_splits.db", .{dir_path});

    const N: u32 = 80;
    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    // Phase 1: create tree with many keys, close it
    var final_root_id: u32 = undefined;
    {
        const pager = try allocator.create(Pager);
        pager.* = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });

        const init_root = try pager.allocPage();
        {
            const raw = try pager.allocPageBuf();
            defer pager.freePageBuf(raw);
            initLeafPage(raw, pager.page_size, init_root);
            try pager.writePage(init_root, raw);
        }

        const pool = try allocator.create(BufferPool);
        pool.* = try BufferPool.init(allocator, pager, 200);

        var tree = BTree.init(pool, init_root);

        for (0..N) |i| {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
            const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
            try tree.insert(k, v);
        }

        // Save final root (may have changed due to splits)
        final_root_id = tree.root_page_id;

        try pool.flushAll();
        pool.deinit();
        pager.deinit();
        allocator.destroy(pool);
        allocator.destroy(pager);
    }

    // Phase 2: reopen and verify all keys
    {
        const pager = try allocator.create(Pager);
        pager.* = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
        defer {
            pager.deinit();
            allocator.destroy(pager);
        }

        const pool = try allocator.create(BufferPool);
        pool.* = try BufferPool.init(allocator, pager, 200);
        defer {
            pool.deinit();
            allocator.destroy(pool);
        }

        var tree = BTree.init(pool, final_root_id);

        for (0..N) |i| {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
            const expected = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
            const val = try tree.get(allocator, k);
            try std.testing.expect(val != null);
            try std.testing.expectEqualStrings(expected, val.?);
            allocator.free(val.?);
        }
    }
}

test "BTree delete all then reinsert larger dataset" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/test_btree_delete_reinsert_larger.db",
        .{dir_path},
    );

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [12]u8 = undefined;
    var val_buf: [12]u8 = undefined;

    // Insert 40 keys
    for (0..40) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>8}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>8}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete all 40
    for (0..40) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>8}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    // Insert 100 keys (larger than original set)
    for (0..100) |i| {
        const k = std.fmt.bufPrint(&key_buf, "n{d:0>8}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "w{d:0>8}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Verify all 100 new keys
    for (0..100) |i| {
        const k = std.fmt.bufPrint(&key_buf, "n{d:0>8}", .{i}) catch unreachable;
        const expected = std.fmt.bufPrint(&val_buf, "w{d:0>8}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        try std.testing.expectEqualStrings(expected, val.?);
        allocator.free(val.?);
    }

    // Old keys should not exist
    for (0..40) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>8}", .{i}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val == null);
    }
}

test "BTree cursor backward scan after heavy deletion" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/test_btree_cursor_backward_del.db",
        .{dir_path},
    );

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;
    const N: u32 = 80;

    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    // Delete 75% of keys
    for (0..N) |i| {
        if (i % 4 != 0) {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i}) catch unreachable;
            try tree.delete(k);
        }
    }

    // Backward scan should produce remaining keys in reverse order
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekLast();

    var count: u32 = 0;
    var prev_key: ?[]u8 = null;
    while (try cursor.prev()) |entry| {
        defer allocator.free(entry.key);
        defer allocator.free(entry.value);

        if (prev_key) |pk| {
            try std.testing.expect(std.mem.order(u8, entry.key, pk) == .lt);
            allocator.free(pk);
        }
        prev_key = try allocator.alloc(u8, entry.key.len);
        @memcpy(prev_key.?, entry.key);
        count += 1;
    }
    if (prev_key) |pk| allocator.free(pk);

    try std.testing.expectEqual(N / 4, count);
}

test "BTree alternating insert-delete stress" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_alt_stress.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    // Alternating: insert 5, delete 3, repeat — stresses split/merge interplay
    var inserted = std.ArrayList(u32).empty;
    defer inserted.deinit(allocator);
    var next_key: u32 = 0;

    for (0..10) |_| {
        // Insert 5
        for (0..5) |_| {
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{next_key}) catch unreachable;
            const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{next_key}) catch unreachable;
            try tree.insert(k, v);
            try inserted.append(allocator, next_key);
            next_key += 1;
        }
        // Delete 3 from front of list
        for (0..3) |_| {
            if (inserted.items.len == 0) break;
            const del_key = inserted.items[0];
            const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{del_key}) catch unreachable;
            try tree.delete(k);
            _ = inserted.orderedRemove(0);
        }
    }

    // Verify only remaining keys exist
    for (inserted.items) |key_num| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{key_num}) catch unreachable;
        const val = try tree.get(allocator, k);
        try std.testing.expect(val != null);
        allocator.free(val.?);
    }
}

test "BTree get on non-existent key in multi-level tree" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_get_missing_deep.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 200);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [10]u8 = undefined;
    var val_buf: [10]u8 = undefined;

    // Insert enough to create multiple levels
    for (0..100) |i| {
        const k = std.fmt.bufPrint(&key_buf, "k{d:0>6}", .{i * 2}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "v{d:0>6}", .{i * 2}) catch unreachable;
        try tree.insert(k, v);
    }

    // Look up keys that don't exist (odd numbers, before first, after last)
    const missing_keys = [_][]const u8{
        "k000001", "k000003", "k000099", "k000199", "a000000", "z999999",
    };
    for (missing_keys) |missing| {
        const val = try tree.get(allocator, missing);
        try std.testing.expect(val == null);
    }
}

// NOTE: PageCorrupt tests are challenging because insertLeafCell's varint.encode errors
// only occur when key.len or value.len exceed u64 max, which is impractical to test.
// PageCorrupt is returned when insertLeafCell/insertInternalCell catch errors during splits,
// but these are defensive error paths that are difficult to trigger without actual disk corruption.
// The error is tested implicitly through:
// 1. Existing split tests verify correct cell insertion
// 2. MergeError test verifies detection of corrupted cells during merge (removed due to compiler
// bug)
// 3. Real-world corruption would be caught by CRC32 checksums at page read time

test "BTree InvalidNodeType error on get from non-leaf/internal page" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_invalid_type.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{});
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);

        // Create a page with invalid type (overflow page as root)
        const header = PageHeader{
            .page_type = .overflow,
            .page_id = root_id,
            .cell_count = 0,
            .free_offset = 0,
        };
        header.serialize(raw[0..PAGE_HEADER_SIZE]);

        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 10);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    // Attempting to get from invalid page type should fail
    const result = tree.get(allocator, "key1");
    try std.testing.expectError(BTreeError.InvalidNodeType, result);
}

// NOTE: Additional InvalidNodeType test for cursor with corrupted tree structure removed
// due to Zig 0.15.2 compiler bug. The simpler InvalidNodeType test below adequately
// covers the error path.

// NOTE: MergeError test removed due to Zig 0.15.2 compiler bug (LLVM "Instruction does not
// dominate")
// MergeError is tested implicitly through existing merge tests - corruption during merge would
// trigger the error path in mergeLeaves() when insertLeafCell fails on corrupted data.

test "BTree depth invariant: all leaves at same depth after heavy insert+delete cycle" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_btree_depth_invariant.db", .{dir_path});

    var pager = try Pager.init(std.testing.io, allocator, path, .{ .page_size = 512 });
    defer pager.deinit();

    const root_id = try pager.allocPage();
    {
        const raw = try pager.allocPageBuf();
        defer pager.freePageBuf(raw);
        initLeafPage(raw, pager.page_size, root_id);
        try pager.writePage(root_id, raw);
    }

    var pool = try BufferPool.init(allocator, &pager, 300);
    defer pool.deinit();

    var tree = BTree.init(&pool, root_id);

    var key_buf: [16]u8 = undefined;
    var val_buf: [16]u8 = undefined;

    const N: u32 = 300;

    // Insert enough keys with small pages to force multiple levels of splits.
    for (0..N) |i| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>8}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }

    try expectAllLeavesSameDepth(&pool, root_id);

    // All keys must survive the bulk insert, including through any internal
    // node splits (multi-level tree growth) that occur along the way.
    for (0..N) |j| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{j}) catch unreachable;
        const v = try tree.get(allocator, k);
        try std.testing.expect(v != null);
        allocator.free(v.?);
    }

    // Delete every third key to force leaf merges/borrows, interleaved with the
    // survivors so the tree stays unbalanced in shape, not just size.
    var i: u32 = 0;
    while (i < N) : (i += 3) {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{i}) catch unreachable;
        try tree.delete(k);
    }

    try expectAllLeavesSameDepth(&pool, root_id);

    // Reinsert half the deleted keys plus new keys beyond the original range,
    // forcing more splits on top of the post-merge tree shape.
    i = 0;
    while (i < N) : (i += 6) {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{i}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>8}", .{i}) catch unreachable;
        try tree.insert(k, v);
    }
    for (N..N + 100) |j| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{j}) catch unreachable;
        const v = std.fmt.bufPrint(&val_buf, "val{d:0>8}", .{j}) catch unreachable;
        try tree.insert(k, v);
    }

    try expectAllLeavesSameDepth(&pool, root_id);

    // Delete almost everything to force cascading merges back toward the root.
    for (0..N + 100) |j| {
        const k = std.fmt.bufPrint(&key_buf, "key{d:0>8}", .{j}) catch unreachable;
        tree.delete(k) catch {};
    }

    try expectAllLeavesSameDepth(&pool, root_id);
}

// Walks every root-to-leaf path in the tree and asserts they all end at the
// same depth (root = depth 0). Internal nodes reference children via both
// numbered cells (left_child) and the trailing right_child pointer.
fn expectAllLeavesSameDepth(pool: *BufferPool, root_id: u32) !void {
    const WorkItem = struct { page_id: u32, depth: u32 };

    var stack = std.ArrayList(WorkItem).empty;
    defer stack.deinit(std.testing.allocator);
    try stack.append(std.testing.allocator, .{ .page_id = root_id, .depth = 0 });

    var leaf_depth: ?u32 = null;

    while (stack.pop()) |item| {
        const frame = try pool.fetchPage(item.page_id);
        defer pool.unpinPage(item.page_id, false);

        const header = try PageHeader.deserialize(frame.data[0..PAGE_HEADER_SIZE]);

        switch (header.page_type) {
            .leaf => {
                if (leaf_depth) |expected| {
                    try std.testing.expectEqual(expected, item.depth);
                } else {
                    leaf_depth = item.depth;
                }
            },
            .internal => {
                for (0..header.cell_count) |idx| {
                    const cell = readInternalCell(frame.data, pool.pager.page_size, @intCast(idx));
                    try stack.append(
                        std.testing.allocator,
                        .{ .page_id = cell.left_child, .depth = item.depth + 1 },
                    );
                }
                const right_child = getRightChild(frame.data);
                try stack.append(
                    std.testing.allocator,
                    .{ .page_id = right_child, .depth = item.depth + 1 },
                );
            },
            else => return error.InvalidNodeType,
        }
    }
}

// ── Rows of any size ───────────────────────

const TestPool = buffer_pool_mod.TestPool;

/// A tree and what it has to contain.
const TreeModel = struct {
    tree: BTree,
    random: std.Random,
    /// The value of each key, as a length: all bytes of a value are the low byte of its length.
    lengths: [key_count]?u16 = @splat(null),
    value_length_max: u16,

    const key_count = 400;
    const allocator = std.testing.allocator;

    /// Insert, replace or delete a random row.
    fn change(self: *TreeModel) !void {
        const i = self.random.uintLessThan(usize, key_count);
        var key_buffer: [64]u8 = undefined;
        const key = rowKey(i, &key_buffer);
        if (self.lengths[i] != null) try self.tree.delete(key);
        if (self.lengths[i] == null or self.random.boolean()) {
            // Most rows are small. A few of the others are longer than a page.
            const length_max = if (self.random.uintLessThan(u8, 10) == 0)
                self.value_length_max
            else
                40;
            const length = self.random.uintAtMost(u16, length_max);
            const value = try allocator.alloc(u8, length);
            defer allocator.free(value);
            @memset(value, @truncate(length));
            try self.tree.insert(key, value);
            self.lengths[i] = length;
        } else {
            self.lengths[i] = null;
        }
    }

    /// Keys have different lengths as well, and sort in the order of `i`.
    fn rowKey(i: usize, buffer: *[64]u8) []const u8 {
        const key = std.fmt.bufPrint(buffer, "{d:0>4}", .{i}) catch unreachable; // SAFETY: fits
        const length = key.len + (i * 7) % 50;
        @memset(buffer[key.len..length], 'k');
        return buffer[0..length];
    }

    fn check(self: *TreeModel) !void {
        var forward = Cursor.init(allocator, &self.tree);
        defer forward.deinit();
        try forward.seekFirst();
        for (0..key_count) |i| try self.checkEntry(i, &forward, Cursor.next);
        try std.testing.expect(try forward.next() == null);

        var backward = Cursor.init(allocator, &self.tree);
        defer backward.deinit();
        try backward.seekLast();
        var i: usize = key_count;
        while (i > 0) {
            i -= 1;
            try self.checkEntry(i, &backward, Cursor.prev);
        }
        try std.testing.expect(try backward.prev() == null);
    }

    fn checkEntry(
        self: *TreeModel,
        i: usize,
        cursor: *Cursor,
        comptime step: anytype,
    ) !void {
        var key_buffer: [64]u8 = undefined;
        const key = rowKey(i, &key_buffer);
        const length = self.lengths[i] orelse {
            try std.testing.expect(try self.tree.get(allocator, key) == null);
            return;
        };

        const entry = try step(cursor) orelse return error.RowIsMissing;
        defer allocator.free(entry.key);
        defer allocator.free(entry.value);
        try std.testing.expectEqualStrings(key, entry.key);
        try std.testing.expectEqual(@as(usize, length), entry.value.len);
        for (entry.value) |byte| try std.testing.expectEqual(@as(u8, @truncate(length)), byte);

        const value = try self.tree.get(allocator, key) orelse return error.RowIsMissing;
        defer allocator.free(value);
        try std.testing.expectEqualSlices(u8, entry.value, value);
    }

    fn deleteAll(self: *TreeModel) !void {
        for (&self.lengths, 0..) |*length, i| {
            if (length.* == null) continue;
            var key_buffer: [64]u8 = undefined;
            try self.tree.delete(rowKey(i, &key_buffer));
            length.* = null;
        }
    }
};

test "BTree: random rows of any size, compared with a model" {
    for ([_]u32{ 512, 4096 }) |page_size| {
        for (0..4) |seed| {
            errdefer std.debug.print("page size {d}, seed {d}\n", .{ page_size, seed });
            var fixture: TestPool = undefined;
            // Fewer pages than the tree has, so that pages are evicted and read again.
            try fixture.init(page_size, 24);
            defer fixture.deinit();

            var prng: std.Random.DefaultPrng = .init(seed);
            const root_id = try BTree.create(&fixture.pool);
            var model: TreeModel = .{
                .tree = .init(&fixture.pool, root_id),
                .random = prng.random(),
                .value_length_max = @intCast(page_size * 2),
            };
            for (0..5) |_| {
                for (0..600) |_| try model.change();
                try model.check();
                try fixture.reopen();
                try model.check();
            }
            try std.testing.expectEqual(root_id, model.tree.root_page_id);

            // All pages but the root are free now, and the next rows get them.
            try model.deleteAll();
            try model.check();
            const page_count = fixture.pager.page_count;
            for (0..200) |_| try model.change();
            try model.check();
            try std.testing.expectEqual(page_count, fixture.pager.page_count);
        }
    }
}

test "BTree: a key that is too long for a page is rejected" {
    var fixture: TestPool = undefined;
    try fixture.init(4096, 24);
    defer fixture.deinit();
    var tree = BTree.init(&fixture.pool, try BTree.create(&fixture.pool));

    const key_max = maxKeySize(4096);
    var key: [4096]u8 = @splat('k');
    try std.testing.expectError(error.KeyTooLarge, tree.insert(key[0 .. key_max + 1], "value"));
    // Several of the longest keys, so that pages split.
    for (0..10) |i| {
        key[0] = 'a' + @as(u8, @intCast(i));
        try tree.insert(key[0..key_max], "value");
    }
    for (0..10) |i| {
        key[0] = 'a' + @as(u8, @intCast(i));
        const value = try tree.get(std.testing.allocator, key[0..key_max]) orelse
            return error.RowIsMissing;
        defer std.testing.allocator.free(value);
        try std.testing.expectEqualStrings("value", value);
    }
}

test "BTree: a node with a key that only v1.0.x accepted can be split" {
    const allocator = std.testing.allocator;
    const page_size = 4096;
    var fixture: TestPool = undefined;
    try fixture.init(page_size, 24);
    defer fixture.deinit();
    const pool = &fixture.pool;

    // Two empty leaves under a root with a key of 3000 bytes.
    const left_id = try BTree.create(pool);
    const right_id = try BTree.create(pool);
    const root_id = try BTree.create(pool);
    {
        const left = try pool.fetchPage(left_id);
        defer pool.unpinPage(left_id, true);
        setNextLeaf(left.data, right_id);
        const right = try pool.fetchPage(right_id);
        defer pool.unpinPage(right_id, true);
        setPrevLeaf(right.data, left_id);

        const root = try pool.fetchPage(root_id);
        defer pool.unpinPage(root_id, true);
        const old_key: [3000]u8 = @splat('m');
        initInternalPage(root.data, page_size, root_id);
        setRightChild(root.data, right_id);
        try insertInternalCell(root.data, page_size, 0, 0, left_id, &old_key);
    }

    var tree = BTree.init(pool, root_id);
    var key: [maxKeySize(page_size)]u8 = @splat('k');
    for ("abcdnopq") |first| {
        key[0] = first;
        try tree.insert(&key, &.{first});
    }
    for ("abcdnopq") |first| {
        key[0] = first;
        const value = try tree.get(allocator, &key) orelse return error.RowIsMissing;
        defer allocator.free(value);
        try std.testing.expectEqualStrings(&.{first}, value);
    }
    for ("abcdnopq") |first| {
        key[0] = first;
        try tree.delete(&key);
        try std.testing.expectEqual(null, try tree.get(allocator, &key));
    }
}

test "BTree: a damaged tree that leads back to itself ends in an error" {
    const allocator = std.testing.allocator;
    var fixture: TestPool = undefined;
    try fixture.init(512, 24);
    defer fixture.deinit();
    const pool = &fixture.pool;
    var tree = BTree.init(pool, try BTree.create(pool));
    for (0..100) |i| {
        var key: [8]u8 = undefined;
        std.mem.writeInt(u64, &key, i, .big);
        try tree.insert(&key, "some text to fill the page");
    }

    // The last leaf leads to the first one.
    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekLast();
    const last_id = cursor.page_id;
    try cursor.seekFirst();
    {
        const last = try pool.fetchPage(last_id);
        defer pool.unpinPage(last_id, true);
        setNextLeaf(last.data, cursor.page_id);
    }
    const result = while (true) {
        const entry = cursor.next() catch |err| break err;
        allocator.free(entry.?.key);
        allocator.free(entry.?.value);
    };
    try std.testing.expectEqual(error.PageCorrupt, result);

    // The root is its own child.
    {
        const root = try pool.fetchPage(tree.root_page_id);
        defer pool.unpinPage(tree.root_page_id, true);
        setRightChild(root.data, tree.root_page_id);
    }
    const key: [8]u8 = @splat(0xFF);
    try std.testing.expectError(error.PageCorrupt, tree.get(allocator, &key));
    try std.testing.expectError(error.PageCorrupt, tree.insert(&key, "value"));
    try std.testing.expectError(error.PageCorrupt, tree.delete(&key));
    try std.testing.expectError(error.PageCorrupt, cursor.seek(&key));
    try std.testing.expectError(error.PageCorrupt, cursor.seekLast());
}

test "BTree cursor passes over leaves without rows" {
    const allocator = std.testing.allocator;
    var fixture: TestPool = undefined;
    try fixture.init(512, 100);
    defer fixture.deinit();
    var tree = BTree.init(&fixture.pool, try BTree.create(&fixture.pool));
    for (0..60) |i| {
        var key_buffer: [64]u8 = undefined;
        try tree.insert(TreeModel.rowKey(i, &key_buffer), "value");
    }

    // Empty the second leaf, as v1.0.x could leave one behind.
    const second_leaf = blk: {
        var cursor = Cursor.init(allocator, &tree);
        defer cursor.deinit();
        try cursor.seekFirst();
        const frame = try fixture.pool.fetchPage(cursor.page_id);
        defer fixture.pool.unpinPage(cursor.page_id, false);
        break :blk getNextLeaf(frame.data);
    };
    const rows_removed = blk: {
        const frame = try fixture.pool.fetchPage(second_leaf);
        defer fixture.pool.unpinPage(second_leaf, true);
        var header = try frame.getHeader();
        const cell_count = header.cell_count;
        header.cell_count = 0;
        header.serialize(frame.data[0..PAGE_HEADER_SIZE]);
        break :blk cell_count;
    };
    try std.testing.expect(rows_removed > 0);

    var cursor = Cursor.init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();
    var rows: usize = 0;
    while (try cursor.next()) |entry| : (rows += 1) {
        allocator.free(entry.key);
        allocator.free(entry.value);
    }
    try std.testing.expectEqual(60 - @as(usize, rows_removed), rows);
}
