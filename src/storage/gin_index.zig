//! An index that lists what is in the values of a column: the elements of arrays, the keys and
//! values of JSON documents and the words of texts. It finds the rows that contain all elements of
//! a query.
//!
//! Each element of each row is an entry of a B+Tree, see `Entry`. The rows of an element are next
//! to each other, in the order of their keys. An operator class says what the elements of a value
//! are. A row that the index finds may still not be one that the query wants, so the caller checks
//! each of them.
//!
//! In Silica 2.0, the elements were in the root page alone, which had room for a few dozen of them.
//! `isOld` knows such an index, and `renew` makes an empty one of it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const btree = @import("btree.zig");
const BTree = btree.BTree;
const Cursor = btree.Cursor;
const json = @import("../sql/json.zig");
const page_mod = @import("page.zig");
const page_header_size = page_mod.PAGE_HEADER_SIZE;
const pages_mod = @import("pages.zig");
const Pages = pages_mod.Pages;
const TestPages = pages_mod.TestPages;

/// The key of a row in its table.
pub const RowKey = [8]u8;

// ── The index ──

/// The key of an entry: the element, and then the row.
const Entry = struct {
    /// An element of more bytes is there with its first ones, its length and a hash.
    const element_length_max = 48;
    const start_length = 32;
    /// Stands where a short element has its length.
    const long_mark = 0xff;
    const length_max = 1 + element_length_max + @sizeOf(RowKey);

    comptime {
        assert(start_length + 4 + 8 <= element_length_max);
        assert(length_max <= btree.maxKeySize(page_mod.MIN_PAGE_SIZE));
    }

    bytes: [length_max]u8,
    element_end: usize,

    /// Without a row.
    fn of(element: []const u8) Entry {
        // SAFETY: only the bytes before `element_end` are read, and this writes them.
        var self: Entry = .{ .bytes = undefined, .element_end = 0 };
        if (element.len <= element_length_max) {
            self.add(&.{@intCast(element.len)});
            self.add(element);
        } else {
            self.add(&.{long_mark});
            self.add(element[0..start_length]);
            self.add(std.mem.asBytes(&std.mem.nativeToLittle(u32, @truncate(element.len))));
            const hash = std.hash.Wyhash.hash(0, element);
            self.add(std.mem.asBytes(&std.mem.nativeToLittle(u64, hash)));
        }
        return self;
    }

    fn add(self: *Entry, part: []const u8) void {
        @memcpy(self.bytes[self.element_end..][0..part.len], part);
        self.element_end += part.len;
    }

    fn elementPart(self: *const Entry) []const u8 {
        return self.bytes[0..self.element_end];
    }

    /// The whole key. It is good until the next call.
    fn withRow(self: *Entry, row: *const RowKey) []const u8 {
        self.bytes[self.element_end..][0..row.len].* = row.*;
        return self.bytes[0 .. self.element_end + row.len];
    }
};

pub const GIN = struct {
    allocator: Allocator,
    pages: *Pages,
    root_page_id: u32,
    opclass: OpClass,

    pub fn init(
        allocator: Allocator,
        pages: *Pages,
        root_page_id: u32,
        opclass: OpClass,
    ) GIN {
        return .{
            .allocator = allocator,
            .pages = pages,
            .root_page_id = root_page_id,
            .opclass = opclass,
        };
    }

    /// Make a new, empty index and return its root page, which it keeps.
    pub fn create(pages: *Pages) !u32 {
        return BTree.create(pages);
    }

    /// The pages of an index, once each. Fails if one of them is damaged.
    pub fn listPages(pages: *Pages, gpa: Allocator, root_page_id: u32) ![]const u32 {
        if (try isOld(pages, root_page_id)) return listOldPages(pages, gpa, root_page_id);
        var tree: BTree = .init(pages, root_page_id);
        return tree.listPages(gpa);
    }

    /// Add the elements of a value of a row. It is no error if some are there already.
    pub fn insert(self: *GIN, value: []const u8, row: *const RowKey) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        var tree: BTree = .init(self.pages, self.root_page_id);
        for (try self.opclass.extractValue(arena.allocator(), value)) |element| {
            var entry: Entry = .of(element);
            tree.insert(entry.withRow(row), "") catch |err|
                if (err != error.DuplicateKey) return err;
        }
    }

    /// Remove the elements of a value of a row. It is no error if some are not there.
    pub fn delete(self: *GIN, value: []const u8, row: *const RowKey) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        var tree: BTree = .init(self.pages, self.root_page_id);
        for (try self.opclass.extractValue(arena.allocator(), value)) |element| {
            var entry: Entry = .of(element);
            tree.delete(entry.withRow(row)) catch |err|
                if (err != error.KeyNotFound) return err;
        }
    }

    /// The rows that have all elements of a query, in the order of their keys. The caller owns
    /// them. `NoElements` if the query has none, because the index does not know all rows.
    pub fn search(self: *GIN, query: []const u8) ![]RowKey {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        var tree: BTree = .init(self.pages, self.root_page_id);
        const elements = try self.opclass.extractQuery(arena.allocator(), query);
        if (elements.len == 0) return error.NoElements;
        const lists = try arena.allocator().alloc(RowList, elements.len);
        for (lists, elements) |*list, element| {
            list.* = .{ .entry = .of(element), .cursor = .init(self.allocator, &tree) };
        }
        defer for (lists) |*list| list.cursor.deinit();

        var rows: std.ArrayList(RowKey) = .empty;
        errdefer rows.deinit(self.allocator);
        var wanted: RowKey = @splat(0);
        while (try findCommon(lists, &wanted)) {
            try rows.append(self.allocator, wanted);
            if (!try lists[0].next()) break;
            wanted = lists[0].row;
        }
        return rows.toOwnedSlice(self.allocator);
    }

    /// Change `wanted` to the first row from there on that all lists have. False if there is none.
    fn findCommon(lists: []RowList, wanted: *RowKey) !bool {
        var agreed: usize = 0;
        while (agreed < lists.len) {
            const list = &lists[agreed];
            if (!try list.moveTo(wanted)) return false;
            if (std.mem.eql(u8, &list.row, wanted)) {
                agreed += 1;
            } else {
                wanted.* = list.row;
                agreed = 0;
            }
        }
        return true;
    }
};

/// The rows of one element.
const RowList = struct {
    entry: Entry,
    cursor: Cursor,
    /// Where the list stands, once `moveTo` or `next` has said that there is a row.
    row: RowKey = @splat(0),
    has_row: bool = false,

    /// How many rows to pass before a search from the root of the tree is the faster way.
    const steps_max = 16;

    /// Go on to the first row that is not before `wanted`. False if there is none.
    fn moveTo(self: *RowList, wanted: *const RowKey) !bool {
        if (self.has_row) {
            if (!self.isBefore(wanted)) return true;
            for (0..steps_max) |_| {
                if (!try self.next()) return false;
                if (!self.isBefore(wanted)) return true;
            }
        }
        try self.cursor.seek(self.entry.withRow(wanted));
        return self.next();
    }

    fn isBefore(self: *const RowList, wanted: *const RowKey) bool {
        return std.mem.order(u8, &self.row, wanted) == .lt;
    }

    fn next(self: *RowList) !bool {
        self.has_row = false;
        const found = try self.cursor.next() orelse return false;
        defer self.cursor.freeEntry(found);
        const element = self.entry.elementPart();
        if (!std.mem.startsWith(u8, found.key, element)) return false;
        if (found.key.len != element.len + @sizeOf(RowKey)) return error.PageCorrupt;
        self.row = found.key[element.len..][0..@sizeOf(RowKey)].*;
        self.has_row = true;
        return true;
    }
};

// ── Indexes of Silica 2.0 ──
//
// Behind the header of the root page were the count of the elements (u16), two free bytes and six
// bytes for each element: its length (u16) and where its rows are (u32). That was a count of rows
// in the page itself or, with the highest bit, the first page of a chain. Each page of a chain had
// a count (u32) and the next page (u32) behind its header.

const old_elements_offset = page_header_size + 4;
const old_element_size = 6;
const chain_bit: u32 = 1 << 31;

/// Whether an index has the form of Silica 2.0, so that nothing here can read it. One without
/// elements looks the same in both.
pub fn isOld(pages: *Pages, root_page_id: u32) !bool {
    const root = try pages.view(root_page_id);
    defer pages.release(root);
    const header = try root.header();
    // The first leaf of a tree that has no entries has no neighbors either.
    return header.page_type == .leaf and header.cell_count == 0 and oldCount(root.data) > 0;
}

/// Make an empty index of an old one, with the same root page.
pub fn renew(pages: *Pages, gpa: Allocator, root_page_id: u32) !void {
    assert(try isOld(pages, root_page_id));
    const page_ids = try listOldPages(pages, gpa, root_page_id);
    defer gpa.free(page_ids);
    for (page_ids) |page_id| if (page_id != root_page_id) try pages.free(page_id);
    const root = try pages.edit(root_page_id);
    defer pages.releaseEdit(root);
    btree.initLeafPage(root.data, pages.page_size, root_page_id);
}

fn listOldPages(pages: *Pages, gpa: Allocator, root_page_id: u32) ![]const u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    try ids.append(gpa, root_page_id);
    const root = try pages.view(root_page_id);
    defer pages.release(root);
    const count = oldCount(root.data);
    if (old_elements_offset + count * old_element_size > root.data.len) return error.PageCorrupt;
    for (0..count) |i| {
        const place = old_elements_offset + i * old_element_size + 2;
        const rows = std.mem.readInt(u32, root.data[place..][0..4], .little);
        if (rows & chain_bit == 0) continue;
        var next_id = rows & ~chain_bit;
        while (next_id != 0) {
            if (ids.items.len > pages.pageCount()) return error.PageCorrupt; // A ring.
            try ids.append(gpa, next_id);
            const page = try pages.view(next_id);
            defer pages.release(page);
            _ = try page.header();
            next_id = std.mem.readInt(u32, page.data[page_header_size + 4 ..][0..4], .little);
        }
    }
    try pages_mod.checkDistinct(ids.items);
    return ids.toOwnedSlice(gpa);
}

fn oldCount(root: []const u8) usize {
    return std.mem.readInt(u16, root[page_header_size..][0..2], .little);
}

// ── Operator classes ──

pub const OpClassError = error{ InvalidKey, OutOfMemory };

/// What the elements of a value are, and those of a query. The caller owns the slice and each
/// element.
pub const OpClass = struct {
    extractValue: *const fn (gpa: Allocator, value: []const u8) OpClassError![][]const u8,
    extractQuery: *const fn (gpa: Allocator, query: []const u8) OpClassError![][]const u8,
};

// ── Real-world Operator Class: JsonbOpsOpClass ───────────────

/// JsonbOpsOpClass — operator class for `jsonb_ops`: GIN support for the
/// `@>` (containment) operator on JSON/JSONB columns.
///
/// `column_value` and `query_value` are JSONB, JSON or a TEXT that holds JSON, in the form of
/// `serializeValueBytes`: `[tag][u32 len LE][json text bytes]`.
///
/// Indexed entries are produced by a recursive walk shared by extractValue
/// AND extractQuery — this is required for soundness: `@>` GIN-accelerated
/// scans must never produce false negatives, which holds as long as every
/// key/kv-pair/element the query's own walk would emit is also emitted by
/// the row's walk whenever the row genuinely contains the query (recursive
/// containment implies the same entries appear somewhere in the row's own
/// flattened entry set, just not necessarily at the same nesting depth —
/// that's why this opclass is lossy and a downstream recheck against the
/// real containment is mandatory, never optional).
///
/// Entry shapes (each is its own GIN key):
///   - object key existence, any depth:      0x01 ++ u32 keylen ++ key
///   - object key + scalar value, any depth: 0x02 ++ u32 keylen ++ key ++ scalarEncode(value)
///   - array scalar element, any depth:      0x03 ++ scalarEncode(value)
/// - bare scalar document root:            0x03 ++ scalarEncode(value) (same shape as array element
/// — the "this scalar exists" query is identical either way)
///
/// `scalarEncode` is a local tag+payload scheme (independent of executor.zig's):
///   0x00 null, 0x01 bool (1B), 0x02 integer i64 LE (8B), 0x03 any other number as f64-bits LE
///   (8B), 0x04 string (u32 len + bytes). Equal numbers, such as 1 and 1.0, have the same bytes.
pub const JsonbOpsOpClass = struct {
    fn appendString(
        gpa: Allocator,
        entry: *std.ArrayList(u8),
        string: []const u8,
    ) OpClassError!void {
        const bytes = json.stringBytes(gpa, string) catch |err| return keyError(err);
        defer gpa.free(bytes);
        std.mem.writeInt(u32, try entry.addManyAsArray(gpa, 4), @intCast(bytes.len), .little);
        try entry.appendSlice(gpa, bytes);
    }

    fn keyError(err: json.Error) OpClassError {
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    }

    fn scalarEncode(
        gpa: Allocator,
        entry: *std.ArrayList(u8),
        text: []const u8,
    ) OpClassError!void {
        switch (json.kindOf(text)) {
            .null => try entry.append(gpa, 0x00),
            .boolean => try entry.appendSlice(gpa, &.{ 0x01, @intFromBool(text[0] == 't') }),
            .number => {
                const point = std.mem.findScalar(u8, text, '.') orelse text.len;
                const is_whole = std.mem.findNone(u8, text[point..], ".0") == null;
                const integer = std.fmt.parseInt(i64, text[0..point], 10) catch null;
                if (is_whole and integer != null) {
                    try entry.append(gpa, 0x02);
                    std.mem.writeInt(i64, try entry.addManyAsArray(gpa, 8), integer.?, .little);
                    return;
                }
                const real = std.fmt.parseFloat(f64, text) catch return error.InvalidKey;
                try entry.append(gpa, 0x03);
                const bits: u64 = @bitCast(real);
                std.mem.writeInt(u64, try entry.addManyAsArray(gpa, 8), bits, .little);
            },
            .string => {
                try entry.append(gpa, 0x04);
                try appendString(gpa, entry, text);
            },
            .object, .array => return error.InvalidKey, // scalarEncode is for leaf values only.
        }
    }

    fn isScalar(text: []const u8) bool {
        const kind = json.kindOf(text);
        return kind != .object and kind != .array;
    }

    /// Append an entry: its shape, a key if it has one, and a scalar if it has one.
    fn addEntry(
        gpa: Allocator,
        entries: *std.ArrayList([]const u8),
        shape: u8,
        key: ?[]const u8,
        scalar: ?[]const u8,
    ) OpClassError!void {
        var entry: std.ArrayList(u8) = .empty;
        defer entry.deinit(gpa);
        try entry.append(gpa, shape);
        if (key) |string| try appendString(gpa, &entry, string);
        if (scalar) |text| try scalarEncode(gpa, &entry, text);
        const bytes = try entry.toOwnedSlice(gpa);
        errdefer gpa.free(bytes);
        try entries.append(gpa, bytes);
    }

    /// Append the entries for every key, member and array element at every depth. A scalar alone
    /// has none here, because the array or the object that has it makes the entry.
    fn walk(
        gpa: Allocator,
        text: []const u8,
        entries: *std.ArrayList([]const u8),
    ) OpClassError!void {
        switch (json.kindOf(text)) {
            .object => {
                var members: json.Members = .init(text);
                while (members.next()) |member| {
                    try addEntry(gpa, entries, 0x01, member.key, null);
                    if (isScalar(member.value)) {
                        try addEntry(gpa, entries, 0x02, member.key, member.value);
                    } else try walk(gpa, member.value, entries);
                }
            },
            .array => {
                var items: json.Items = .init(text);
                while (items.next()) |item| {
                    if (isScalar(item)) {
                        try addEntry(gpa, entries, 0x03, null, item);
                    } else try walk(gpa, item, entries);
                }
            },
            else => {},
        }
    }

    /// The entries of a document, one GIN key for each (see the type doc comment for the shapes).
    pub fn extractValue(
        allocator: Allocator,
        column_value: []const u8,
    ) OpClassError![][]const u8 {
        if (column_value.len < 5) return error.InvalidKey;
        switch (column_value[0]) {
            0x03, 0x11, 0x12 => {},
            else => return error.InvalidKey,
        }
        const len = std.mem.readInt(u32, column_value[1..5], .little);
        if (column_value.len < 5 + @as(usize, len)) return error.InvalidKey;
        const text = json.normalized(allocator, column_value[5..][0..len]) catch |err|
            return keyError(err);
        defer allocator.free(text);

        var entries: std.ArrayList([]const u8) = .empty;
        errdefer {
            for (entries.items) |entry| allocator.free(entry);
            entries.deinit(allocator);
        }
        if (isScalar(text)) {
            try addEntry(allocator, &entries, 0x03, null, text);
        } else try walk(allocator, text, &entries);
        return try entries.toOwnedSlice(allocator);
    }

    /// Query-side extraction: identical format/semantics to extractValue —
    /// the right-hand side of `@>` is serialized the same way and must
    /// share the exact same recursive walker for soundness (see type doc).
    pub fn extractQuery(
        allocator: Allocator,
        query_value: []const u8,
    ) OpClassError![][]const u8 {
        return extractValue(allocator, query_value);
    }

    pub fn getOpClass() OpClass {
        return .{
            .extractValue = extractValue,
            .extractQuery = extractQuery,
        };
    }
};

// ── Real-world Operator Class: TsvectorOpsOpClass ──────────────

/// TsvectorOpsOpClass — operator class for `tsvector_ops`: GIN support for
/// full-text search with `@@` (match) operator on TSVECTOR columns.
///
/// Wire format:
///   - tsvector column value: tag 0x0F + u32 LE len + text bytes
///     Text format: space-separated sorted-unique lexemes from textToTsvector
///     (lowercased, stemmed, stop-word-filtered)
///   - tsquery query value: tag 0x10 + u32 LE len + text bytes
///     Text format: space-ampersand-space joined lexemes from textToTsquery
///     (lowercased, stemmed, stop-word-filtered; AND-only semantics currently)
///
/// Each lexeme in the text becomes one GIN key (indexed separately).
/// All words of a query have to be in a row that matches it.
pub const TsvectorOpsOpClass = struct {
    /// Extract lexemes from a tsvector column value.
    /// Input format: [0x0F][u32 len LE][text bytes]
    /// Text format: space-separated lexemes (e.g., "cat dog run")
    /// Returns: slice of duped lexemes, one per GIN key.
    /// Empty text → empty slice (not an error).
    pub fn extractValue(
        allocator: Allocator,
        column_value: []const u8,
    ) OpClassError![][]const u8 {
        // Validate tag and length prefix
        if (column_value.len < 5 or column_value[0] != 0x0F) return error.InvalidKey;
        const len = std.mem.readInt(u32, column_value[1..5], .little);
        if (column_value.len < 5 + @as(usize, len)) return error.InvalidKey;

        const text = column_value[5..][0..len];

        // If empty text, return empty slice
        if (text.len == 0) {
            const keys = try allocator.alloc([]const u8, 0);
            return keys;
        }

        // Split on single space " "
        var lexemes = std.ArrayList([]const u8).empty;
        errdefer {
            for (lexemes.items) |lex| allocator.free(lex);
            lexemes.deinit(allocator);
        }

        var pos: usize = 0;
        while (pos < text.len) {
            // Find next space starting from pos
            var sep_pos: ?usize = null;
            var i = pos;
            while (i < text.len) {
                if (text[i] == ' ') {
                    sep_pos = i;
                    break;
                }
                i += 1;
            }

            if (sep_pos) |sep| {
                // Found separator
                const lexeme = text[pos..sep];
                if (lexeme.len > 0) {
                    const lex_dup = try allocator.dupe(u8, lexeme);
                    lexemes.append(allocator, lex_dup) catch |err| {
                        allocator.free(lex_dup);
                        return err;
                    };
                }
                pos = sep + 1;
            } else {
                // No more separators
                if (pos < text.len) {
                    const lexeme = text[pos..];
                    if (lexeme.len > 0) {
                        const lex_dup = try allocator.dupe(u8, lexeme);
                        lexemes.append(allocator, lex_dup) catch |err| {
                            allocator.free(lex_dup);
                            return err;
                        };
                    }
                }
                break;
            }
        }

        return try lexemes.toOwnedSlice(allocator);
    }

    /// Extract lexemes from a tsquery query value.
    /// Input format: [0x10][u32 len LE][text bytes]
    /// Text format: space-ampersand-space joined lexemes (e.g., "cat & dog & run")
    /// Returns: slice of duped lexemes, one per GIN key.
    /// Empty text → empty slice (not an error).
    pub fn extractQuery(
        allocator: Allocator,
        query_value: []const u8,
    ) OpClassError![][]const u8 {
        // Validate tag and length prefix
        if (query_value.len < 5 or query_value[0] != 0x10) return error.InvalidKey;
        const len = std.mem.readInt(u32, query_value[1..5], .little);
        if (query_value.len < 5 + @as(usize, len)) return error.InvalidKey;

        const text = query_value[5..][0..len];

        // If empty text, return empty slice
        if (text.len == 0) {
            const keys = try allocator.alloc([]const u8, 0);
            return keys;
        }

        // Split on " & " (space-ampersand-space)
        var lexemes = std.ArrayList([]const u8).empty;
        errdefer {
            for (lexemes.items) |lex| allocator.free(lex);
            lexemes.deinit(allocator);
        }

        var pos: usize = 0;
        while (pos < text.len) {
            // Find next " & " starting from pos
            var sep_pos: ?usize = null;
            var i = pos;
            while (i + 3 <= text.len) {
                if (text[i] == ' ' and text[i + 1] == '&' and text[i + 2] == ' ') {
                    sep_pos = i;
                    break;
                }
                i += 1;
            }

            if (sep_pos) |sep| {
                // Found separator
                const lexeme = text[pos..sep];
                if (lexeme.len > 0) {
                    const lex_dup = try allocator.dupe(u8, lexeme);
                    lexemes.append(allocator, lex_dup) catch |err| {
                        allocator.free(lex_dup);
                        return err;
                    };
                }
                pos = sep + 3;
            } else {
                // No more separators
                if (pos < text.len) {
                    const lexeme = text[pos..];
                    if (lexeme.len > 0) {
                        const lex_dup = try allocator.dupe(u8, lexeme);
                        lexemes.append(allocator, lex_dup) catch |err| {
                            allocator.free(lex_dup);
                            return err;
                        };
                    }
                }
                break;
            }
        }

        return try lexemes.toOwnedSlice(allocator);
    }

    pub fn getOpClass() OpClass {
        return .{
            .extractValue = extractValue,
            .extractQuery = extractQuery,
        };
    }
};

// ── JsonbOpsOpClass ──

test "JsonbOpsOpClass extractValue simple object with integer and string keys" {
    const allocator = std.testing.allocator;

    // JSON: {"a":1,"b":"hi"}
    // Wire format: [0x03, len(u32 LE), json text]
    const json_text = "{\"a\":1,\"b\":\"hi\"}";
    var input: [5 + json_text.len]u8 = undefined;
    input[0] = 0x03; // tag
    std.mem.writeInt(u32, input[1..5], @intCast(json_text.len), .little);
    @memcpy(input[5..], json_text);

    const keys = try JsonbOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Expected: key-exists for "a", key-value for "a"(1), key-exists for "b", key-value for
    // "b"("hi")
    // That's 4 entries total
    try std.testing.expectEqual(@as(usize, 4), keys.len);

    // Verify first entry is key-exists for "a": 0x01 + u32(1) + "a"
    try std.testing.expectEqual(@as(u8, 0x01), keys[0][0]);
    const a_keylen = std.mem.readInt(u32, keys[0][1..5], .little);
    try std.testing.expectEqual(@as(u32, 1), a_keylen);
    try std.testing.expectEqualSlices(u8, "a", keys[0][5..6]);
}

test "JsonbOpsOpClass extractValue nested object" {
    const allocator = std.testing.allocator;

    // JSON: {"a":{"b":1}}
    // Outer key "a" should have key-exists only (value is object, not scalar)
    // Inner key "b" should have key-exists and key-value (value is scalar 1)
    const json_text = "{\"a\":{\"b\":1}}";
    var input: [5 + json_text.len]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], @intCast(json_text.len), .little);
    @memcpy(input[5..], json_text);

    const keys = try JsonbOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Expected: key-exists for "a", key-exists for "b", key-value for "b"(1)
    try std.testing.expect(keys.len >= 3);
}

test "JsonbOpsOpClass extractValue array of scalars" {
    const allocator = std.testing.allocator;

    // JSON: [1,2,3]
    // Should produce: element-scalar for 1, element-scalar for 2, element-scalar for 3
    const json_text = "[1,2,3]";
    var input: [5 + json_text.len]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], @intCast(json_text.len), .little);
    @memcpy(input[5..], json_text);

    const keys = try JsonbOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Array elements should produce entries
    try std.testing.expect(keys.len >= 3);
}

test "JsonbOpsOpClass extractValue array containing object" {
    const allocator = std.testing.allocator;

    // JSON: [{"x":1}]
    // Should produce both object key entries and array element entries
    const json_text = "[{\"x\":1}]";
    var input: [5 + json_text.len]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], @intCast(json_text.len), .little);
    @memcpy(input[5..], json_text);

    const keys = try JsonbOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Should have entries for the nested key "x"
    try std.testing.expect(keys.len >= 2);
}

test "JsonbOpsOpClass extractValue bare scalar root" {
    const allocator = std.testing.allocator;

    // JSON: 5 (bare scalar)
    // Should produce exactly one entry: 0x03 + scalarEncode(5)
    const json_text = "5";
    var input: [5 + json_text.len]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], @intCast(json_text.len), .little);
    @memcpy(input[5..], json_text);

    const keys = try JsonbOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    try std.testing.expectEqual(@as(usize, 1), keys.len);
    try std.testing.expectEqual(@as(u8, 0x03), keys[0][0]); // array-element-scalar tag
}

test "JsonbOpsOpClass extractValue malformed tag" {
    const allocator = std.testing.allocator;

    // Wrong leading tag (not 0x03)
    var input: [10]u8 = undefined;
    input[0] = 0x01; // integer tag, not text
    std.mem.writeInt(u32, input[1..5], 5, .little);

    const result = JsonbOpsOpClass.extractValue(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "JsonbOpsOpClass extractValue truncated length prefix" {
    const allocator = std.testing.allocator;

    // Tag 0x03 claims more bytes than actually present
    var input: [5]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], 1000, .little); // claims 1000 bytes

    const result = JsonbOpsOpClass.extractValue(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "JsonbOpsOpClass extractValue non-JSON text" {
    const allocator = std.testing.allocator;

    // Valid tag 0x03 but invalid JSON text
    const invalid_json = "not { valid json";
    var input: [5 + invalid_json.len]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], @intCast(invalid_json.len), .little);
    @memcpy(input[5..], invalid_json);

    const result = JsonbOpsOpClass.extractValue(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "JsonbOpsOpClass extractQuery equivalence with extractValue" {
    const allocator = std.testing.allocator;

    // JSON: {"key":"value"}
    const json_text = "{\"key\":\"value\"}";
    var input: [5 + json_text.len]u8 = undefined;
    input[0] = 0x03;
    std.mem.writeInt(u32, input[1..5], @intCast(json_text.len), .little);
    @memcpy(input[5..], json_text);

    const value_keys = try JsonbOpsOpClass.extractValue(allocator, &input);
    defer {
        for (value_keys) |key| allocator.free(key);
        allocator.free(value_keys);
    }

    const query_keys = try JsonbOpsOpClass.extractQuery(allocator, &input);
    defer {
        for (query_keys) |key| allocator.free(key);
        allocator.free(query_keys);
    }

    try std.testing.expectEqual(value_keys.len, query_keys.len);
}

// ── Operator Class: TsvectorOpsOpClass Tests ────────────────
// TsvectorOpsOpClass implements tsvector_ops: full-text search with tsvector
// column values and tsquery predicates. Supports only strategy 0 (@@).
// Wire format: tag 0x0F (tsvector) or 0x10 (tsquery), u32 LE len + raw text.
// tsvector: space-separated sorted-unique lexemes (e.g. "cat dog run")
// tsquery: space-ampersand-space joined lexemes (e.g. "cat & dog & run")

test "TsvectorOpsOpClass extractValue single lexeme" {
    const allocator = std.testing.allocator;

    // tsvector with single lexeme: "hello"
    const text = "hello";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x0F; // tsvector tag
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    try std.testing.expectEqual(@as(usize, 1), keys.len);
    try std.testing.expectEqualSlices(u8, "hello", keys[0]);
}

test "TsvectorOpsOpClass extractValue multiple lexemes" {
    const allocator = std.testing.allocator;

    // tsvector with multiple space-separated lexemes: "cat dog run"
    const text = "cat dog run";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x0F;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractValue(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    try std.testing.expectEqual(@as(usize, 3), keys.len);
    try std.testing.expectEqualSlices(u8, "cat", keys[0]);
    try std.testing.expectEqualSlices(u8, "dog", keys[1]);
    try std.testing.expectEqualSlices(u8, "run", keys[2]);
}

test "TsvectorOpsOpClass extractValue empty tsvector" {
    const allocator = std.testing.allocator;

    // Empty tsvector text (valid, 0 keys)
    const text = "";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x0F;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);

    const keys = try TsvectorOpsOpClass.extractValue(allocator, &input);
    defer allocator.free(keys);

    try std.testing.expectEqual(@as(usize, 0), keys.len);
}

test "TsvectorOpsOpClass extractValue wrong tag rejected" {
    const allocator = std.testing.allocator;

    // Wrong tag (0x03 instead of 0x0F)
    const text = "hello";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x03; // text tag, not tsvector
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const result = TsvectorOpsOpClass.extractValue(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "TsvectorOpsOpClass extractValue truncated length prefix" {
    const allocator = std.testing.allocator;

    // Only 1 byte (tag) but no length prefix
    var input: [1]u8 = undefined;
    input[0] = 0x0F;

    const result = TsvectorOpsOpClass.extractValue(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "TsvectorOpsOpClass extractValue length exceeds buffer" {
    const allocator = std.testing.allocator;

    // Length prefix claims more bytes than actually present
    var input: [5]u8 = undefined;
    input[0] = 0x0F;
    std.mem.writeInt(u32, input[1..5], 1000, .little); // claims 1000 bytes

    const result = TsvectorOpsOpClass.extractValue(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "TsvectorOpsOpClass extractQuery single lexeme" {
    const allocator = std.testing.allocator;

    // tsquery with single lexeme: "hello"
    const text = "hello";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10; // tsquery tag
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractQuery(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    try std.testing.expectEqual(@as(usize, 1), keys.len);
    try std.testing.expectEqualSlices(u8, "hello", keys[0]);
}

test "TsvectorOpsOpClass extractQuery multiple lexemes with AND" {
    const allocator = std.testing.allocator;

    // tsquery with multiple lexemes joined by " & ": "cat & dog & run"
    const text = "cat & dog & run";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractQuery(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    try std.testing.expectEqual(@as(usize, 3), keys.len);
    try std.testing.expectEqualSlices(u8, "cat", keys[0]);
    try std.testing.expectEqualSlices(u8, "dog", keys[1]);
    try std.testing.expectEqualSlices(u8, "run", keys[2]);
}

test "TsvectorOpsOpClass extractQuery empty tsquery" {
    const allocator = std.testing.allocator;

    // Empty tsquery text (valid, 0 keys)
    const text = "";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);

    const keys = try TsvectorOpsOpClass.extractQuery(allocator, &input);
    defer allocator.free(keys);

    try std.testing.expectEqual(@as(usize, 0), keys.len);
}

test "TsvectorOpsOpClass extractQuery wrong tag rejected" {
    const allocator = std.testing.allocator;

    // Wrong tag (0x03 instead of 0x10)
    const text = "hello";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x03; // text tag, not tsquery
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const result = TsvectorOpsOpClass.extractQuery(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "TsvectorOpsOpClass extractQuery truncated length prefix" {
    const allocator = std.testing.allocator;

    // Only 1 byte (tag) but no length prefix
    var input: [1]u8 = undefined;
    input[0] = 0x10;

    const result = TsvectorOpsOpClass.extractQuery(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "TsvectorOpsOpClass extractQuery length exceeds buffer" {
    const allocator = std.testing.allocator;

    // Length prefix claims more bytes than actually present (for tsquery tag 0x10)
    var input: [5]u8 = undefined;
    input[0] = 0x10; // tsquery tag
    std.mem.writeInt(u32, input[1..5], 1000, .little); // claims 1000 bytes

    const result = TsvectorOpsOpClass.extractQuery(allocator, &input);
    try std.testing.expectError(error.InvalidKey, result);
}

test "TsvectorOpsOpClass extractQuery leading separator produces one key" {
    const allocator = std.testing.allocator;

    // tsquery with leading separator: " & cat"
    // Bug: current code produces 2 keys (empty string and "cat")
    // Expected: exactly 1 key "cat"
    const text = " & cat";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractQuery(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Should be exactly 1 key "cat", not 2 keys with empty string first
    try std.testing.expectEqual(@as(usize, 1), keys.len);
    try std.testing.expectEqualSlices(u8, "cat", keys[0]);
}

test "TsvectorOpsOpClass extractQuery trailing separator produces one key" {
    const allocator = std.testing.allocator;

    // tsquery with trailing separator: "cat & "
    // Bug: current code produces 2 keys ("cat" and empty string)
    // Expected: exactly 1 key "cat"
    const text = "cat & ";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractQuery(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Should be exactly 1 key "cat", not 2 keys with empty string at end
    try std.testing.expectEqual(@as(usize, 1), keys.len);
    try std.testing.expectEqualSlices(u8, "cat", keys[0]);
}

test "TsvectorOpsOpClass extractQuery consecutive separators produces correct count" {
    const allocator = std.testing.allocator;

    // tsquery with consecutive separators: "cat &  & dog"
    // (double space before the & and after)
    // Bug: current code produces 3 keys ("cat", empty string, "dog")
    // Expected: exactly 2 keys "cat" and "dog"
    const text = "cat &  & dog";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const keys = try TsvectorOpsOpClass.extractQuery(allocator, &input);
    defer {
        for (keys) |key| allocator.free(key);
        allocator.free(keys);
    }

    // Should be exactly 2 keys "cat" and "dog", no empty key in between
    try std.testing.expectEqual(@as(usize, 2), keys.len);
    try std.testing.expectEqualSlices(u8, "cat", keys[0]);
    try std.testing.expectEqualSlices(u8, "dog", keys[1]);
}

// ────────────────────────────────
// Allocation Failure Tests for Opclass Functions
// ────────────────────────────────

test "TsvectorOpsOpClass extractValue allocation failure on lexeme dupe" {
    // Use FailingAllocator to trigger allocation failure during lexeme duplication
    // Verify that cleanup doesn't leak (detected by testing.allocator's own leak detection)
    const backing_allocator = std.testing.allocator;
    var failing_allocator = std.testing.FailingAllocator.init(backing_allocator, .{
        .fail_index = 1, // Fail on the SECOND allocation (first is ArrayList init)
    });

    // tsvector with 3 lexemes
    const text = "cat dog run";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x0F;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const result = TsvectorOpsOpClass.extractValue(failing_allocator.allocator(), &input);

    // Should fail gracefully with OutOfMemory
    try std.testing.expectError(error.OutOfMemory, result);
}

test "TsvectorOpsOpClass extractQuery allocation failure on lexeme dupe" {
    // Use FailingAllocator to trigger allocation failure during lexeme duplication
    // This tests the " & " separator splitting path
    const backing_allocator = std.testing.allocator;
    var failing_allocator = std.testing.FailingAllocator.init(backing_allocator, .{
        .fail_index = 1, // Fail on the SECOND allocation
    });

    // tsquery with 2 lexemes joined by " & "
    const text = "cat & dog";
    var input: [5 + text.len]u8 = undefined;
    input[0] = 0x10;
    std.mem.writeInt(u32, input[1..5], @intCast(text.len), .little);
    @memcpy(input[5..], text);

    const result = TsvectorOpsOpClass.extractQuery(failing_allocator.allocator(), &input);

    // Should fail gracefully with OutOfMemory
    try std.testing.expectError(error.OutOfMemory, result);
}

// ── The index ──

const testing = std.testing;

/// A value is a list of numbers here, and each has an entry.
fn numbersOf(gpa: Allocator, value: []const u8) OpClassError![][]const u8 {
    if (value.len % 8 != 0) return error.InvalidKey;
    var entries: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (entries.items) |entry| gpa.free(entry);
        entries.deinit(gpa);
    }
    var rest = value;
    while (rest.len > 0) : (rest = rest[8..]) {
        const entry = try gpa.dupe(u8, rest[0..8]);
        errdefer gpa.free(entry);
        try entries.append(gpa, entry);
    }
    return entries.toOwnedSlice(gpa);
}

fn rowKey(number: u64) RowKey {
    return std.mem.toBytes(std.mem.nativeToBig(u64, number));
}

const Change = enum { insert, delete };

const Fixture = struct {
    pages: TestPages,
    gin: GIN,

    fn init(self: *Fixture) !void {
        try self.pages.init(512, 100);
        errdefer self.pages.deinit();
        const root = try GIN.create(&self.pages.pages);
        self.gin = .init(testing.allocator, &self.pages.pages, root, .{
            .extractValue = numbersOf,
            .extractQuery = numbersOf,
        });
    }

    fn change(self: *Fixture, kind: Change, row: u64, elements: []const i64) !void {
        const value = std.mem.sliceAsBytes(elements);
        switch (kind) {
            .insert => try self.gin.insert(value, &rowKey(row)),
            .delete => try self.gin.delete(value, &rowKey(row)),
        }
    }

    fn expect(self: *Fixture, elements: []const i64, rows: []const u64) !void {
        const found = try self.gin.search(std.mem.sliceAsBytes(elements));
        defer testing.allocator.free(found);
        const wanted = try testing.allocator.alloc(RowKey, rows.len);
        defer testing.allocator.free(wanted);
        for (wanted, rows) |*key, row| key.* = rowKey(row);
        try testing.expectEqualSlices(RowKey, wanted, found);
    }
};

test "rows with all elements of a query" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.pages.deinit();
    try fixture.change(.insert, 1, &.{ 1, 2, 3 });
    try fixture.change(.insert, 9, &.{ 3, 1 });
    try fixture.change(.insert, 5, &.{ 2, 2, 2 });
    try fixture.change(.insert, 7, &.{});
    try fixture.expect(&.{1}, &.{ 1, 9 });
    try fixture.expect(&.{2}, &.{ 1, 5 });
    try fixture.expect(&.{ 3, 1 }, &.{ 1, 9 });
    try fixture.expect(&.{ 1, 2, 1 }, &.{1});
    try fixture.expect(&.{4}, &.{});
    try fixture.expect(&.{ 1, 4 }, &.{});
    try testing.expectError(error.NoElements, fixture.expect(&.{}, &.{}));

    // What is there or gone already is no error.
    try fixture.change(.insert, 1, &.{ 1, 4 });
    try fixture.change(.delete, 1, &.{ 1, 5 });
    try fixture.change(.delete, 5, &.{ 2, 2 });
    try fixture.pages.reopen();
    try fixture.expect(&.{1}, &.{9});
    try fixture.expect(&.{2}, &.{1});
    try fixture.expect(&.{4}, &.{1});
}

test "an index has room for all elements, and finds what a list of the rows has" {
    const row_count = 400;
    const element_count = 300;
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.pages.deinit();
    var random_state: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = random_state.random();
    // Low elements are in many rows, and high ones in a few.
    const rows = try testing.allocator.alloc([element_count]bool, row_count);
    defer testing.allocator.free(rows);
    for (rows, 0..) |*row, number| {
        for (row, 0..) |*has, element| has.* = random.uintLessThan(usize, element + 2) < 2;
        try changeRow(&fixture, .insert, number, row);
    }
    for (rows, 0..) |*row, number| {
        if (random.boolean()) continue;
        try changeRow(&fixture, .delete, number, row);
        row.* = @splat(false);
    }
    for (0..300) |_| {
        var buffer: [3]i64 = undefined;
        const query = buffer[0..random.intRangeAtMost(usize, 1, buffer.len)];
        for (query) |*element| {
            const limit: u32 = if (random.boolean()) 5 else element_count;
            element.* = random.uintLessThan(u32, limit);
        }
        var wanted: std.ArrayList(u64) = .empty;
        defer wanted.deinit(testing.allocator);
        for (rows, 0..) |*row, number| {
            for (query) |element| {
                if (!row[@intCast(element)]) break;
            } else try wanted.append(testing.allocator, number);
        }
        try fixture.expect(query, wanted.items);
    }
}

fn changeRow(fixture: *Fixture, kind: Change, number: u64, row: []const bool) !void {
    var elements: std.ArrayList(i64) = .empty;
    defer elements.deinit(testing.allocator);
    for (row, 0..) |has, element| {
        if (has) try elements.append(testing.allocator, @intCast(element));
    }
    try fixture.change(kind, number, elements.items);
}

test "long elements" {
    var pages: TestPages = undefined;
    try pages.init(512, 100);
    defer pages.deinit();
    const root = try GIN.create(&pages.pages);
    var gin: GIN = .init(testing.allocator, &pages.pages, root, TsvectorOpsOpClass.getOpClass());
    // Words that differ behind the part that is in the entry, and one that ends there.
    const lengths = [_]usize{ 1, 47, 48, 49, 50, 5000, 70_000 };
    const text: []const u8 = &@as([70_000]u8, @splat('x'));
    for (lengths, 0..) |length, i| {
        const value = try wordBytes(0x0F, text[0..length]);
        defer testing.allocator.free(value);
        try gin.insert(value, &rowKey(i));
    }
    for (lengths, 0..) |length, i| {
        const query = try wordBytes(0x10, text[0..length]);
        defer testing.allocator.free(query);
        const found = try gin.search(query);
        defer testing.allocator.free(found);
        try testing.expectEqualSlices(RowKey, &.{rowKey(i)}, found);
    }
}

fn wordBytes(tag: u8, word: []const u8) ![]u8 {
    const length = std.mem.toBytes(@as(u32, @intCast(word.len)));
    return std.mem.concat(testing.allocator, u8, &.{ &.{tag}, &length, word });
}

test "an index of Silica 2.0 makes room for a new one" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.pages.deinit();
    const pages = &fixture.pages.pages;
    const root = fixture.gin.root_page_id;
    try testing.expect(!try isOld(pages, root));

    // Two elements, one of them with a chain of two pages.
    var chain: [2]u32 = undefined;
    for (&chain) |*id| {
        const page = try pages.create();
        defer pages.releaseEdit(page);
        btree.initLeafPage(page.data, pages.page_size, page.id);
        id.* = page.id;
    }
    {
        const page = try pages.edit(chain[0]);
        defer pages.releaseEdit(page);
        std.mem.writeInt(u32, page.data[page_header_size + 4 ..][0..4], chain[1], .little);
    }
    {
        const page = try pages.edit(root);
        defer pages.releaseEdit(page);
        std.mem.writeInt(u16, page.data[page_header_size..][0..2], 2, .little);
        const entries = page.data[old_elements_offset..];
        std.mem.writeInt(u32, entries[2..6], 1, .little);
        std.mem.writeInt(u32, entries[8..12], chain[0] | chain_bit, .little);
    }
    try testing.expect(try isOld(pages, root));
    {
        const ids = try GIN.listPages(pages, testing.allocator, root);
        defer testing.allocator.free(ids);
        try testing.expectEqualSlices(u32, &.{ root, chain[0], chain[1] }, ids);
    }
    try renew(pages, testing.allocator, root);
    try testing.expect(!try isOld(pages, root));
    try fixture.change(.insert, 1, &.{1});
    try fixture.expect(&.{1}, &.{1});
    const ids = try GIN.listPages(pages, testing.allocator, root);
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{root}, ids);
}
