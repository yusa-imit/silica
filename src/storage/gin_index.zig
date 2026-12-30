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
const EntryBatch = @import("entry_batch.zig").EntryBatch;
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
    const long_length = start_length + @sizeOf(u32) + @sizeOf(u64);
    /// Stands where a short element has its length.
    const long_mark = 0xff;
    const length_max = 1 + element_length_max + @sizeOf(RowKey);

    comptime {
        assert(long_length <= element_length_max);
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

    /// Add the elements of a value of a row.
    pub fn insert(self: *GIN, value: []const u8, row: *const RowKey) !void {
        return self.change(insertRow, value, row);
    }

    /// Remove the elements of a value of a row.
    pub fn delete(self: *GIN, value: []const u8, row: *const RowKey) !void {
        return self.change(deleteRow, value, row);
    }

    fn change(
        self: *GIN,
        comptime change_index: @TypeOf(insertRow),
        value: []const u8,
        row: *const RowKey,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const elements = try self.opclass.extractValue(arena.allocator(), value);
        return change_index(self.pages, self.root_page_id, elements, row);
    }

    /// The rows that have what a query wants, in the order of their keys. The caller owns them.
    /// `NoElements` if the index cannot tell, because it does not know all rows.
    pub fn search(self: *GIN, query: []const u8) ![]RowKey {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const wanted = try self.opclass.wantedBy(arena.allocator(), query);
        return self.find(wanted orelse return error.NoElements);
    }

    /// The rows with these elements, in the order of their keys. The caller owns them.
    pub fn find(self: *GIN, wanted: Wanted) ![]RowKey {
        return findRows(self.allocator, self.pages, .{
            .index = .{ .root_page_id = self.root_page_id, .wanted = wanted },
        });
    }
};

/// Add the elements of a row to an index. It is no error if some are there already.
pub fn insertRow(
    pages: *Pages,
    root_page_id: u32,
    elements: []const []const u8,
    row: *const RowKey,
) anyerror!void {
    var tree: BTree = .init(pages, root_page_id);
    for (elements) |element| {
        var entry: Entry = .of(element);
        tree.insert(entry.withRow(row), "") catch |err|
            if (err != error.DuplicateKey) return err;
    }
}

/// Remove the elements of a row from an index. It is no error if some are not there.
pub fn deleteRow(
    pages: *Pages,
    root_page_id: u32,
    elements: []const []const u8,
    row: *const RowKey,
) anyerror!void {
    var tree: BTree = .init(pages, root_page_id);
    for (elements) |element| {
        var entry: Entry = .of(element);
        tree.delete(entry.withRow(row)) catch |err|
            if (err != error.KeyNotFound) return err;
    }
}

/// What a condition wants of one or more indexes of a table. No list is empty.
pub const Search = union(enum) {
    index: struct { root_page_id: u32, wanted: Wanted },
    all: []const Search,
    any: []const Search,

    /// The root of an index that it looks into, the first one that the condition names.
    pub fn firstIndex(self: *const Search) u32 {
        return switch (self.*) {
            .index => |index| index.root_page_id,
            .all, .any => |parts| parts[0].firstIndex(),
        };
    }
};

/// The rows that the indexes find, in the order of their keys. The caller owns them.
pub fn findRows(gpa: Allocator, pages: *Pages, search: Search) ![]RowKey {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var source = try sourceOfSearch(arena.allocator(), gpa, pages, search);
    defer source.deinit();

    var rows: std.ArrayList(RowKey) = .empty;
    errdefer rows.deinit(gpa);
    var from: RowKey = @splat(0);
    while (try source.firstFrom(from)) |row| {
        try rows.append(gpa, row);
        from = keyAfter(row) orelse break;
    }
    return rows.toOwnedSlice(gpa);
}

fn sourceOfSearch(arena: Allocator, gpa: Allocator, pages: *Pages, search: Search) !Source {
    switch (search) {
        .index => |index| {
            const tree = try arena.create(BTree);
            tree.* = .init(pages, index.root_page_id);
            const finder: Finder = .{ .arena = arena, .gpa = gpa, .tree = tree };
            return finder.sourceOf(index.wanted);
        },
        .all, .any => |parts| {
            assert(parts.len > 0);
            const sources = try arena.alloc(Source, parts.len);
            var count: usize = 0;
            errdefer for (sources[0..count]) |*source| source.deinit();
            for (sources, parts) |*source, part| {
                source.* = try sourceOfSearch(arena, gpa, pages, part);
                count += 1;
            }
            return if (search == .all) .{ .all = sources } else .{ .any = sources };
        },
    }
}

/// Collects the entries that `insertRow` would make.
pub fn collect(elements: []const []const u8, row: *const RowKey, batch: *EntryBatch) !void {
    for (elements) |element| {
        const entry: Entry = .of(element);
        try batch.add(.{ entry.elementPart(), row }, "", false);
    }
}

fn keyAfter(row: RowKey) ?RowKey {
    const next = std.math.add(u64, std.mem.readInt(u64, &row, .big), 1) catch return null;
    return std.mem.toBytes(std.mem.nativeToBig(u64, next));
}

fn isBefore(a: RowKey, b: RowKey) bool {
    return std.mem.order(u8, &a, &b) == .lt;
}

// ── Search ──

/// Rows in the order of their keys, for a part of a query.
const Source = union(enum) {
    list: RowList,
    sorted: SortedRows,
    all: []Source,
    any: []Source,
    some: Some,

    /// The rows that at least `count` of the parts have.
    const Some = struct {
        count: usize,
        parts: []Source,
        /// Where each part stands: its first row that is not before the last one that was asked
        /// for. Null if it has no more.
        rows: []?RowKey,
        /// Has room for all of `rows`.
        sorted: []RowKey,
        was_asked: bool = false,
    };

    fn deinit(self: *Source) void {
        switch (self.*) {
            .list => |*list| list.cursor.deinit(),
            .sorted => {},
            .all, .any => |parts| for (parts) |*part| part.deinit(),
            .some => |some| for (some.parts) |*part| part.deinit(),
        }
    }

    /// The first row from there on, or null if there is none. No call goes back.
    fn firstFrom(self: *Source, from: RowKey) anyerror!?RowKey {
        switch (self.*) {
            .list => |*list| return if (try list.moveTo(&from)) list.row else null,
            .sorted => |*sorted| return sorted.firstFrom(from),
            .all => |parts| {
                var row = from;
                var agreed: usize = 0;
                while (agreed < parts.len) {
                    const found = try parts[agreed].firstFrom(row) orelse return null;
                    agreed = if (std.mem.eql(u8, &found, &row)) agreed + 1 else 0;
                    row = found;
                }
                return row;
            },
            .any => |parts| {
                var first: ?RowKey = null;
                for (parts) |*part| {
                    const found = try part.firstFrom(from) orelse continue;
                    if (first == null or isBefore(found, first.?)) first = found;
                }
                return first;
            },
            .some => |*some| return firstOfSome(some, from),
        }
    }

    fn firstOfSome(some: *Some, start: RowKey) anyerror!?RowKey {
        var from = start;
        while (true) {
            for (some.parts, some.rows) |*part, *row| {
                if (some.was_asked and !isBefore(row.* orelse continue, from)) continue;
                row.* = try part.firstFrom(from);
            }
            some.was_asked = true;
            const sorted = inOrder(some);
            if (sorted.len < some.count) return null;
            // No row before this one is in so many parts.
            const last = sorted[some.count - 1];
            var count: usize = 0;
            for (sorted) |*row| count += @intFromBool(std.mem.eql(u8, row, &last));
            if (count >= some.count) return last;
            from = last;
        }
    }

    fn inOrder(some: *Some) []const RowKey {
        var count: usize = 0;
        for (some.rows) |row| {
            some.sorted[count] = row orelse continue;
            count += 1;
        }
        std.mem.sort(RowKey, some.sorted[0..count], {}, struct {
            fn lessThan(_: void, a: RowKey, b: RowKey) bool {
                return isBefore(a, b);
            }
        }.lessThan);
        return some.sorted[0..count];
    }
};

/// Makes the sources for a query.
const Finder = struct {
    arena: Allocator,
    gpa: Allocator,
    tree: *BTree,

    fn sourceOf(self: Finder, wanted: Wanted) anyerror!Source {
        switch (wanted) {
            .element => |element| return .{ .list = .{
                .entry = .of(element),
                .cursor = .init(self.gpa, self.tree),
            } },
            .start => |start| return .{ .sorted = .{ .rows = try self.rowsWithStart(start) } },
            .all => |parts| return .{ .all = try self.sourcesOf(parts) },
            .any => |parts| return .{ .any = try self.sourcesOf(parts) },
            .some => |some| {
                assert(some.count > 0 and some.count <= some.parts.len);
                const rows = try self.arena.alloc(?RowKey, some.parts.len);
                const sorted = try self.arena.alloc(RowKey, some.parts.len);
                const parts = try self.sourcesOf(some.parts);
                return .{ .some = .{
                    .count = some.count,
                    .parts = parts,
                    .rows = rows,
                    .sorted = sorted,
                } };
            },
        }
    }

    fn sourcesOf(self: Finder, parts: []const Wanted) anyerror![]Source {
        assert(parts.len > 0);
        const sources = try self.arena.alloc(Source, parts.len);
        var count: usize = 0;
        errdefer for (sources[0..count]) |*source| source.deinit();
        for (sources, parts) |*source, part| {
            source.* = try self.sourceOf(part);
            count += 1;
        }
        return sources;
    }

    /// The rows of all elements that begin with `start`, or can do so if they are long. The
    /// entries have the length of the element first, so those of each length are together.
    fn rowsWithStart(self: Finder, start: []const u8) ![]const RowKey {
        var rows: std.ArrayList(RowKey) = .empty;
        var cursor: Cursor = .init(self.gpa, self.tree);
        defer cursor.deinit();
        var length: usize = start.len;
        while (true) {
            const is_long = length > Entry.element_length_max;
            const known = start[0..if (is_long) @min(start.len, Entry.start_length) else start.len];
            // SAFETY: only the bytes before `end` are read, and this writes them.
            var bytes: [Entry.length_max]u8 = undefined;
            bytes[0] = if (is_long) Entry.long_mark else @intCast(length);
            @memcpy(bytes[1..][0..known.len], known);
            const element_length = if (is_long) Entry.long_length else length;
            try cursor.seek(bytes[0 .. 1 + known.len]);
            const next_length = while (try cursor.next()) |found| {
                defer cursor.freeEntry(found);
                if (!std.mem.startsWith(u8, found.key, bytes[0 .. 1 + known.len])) {
                    break found.key[0];
                }
                if (found.key.len != 1 + element_length + @sizeOf(RowKey)) return error.PageCorrupt;
                try rows.append(self.arena, found.key[1 + element_length ..][0..8].*);
            } else break;
            if (is_long) break;
            length = @max(length + 1, next_length);
        }
        return inOrder(rows.items);
    }

    fn inOrder(rows: []RowKey) []const RowKey {
        std.mem.sort(RowKey, rows, {}, struct {
            fn lessThan(_: void, a: RowKey, b: RowKey) bool {
                return isBefore(a, b);
            }
        }.lessThan);
        var count: usize = 0;
        for (rows) |row| {
            if (count > 0 and std.mem.eql(u8, &rows[count - 1], &row)) continue;
            rows[count] = row;
            count += 1;
        }
        return rows[0..count];
    }
};

/// Rows that were found before.
const SortedRows = struct {
    rows: []const RowKey,

    fn firstFrom(self: *SortedRows, from: RowKey) ?RowKey {
        const passed = std.sort.lowerBound(RowKey, self.rows, from, struct {
            fn order(wanted: RowKey, row: RowKey) std.math.Order {
                return std.mem.order(u8, &wanted, &row);
            }
        }.order);
        self.rows = self.rows[passed..];
        return if (self.rows.len > 0) self.rows[0] else null;
    }
};

/// The rows of one element.
const RowList = struct {
    entry: Entry,
    cursor: Cursor,
    /// Where the list stands, once `moveTo` or `next` has said that there is a row.
    row: RowKey = @splat(0),
    has_row: bool = false,
    is_over: bool = false,

    /// How many rows to pass before a search from the root of the tree is the faster way.
    const steps_max = 16;

    /// Go on to the first row that is not before `wanted`. False if there is none.
    fn moveTo(self: *RowList, wanted: *const RowKey) !bool {
        if (self.is_over) return false;
        if (self.has_row) {
            if (!isBefore(self.row, wanted.*)) return true;
            for (0..steps_max) |_| {
                if (!try self.next()) return false;
                if (!isBefore(self.row, wanted.*)) return true;
            }
        }
        try self.cursor.seek(self.entry.withRow(wanted));
        return self.next();
    }

    fn next(self: *RowList) !bool {
        self.has_row = false;
        self.is_over = true;
        const found = try self.cursor.next() orelse return false;
        defer self.cursor.freeEntry(found);
        const element = self.entry.elementPart();
        if (!std.mem.startsWith(u8, found.key, element)) return false;
        if (found.key.len != element.len + @sizeOf(RowKey)) return error.PageCorrupt;
        self.row = found.key[element.len..][0..@sizeOf(RowKey)].*;
        self.has_row = true;
        self.is_over = false;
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

/// What the elements of a value are, and those that a query wants.
pub const OpClass = struct {
    /// The caller owns the slice and each element.
    extractValue: *const fn (gpa: Allocator, value: []const u8) OpClassError![][]const u8,
    /// Null if the elements say nothing about the rows that the query finds. Lives as long as the
    /// arena.
    wantedBy: *const fn (arena: Allocator, query: []const u8) OpClassError!?Wanted,
};

/// Which elements the rows for a query have. No list is empty.
pub const Wanted = union(enum) {
    element: []const u8,
    /// One or more elements that begin with it.
    start: []const u8,
    all: []const Wanted,
    any: []const Wanted,
    /// At least so many of the parts.
    some: struct { count: usize, parts: []const Wanted },

    /// The same of the elements that have `mark` before them.
    pub fn behind(self: Wanted, arena: Allocator, mark: u8) Allocator.Error!Wanted {
        return switch (self) {
            .element => |element| .{ .element = try marked(arena, mark, element) },
            .start => |start| .{ .start = try marked(arena, mark, start) },
            .all => |parts| .{ .all = try allBehind(parts, arena, mark) },
            .any => |parts| .{ .any = try allBehind(parts, arena, mark) },
            .some => |some| .{ .some = .{
                .count = some.count,
                .parts = try allBehind(some.parts, arena, mark),
            } },
        };
    }

    fn allBehind(
        parts: []const Wanted,
        arena: Allocator,
        mark: u8,
    ) Allocator.Error![]const Wanted {
        const result = try arena.alloc(Wanted, parts.len);
        for (result, parts) |*own, part| own.* = try part.behind(arena, mark);
        return result;
    }

    /// All of these elements, or null if there are none.
    pub fn allOf(arena: Allocator, elements: []const []const u8) Allocator.Error!?Wanted {
        if (elements.len == 0) return null;
        const parts = try arena.alloc(Wanted, elements.len);
        for (parts, elements) |*part, element| part.* = .{ .element = element };
        return .{ .all = parts };
    }
};

/// An element of an index that has those of more than one column.
pub fn marked(arena: Allocator, mark: u8, element: []const u8) Allocator.Error![]const u8 {
    return std.mem.concat(arena, u8, &.{ &.{mark}, element });
}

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
        const bytes = try entryOf(gpa, shape, key, scalar);
        errdefer gpa.free(bytes);
        try entries.append(gpa, bytes);
    }

    fn entryOf(
        gpa: Allocator,
        shape: u8,
        key: ?[]const u8,
        scalar: ?[]const u8,
    ) OpClassError![]const u8 {
        var entry: std.ArrayList(u8) = .empty;
        errdefer entry.deinit(gpa);
        try entry.append(gpa, shape);
        if (key) |string| try appendString(gpa, &entry, string);
        if (scalar) |text| try scalarEncode(gpa, &entry, text);
        return entry.toOwnedSlice(gpa);
    }

    /// The entry of the documents that have this key somewhere.
    pub fn keyEntry(arena: Allocator, key: []const u8) OpClassError![]const u8 {
        return entryOf(arena, 0x01, try quoted(arena, key), null);
    }

    /// The entry of those where the value of the key is this null, boolean, number or string.
    pub fn memberEntry(
        arena: Allocator,
        key: []const u8,
        scalar: []const u8,
    ) OpClassError![]const u8 {
        return entryOf(arena, 0x02, try quoted(arena, key), scalar);
    }

    /// The entry of those that have such a value in an array, or are one.
    pub fn elementEntry(arena: Allocator, scalar: []const u8) OpClassError![]const u8 {
        return entryOf(arena, 0x03, null, scalar);
    }

    /// Those of `documents ? key`: an object with the key, an array with that string, or it alone.
    pub fn wantedKey(arena: Allocator, key: []const u8) OpClassError!Wanted {
        const parts = [_]Wanted{
            .{ .element = try keyEntry(arena, key) },
            .{ .element = try elementEntry(arena, try quoted(arena, key)) },
        };
        return .{ .any = try arena.dupe(Wanted, &parts) };
    }

    fn quoted(arena: Allocator, bytes: []const u8) Allocator.Error![]const u8 {
        var writer: std.Io.Writer.Allocating = .init(arena);
        json.writeString(&writer.writer, bytes) catch return error.OutOfMemory;
        return writer.toOwnedSlice();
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
        return .{ .extractValue = extractValue, .wantedBy = wantedBy };
    }

    fn wantedBy(arena: Allocator, query: []const u8) OpClassError!?Wanted {
        return .allOf(arena, try extractQuery(arena, query));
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

fn allNumbersOf(arena: Allocator, query: []const u8) OpClassError!?Wanted {
    return .allOf(arena, try numbersOf(arena, query));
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
            .wantedBy = allNumbersOf,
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

/// A value is a list of words here, with a space between them.
const words_class: OpClass = .{ .extractValue = wordsOf, .wantedBy = allWordsOf };

fn wordsOf(gpa: Allocator, value: []const u8) OpClassError![][]const u8 {
    var entries: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (entries.items) |entry| gpa.free(entry);
        entries.deinit(gpa);
    }
    var words = std.mem.tokenizeScalar(u8, value, ' ');
    while (words.next()) |word| {
        const entry = try gpa.dupe(u8, word);
        errdefer gpa.free(entry);
        try entries.append(gpa, entry);
    }
    return entries.toOwnedSlice(gpa);
}

fn allWordsOf(arena: Allocator, query: []const u8) OpClassError!?Wanted {
    return .allOf(arena, try wordsOf(arena, query));
}

test "long elements" {
    var pages: TestPages = undefined;
    try pages.init(512, 100);
    defer pages.deinit();
    const root = try GIN.create(&pages.pages);
    var gin: GIN = .init(testing.allocator, &pages.pages, root, words_class);
    // Words that differ behind the part that is in the entry, and one that ends there.
    const lengths = [_]usize{ 1, 47, 48, 49, 50, 5000, 70_000 };
    const text: []const u8 = &@as([70_000]u8, @splat('x'));
    for (lengths, 0..) |length, i| try gin.insert(text[0..length], &rowKey(i));
    for (lengths, 0..) |length, i| {
        const found = try gin.search(text[0..length]);
        defer testing.allocator.free(found);
        try testing.expectEqualSlices(RowKey, &.{rowKey(i)}, found);
    }
    for ([_]struct { usize, usize }{ .{ 1, 0 }, .{ 2, 1 }, .{ 48, 2 }, .{ 49, 3 } }) |case| {
        const length, const first = case;
        const found = try gin.find(.{ .start = text[0..length] });
        defer testing.allocator.free(found);
        try testing.expectEqual(lengths.len - first, found.len);
        try testing.expectEqual(rowKey(first), found[0]);
    }
}

/// Rows of random words, and what a list of them says about a query.
const Words = struct {
    random: std.Random,
    arena: Allocator,
    rows: [200][]const []const u8,

    fn word(self: Words) ![]const u8 {
        const length_max: usize = if (self.random.uintLessThan(u8, 8) == 0) 70 else 5;
        const text = try self.arena.alloc(u8, self.random.intRangeAtMost(usize, 1, length_max));
        for (text) |*letter| letter.* = if (self.random.uintLessThan(u8, 4) == 0) 'b' else 'a';
        return text;
    }

    fn wanted(self: Words, depth: usize) Allocator.Error!Wanted {
        const kind = self.random.uintLessThan(u8, if (depth < 3) 5 else 2);
        if (kind == 0) return .{ .element = try self.word() };
        if (kind == 1) {
            // The entry of a long word has only its first 32 bytes.
            const start = try self.word();
            return .{ .start = start[0..@min(start.len, 32)] };
        }
        const parts = try self.arena.alloc(Wanted, self.random.intRangeAtMost(usize, 1, 4));
        for (parts) |*part| part.* = try self.wanted(depth + 1);
        return switch (kind) {
            2 => .{ .all = parts },
            3 => .{ .any = parts },
            else => .{ .some = .{
                .count = self.random.intRangeAtMost(usize, 1, parts.len),
                .parts = parts,
            } },
        };
    }

    fn has(row: []const []const u8, query: Wanted) bool {
        switch (query) {
            .element => |element| return for (row) |own| {
                if (std.mem.eql(u8, own, element)) break true;
            } else false,
            .start => |start| return for (row) |own| {
                if (std.mem.startsWith(u8, own, start)) break true;
            } else false,
            .all => |parts| return for (parts) |part| {
                if (!has(row, part)) break false;
            } else true,
            .any => |parts| return for (parts) |part| {
                if (has(row, part)) break true;
            } else false,
            .some => |some| {
                var count: usize = 0;
                for (some.parts) |part| count += @intFromBool(has(row, part));
                return count >= some.count;
            },
        }
    }
};

test "queries with alternatives and starts of words find what a list of the rows has" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var random_state: std.Random.DefaultPrng = .init(testing.random_seed);
    // SAFETY: the loop below fills the rows.
    var words: Words = .{
        .random = random_state.random(),
        .arena = arena.allocator(),
        .rows = undefined,
    };
    var pages: TestPages = undefined;
    try pages.init(512, 100);
    defer pages.deinit();
    const root = try GIN.create(&pages.pages);
    var gin: GIN = .init(testing.allocator, &pages.pages, root, words_class);
    for (&words.rows, 0..) |*row, number| {
        const own = try arena.allocator().alloc([]const u8, words.random.uintLessThan(usize, 6));
        for (own) |*word| word.* = try words.word();
        row.* = own;
        const value = try std.mem.join(arena.allocator(), " ", own);
        try gin.insert(value, &rowKey(number));
    }
    for (0..500) |_| {
        const query = try words.wanted(0);
        const found = try gin.find(query);
        defer testing.allocator.free(found);
        var rows: std.ArrayList(RowKey) = .empty;
        for (words.rows, 0..) |row, number| {
            if (Words.has(row, query)) try rows.append(arena.allocator(), rowKey(number));
        }
        try testing.expectEqualSlices(RowKey, rows.items, found);
    }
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
