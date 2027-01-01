//! The entries of an index `USING hnsw`, which finds the vectors that are near another one. See
//! `storage/graph_tree.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const Database = @import("engine.zig").Database;
const graph_tree = @import("../storage/graph_tree.zig");
const Head = graph_tree.Head;
pub const RowKey = graph_tree.RowKey;
const Tree = graph_tree.Tree;
const Memory = @import("../storage/graph_memory.zig").Memory;
const nearest_graph = @import("../storage/nearest_graph.zig");
pub const Options = nearest_graph.Options;
const notice = @import("notice.zig");
const Pages = @import("../storage/pages.zig").Pages;
const Value = @import("executor.zig").Value;
const vector = @import("vector.zig");
const vector_code = @import("../storage/vector_code.zig");
const Measure = vector_code.Measure;

/// What the operator classes measure. Those of `vector` and of `halfvec` have the same endings.
const class_endings = [_]struct { []const u8, Measure }{
    .{ "_l2_ops", .l2 },
    .{ "_ip_ops", .inner_product },
    .{ "_cosine_ops", .cosine },
    .{ "_l1_ops", .l1 },
};

pub fn measureOf(index: *const IndexInfo) Measure {
    // None is the usual one, so that CREATE INDEX wants a name.
    const class = index.classAt(0) orelse "";
    return for (class_endings) |pair| {
        if (std.mem.endsWith(u8, class, pair[0])) break pair[1];
    } else .l2;
}

/// Makes the entries of an index without rows. Returns its root page.
pub fn create(pages: *Pages, index: *const IndexInfo, options: Options) !u32 {
    return graph_tree.create(pages, .{ .measure = measureOf(index), .options = options });
}

/// As `create`, with the options of an index like it.
pub fn createLike(pages: *Pages, index: *const IndexInfo) !u32 {
    return create(pages, index, try optionsOf(pages, index));
}

pub fn optionsOf(pages: *Pages, index: *const IndexInfo) !Options {
    return (try Head.read(pages, index.root_page_id)).options;
}

/// The options of CREATE INDEX that are not the usual ones.
pub fn unusualOptions(options: Options) [2]?struct { []const u8, u16 } {
    const usual: Options = .{};
    return .{
        if (options.degree == usual.degree) null else .{ "m", options.degree },
        if (options.width == usual.width) null else .{ "ef_construction", options.width },
    };
}

/// ` WITH (m='8', ef_construction='100')`
pub fn writeOptions(out: *Writer, options: Options) Writer.Error!void {
    var is_first = true;
    for (unusualOptions(options)) |option| {
        const name, const value = option orelse continue;
        try out.writeAll(if (is_first) " WITH (" else ", ");
        try out.print("{s}='{d}'", .{ name, value });
        is_first = false;
    }
    if (!is_first) try out.writeAll(")");
}

// ── Codes ──

/// The short form of a vector, or null if an index with this measure does not have it. `gpa` owns
/// it.
pub fn codeOf(gpa: Allocator, measure: Measure, value: []const u8) Allocator.Error!?[]const u8 {
    return switch (vector.Kind.ofValue(value)) {
        inline else => |kind| {
            const Own = vector.Of(kind);
            const Numbers = struct {
                fn at(bytes: []const u8, place: usize) f32 {
                    return Own.at(bytes, place);
                }
            };
            const code = try gpa.alloc(u8, vector_code.lengthOf(Own.dimensionsOf(value)));
            if (vector_code.encode(measure, value, Numbers.at, code)) return code;
            gpa.free(code);
            return null;
        },
    };
}

/// As `codeOf`, for the value of the column of an index. A NULL has none.
fn codeFor(gpa: Allocator, index: *const IndexInfo, value: Value) !?[]const u8 {
    if (value == .null_value) return null;
    if (value != .extended) return error.TypeMismatch;
    return codeOf(gpa, measureOf(index), value.extended);
}

// ── Rows ──

pub fn insertRow(
    db: *Database,
    gpa: Allocator,
    index: *const IndexInfo,
    values: []const Value,
    row_key: []const u8,
) !void {
    const code = try codeFor(gpa, index, values[0]) orelse return;
    defer gpa.free(code);
    var tree: Tree = try .open(db.allocator, db.pages, index.root_page_id);
    defer tree.close();
    try tree.insertRow(row_key[0..8].*, code);
}

pub fn deleteRow(db: *Database, index: *const IndexInfo, row_key: []const u8) !void {
    var tree: Tree = try .open(db.allocator, db.pages, index.root_page_id);
    defer tree.close();
    try tree.deleteRow(row_key[0..8].*);
}

/// Whether an index has the entry that a row with these values needs.
pub fn hasRow(
    db: *Database,
    gpa: Allocator,
    index: *const IndexInfo,
    values: []const Value,
    row_key: []const u8,
) !bool {
    var tree: Tree = try .open(db.allocator, db.pages, index.root_page_id);
    defer tree.close();
    const found = try tree.codeOfRow(gpa, row_key[0..8].*);
    defer if (found) |code| gpa.free(code);
    const wanted = try codeFor(gpa, index, values[0]) orelse return found == null;
    defer gpa.free(wanted);
    return std.mem.eql(u8, wanted, found orelse return false);
}

pub fn countRows(db: *Database, index: *const IndexInfo) !usize {
    var tree: Tree = try .open(db.allocator, db.pages, index.root_page_id);
    defer tree.close();
    return tree.countRows();
}

/// Adds the rows of a table to a new index. The graph is made in memory as long as there is room.
pub const Filler = struct {
    db: *Database,
    gpa: Allocator,
    index: *const IndexInfo,
    /// How many bytes the graph can have.
    size_max: usize,
    tree: Tree,
    memory: ?Memory = null,
    rows: std.ArrayList(RowKey) = .empty,
    nodes: std.ArrayList(u32) = .empty,
    is_in_tree: bool = false,

    pub fn open(db: *Database, index: *const IndexInfo, size_max: usize) !Filler {
        return .{
            .db = db,
            .gpa = db.allocator,
            .index = index,
            .size_max = size_max,
            .tree = try .open(db.allocator, db.pages, index.root_page_id),
        };
    }

    pub fn close(self: *Filler) void {
        if (self.memory) |*memory| memory.deinit();
        self.rows.deinit(self.gpa);
        self.nodes.deinit(self.gpa);
        self.tree.close();
    }

    pub fn add(self: *Filler, gpa: Allocator, values: []const Value, row_key: []const u8) !void {
        const code = try codeFor(gpa, self.index, values[0]) orelse return;
        const row = row_key[0..8].*;
        if (self.is_in_tree) return self.tree.insertRow(row, code);
        if (self.memory == null) {
            const head = &self.tree.head;
            self.memory = .init(self.gpa, head.measure, head.options, code.len);
        }
        const memory = &self.memory.?;
        try self.rows.append(self.gpa, row);
        try self.nodes.append(self.gpa, try memory.addRow(code));
        if (@as(usize, memory.count) * memory.nodeSize() < self.size_max) return;
        // As pgvector says it.
        const text = "hnsw graph no longer fits into maintenance_work_mem after {d} tuples";
        try notice.tell(self.db, text, .{self.rows.items.len});
        try self.finish();
    }

    /// Writes the graph that is in memory.
    pub fn finish(self: *Filler) !void {
        if (self.is_in_tree) return;
        self.is_in_tree = true;
        const memory = if (self.memory) |*own| own else return;
        try self.tree.fill(memory, self.rows.items, self.nodes.items);
        memory.deinit();
        self.memory = null;
    }
};
