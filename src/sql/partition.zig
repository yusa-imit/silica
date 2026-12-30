//! How the catalog keeps the partitions of a table: `PARTITION BY RANGE (day)`.
//!
//! A partitioned table has no rows and no entries of its own, and each of its partitions is a table
//! like any other. The record of the table has its key, and the one of a partition has the name of
//! its parent. The list of the partitions stands beside the record of the parent, because few
//! statements need it:
//!
//!   count: u32, partitions: name, whether it is divided: u8, the number of its triggers that are
//!     off: u16, and their names, tag: u8, and what the tag asks for
//!     default: nothing
//!     hash:    modulus: u32, remainder: u32
//!     keys:    count: u32, spans: low, whether it has an end: u8, high; edges; values: u32 and
//!              bytes
//!
//! A name, a key and the edges have their length (u16) before them. Numbers are little-endian.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Reader = std.Io.Reader;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const catalog_mod = @import("catalog.zig");
const Catalog = catalog_mod.Catalog;
const IndexInfo = catalog_mod.IndexInfo;
const TableInfo = catalog_mod.TableInfo;
const Span = @import("table_index.zig").Span;

pub const Strategy = ast.PartitionStrategy;

/// How a table is divided.
pub const Partitioning = struct {
    strategy: Strategy,
    /// The key, as an index of its columns and expressions would have it. It has no pages.
    key: IndexInfo,

    pub fn deinit(self: *const Partitioning, gpa: Allocator) void {
        self.key.deinit(gpa);
    }
};

/// One of the tables that have the rows.
pub const Partition = struct {
    /// The name of its table.
    name: []const u8,
    /// Whether it is a partitioned table too.
    is_divided: bool = false,
    bound: Bound,
    /// The triggers of its parents that it has switched off for itself.
    silenced: []const []const u8 = &.{},
};

/// Which rows a partition takes.
pub const Bound = union(Tag) {
    /// Those that no other partition takes.
    default,
    hash: Hash,
    /// Of LIST and RANGE.
    keys: Keys,

    pub const Hash = struct { modulus: u32, remainder: u32 };

    pub const Keys = struct {
        /// What it takes of the keys of `value_key.zig`, in their order and with nothing in common.
        spans: []const Span,
        /// For RANGE, what each of `values` is: those of FROM come first, then those of TO.
        edges: []const Edge,
        /// The values of the statement, as a row has them. A NULL stands for an edge that has none.
        values: []const u8,
    };

    pub const Edge = enum(u8) { value, min, max };
};

/// The numbers stand in the file.
const Tag = enum(u8) { default = 0, hash = 1, keys = 2 };

pub const Error = error{ OutOfMemory, InvalidSchemaData };

/// The partitions of a table in the order of their keys. `arena` owns the result.
pub fn list(catalog: *Catalog, arena: Allocator, table: []const u8) ![]const Partition {
    const bytes = try catalog.getEntry(arena, .partitions, table) orelse return &.{};
    var in: Reader = .fixed(bytes);
    return readList(&in, arena) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidSchemaData,
    };
}

/// The names of the partitions that have rows themselves, in the order of what they take. `arena`
/// owns the result.
pub fn leavesOf(catalog: *Catalog, arena: Allocator, table: []const u8) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    try addLeaves(catalog, arena, &names, table);
    return names.items;
}

fn addLeaves(
    catalog: *Catalog,
    arena: Allocator,
    names: *std.ArrayList([]const u8),
    table: []const u8,
) !void {
    for (try list(catalog, arena, table)) |*own| {
        if (own.is_divided)
            try addLeaves(catalog, arena, names, own.name)
        else
            try names.append(arena, own.name);
    }
}

/// Takes a table that is dropped out of the list of its parent, if that is still there.
pub fn forget(catalog: *Catalog, table: *const TableInfo) !void {
    if (!table.isPartition()) return;
    var arena: std.heap.ArenaAllocator = .init(catalog.allocator);
    defer arena.deinit();
    const partitions = try list(catalog, arena.allocator(), table.parent);
    var rest: std.ArrayList(Partition) = .empty;
    for (partitions) |own| {
        if (!std.mem.eql(u8, own.name, table.name)) try rest.append(arena.allocator(), own);
    }
    if (rest.items.len < partitions.len) try store(catalog, table.parent, rest.items);
}

/// Gives a table its new name in the list of its parent and in its partitions. The list of the
/// table is under the new name already.
pub fn rename(catalog: *Catalog, table: *const TableInfo, new_name: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(catalog.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    if (table.isPartition()) {
        const partitions = try gpa.dupe(Partition, try list(catalog, gpa, table.parent));
        for (partitions) |*own| if (std.mem.eql(u8, own.name, table.name)) {
            own.name = new_name;
        };
        try store(catalog, table.parent, partitions);
    }
    if (!table.isPartitioned()) return;
    for (try list(catalog, gpa, new_name)) |*own| {
        const info = try catalog.getTable(own.name);
        defer info.deinit(catalog.allocator);
        var moved = info;
        moved.parent = new_name;
        try catalog.storeTable(&moved);
    }
}

pub fn store(catalog: *Catalog, table: []const u8, partitions: []const Partition) !void {
    if (partitions.len == 0) return catalog.removeEntry(.partitions, table);
    var buffer: Writer.Allocating = .init(catalog.allocator);
    defer buffer.deinit();
    writeList(&buffer.writer, partitions) catch |err| return switch (err) {
        // An Allocating writer can only fail for lack of memory.
        error.WriteFailed => error.OutOfMemory,
        error.DefinitionTooLarge => error.DefinitionTooLarge,
    };
    try catalog.setEntry(.partitions, table, buffer.written());
}

fn writeList(out: *Writer, partitions: []const Partition) !void {
    try out.writeInt(u32, @intCast(partitions.len), .little);
    for (partitions) |*partition| {
        try writeText(out, partition.name);
        try out.writeByte(@intFromBool(partition.is_divided));
        const count = std.math.cast(u16, partition.silenced.len) orelse
            return error.DefinitionTooLarge;
        try out.writeInt(u16, count, .little);
        for (partition.silenced) |name| try writeText(out, name);
        try out.writeByte(@backingInt(std.meta.activeTag(partition.bound)));
        switch (partition.bound) {
            .default => {},
            .hash => |hash| {
                try out.writeInt(u32, hash.modulus, .little);
                try out.writeInt(u32, hash.remainder, .little);
            },
            .keys => |*keys| {
                try out.writeInt(u32, @intCast(keys.spans.len), .little);
                for (keys.spans) |span| {
                    try writeText(out, span.low);
                    try out.writeByte(@intFromBool(span.high != null));
                    if (span.high) |high| try writeText(out, high);
                }
                try writeText(out, @ptrCast(keys.edges));
                try out.writeInt(u32, @intCast(keys.values.len), .little);
                try out.writeAll(keys.values);
            },
        }
    }
}

fn writeText(out: *Writer, text: []const u8) !void {
    const length = std.math.cast(u16, text.len) orelse return error.DefinitionTooLarge;
    try out.writeInt(u16, length, .little);
    try out.writeAll(text);
}

fn readList(in: *Reader, arena: Allocator) ![]const Partition {
    var partitions: std.ArrayList(Partition) = .empty;
    for (0..try in.takeInt(u32, .little)) |_| {
        const name = try takeText(in);
        const is_divided = try in.takeByte() != 0;
        var silenced: std.ArrayList([]const u8) = .empty;
        for (0..try in.takeInt(u16, .little)) |_| try silenced.append(arena, try takeText(in));
        const tag = std.enums.fromInt(Tag, try in.takeByte()) orelse return error.InvalidSchemaData;
        const bound: Bound = switch (tag) {
            .default => .default,
            .hash => .{ .hash = .{
                .modulus = try in.takeInt(u32, .little),
                .remainder = try in.takeInt(u32, .little),
            } },
            .keys => .{ .keys = try readKeys(in, arena) },
        };
        try partitions.append(arena, .{
            .name = name,
            .is_divided = is_divided,
            .bound = bound,
            .silenced = silenced.items,
        });
    }
    if (in.end != in.seek) return error.InvalidSchemaData;
    return partitions.items;
}

fn readKeys(in: *Reader, arena: Allocator) !Bound.Keys {
    var spans: std.ArrayList(Span) = .empty;
    for (0..try in.takeInt(u32, .little)) |_| {
        const low = try takeText(in);
        const has_high = try in.takeByte() != 0;
        try spans.append(arena, .{ .low = low, .high = if (has_high) try takeText(in) else null });
    }
    const edges = try takeText(in);
    for (edges) |edge| {
        if (std.enums.fromInt(Bound.Edge, edge) == null) return error.InvalidSchemaData;
    }
    return .{
        .spans = spans.items,
        .edges = @ptrCast(edges),
        .values = try in.take(try in.takeInt(u32, .little)),
    };
}

/// A part of the entry, which `Reader.fixed` keeps.
fn takeText(in: *Reader) ![]const u8 {
    return in.take(try in.takeInt(u16, .little));
}
