//! The rows of a table about in the order of their distance from a vector, which an HNSW index
//! gives: `ORDER BY embedding <=> '[1,2,3]' LIMIT 10`.
//!
//! The rows come in groups. The index finds the first one, each of its rows is measured, and the
//! nearest come first. If that is not enough, because a condition leaves many of them out, the
//! next search goes further. At last come all other rows of the table as it has them, and whoever
//! sorts these rows reads all of them. So no row is missing because the index has not found it.
//!
//! A row of a later group can be nearer than one before it. So whoever wants ten rows takes the
//! first ten, and sorts them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const BTree = @import("../storage/btree.zig").BTree;
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const Condition = @import("index_lookup.zig").Condition;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const GinIndexScanOp = executor.GinIndexScanOp;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const ScanOp = executor.ScanOp;
const SortOp = executor.SortOp;
const Value = executor.Value;
const extended = @import("extended.zig");
const graph_entries = @import("graph_entries.zig");
const RowKey = graph_entries.RowKey;
const graph_tree = @import("../storage/graph_tree.zig");
const index_rule = @import("index_rule.zig");
const interrupt = @import("interrupt.zig");
const nearest_graph = @import("../storage/nearest_graph.zig");
const HeldTable = @import("table_cache.zig").HeldTable;
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const vector = @import("vector.zig");
const vector_code = @import("../storage/vector_code.zig");

/// What an index can give.
pub const Found = struct {
    index: *const IndexInfo,
    /// The vector that the rows are to be near to. Empty if EXPLAIN does not know it. The arena of
    /// the condition can own it.
    target: []const u8,
    /// How many bytes a vector of the index has.
    size: usize,
};

/// The functions behind the operators for the distance of two vectors.
const distances = [_]struct { []const u8, vector_code.Measure }{
    .{ "l2_distance", .l2 },
    .{ "vector_negative_inner_product", .inner_product },
    .{ "halfvec_negative_inner_product", .inner_product },
    .{ "cosine_distance", .cosine },
    .{ "l1_distance", .l1 },
};

/// The index with the order of `items`, or null if there is none.
pub fn find(condition: *const Condition, items: []const ast.OrderByItem) EngineError!?Found {
    const item = items[0];
    if (item.direction != .asc or item.nulls == .first) return null;
    const expr = rewrite.bare(item.expr);
    if (expr.* != .function_call) return null;
    const call = expr.function_call;
    // A call of the function is the way to the exact answer.
    if (!call.is_operator or call.args.len != 2) return null;
    const name = schema.ownName(call.name);
    const measure = for (distances) |own| {
        if (std.mem.eql(u8, own[0], name)) break own[1];
    } else return null;
    for (condition.table.indexes) |*index| {
        if (index.state != .valid or index.entries() != .graph) continue;
        if (graph_entries.measureOf(index) != measure) continue;
        for ([_][2]*const ast.Expr{ call.args[0..2].*, .{ call.args[1], call.args[0] } }) |sides| {
            const own = try condition.typeIn(index, 0, sides[0]) orelse continue;
            const target = try targetOf(condition, own, sides[1]) orelse continue;
            const kind = own.extendedKind().?;
            const number_size: usize = if (kind == .halfvec) 2 else 4;
            return .{
                .index = index,
                .target = target,
                .size = number_size * @as(usize, @intCast(own.modifier.length)),
            };
        }
    }
    return null;
}

/// The value of the other side, if it is the same for all rows and the index can look for it.
fn targetOf(
    condition: *const Condition,
    own: cast.Target,
    expr: *const ast.Expr,
) EngineError!?[]const u8 {
    if (condition.db.explanation) |explanation| if (explanation.isDry()) {
        const any: cast.Target = .{ .column_type = .untyped };
        return if (try condition.valueFor(any, expr) == null) null else "";
    };
    const value = try condition.valueFor(own, expr) orelse return null;
    if (value != .extended) return null;
    const kind = own.extendedKind() orelse return null;
    // An error about the number of dimensions belongs to the rows.
    if (value.extended[0] != @backingInt(kind)) return null;
    if (vectorLength(value.extended) != own.modifier.length) return null;
    return value.extended;
}

fn vectorLength(value: []const u8) usize {
    return switch (vector.Kind.ofValue(value)) {
        inline else => |kind| vector.Of(kind).dimensionsOf(value),
    };
}

/// How far the first search goes.
pub const Search = struct {
    width: f64,
    /// To look at the neighbors of a node is as much work as to read so many rows of the table.
    node_cost: f64,

    /// `share` is the part of the table that the condition leaves.
    pub fn init(db: *const Database, found: *const Found, row_goal: u64, share: f64) Search {
        const goal: f64 = @floatFromInt(row_goal);
        // Half as much again, as the rows that the condition wants can be a bit further away.
        const wanted = goal + (goal / @max(share, 1e-9) - goal) * 1.5;
        const configured: f64 = @floatFromInt(db.config.integer("hnsw.ef_search"));
        // A scan reads more pages for rows that do not fit into one. The index has shorter ones.
        const is_long = found.size > db.pages.page_size / 4;
        return .{ .width = @max(wanted, configured), .node_cost = if (is_long) 4 else 16 };
    }

    /// The work as a number of rows.
    pub fn cost(self: *const Search) f64 {
        return self.width * self.node_cost;
    }
};

pub const NearestOp = struct {
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    /// Keeps `table` and `index`.
    held: *HeldTable,
    target: []const u8,
    code: ?[]const u8,
    /// Reads the rows of a group.
    scan: *GinIndexScanOp,
    /// How many nodes the next search looks for.
    width: usize,
    node_cost: f64,
    table_count: f64,
    /// Those that the scan has given.
    given: std.AutoHashMapUnmanaged(RowKey, void) = .empty,
    /// Reads all others, once the index cannot help any more.
    rest: ?ScanOp = null,
    enough: SortOp.Enough,

    /// Takes over `held`. `found.target` is copied.
    pub fn create(
        db: *Database,
        held: *HeldTable,
        found: *const Found,
        first: *const Search,
        row_goal: u64,
        scan: *GinIndexScanOp,
    ) EngineError!*NearestOp {
        const gpa = db.allocator;
        const table_count = try db.guessRowCount(&held.table);
        const self = try gpa.create(NearestOp);
        errdefer gpa.destroy(self);
        const target = try gpa.dupe(u8, found.target);
        errdefer gpa.free(target);
        const measure = graph_entries.measureOf(found.index);
        self.* = .{
            .db = db,
            .gpa = gpa,
            .table = &held.table,
            .index = found.index,
            .held = held,
            .target = target,
            .code = if (target.len == 0) null else try graph_entries.codeOf(gpa, measure, target),
            .scan = scan,
            .width = @intFromFloat(@min(first.width, table_count + 1)),
            .node_cost = first.node_cost,
            .table_count = table_count,
            .enough = .{ .left = row_goal },
        };
        // No row is near to a vector without a direction.
        if (self.code == null) self.beginRest();
        return self;
    }

    pub fn next(self: *NearestOp) ExecError!?Row {
        while (self.rest == null) {
            if (try self.scan.next()) |row| return row;
            try self.readGroup();
        }
        return self.rest.?.next();
    }

    pub fn lend(self: *NearestOp) ExecError!?Row {
        return if (self.rest) |*rest| rest.lend() else self.next();
    }

    fn beginRest(self: *NearestOp) void {
        const scan = self.scan;
        self.rest = .init(self.gpa, self.db.pages, scan.data_root_page_id, scan.col_names);
        const rest = &self.rest.?;
        rest.col_defaults = scan.col_defaults;
        rest.hidden_table = scan.hidden_table;
        rest.reader = scan.reader;
        rest.usage = scan.usage;
        rest.skipped = &self.given;
        self.enough.is_off = true;
    }

    /// Finds the rows of the next group.
    fn readGroup(self: *NearestOp) ExecError!void {
        if (self.width == 0) return self.beginRest();
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        var group: std.ArrayList(Measured) = .empty;
        try self.search(arena.allocator(), &group);
        std.mem.sort(Measured, group.items, {}, Measured.isBefore);
        const keys = try self.gpa.alloc(RowKey, group.items.len);
        for (keys, group.items) |*key, *own| key.* = own.key;
        self.gpa.free(self.scan.found);
        self.scan.found = keys;
        self.scan.cursor = 0;
    }

    const Measured = struct {
        key: RowKey,
        distance: f64,

        fn isBefore(_: void, a: Measured, b: Measured) bool {
            if (a.distance != b.distance) return a.distance < b.distance;
            return std.mem.order(u8, &a.key, &b.key) == .lt;
        }
    };

    fn search(self: *NearestOp, arena: Allocator, group: *std.ArrayList(Measured)) ExecError!void {
        var tree: graph_tree.Tree =
            graph_tree.Tree.open(self.gpa, self.db.pages, self.index.root_page_id) catch |err|
                return storageError(err);
        defer tree.close();
        var found: std.ArrayList(graph_tree.Found) = .empty;
        tree.search(self.code.?, self.width, arena, &found) catch |err| return storageError(err);

        var rows: BTree = .init(self.db.pages, self.table.data_root_page_id);
        for (found.items) |*own| {
            try interrupt.goOn();
            const place = try self.given.getOrPut(self.gpa, own.row);
            if (place.found_existing) continue;
            const data = rows.get(arena, &own.row) catch |err| return storageError(err);
            const distance = try self.distanceOf(arena, data orelse return error.StorageError);
            try group.append(arena, .{ .key = own.row, .distance = distance });
        }
        self.db.usage.noteSearch(self.index.root_page_id, found.items.len, 0);
        const wider = self.width *| 4;
        // Nothing more can be reached, or it is about as much work to look at all rows.
        const is_last = found.items.len < self.width or
            self.node_cost * @as(f64, @floatFromInt(wider)) > self.table_count / 2 or
            wider > self.db.config.integer("hnsw.max_scan_tuples");
        self.width = if (is_last) 0 else wider;
    }

    fn distanceOf(self: *NearestOp, arena: Allocator, data: []const u8) ExecError!f64 {
        const db = self.db;
        const table = self.table;
        const row = Database.readRow(arena, table, data) catch |err| return storageError(err);
        const values = index_rule.valuesOf(db, arena, table, self.index, row.values) catch |err|
            return Database.subqueryError(err);
        // The index has no others.
        const value = values.?[0].extended;
        const measure: vector.Measure = switch (graph_entries.measureOf(self.index)) {
            .l2 => .l2,
            .inner_product => .negative_inner_product,
            .cosine => .cosine,
            .l1 => .l1,
        };
        const distance = switch (vector.Kind.ofValue(self.target)) {
            inline else => |kind| vector.distance(kind, measure, value, self.target),
        } catch |err| return Database.subqueryError(err);
        // NaN is behind all numbers.
        return if (std.math.isNan(distance)) std.math.inf(f64) else distance;
    }

    pub fn close(self: *NearestOp) void {
        self.scan.close();
        if (self.rest) |*rest| rest.close();
        self.given.deinit(self.gpa);
        self.gpa.free(self.target);
        if (self.code) |code| self.gpa.free(code);
        self.held.release();
    }

    pub fn columns(self: *NearestOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.scan.columns(gpa);
    }

    pub fn iterator(self: *NearestOp) RowIterator {
        return RowIterator.from(self);
    }
};

fn storageError(err: anyerror) ExecError {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
}
