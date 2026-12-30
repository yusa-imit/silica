//! `pg_get_partition_constraintdef`: the condition that all rows of a partition meet, in the words
//! of PostgreSQL. `psql` shows it for `\d+`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const TypeModifier = @import("catalog.zig").TypeModifier;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const partition = @import("partition.zig");
const Bound = partition.Bound;
const Partition = partition.Partition;
const partition_bound = @import("partition_bound.zig");
const system_catalog = @import("system_catalog.zig");
const Relation = system_catalog.Relation;
const Snapshot = system_catalog.Snapshot;
const system_function = @import("system_function.zig");
const system_text = @import("system_text.zig");
const system_types = @import("system_types.zig");

/// NULL for a table that is no partition, and for a DEFAULT that is alone.
pub fn textOf(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    if (values[0] != .integer) return .null_value;
    const snapshot = Snapshot.open(db) catch |err| return system_function.evalError(db, err);
    defer snapshot.release();
    const number = std.math.cast(u32, values[0].integer) orelse return .null_value;
    const relation = snapshot.relations.getPtr(number) orelse return .null_value;
    if (relation.kind != .table or !relation.kind.table.isPartition()) return .null_value;
    var parts: Texts = .empty;
    addAll(snapshot, arena, &parts, relation) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => system_function.evalError(db, Database.catalogError(err)),
    };
    if (parts.items.len == 0) return .null_value;
    return .{ .text = try joined(arena, parts.items, " AND ") };
}

const Texts = std.ArrayList([]const u8);

/// Those of the parent come first.
fn addAll(
    snapshot: *Snapshot,
    arena: Allocator,
    parts: *Texts,
    relation: *const Relation,
) anyerror!void {
    const table = relation.kind.table;
    const parent = snapshot.findRelation(table.parent) orelse return;
    if (parent.kind.table.isPartition()) try addAll(snapshot, arena, parts, parent);
    const all = try partition.list(&snapshot.catalog, arena, table.parent);
    const own = for (all) |*one| {
        if (std.mem.eql(u8, one.name, table.name)) break one;
    } else return;
    const key: Key = try .of(snapshot, arena, parent);
    try key.add(parts, own, all);
}

const Key = struct {
    arena: Allocator,
    snapshot: *const Snapshot,
    parent: u32,
    columns: []const []const u8,
    types: []const cast.Target,

    fn of(snapshot: *Snapshot, arena: Allocator, parent: *const Relation) !Key {
        const table = parent.kind.table;
        const own = &table.partitioning.?.key;
        const index: Relation.Index = .{ .info = own, .table = table, .table_number = 0 };
        const columns = try arena.alloc([]const u8, own.columnCount());
        for (columns, 0..) |*column, i| {
            var out: Writer.Allocating = .init(arena);
            try system_text.writePart(&out.writer, snapshot, index, i, true);
            column.* = out.written();
        }
        return .{
            .arena = arena,
            .snapshot = snapshot,
            .parent = parent.number,
            .columns = columns,
            .types = try partition_bound.keyTypes(snapshot.db, arena, table),
        };
    }

    fn add(
        self: *const Key,
        parts: *Texts,
        own: *const Partition,
        all: []const Partition,
    ) !void {
        switch (own.bound) {
            .default => try self.addOthers(parts, all),
            .hash => |hash| try parts.append(self.arena, try self.print(
                "satisfies_hash_partition('{d}'::oid, {d}, {d}, {s})",
                .{
                    self.parent,
                    hash.modulus,
                    hash.remainder,
                    try std.mem.join(self.arena, ", ", self.columns),
                },
            )),
            .keys => |*keys| if (keys.edges.len == 0) {
                try self.addList(parts, try partition_bound.valuesOf(self.arena, keys));
            } else {
                try self.addNotNull(parts);
                try self.addRange(parts, keys);
            },
        }
    }

    /// What no other partition takes.
    fn addOthers(self: *const Key, parts: *Texts, all: []const Partition) !void {
        var values: std.ArrayList(Value) = .empty;
        var ranges: Texts = .empty;
        for (all) |*other| {
            if (other.bound != .keys) continue;
            const keys = &other.bound.keys;
            if (keys.edges.len == 0) {
                const own = try partition_bound.valuesOf(self.arena, keys);
                try values.appendSlice(self.arena, own);
                continue;
            }
            var range: Texts = .empty;
            try self.addRange(&range, keys);
            if (range.items.len == 0) try range.append(self.arena, "true");
            try ranges.append(self.arena, try joined(self.arena, range.items, " AND "));
        }
        var taken: Texts = .empty;
        if (ranges.items.len > 0) {
            try self.addNotNull(&taken);
            try taken.append(self.arena, try joined(self.arena, ranges.items, " OR "));
        } else if (values.items.len > 0) {
            try self.addList(&taken, values.items);
        } else return;
        const text = try joined(self.arena, taken.items, " AND ");
        try parts.append(self.arena, try self.print("(NOT {s})", .{text}));
    }

    fn addNotNull(self: *const Key, parts: *Texts) !void {
        for (self.columns) |column| {
            try parts.append(self.arena, try self.print("({s} IS NOT NULL)", .{column}));
        }
    }

    fn addList(self: *const Key, parts: *Texts, values: []const Value) !void {
        var texts: Texts = .empty;
        var has_null = false;
        for (values) |value| {
            if (value == .null_value) {
                has_null = true;
            } else try texts.append(self.arena, try self.valueText(0, value));
        }
        const column = self.columns[0];
        const equal = switch (texts.items.len) {
            0 => return parts.append(self.arena, try self.print("({s} IS NULL)", .{column})),
            1 => try self.print("({s} = {s})", .{ try self.operand(0), texts.items[0] }),
            else => try self.print("({s} = ANY (ARRAY[{s}]))", .{
                try self.operand(0),
                try std.mem.join(self.arena, ", ", texts.items),
            }),
        };
        if (has_null) {
            const text = try self.print("(({s} IS NULL) OR {s})", .{ column, equal });
            return parts.append(self.arena, text);
        }
        try self.addNotNull(parts);
        try parts.append(self.arena, equal);
    }

    /// The columns before the first with two ends that differ are equal to them. From there each
    /// end is a row, which PostgreSQL compares column by column.
    fn addRange(self: *const Key, parts: *Texts, keys: *const Bound.Keys) !void {
        const count = self.columns.len;
        const values = try partition_bound.valuesOf(self.arena, keys);
        const lower: Side =
            .{ .key = self, .values = values[0..count], .edges = keys.edges[0..count] };
        const upper: Side = .{
            .key = self,
            .values = values[count..],
            .edges = keys.edges[count..],
            .is_upper = true,
        };
        var first: usize = 0;
        while (first < count) : (first += 1) {
            if (lower.edges[first] != .value or upper.edges[first] != .value) break;
            const text = try lower.compare(first, "=");
            if (!std.mem.eql(u8, text, try upper.compare(first, "="))) break;
            try parts.append(self.arena, text);
        }
        for ([_]Side{ lower, upper }) |side| {
            if (try side.textFrom(first)) |text| try parts.append(self.arena, text);
        }
    }

    const Side = struct {
        key: *const Key,
        values: []const Value,
        edges: []const Bound.Edge,
        is_upper: bool = false,

        fn compare(self: Side, i: usize, sign: []const u8) ![]const u8 {
            const value = try self.key.valueText(i, self.values[i]);
            return self.key.print("({s} {s} {s})", .{ try self.key.operand(i), sign, value });
        }

        /// Null for an end without a value.
        fn textFrom(self: Side, first: usize) !?[]const u8 {
            const arena = self.key.arena;
            var arms: Texts = .empty;
            for (first..self.edges.len) |last| {
                if (self.edges[last] != .value) break;
                var arm: Texts = .empty;
                for (first..last) |i| try arm.append(arena, try self.compare(i, "="));
                try arm.append(arena, try self.compare(last, self.signAt(last)));
                try arms.append(arena, try joined(arena, arm.items, " AND "));
            }
            return if (arms.items.len == 0) null else try joined(arena, arms.items, " OR ");
        }

        /// All values of the column are inside if the next one has no end.
        fn signAt(self: Side, i: usize) []const u8 {
            const next = if (i + 1 < self.edges.len) self.edges[i + 1] else null;
            if (self.is_upper) return if (next == .max) "<=" else "<";
            return if (next == null or next == .min) ">=" else ">";
        }
    };

    /// PostgreSQL compares a VARCHAR as a TEXT.
    fn operand(self: *const Key, i: usize) ![]const u8 {
        const own = self.types[i];
        const is_varchar = own.column_type == .text and
            own.modifier.precision == TypeModifier.varchar;
        if (!is_varchar) return self.columns[i];
        return self.print("({s})::text", .{self.columns[i]});
    }

    fn valueText(self: *const Key, i: usize, value: Value) ![]const u8 {
        const text = try partition_bound.valueText(self.arena, self.types[i], value);
        const is_limited = self.types[i].column_type == .numeric and
            self.types[i].modifier.precision > 0;
        if (text[0] != '\'' and !is_limited) return text;
        const own = self.types[i].withoutDomain();
        var out: Writer.Allocating = .init(self.arena);
        try out.writer.print("{s}::", .{text});
        const limits = system_types.limitsOf(own);
        const number = self.snapshot.typeNumber(own);
        _ = try system_text.writeType(&out.writer, self.snapshot, number, limits);
        return out.written();
    }

    fn print(self: *const Key, comptime text: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(self.arena, text, args);
    }
};

/// In parentheses if there are more than one.
fn joined(arena: Allocator, parts: []const []const u8, between: []const u8) ![]const u8 {
    if (parts.len == 1) return parts[0];
    return std.mem.concat(arena, u8, &.{ "(", try std.mem.join(arena, between, parts), ")" });
}
