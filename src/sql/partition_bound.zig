//! Which rows go to which partition. The key of a row are the bytes that an index of the columns
//! of PARTITION BY would have for it (`value_key.zig`), and a partition of LIST or RANGE takes
//! spans of them. HASH divides a number that is made of the values.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const evalError = @import("engine.zig").evalError;
const executor = @import("executor.zig");
const Value = executor.Value;
const index_rule = @import("index_rule.zig");
const partition = @import("partition.zig");
const Bound = partition.Bound;
const partition_hash = @import("partition_hash.zig");
const schema = @import("schema.zig");
const table_index = @import("table_index.zig");
const Span = table_index.Span;
const table_rules = @import("table_rules.zig");
const TypeChange = @import("type_change.zig").TypeChange;
const value_key = @import("value_key.zig");

const wrong_definition = "42P16";
const wrong_object = "42P17";

// ── The key ──

/// The types of the columns and expressions in the key of a partitioned table.
pub fn keyTypes(
    db: *Database,
    arena: Allocator,
    table: *const TableInfo,
) EngineError![]const cast.Target {
    const key = &table.partitioning.?.key;
    const types = try arena.alloc(cast.Target, key.columnCount());
    const rule = if (key.expressions.len > 0) try db.index_rules.of(db, table, key) else null;
    defer if (rule) |own| own.release();
    for (types, 0..) |*to, i| to.* = switch (key.partAt(i)) {
        .column => |place| .ofColumn(&table.columns[place]),
        .expression => rule.?.expressions[i].?.type,
    };
    return types;
}

/// The values of a row that say where it belongs. They are of `scratch` and of the row.
pub fn keyValues(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    row: []const Value,
) EngineError![]const Value {
    const key = &table.partitioning.?.key;
    return (try index_rule.valuesOf(db, scratch, table, key, row)).?;
}

/// The place in `partitions` of the one that takes a row with these values, or null.
pub fn find(
    scratch: Allocator,
    strategy: partition.Strategy,
    partitions: []const partition.Partition,
    values: []const Value,
) Allocator.Error!?usize {
    if (strategy == .hash) {
        const hash = try partition_hash.ofRow(scratch, values);
        for (partitions, 0..) |*own, i| {
            if (hash % own.bound.hash.modulus == own.bound.hash.remainder) return i;
        }
        return null;
    }
    const has_default = partitions.len > 0 and partitions[partitions.len - 1].bound == .default;
    const other: ?usize = if (has_default)
        partitions.len - 1
    else
        null;
    // No range has a NULL in it.
    if (strategy == .range) for (values) |value| if (value == .null_value) return other;
    const key = try value_key.ofRow(scratch, values);
    if (strategy == .range) return findRange(partitions, key) orelse other;
    for (partitions, 0..) |*own, i| {
        if (own.bound == .keys and hasKey(own.bound.keys.spans, key)) return i;
    }
    return other;
}

/// The ranges have the order of their keys and nothing in common.
fn findRange(partitions: []const partition.Partition, key: []const u8) ?usize {
    var low: usize = 0;
    var high = partitions.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        const own = &partitions[middle];
        const is_behind = own.bound == .default or
            std.mem.order(u8, key, own.bound.keys.spans[0].low) == .lt;
        if (is_behind) {
            high = middle;
        } else if (own.bound.keys.spans[0].has(key)) {
            return middle;
        } else low = middle + 1;
    }
    return null;
}

/// The spans have the order of their keys and nothing in common.
fn hasKey(spans: []const Span, key: []const u8) bool {
    var low: usize = 0;
    var high = spans.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (std.mem.order(u8, key, spans[middle].low) == .lt) {
            high = middle;
        } else if (spans[middle].has(key)) {
            return true;
        } else low = middle + 1;
    }
    return false;
}

/// Whether two lists of spans have something in common.
pub fn overlap(a: []const Span, b: []const Span) bool {
    var i: usize = 0;
    var j: usize = 0;
    while (i < a.len and j < b.len) {
        if (isBefore(a[i], b[j])) {
            i += 1;
        } else if (isBefore(b[j], a[i])) {
            j += 1;
        } else return true;
    }
    return false;
}

fn isBefore(a: Span, b: Span) bool {
    const high = a.high orelse return false;
    return std.mem.order(u8, high, b.low) != .gt;
}

/// The order in which PostgreSQL has the partitions of a table.
pub fn comesBefore(_: void, a: partition.Partition, b: partition.Partition) bool {
    if (a.bound == .default or b.bound == .default) return a.bound != .default;
    if (a.bound == .hash) {
        const one, const other = .{ a.bound.hash, b.bound.hash };
        if (one.modulus != other.modulus) return one.modulus < other.modulus;
        return one.remainder < other.remainder;
    }
    return Span.isBefore({}, a.bound.keys.spans[0], b.bound.keys.spans[0]);
}

// ── What a statement says ──

/// Reads what FOR VALUES says of a new partition. `arena` owns the result.
pub fn read(
    db: *Database,
    arena: *ast.AstArena,
    /// The parent.
    table: *const TableInfo,
    name: []const u8,
    bound: *const ast.PartitionBound,
) EngineError!Bound {
    const strategy = table.partitioning.?.strategy;
    switch (bound.*) {
        .default => {
            if (strategy != .hash) return .default;
            const text = "a hash-partitioned table may not have a default partition";
            return db.refuse(wrong_object, "", text, .{});
        },
        .hash => |*hash| if (strategy == .hash) return readHash(db, hash.modulus, hash.remainder),
        .list => |values| if (strategy == .list) return readList(db, arena, table, values),
        .range => |*range| if (strategy == .range) {
            return readRange(db, arena, table, name, range.from, range.to);
        },
    }
    const text = "invalid bound specification for a {t} partition";
    return db.refuse(wrong_definition, "", text, .{strategy});
}

fn readHash(db: *Database, modulus: i64, remainder: i64) EngineError!Bound {
    if (modulus <= 0) {
        const text = "modulus for hash partition must be an integer value greater than zero";
        return db.refuse(wrong_definition, "", text, .{});
    }
    assert(remainder >= 0); // The parser takes no sign.
    if (remainder >= modulus) {
        const text = "remainder for hash partition must be less than modulus";
        return db.refuse(wrong_definition, "", text, .{});
    }
    return .{ .hash = .{ .modulus = @intCast(modulus), .remainder = @intCast(remainder) } };
}

fn readList(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    exprs: []const *const ast.Expr,
) EngineError!Bound {
    const gpa = arena.allocator();
    const types = try keyTypes(db, gpa, table);
    var values: std.ArrayList(Value) = .empty;
    var known: std.StringHashMapUnmanaged(void) = .empty;
    for (exprs) |expr| {
        const value = try valueOf(db, arena, table, 0, types[0], expr);
        const own = try known.getOrPut(gpa, try value_key.ofRow(gpa, &.{value}));
        // PostgreSQL forgets one that is there already.
        if (!own.found_existing) try values.append(gpa, value);
    }
    return .{ .keys = try keysOf(gpa, values.items, &.{}) };
}

/// `edges` is empty for LIST.
fn keysOf(
    gpa: Allocator,
    values: []const Value,
    edges: []const Bound.Edge,
) EngineError!Bound.Keys {
    const bytes = executor.serializeRow(gpa, values) catch return EngineError.OutOfMemory;
    if (edges.len == 0) {
        const spans = try gpa.alloc(Span, values.len);
        for (spans, values) |*span, value| {
            span.* = try .ofPrefix(gpa, try value_key.ofRow(gpa, &.{value}));
        }
        std.mem.sort(Span, spans, {}, Span.isBefore);
        return .{ .spans = spans, .edges = &.{}, .values = bytes };
    }
    const half = values.len / 2;
    const span: Span = .{
        .low = try endOf(gpa, values[0..half], edges[0..half]),
        .high = try endOf(gpa, values[half..], edges[half..]),
    };
    return .{ .spans = try gpa.dupe(Span, &.{span}), .edges = edges, .values = bytes };
}

fn endOf(
    gpa: Allocator,
    values: []const Value,
    edges: []const Bound.Edge,
) Allocator.Error![]const u8 {
    var key: std.ArrayList(u8) = .empty;
    for (values, edges) |value, edge| switch (edge) {
        .value => try value_key.append(gpa, &key, value),
        .min, .max => {
            // Before the NULLs. All columns behind have no end either.
            try key.append(gpa, value_key.value_mark + @intFromBool(edge == .max));
            break;
        },
    };
    return key.items;
}

/// The bounds of the partitions follow a type whose values have changed.
pub fn changeType(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    change: *const TypeChange,
) EngineError!void {
    const types = try keyTypes(db, gpa, table);
    for (types) |target| {
        if (change.changes(target)) break;
    } else return;
    if (table.partitioning.?.strategy == .hash) {
        if (change.keepsPlaces()) return;
        const text = "cannot change type \"{s}\" because table \"{s}\" is partitioned by its hash";
        return db.refuse("0A000", change.typeName(), text, .{
            schema.ownName(change.typeName()),
            schema.ownName(table.name),
        });
    }
    const catalog = &db.catalog;
    const partitions = partition.list(catalog, gpa, table.name) catch |err|
        return Database.catalogError(err);
    if (partitions.len == 0) return;
    const changed = try gpa.dupe(partition.Partition, partitions);
    for (changed) |*own| {
        if (own.bound != .keys) continue;
        const keys = &own.bound.keys;
        const values = try gpa.dupe(Value, try valuesOf(gpa, keys));
        for (values, 0..) |*value, i| {
            value.* = try change.value(gpa, types[i % types.len], value.*);
        }
        keys.* = try keysOf(gpa, values, keys.edges);
    }
    partition.store(catalog, table.name, changed) catch |err| return Database.catalogError(err);
}

fn readRange(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    name: []const u8,
    from: []const ast.PartitionBound.Edge,
    to: []const ast.PartitionBound.Edge,
) EngineError!Bound {
    const gpa = arena.allocator();
    const types = try keyTypes(db, gpa, table);
    var values: std.ArrayList(Value) = .empty;
    var kinds: std.ArrayList(Bound.Edge) = .empty;
    const Edges = []const ast.PartitionBound.Edge;
    for ([_]Edges{ from, to }, [_][]const u8{ "FROM", "TO" }) |edges, word| {
        if (edges.len == types.len) continue;
        const text = "{s} must specify exactly one value per partitioning column";
        return db.refuse(wrong_definition, "", text, .{word});
    }
    for ([_]Edges{ from, to }) |edges| {
        var last: Bound.Edge = .value;
        for (edges, types, 0..) |edge, target, i| {
            const kind: Bound.Edge = switch (edge) {
                .min => .min,
                .max => .max,
                .value => .value,
            };
            if (last != .value and kind != last) {
                const word = if (last == .min) "MINVALUE" else "MAXVALUE";
                const text = "every bound following {s} must also be {s}";
                return db.refuse("42804", "", text, .{ word, word });
            }
            const value: Value = if (kind == .value)
                try valueOf(db, arena, table, i, target, edge.value)
            else
                .null_value;
            if (kind == .value and value == .null_value) {
                return db.refuse(wrong_definition, "", "cannot specify NULL in range bound", .{});
            }
            try kinds.append(gpa, kind);
            try values.append(gpa, value);
            last = kind;
        }
    }
    const keys = try keysOf(gpa, values.items, kinds.items);
    if (!keys.spans[0].isEmpty()) return .{ .keys = keys };
    const text = "empty range bound specified for partition \"{s}\"";
    const err = db.refuse(wrong_object, "", text, .{schema.ownName(name)});
    const parts = try rangeText(gpa, types, &keys);
    const detail = "Specified lower bound {s} is greater than or equal to upper bound {s}.";
    db.detail.explain(detail, .{ parts[0], parts[1] });
    return err;
}

/// The value of an expression as the key has it.
fn valueOf(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    i: usize,
    target: cast.Target,
    expr: *const ast.Expr,
) EngineError!Value {
    const typed = try table_rules.boundExpr(db, arena, expr);
    if (!cast.isAssignable(typed.type, target)) {
        const key = &table.partitioning.?.key;
        const name = switch (key.partAt(i)) {
            .column => |place| table.columns[place].name,
            .expression => |sql| sql,
        };
        const text = "specified value cannot be cast to type {f} for column \"{s}\"";
        const wanted: cast_failure.TypeName = .{ .target = target };
        return db.refuse("42804", "", text, .{ wanted, name });
    }
    const gpa = arena.allocator();
    const value = try db.valueOf(gpa, typed.expr, &Database.no_columns);
    return cast.cast(gpa, value, target, .assignment) catch |err| evalError(err);
}

// ── What PostgreSQL shows of it ──

/// `FOR VALUES FROM ('2024-01-01') TO ('2025-01-01')`, or `DEFAULT`. `arena` owns the result.
pub fn textOf(
    arena: Allocator,
    /// Those of the key, see `keyTypes`.
    types: []const cast.Target,
    bound: *const Bound,
) EngineError![]const u8 {
    const keys = switch (bound.*) {
        .default => return "DEFAULT",
        .hash => |hash| {
            const text = "FOR VALUES WITH (modulus {d}, remainder {d})";
            return std.fmt.allocPrint(arena, text, .{ hash.modulus, hash.remainder });
        },
        .keys => |*keys| keys,
    };
    if (keys.edges.len > 0) {
        const parts = try rangeText(arena, types, keys);
        return std.fmt.allocPrint(arena, "FOR VALUES FROM {s} TO {s}", .{ parts[0], parts[1] });
    }
    var texts: std.ArrayList([]const u8) = .empty;
    for (try valuesOf(arena, keys)) |value| {
        try texts.append(arena, try valueText(arena, types[0], value));
    }
    const all = try std.mem.join(arena, ", ", texts.items);
    return std.fmt.allocPrint(arena, "FOR VALUES IN ({s})", .{all});
}

pub fn valuesOf(arena: Allocator, keys: *const Bound.Keys) EngineError![]const Value {
    return executor.deserializeRow(arena, keys.values) catch |err| switch (err) {
        error.OutOfMemory => EngineError.OutOfMemory,
        else => EngineError.StorageError,
    };
}

/// The lower and the upper end: `(10, MINVALUE)`.
fn rangeText(
    arena: Allocator,
    types: []const cast.Target,
    keys: *const Bound.Keys,
) EngineError![2][]const u8 {
    const values = try valuesOf(arena, keys);
    const is_whole = values.len == 2 * types.len and keys.edges.len == values.len;
    if (!is_whole) return EngineError.StorageError;
    var parts: [2][]const u8 = undefined; // SAFETY: the loop fills it.
    for (&parts, 0..) |*part, side| {
        const start = side * types.len;
        const texts = try arena.alloc([]const u8, types.len);
        for (texts, types, values[start..][0..types.len], keys.edges[start..][0..types.len]) |
            *text,
            target,
            value,
            edge,
        | {
            text.* = switch (edge) {
                .min => "MINVALUE",
                .max => "MAXVALUE",
                .value => try valueText(arena, target, value),
            };
        }
        const all = try std.mem.join(arena, ", ", texts);
        part.* = try std.fmt.allocPrint(arena, "({s})", .{all});
    }
    return parts;
}

/// A constant as PostgreSQL writes it where its type is known.
pub fn valueText(arena: Allocator, target: cast.Target, value: Value) EngineError![]const u8 {
    switch (value) {
        .null_value => return "NULL",
        .boolean => |is_true| return if (is_true) "true" else "false",
        else => {},
    }
    const text = cast.asText(arena, value) catch |err| return evalError(err);
    const is_bare = switch (target.column_type) {
        .integer => target.modifier.precision == 4,
        .numeric, .real => true,
        else => false,
    };
    const starts_bare = is_bare and std.ascii.isDigit(text[0]); // Only a text can be empty.
    if (starts_bare and std.mem.findAny(u8, text, "eE") == null) return text;
    const doubled = try std.mem.replaceOwned(u8, arena, text, "'", "''");
    return std.fmt.allocPrint(arena, "'{s}'", .{doubled});
}
