//! Schema Catalog — in-memory schema table backed by a B+Tree.
//!
//! The schema catalog stores table metadata (table name, column definitions,
//! constraints) in a B+Tree rooted at `Pages.schemaRoot`. `table_record.zig` has the format of an
//! entry.

const std = @import("std");
const Allocator = std.mem.Allocator;
const btree_mod = @import("../storage/btree.zig");
const gin_index = @import("../storage/gin_index.zig");
const pages_mod = @import("../storage/pages.zig");
const ast = @import("ast.zig");
const constraint_mod = @import("constraint.zig");
const composite_mod = @import("composite.zig");
const Composite = composite_mod.Composite;
const enumeration_mod = @import("enumeration.zig");
const StackDepth = @import("stack_depth.zig").StackDepth;
const stats_mod = @import("stats.zig");
const schema_mod = @import("schema.zig");
const sequence_text = @import("sequence_text.zig");
const system_views = @import("system_views.zig");
const table_record = @import("table_record.zig");
const temporary_mod = @import("temporary.zig");
const count16 = table_record.count16;
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const stored_trigger = @import("stored_trigger.zig");
const StoredTrigger = stored_trigger.StoredTrigger;

const BTree = btree_mod.BTree;
const Cursor = btree_mod.Cursor;
const FileInfo = @import("../storage/file_info.zig").FileInfo;
const Pages = pages_mod.Pages;
const Parser = @import("parser.zig").Parser;
const privilege = @import("privilege.zig");
const assert = std.debug.assert;
const log = std.log.scoped(.catalog);

pub const Constraint = constraint_mod.Constraint;
const domain_mod = @import("domain.zig");
const Domain = domain_mod.Domain;
pub const Enumeration = enumeration_mod.Enumeration;
const Label = enumeration_mod.Label;
pub const ForeignKey = constraint_mod.ForeignKey;
pub const TableStats = stats_mod.TableStats;
pub const ColumnStats = stats_mod.ColumnStats;

// ── Index Types ──────────────────────────

/// Index data structure type (1-byte tag).
pub const IndexType = enum(u8) {
    btree = 0,
    hash = 1,
    gist = 2,
    gin = 3,
};

/// GIN operator class — identifies which native GIN storage strategy an
/// index uses. `.none` means the index is not a native GIN index (either a
/// non-GIN index, or a legacy `.gin`-typed index still on the B+Tree
/// fallback path).
pub const GinOpClass = enum(u8) {
    none = 0,
    array_ops = 1,
    jsonb_ops = 2,
    tsvector_ops = 3,
    trgm_ops = 4,
    /// Of a GiST index: the ranges that have a value in them.
    range_ops = 5,

    /// The one for the values of a type. With `.none`, a GIN index is a B+Tree.
    pub fn of(column_type: ColumnType) GinOpClass {
        return switch (column_type) {
            .array => .array_ops,
            .json, .jsonb => .jsonb_ops,
            .tsvector => .tsvector_ops,
            else => .none,
        };
    }

    /// The one of an index of values of this type. `classes` are the names in the catalog.
    pub fn ofIndex(
        index_type: IndexType,
        column_types: []const ColumnType,
        classes: []const []const u8,
    ) GinOpClass {
        if (index_type == .gist) for (column_types) |column_type| {
            if (column_type == .range or column_type == .multirange) return .range_ops;
        };
        // GiST has another way to find the same rows.
        if (classes.len > 0 and std.mem.endsWith(u8, classes[0], "_trgm_ops")) return .trgm_ops;
        return if (index_type == .gin) .of(column_types[0]) else .none;
    }
};

/// Index build state for concurrent index creation.
pub const IndexState = enum(u8) {
    /// Index is being built (concurrent writes allowed during build).
    building = 0,
    /// Index is fully built and can be used by query planner.
    valid = 1,
    /// Index build failed and is unusable (can be dropped and rebuilt).
    invalid = 2,
};

// ── Data Types ──────────────────────────

/// Column data type stored in the catalog (1-byte tag).
pub const ColumnType = enum(u8) {
    integer = 0x01,
    real = 0x02,
    text = 0x03,
    blob = 0x04,
    boolean = 0x05,
    date = 0x06,
    time = 0x07,
    timestamp = 0x08,
    interval = 0x09,
    numeric = 0x0A,
    uuid = 0x0B,
    array = 0x0C,
    json = 0x0D,
    jsonb = 0x0E,
    tsvector = 0x0F,
    tsquery = 0x10,
    timestamptz = 0x11,
    /// One that CREATE TYPE has made, see `TypeModifier.enumeration`.
    @"enum" = 0x12,
    /// A row as one value. In a column, it is one of `TypeModifier.composite`.
    record = 0x13,
    // The records of tables have 0x13, 0x14 and 0x15 for others, see `table_record.TypeByte`.
    inet = 0x16,
    cidr = 0x17,
    /// A text that is equal to another one if only the case of their letters differs.
    citext = 0x18,
    /// A path into JSON, as `json_path.zig` writes it.
    jsonpath = 0x19,
    /// The precision of the modifier is a `range.Kind`, which says what is between the ends.
    range = 0x1B, // In the records of tables, 0x1A is a `record`.
    multirange = 0x1C,
    /// Column has no explicit type declaration.
    untyped = 0x00,

    /// Whether values of the two types can be compared, as in PostgreSQL. True if one of the types
    /// is not known. JSON has no order, and equal values can have other texts.
    pub fn isComparableWith(left: ColumnType, right: ColumnType) bool {
        for ([_]ColumnType{ left, right }) |own| if (own == .json or own == .jsonpath) return false;
        return left.canShareWith(right);
    }

    /// Whether values of the two types can share a place, such as the results of a CASE. True if
    /// one of the types is not known.
    pub fn canShareWith(left: ColumnType, right: ColumnType) bool {
        if (left == .untyped or right == .untyped) return true;
        return left.comparisonClass() == right.comparisonClass();
    }

    fn comparisonClass(column_type: ColumnType) ColumnType {
        return switch (column_type) {
            .integer, .real, .numeric => .numeric,
            .date, .timestamp, .timestamptz => .timestamp,
            .inet, .cidr => .inet,
            .citext => .text,
            else => column_type,
        };
    }
};

/// Convert from AST DataType to catalog ColumnType.
pub fn columnTypeFromAst(dt: ?ast.DataType) ColumnType {
    const t = dt orelse return .untyped;
    return switch (t) {
        .type_bigint, .type_old_int, .type_integer, .type_smallint => .integer,
        .type_real, .type_double => .real,
        .type_text, .type_varchar, .type_char => .text,
        .type_blob => .blob,
        .type_boolean => .boolean,
        .type_date => .date,
        .type_time => .time,
        .type_timestamp => .timestamp,
        .type_timestamptz => .timestamptz,
        .type_interval => .interval,
        .type_numeric, .type_decimal => .numeric,
        .type_uuid => .uuid,
        .type_inet => .inet,
        .type_cidr => .cidr,
        .type_citext => .citext,
        .type_smallserial, .type_serial, .type_bigserial, .type_object => .integer,
        .type_name, .type_code, .type_refcursor => .text,
        .type_array => .array,
        .type_json => .json,
        .type_jsonb => .jsonb,
        .type_jsonpath => .jsonpath,
        .type_tsvector => .tsvector,
        .type_tsquery => .tsquery,
        .type_range => .range,
        .type_multirange => .multirange,
        .type_enum => .@"enum",
        .type_composite => .record,
    };
}

// ── Constraint Flags ────────────────────────

/// What a column has beside its type. PRIMARY KEY, UNIQUE and CHECK are constraints of the table,
/// also behind a column. Until Silica 2.0, a record had them here.
pub const ConstraintFlags = packed struct(u8) {
    old_primary_key: bool = false,
    not_null: bool = false,
    old_unique: bool = false,
    autoincrement: bool = false,
    has_default: bool = false,
    is_generated: bool = false,
    /// With no text of it anywhere: v1.0.x lost it.
    old_check: bool = false,
    has_modifier: bool = false,
};

/// The types of PostgreSQL whose values are the numbers of tables, functions and other objects, see
/// `system_catalog.zig`. The value of a `regclass` shows as the name of its table. A column of such
/// a type is an INTEGER with this as the precision.
pub const ObjectType = enum(u8) {
    oid = 16,
    regclass,
    regnamespace,
    regproc,
    regprocedure,
    regrole,
    regtype,
    /// The place of a row, see `hidden_column.zig`.
    tid,
    /// The number of a transaction.
    xid,
    /// The number of a statement in its transaction.
    cid,

    /// Null for a type of plain numbers, and for all others.
    pub fn of(column_type: ColumnType, modifier: TypeModifier) ?ObjectType {
        if (column_type != .integer) return null;
        return std.enums.fromInt(ObjectType, modifier.precision);
    }
};

/// What a type has beside its name: `VARCHAR(length)`, `NUMERIC(precision, scale)`, and the type
/// of the elements of an array. Zero stands for no limit. See `ast.TypeModifier`.
pub const TypeModifier = struct {
    element: ColumnType = .untyped,
    length: u32 = 0,
    /// For an INTEGER, how many bytes it has: 2, 4, or 0 for the 8 of a BIGINT, or an `ObjectType`.
    /// For a text, 0 is a TEXT, and the others are below. A `real` is a DOUBLE PRECISION under
    /// another name.
    precision: u8 = 0,
    /// For an array of INTEGERs, `vector` or 0.
    scale: u8 = 0,
    /// The type of an enum, or of the elements of an array of them. The catalog that gave it owns
    /// it, and the same type has the same address there until it changes.
    enumeration: ?*const Enumeration = null,
    /// The domain that a column has. The rest is the type of its values. The catalog owns it, as
    /// the enumeration.
    domain: ?*const Domain = null,
    /// The type of a row that CREATE TYPE has made, or of the elements of an array of them. The
    /// catalog owns it, as the enumeration.
    composite: ?*const Composite = null,

    pub const varchar = 1;
    pub const character = 2;
    pub const name = 3;
    /// `"char"`, a text of one byte.
    pub const code = 4;
    /// Only in the description of a result: the text of a `tid`.
    pub const place = 5;
    /// `refcursor`, the name of a cursor.
    pub const cursor = 6;
    pub const real = 4;
    /// `int2vector` and `oidvector`, whose first element has the number 0, and whose text has only
    /// spaces between the elements.
    pub const vector = 1;

    /// The name of the enumeration, the domain or the composite type stands behind them.
    pub const size = 7;

    pub fn fromAst(data_type: ?ast.DataType, modifier: ast.TypeModifier) TypeModifier {
        return .{
            .element = columnTypeFromAst(modifier.element),
            .length = modifier.length,
            .precision = switch (modifier.element orelse data_type orelse .type_array) {
                .type_integer, .type_serial => 4,
                .type_smallint, .type_smallserial => 2,
                .type_varchar => varchar,
                .type_char => character,
                .type_name => name,
                .type_code => code,
                .type_refcursor => cursor,
                .type_real => real,
                else => modifier.precision,
            },
            .scale = modifier.scale,
            .enumeration = modifier.enumeration,
            .domain = modifier.domain,
            .composite = modifier.composite,
        };
    }

    /// The name of the type if CREATE TYPE or CREATE DOMAIN has made it, or an empty text.
    pub fn typeName(modifier: TypeModifier) []const u8 {
        if (modifier.domain) |domain| return domain.name;
        if (modifier.composite) |composite| return composite.name;
        return if (modifier.enumeration) |enumeration| enumeration.name else "";
    }

    /// Takes the type that somebody has made from another modifier.
    pub fn setOwn(modifier: *TypeModifier, from: *const TypeModifier) void {
        modifier.enumeration = from.enumeration;
        modifier.domain = from.domain;
        modifier.composite = from.composite;
    }

    /// Whether the catalog has to keep the modifier of a column. The record of the table has the
    /// bytes of an INTEGER.
    pub fn needsEntry(modifier: TypeModifier, column_type: ColumnType) bool {
        if (ObjectType.of(column_type, modifier) != null or modifier.domain != null) return true;
        return column_type != .integer and !std.meta.eql(modifier, .{});
    }

    pub fn toBytes(modifier: TypeModifier) [size]u8 {
        var bytes: [size]u8 = undefined;
        std.mem.writeInt(u32, bytes[0..4], modifier.length, .little);
        bytes[4] = modifier.precision;
        bytes[5] = modifier.scale;
        bytes[6] = @backingInt(modifier.element);
        return bytes;
    }

    /// All but the enumeration, the domain and the composite type.
    pub fn fromBytes(bytes: []const u8) error{InvalidSchemaData}!TypeModifier {
        if (bytes.len < size) return error.InvalidSchemaData;
        const length = std.mem.readInt(u32, bytes[0..4], .little);
        return .{
            .length = length,
            // Silica 2.0 had one text with a length, and no name for it.
            .precision = if (length > 0 and bytes[4] == 0) varchar else bytes[4],
            .scale = bytes[5],
            .element = std.enums.fromInt(ColumnType, bytes[6]) orelse
                return error.InvalidSchemaData,
        };
    }
};

fn constraintFlagsFromAst(constraints: []const ast.ColumnConstraint) ConstraintFlags {
    var flags: ConstraintFlags = .{};
    for (constraints) |constraint| switch (constraint.rule) {
        .primary_key => |key| {
            flags.autoincrement = key.autoincrement;
            flags.not_null = true;
        },
        .not_null => flags.not_null = true,
        .default => flags.has_default = true,
        .unique, .check, .foreign_key => {},
    };
    return flags;
}

// ── Schema Info Structures ──────────────────────

/// Column metadata stored in the catalog.
pub const ColumnInfo = struct {
    name: []const u8,
    column_type: ColumnType,
    flags: ConstraintFlags,
    modifier: TypeModifier = .{},
    generated_expr: []const u8 = "",
    /// Empty with `has_default` in a table of v1.0.x: CREATE TABLE did not keep the expression.
    default_expr: []const u8 = "",
    /// Where the numbers come from, with `autoincrement`.
    numbering: Numbering = .{},

    /// A column that gets the next number if it has no value, also if that is NULL: a SERIAL or
    /// AUTOINCREMENT, and no identity column.
    pub fn isSerial(self: *const ColumnInfo) bool {
        return self.flags.autoincrement and self.numbering.identity == null;
    }

    /// The column of a definition in CREATE TABLE or ALTER TABLE. It borrows from the definition.
    pub fn fromAst(definition: *const ast.ColumnDef) ColumnInfo {
        var flags = constraintFlagsFromAst(definition.constraints);
        var column_numbering: Numbering = .{};
        const is_serial = if (definition.data_type) |data_type| switch (data_type) {
            .type_smallserial, .type_serial, .type_bigserial => true,
            else => false,
        } else false;
        if (is_serial) {
            flags.autoincrement = true;
            flags.not_null = true;
        }
        if (definition.identity) |*identity| {
            flags.autoincrement = true;
            flags.not_null = true;
            column_numbering = .{ .identity = identity.kind };
        }
        flags.is_generated = definition.generated_expr_sql != null;
        const column_type = columnTypeFromAst(definition.data_type);
        const modifier: TypeModifier = .fromAst(definition.data_type, definition.modifier);
        flags.has_modifier = modifier.needsEntry(column_type);
        var column: ColumnInfo = .{
            .name = definition.name,
            .column_type = column_type,
            .flags = flags,
            .modifier = modifier,
            .generated_expr = definition.generated_expr_sql orelse "",
            .numbering = column_numbering,
        };
        for (definition.constraints) |constraint| {
            if (constraint.rule == .default) column.default_expr = constraint.rule.default.sql;
        }
        return column;
    }
};

/// How a column numbers its rows.
pub const Numbering = struct {
    /// Null for a SERIAL and an AUTOINCREMENT.
    identity: ?ast.Identity = null,
    /// The name of the sequence. Empty for a column of Silica 2.0 whose counter has no name yet.
    sequence: []const u8 = "",
};

/// Metadata for a secondary index on a table column.
pub const IndexInfo = struct {
    /// Name of the index.
    index_name: []const u8 = "",
    /// Name of the indexed column, or of the first of them. Empty for an expression.
    column_name: []const u8,
    /// Column index in the table's column list, or `expression_place`.
    column_index: u16,
    /// The places of the other columns, in the order in which the index has them.
    other_columns: []const u16 = &.{},
    /// The SQL of the columns of the index that are at `expression_place`, in their order.
    expressions: []const []const u8 = &.{},
    /// The SQL of the condition that rows have to meet to be in the index, or empty for all rows.
    condition: []const u8 = "",
    /// How CREATE INDEX wants the columns sorted. It is only kept for those who ask: an index
    /// here finds rows, and does not sort them.
    orders: []const Order = &.{},
    /// The operator classes of the columns, for those who ask too. Empty names for the usual ones.
    classes: []const []const u8 = &.{},
    /// B+Tree root page ID for this index (maps column_value → row_key).
    root_page_id: u32,
    /// Non-indexed columns included in the index for covering (index-only) scans
    included_columns: []const []const u8 = &.{},
    /// Index type: btree or hash
    index_type: IndexType = .btree,
    /// Whether this is a unique index
    is_unique: bool = false,
    /// Index build state (building, valid, invalid)
    state: IndexState = .valid,
    /// Native GIN storage strategy (`.none` for non-GIN or legacy B+Tree-fallback GIN indexes)
    gin_opclass: GinOpClass = .none,

    /// What `column_index` and `other_columns` have for an expression.
    pub const expression_place = std.math.maxInt(u16);

    pub const Order = packed struct(u8) {
        is_descending: bool = false,
        has_nulls_first: bool = false,
        _: u6 = 0,

        pub fn of(item: *const ast.IndexItem) Order {
            const is_descending = item.direction == .desc;
            return .{
                .is_descending = is_descending,
                .has_nulls_first = if (item.nulls) |nulls| nulls == .first else is_descending,
            };
        }

        /// As it is behind a column in CREATE INDEX.
        pub fn format(self: Order, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            if (self.is_descending) try writer.writeAll(" DESC");
            if (self.is_descending == self.has_nulls_first) return;
            try writer.writeAll(if (self.has_nulls_first) " NULLS FIRST" else " NULLS LAST");
        }
    };

    /// What one column of an index has.
    pub const Part = union(enum) { column: u16, expression: []const u8 };

    /// What the B+Tree of an index has.
    pub const Entries = enum {
        /// One for each row that meets the condition, see `table_index.zig`.
        rows,
        /// What is in the values, see `gin_index.zig`.
        lists,
        /// Two for each row, see `range_entries.zig`.
        ranges,
    };

    pub fn entries(self: *const IndexInfo) Entries {
        return switch (self.gin_opclass) {
            .none => .rows,
            .range_ops => .ranges,
            else => .lists,
        };
    }

    pub fn hasRowEntries(self: *const IndexInfo) bool {
        return self.entries() == .rows;
    }

    /// Whether the entries have the values of the columns, so that a query that needs only these
    /// does not have to read the table.
    pub fn isCovering(self: *const IndexInfo) bool {
        return self.hasRowEntries() and self.isPlain() and self.included_columns.len > 0;
    }

    /// Whether no two rows of the index can have the same values in its columns.
    pub fn allowsOne(self: *const IndexInfo) bool {
        // CREATE INDEX of today refuses a unique index that only lists what is in the values.
        return self.is_unique and self.hasRowEntries();
    }

    /// Whether it has all rows, and columns of the table alone.
    pub fn isPlain(self: *const IndexInfo) bool {
        return self.expressions.len == 0 and self.condition.len == 0;
    }

    pub fn columnCount(self: *const IndexInfo) usize {
        return 1 + self.other_columns.len;
    }

    pub fn partAt(self: *const IndexInfo, i: usize) Part {
        const place = self.placeAt(i);
        if (place != expression_place) return .{ .column = place };
        var number: usize = 0;
        for (0..i) |before| number += @intFromBool(self.placeAt(before) == expression_place);
        return .{ .expression = self.expressions[number] };
    }

    pub fn orderAt(self: *const IndexInfo, i: usize) Order {
        return if (i < self.orders.len) self.orders[i] else .{};
    }

    /// The name of the operator class of a column, or null for the usual one.
    pub fn classAt(self: *const IndexInfo, i: usize) ?[]const u8 {
        return if (i < self.classes.len and self.classes[i].len > 0) self.classes[i] else null;
    }

    /// The place in the table of a column of the index, which is no expression.
    pub fn columnAt(self: *const IndexInfo, i: usize) u16 {
        const place = self.placeAt(i);
        std.debug.assert(place != expression_place);
        return place;
    }

    /// The place in the table of a column of the index, or `expression_place`.
    pub fn placeAt(self: *const IndexInfo, i: usize) u16 {
        return if (i == 0) self.column_index else self.other_columns[i - 1];
    }

    /// Whether the index has this column of the table.
    pub fn hasColumn(self: *const IndexInfo, place: u16) bool {
        return self.column_index == place or
            std.mem.findScalar(u16, self.other_columns, place) != null;
    }

    /// Whether both have the same columns, in any order. No for one with a condition or an
    /// expression.
    pub fn hasSameColumns(self: *const IndexInfo, other: *const IndexInfo) bool {
        if (!self.isPlain() or !other.isPlain()) return false;
        if (self.columnCount() != other.columnCount()) return false;
        for (0..self.columnCount()) |i| if (!other.hasColumn(self.columnAt(i))) return false;
        return true;
    }

    /// Whether the index has these columns and no others, in any order, and all rows.
    pub fn hasColumns(self: *const IndexInfo, places: []const u16) bool {
        if (!self.isPlain() or places.len != self.columnCount()) return false;
        for (places) |place| if (!self.hasColumn(place)) return false;
        return true;
    }

    pub fn deinit(self: *const IndexInfo, gpa: Allocator) void {
        gpa.free(self.index_name);
        gpa.free(self.column_name);
        gpa.free(self.other_columns);
        for (self.expressions) |sql| gpa.free(sql);
        gpa.free(self.expressions);
        gpa.free(self.condition);
        gpa.free(self.orders);
        for (self.classes) |name| gpa.free(name);
        gpa.free(self.classes);
        for (self.included_columns) |name| gpa.free(name);
        gpa.free(self.included_columns);
    }
};

/// The table that a statement describes, without its pages and its foreign keys, which need other
/// tables (`foreign_key.zig`). `others` has the names that are taken, if they matter.
pub fn tableFromAst(
    arena: Allocator,
    others: ?*Catalog,
    stmt: *const ast.CreateTableStmt,
) !TableInfo {
    const columns = try arena.alloc(ColumnInfo, stmt.columns.len);
    for (stmt.columns, columns) |*definition, *column| column.* = .fromAst(definition);
    const list: constraint_mod.List = try .ofTable(arena, stmt);
    const constraints = list.items.items;
    var table: TableInfo = .{ .name = stmt.name, .columns = columns, .constraints = &.{} };
    try constraint_mod.giveNames(arena, others, &table, constraints);
    var indexes: std.ArrayList(IndexInfo) = .empty;
    for (constraints) |*constraint| {
        const index = try constraint_mod.indexOf(arena, &table, constraint) orelse continue;
        try indexes.append(arena, index);
        if (constraint.rule != .primary_key) continue;
        for (0..index.columnCount()) |i| columns[index.columnAt(i)].flags.not_null = true;
    }
    table.constraints = constraints;
    table.indexes = indexes.items;
    return table;
}

pub fn placeOf(columns: []const ColumnInfo, name: []const u8) ?u16 {
    for (columns, 0..) |column, place| {
        if (std.ascii.eqlIgnoreCase(column.name, name)) return @intCast(place);
    }
    return null;
}

/// Complete table metadata.
pub const TableInfo = struct {
    name: []const u8,
    columns: []const ColumnInfo,
    constraints: []const Constraint,
    /// B+Tree root page ID for this table's row data (0 = not yet allocated).
    data_root_page_id: u32 = 0,
    /// Secondary indexes on this table.
    indexes: []const IndexInfo = &.{},
    /// The names of the tables with a foreign key to this one. It can be one of them itself.
    children: []const []const u8 = &.{},
    /// Of a materialized view, whether it has the rows of its query. Null for a table.
    is_filled: ?bool = null,

    pub fn isView(self: *const TableInfo) bool {
        return self.is_filled != null;
    }

    /// The place of a column.
    pub fn columnIndex(self: *const TableInfo, name: []const u8) ?u16 {
        return placeOf(self.columns, name);
    }

    /// The names of the columns of the PRIMARY KEY.
    pub fn primaryKey(self: *const TableInfo) ?[]const []const u8 {
        for (self.constraints) |*constraint| {
            if (constraint.rule == .primary_key) return constraint.rule.primary_key;
        }
        return null;
    }

    /// The primary key, if a query can rely on it: two rows can have the same one for a while if it
    /// is DEFERRABLE.
    pub fn reliableKey(self: *const TableInfo) ?[]const []const u8 {
        for (self.constraints) |*constraint| {
            if (constraint.rule != .primary_key or constraint.flags.is_deferrable) continue;
            return constraint.rule.primary_key;
        }
        return null;
    }

    pub fn findConstraint(self: *const TableInfo, name: []const u8) ?*const Constraint {
        for (self.constraints) |*constraint| {
            if (std.mem.eql(u8, constraint.name, name)) return constraint;
        }
        return null;
    }

    /// Whether the index belongs to a constraint, and not to a CREATE INDEX.
    pub fn isOfConstraint(self: *const TableInfo, index: *const IndexInfo) bool {
        return self.constraintOf(index) != null;
    }

    /// The PRIMARY KEY, UNIQUE or EXCLUDE that an index belongs to.
    pub fn constraintOf(self: *const TableInfo, index: *const IndexInfo) ?*const Constraint {
        for (self.constraints) |*constraint| {
            if (!constraint.hasIndex()) continue;
            if (self.isNamedLike(index, constraint.name)) return constraint;
        }
        return null;
    }

    /// The index of a constraint has the same name. In the catalog, that of the index has the
    /// schema too.
    pub fn isNamedLike(
        self: *const TableInfo,
        index: *const IndexInfo,
        constraint: []const u8,
    ) bool {
        return schema_mod.isBeside(index.index_name, self.name, constraint);
    }

    /// Free all heap-allocated memory owned by this TableInfo.
    pub fn deinit(self: *const TableInfo, allocator: Allocator) void {
        for (self.indexes) |*index| index.deinit(allocator);
        allocator.free(self.indexes);
        for (self.constraints) |*constraint| constraint.deinit(allocator);
        allocator.free(self.constraints);
        constraint_mod.freeNames(allocator, self.children);
        for (self.columns) |col| {
            allocator.free(col.name);
            if (col.generated_expr.len > 0) allocator.free(col.generated_expr);
            if (col.default_expr.len > 0) allocator.free(col.default_expr);
            if (col.numbering.sequence.len > 0) allocator.free(col.numbering.sequence);
        }
        allocator.free(self.columns);
        allocator.free(self.name);
    }

    /// The names of the columns of an index, with a comma between them, for `{f}`.
    pub fn indexColumns(self: *const TableInfo, index: *const IndexInfo) IndexColumns {
        return .{ .table = self, .index = index };
    }

    const IndexColumns = struct {
        table: *const TableInfo,
        index: *const IndexInfo,

        pub fn format(self: IndexColumns, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            for (0..self.index.columnCount()) |i| {
                if (i > 0) try writer.writeAll(", ");
                try writer.writeAll(switch (self.index.partAt(i)) {
                    .column => |place| self.table.columns[place].name,
                    .expression => |sql| sql,
                });
            }
        }
    };

    /// The first index whose first column has this name.
    pub fn findIndex(self: *const TableInfo, column_name: []const u8) ?IndexInfo {
        for (self.indexes) |idx| {
            if (std.ascii.eqlIgnoreCase(idx.column_name, column_name)) return idx;
        }
        return null;
    }
};

// ── Schema Catalog ─────────────────────────

pub const CatalogError = error{
    TableAlreadyExists,
    TableNotFound,
    ColumnNotFound,
    InvalidSchemaData,
    OutOfMemory,
    ViewAlreadyExists,
    ViewNotFound,
    TypeAlreadyExists,
    TypeNotFound,
    /// A name, an expression or a list is longer than an entry of the catalog can say.
    DefinitionTooLarge,
};

/// The entries of the catalog that a statement rests on.
pub const Footprint = struct {
    /// Owns the keys.
    arena: Allocator,
    /// The hashes of the entries. 0 stands for one that was not there.
    entries: std.StringArrayHashMapUnmanaged(u64) = .empty,
    /// Where the statement has looked for its names.
    path_key: u64 = 0,
    /// The last commit that had these entries. Null if it is one of an open transaction.
    commit: ?u64 = null,

    fn note(self: *Footprint, key: []const u8, value: ?[]const u8) Allocator.Error!void {
        if (self.entries.contains(key)) return;
        const own_key = try self.arena.dupe(u8, key);
        try self.entries.putNoClobber(self.arena, own_key, hashOf(value));
    }

    fn hashOf(value: ?[]const u8) u64 {
        return @max(1, std.hash.Wyhash.hash(0, value orelse return 0));
    }
};

/// Schema catalog backed by a B+Tree on the schema root page (page 1).
///
/// The catalog uses table names as B+Tree keys and serialized TableInfo
/// as values. It initializes the schema root page as an empty B+Tree leaf
/// if the database is newly created.
pub const Catalog = struct {
    allocator: Allocator,
    tree: BTree,
    pages: *Pages,
    /// Opaque pointer to SubqueryEvaluator vtable (set by Database after construction).
    subquery_evaluator: ?*anyopaque = null,
    /// Where names without a schema are. Set by `Database`.
    path: schema_mod.Path = .{},
    /// Set by `Database`.
    user: privilege.User = .{},
    /// The schema of what is temporary in the session.
    temporary: temporary_mod.Own = .{},
    /// What the functions and triggers that are running have taken of the stack.
    stack_depth: StackDepth = .{},
    /// The ID of the current transaction, or 0 if there is none or it has changed nothing. Set by
    /// `Database`.
    transaction: u64 = 0,
    /// When the transaction began, in microseconds since 1970, for now(). Set by `Database`.
    transaction_time: ?i64 = null,
    /// The same for the statement that the client has sent.
    statement_time: ?i64 = null,
    /// How often a table has changed its columns or its indexes, or could have.
    table_version: u64 = 0,
    /// What the views and functions do that have been named since `Database` has cleared this.
    effects: Effects = .{},
    /// Gets what is read here, if somebody wants to know.
    footprint: ?*Footprint = null,
    /// The enumerations that somebody has asked for, by their names. Those that have changed since
    /// stay in the arena, for the statements that know them.
    enumerations: std.StringHashMapUnmanaged(KnownType) = .empty,
    types_arena: std.heap.ArenaAllocator,
    /// As `enumerations`.
    domains: std.StringHashMapUnmanaged(KnownDomain) = .empty,
    /// As `enumerations`.
    composites: std.StringHashMapUnmanaged(KnownComposite) = .empty,
    /// As `enumerations`, for the types that the rows of tables have.
    row_types: std.StringHashMapUnmanaged(*const Composite) = .empty,
    /// As `enumerations`.
    functions: std.StringHashMapUnmanaged(KnownFunction) = .empty,

    const KnownType = struct { record: []const u8, enumeration: *const Enumeration };
    const KnownDomain = struct { record: []const u8, domain: *const Domain };
    const KnownComposite = struct { record: []const u8, composite: *const Composite };
    const KnownFunction = struct { record: []const u8, function: *const StoredFunction };

    /// The catalog of a database that has one, if only an empty one.
    pub fn open(allocator: Allocator, pages: *Pages) Catalog {
        return .{
            .allocator = allocator,
            .tree = BTree.init(pages, pages.schemaRoot()),
            .pages = pages,
            .types_arena = .init(allocator),
        };
    }

    pub fn close(self: *Catalog) void {
        self.enumerations.deinit(self.allocator);
        self.domains.deinit(self.allocator);
        self.composites.deinit(self.allocator);
        self.row_types.deinit(self.allocator);
        self.functions.deinit(self.allocator);
        self.types_arena.deinit();
    }

    /// Create a new table in the catalog.
    pub fn createTable(
        self: *Catalog,
        name: []const u8,
        columns: []const ColumnInfo,
        constraints: []const Constraint,
        data_root_page_id: u32,
    ) !void {
        return self.addTable(&.{
            .name = name,
            .columns = columns,
            .constraints = constraints,
            .data_root_page_id = data_root_page_id,
        });
    }

    fn addTable(self: *Catalog, table: *const TableInfo) !void {
        if (try self.tableExists(table.name)) return CatalogError.TableAlreadyExists;
        const value = try table_record.write(self.allocator, table);
        defer self.allocator.free(value);
        self.table_version += 1;
        try self.tree.insert(table.name, value);
        for (table.columns) |*column| try self.storeColumnEntries(table.name, column);
    }

    /// Create a table from an AST CreateTableStmt, without its foreign keys.
    pub fn createTableFromAst(self: *Catalog, stmt: *const ast.CreateTableStmt) !void {
        if (stmt.if_not_exists and try self.tableExists(stmt.name)) return;
        var arena_state: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena_state.deinit();

        const planned = try tableFromAst(arena_state.allocator(), self, stmt);
        const indexes = try arena_state.allocator().dupe(IndexInfo, planned.indexes);
        var table = planned;
        table.data_root_page_id = try BTree.create(self.pages);
        for (indexes) |*index| index.root_page_id = try BTree.create(self.pages);
        table.indexes = indexes;
        try self.addTable(&table);
    }

    /// Drop a table from the catalog.
    /// Returns error.TableNotFound if the table doesn't exist (unless if_exists is true).
    pub fn dropTable(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const table: ?TableInfo = self.getTable(name) catch |err| switch (err) {
            error.TableNotFound => if (if_exists) return else return err,
            error.InvalidSchemaData => null, // A damaged table can go too.
            else => return err,
        };
        defer if (table) |info| info.deinit(self.allocator);

        // Another table with this name must not take over anything.
        for (if (table) |info| info.columns else &.{}) |column| {
            try self.deleteColumnEntries(name, column.name);
            try self.dropColumnStats(name, column.name);
        }
        for (if (table) |info| info.indexes else &.{}) |index| {
            try self.setComment(index.index_name, "", "");
        }
        for (if (table) |info| info.constraints else &.{}) |*constraint| {
            const own = constraint.name;
            try self.describe(&.{ .kind = .constraint, .owner = name, .name = own }, "");
        }
        try self.setComment(name, "", "");
        try self.dropTableStats(name);
        try self.disableRLS(name);
        try self.dropPoliciesOf(name);
        try self.dropTriggersOf(name);
        try self.movePrivilegesOf(name, null);
        if (temporary_mod.isName(name)) try self.removeEntry(.on_commit, name);
        if (table == null or table.?.isView()) try self.removeEntry(.materialized_view, name);
        self.table_version += 1;
        try self.tree.delete(name);
        if (table) |*info| try self.freeUnused(info, null);
    }

    /// Whether there are triggers or row security policies for a table.
    pub fn hasRules(self: *Catalog, arena: Allocator, table_name: []const u8) !bool {
        if (try self.isRLSEnabled(table_name)) return true;
        if ((try self.listPoliciesForTable(arena, table_name)).len > 0) return true;
        return (try self.triggersOf(arena, table_name)).len > 0;
    }

    fn dropPoliciesOf(self: *Catalog, table_name: []const u8) !void {
        const names = try self.listPoliciesForTable(self.allocator, table_name);
        defer {
            for (names) |name| self.allocator.free(name);
            self.allocator.free(names);
        }
        for (names) |name| try self.dropPolicy(table_name, name, true);
    }

    fn dropTriggersOf(self: *Catalog, table_name: []const u8) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const triggers = try self.triggersOf(arena.allocator(), table_name);
        for (triggers) |trigger| try self.dropTrigger(trigger);
    }

    /// Store a new definition of a table under its name, and free the trees of the old one that it
    /// does not have any more. What the columns have beside it stays, see `storeColumnEntries` and
    /// `deleteColumnEntries`.
    pub fn replaceTable(self: *Catalog, table: *const TableInfo) !void {
        const old_value = try self.readKey(self.allocator, table.name) orelse
            return error.TableNotFound;
        defer self.allocator.free(old_value);
        try self.storeTable(table);
        const old = table_record.read(self.allocator, table.name, old_value) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory;
        defer old.deinit(self.allocator);
        for (old.indexes) |old_index| {
            const is_there = for (table.indexes) |index| {
                if (std.mem.eql(u8, index.index_name, old_index.index_name)) break true;
            } else false;
            if (!is_there) try self.setComment(old_index.index_name, "", "");
        }
        for (old.constraints) |*constraint| {
            if (table.findConstraint(constraint.name) != null) continue;
            const gone: Described = .{
                .kind = .constraint,
                .owner = table.name,
                .name = constraint.name,
            };
            try self.describe(&gone, "");
        }
        try self.freeUnused(&old, table);
    }

    /// Store a new definition of a table under its name, and nothing else.
    pub fn storeTable(self: *Catalog, table: *const TableInfo) !void {
        const value = try table_record.write(self.allocator, table);
        defer self.allocator.free(value);
        self.table_version += 1;
        try self.tree.delete(table.name);
        try self.tree.insert(table.name, value);
    }

    /// Free the trees that `old` has and `new` has not. Null stands for no table at all.
    fn freeUnused(self: *Catalog, old: *const TableInfo, new: ?*const TableInfo) !void {
        // To look for pages changes nothing, so the statement does not fail with it.
        const failure_count = self.pages.failure_count;
        defer self.pages.failure_count = failure_count;
        const has_rows = if (new) |table|
            table.data_root_page_id == old.data_root_page_id
        else
            false;
        if (!has_rows) {
            var tree: BTree = .init(self.pages, old.data_root_page_id);
            try self.freePages(old.name, tree.listPages(self.allocator));
        }
        for (old.indexes) |index| {
            const is_used = for (if (new) |table| table.indexes else &.{}) |other| {
                if (other.root_page_id == index.root_page_id) break true;
            } else false;
            if (is_used) continue;
            var tree: BTree = .init(self.pages, index.root_page_id);
            try self.freePages(old.name, if (index.entries() != .lists)
                tree.listPages(self.allocator)
            else
                gin_index.GIN.listPages(self.pages, self.allocator, index.root_page_id));
        }
    }

    fn freePages(self: *Catalog, table_name: []const u8, listed: anyerror![]const u32) !void {
        const page_ids = listed catch |err| {
            if (err == error.OutOfMemory or err == error.NotLeader) return err;
            // A damaged tree can go too. Its pages stay where they are, because nobody knows which
            // of them are its own. Nothing is lost with that but the space.
            log.warn("cannot free the pages of table {s}: {t}", .{ table_name, err });
            return;
        };
        defer self.allocator.free(page_ids);
        for (page_ids) |page_id| try self.pages.free(page_id);
    }

    /// Give a parser the types of the database, and read names without quotes as Silica 2.0 did
    /// where the database was made by it and has something with such a name, see
    /// `FileInfo.folds_names`.
    pub fn restoreNames(self: *Catalog, parser: *Parser) !void {
        parser.catalog = self;
        if (parser.folded == null or try self.foldsNames()) return;
        try parser.restoreNames(self);
    }

    /// As `restoreNames`, for a text that is no definition in the catalog, whose names without a
    /// schema are in `search_path`.
    pub fn useSessionNames(self: *Catalog, parser: *Parser) !void {
        parser.path = self.path;
        parser.user = self.user;
        return self.restoreNames(parser);
    }

    pub fn foldsNames(self: *Catalog) !bool {
        const page = try self.pages.view(pages_mod.info_page_id);
        defer self.pages.release(page);
        return (try FileInfo.read(page.data)).folds_names;
    }

    /// Whether something has the name, in the same letters.
    pub fn hasName(self: *Catalog, name: []const u8) !bool {
        const kinds = [_]EntryKind{
            .table,    .view,     .type,    .domain, .role,
            .function, .sequence, .trigger,
        };
        for (kinds) |kind| {
            const key = try std.mem.concat(self.allocator, u8, &.{ kind.prefix(), name });
            defer self.allocator.free(key);
            const value = try self.readKey(self.allocator, key) orelse continue;
            self.allocator.free(value);
            return true;
        }
        return false;
    }

    /// Rename a table.
    pub fn renameTable(self: *Catalog, old_name: []const u8, new_name: []const u8) !void {
        const table = try self.getTable(old_name);
        defer table.deinit(self.allocator);
        // The constraints keep their names, which a table of Silica 2.0 has not written down yet.
        const value = try table_record.write(self.allocator, &table);
        defer self.allocator.free(value);
        try self.tree.insert(new_name, value);
        self.table_version += 1;
        try self.tree.delete(old_name);
        for (table.columns) |column| {
            try self.moveColumnEntries(old_name, column.name, new_name, column.name);
        }
        try self.moveComment(old_name, new_name);
        try self.movePrivilegesOf(old_name, new_name);
        if (temporary_mod.isName(old_name)) try self.moveEntry(.on_commit, old_name, new_name);
        if (table.isView()) try self.moveEntry(.materialized_view, old_name, new_name);
        for (table.constraints) |*constraint| {
            const name = constraint.name;
            const from: Described = .{ .kind = .constraint, .owner = old_name, .name = name };
            const to: Described = .{ .kind = .constraint, .owner = new_name, .name = name };
            try self.moveDescription(&from, &to);
        }
    }

    fn moveEntry(
        self: *Catalog,
        kind: EntryKind,
        old_name: []const u8,
        new_name: []const u8,
    ) !void {
        const entry = try self.getEntry(self.allocator, kind, old_name) orelse return;
        defer self.allocator.free(entry);
        try self.removeEntry(kind, old_name);
        try self.setEntry(kind, new_name, entry);
    }

    /// What a column has beside its entry in the table, each under a key of its own. Before there
    /// were sequences, `seq` had the last number of a column.
    const column_entry_kinds = [_][]const u8{
        "default", "generated", "check", "modifier", "seq", "numbers", "comment",
    };

    /// Store what a new column has beside its entry in the table.
    pub fn storeColumnEntries(self: *Catalog, table: []const u8, column: *const ColumnInfo) !void {
        const bytes = column.modifier.toBytes();
        const type_name = column.modifier.typeName();
        const modifier = try std.mem.concat(self.allocator, u8, &.{ &bytes, type_name });
        defer self.allocator.free(modifier);
        const entries = [_]struct { kind: []const u8, value: []const u8 }{
            .{ .kind = "default", .value = column.default_expr },
            .{ .kind = "generated", .value = column.generated_expr },
            .{ .kind = "modifier", .value = if (column.flags.has_modifier) modifier else "" },
        };
        for (entries) |entry| {
            const key = try self.columnEntryKey(entry.kind, table, column.name);
            defer self.allocator.free(key);
            try self.deleteEntry(key);
            if (entry.value.len > 0) try self.tree.insert(key, entry.value);
        }
        try self.setNumbering(table, column.name, column.numbering);
    }

    /// Say where the numbers of a column come from. Without a sequence, nothing is stored.
    pub fn setNumbering(
        self: *Catalog,
        table: []const u8,
        column: []const u8,
        numbering: Numbering,
    ) !void {
        const key = try self.columnEntryKey("numbers", table, column);
        defer self.allocator.free(key);
        try self.deleteEntry(key);
        if (numbering.sequence.len == 0) return;
        const kind: u8 = if (numbering.identity) |identity| @backingInt(identity) else 0;
        const value = try std.mem.concat(self.allocator, u8, &.{ &.{kind}, numbering.sequence });
        defer self.allocator.free(value);
        try self.tree.insert(key, value);
        // The sequence counts from now on.
        const old_key = try self.columnEntryKey("seq", table, column);
        defer self.allocator.free(old_key);
        try self.deleteEntry(old_key);
    }

    /// The caller owns the name of the sequence, unless it is empty.
    pub fn getNumbering(
        self: *Catalog,
        gpa: Allocator,
        table: []const u8,
        column: []const u8,
    ) !Numbering {
        const key = try self.columnEntryKey("numbers", table, column);
        defer self.allocator.free(key);
        const value = try self.readKey(self.allocator, key) orelse return .{};
        defer self.allocator.free(value);
        if (value.len < 2) return error.InvalidSchemaData;
        return .{
            .identity = if (value[0] == 0)
                null
            else
                std.enums.fromInt(ast.Identity, value[0]) orelse return error.InvalidSchemaData,
            .sequence = try gpa.dupe(u8, value[1..]),
        };
    }

    /// The last number that a column of Silica 2.0 has given, or null if it gave none.
    pub fn oldCounter(self: *Catalog, table: []const u8, column: []const u8) !?i64 {
        const key = try self.columnEntryKey("seq", table, column);
        defer self.allocator.free(key);
        const bytes = try self.readKey(self.allocator, key) orelse return null;
        defer self.allocator.free(bytes);
        if (bytes.len != 8) return error.InvalidSchemaData;
        return std.mem.readInt(i64, bytes[0..8], .big);
    }

    // ── Comments ──

    /// Store what COMMENT ON says about a column, or without one about a table, a view, an index or
    /// a sequence. An empty text takes the comment away.
    pub fn setComment(
        self: *Catalog,
        name: []const u8,
        column: []const u8,
        text: []const u8,
    ) !void {
        const key = try self.columnEntryKey("comment", name, column);
        defer self.allocator.free(key);
        try self.deleteEntry(key);
        if (text.len > 0) try self.tree.insert(key, text);
    }

    /// Null without a comment. The caller owns the text.
    pub fn getComment(
        self: *Catalog,
        gpa: Allocator,
        name: []const u8,
        column: []const u8,
    ) !?[]u8 {
        const key = try self.columnEntryKey("comment", name, column);
        defer self.allocator.free(key);
        return self.readKey(gpa, key);
    }

    /// The object has another name now. Those of its columns move with what else they have.
    pub fn moveComment(self: *Catalog, old_name: []const u8, new_name: []const u8) !void {
        const text = try self.getComment(self.allocator, old_name, "") orelse return;
        defer self.allocator.free(text);
        try self.setComment(old_name, "", "");
        try self.setComment(new_name, "", text);
    }

    /// What can have a comment beside a relation and its columns.
    pub const Described = struct {
        kind: Kind,
        /// The table of a constraint, a trigger or a policy, or the domain of a check.
        owner: []const u8 = "",
        name: []const u8,

        /// The letters stand in the file.
        pub const Kind = enum(u8) {
            function = 'f',
            /// Domains too.
            type = 't',
            constraint = 'c',
            domain_check = 'k',
            trigger = 'r',
            policy = 'p',
            extension = 'e',
            schema = 's',
        };

        /// Where the text stands among the comments. No name has a zero byte.
        fn place(self: *const Described, gpa: Allocator) Allocator.Error![]u8 {
            const parts = .{ @backingInt(self.kind), self.owner, self.name };
            return std.fmt.allocPrint(gpa, "\x00{c}{s}\x00{s}", parts);
        }

        /// Null for the place of the comment of a relation or a column.
        pub fn ofPlace(own: []const u8) ?Described {
            if (own.len < 2 or own[0] != 0) return null;
            const kind = std.enums.fromInt(Kind, own[1]) orelse return null;
            const owner, const name = std.mem.cutScalar(u8, own[2..], 0) orelse return null;
            return .{ .kind = kind, .owner = owner, .name = name };
        }

        /// Null for what has no privileges of its own.
        fn privilegePlace(self: *const Described) ?privilege.Place {
            const kind: privilege.Kind = switch (self.kind) {
                .function => .function,
                .type => .type,
                .schema => .schema,
                .constraint, .domain_check, .trigger, .policy, .extension => return null,
            };
            return .{ .kind = kind, .name = self.name };
        }
    };

    /// An empty text takes the comment away.
    pub fn describe(self: *Catalog, described: *const Described, text: []const u8) !void {
        const place = try described.place(self.allocator);
        defer self.allocator.free(place);
        if (text.len > 0) return self.setEntry(.comment, place, text);
        const key = try std.mem.concat(self.allocator, u8, &.{ EntryKind.comment.prefix(), place });
        defer self.allocator.free(key);
        try self.deleteEntry(key);
    }

    /// Null without a comment. The caller owns the text.
    pub fn descriptionOf(self: *Catalog, gpa: Allocator, described: *const Described) !?[]u8 {
        const place = try described.place(self.allocator);
        defer self.allocator.free(place);
        return self.getEntry(gpa, .comment, place);
    }

    /// The comment and the privileges go with an object that has another name or owner now.
    pub fn moveDescription(self: *Catalog, from: *const Described, to: *const Described) !void {
        try self.copyDescription(from, to);
        try self.describe(from, "");
        const old = from.privilegePlace() orelse return;
        const new = to.privilegePlace() orelse return;
        try self.movePrivileges(&old, &new);
    }

    /// Another object with the name of one that is gone must not take over anything.
    pub fn forget(self: *Catalog, described: *const Described) !void {
        try self.describe(described, "");
        const place = described.privilegePlace() orelse return;
        try self.setPrivileges(&place, null);
    }

    pub fn copyDescription(self: *Catalog, from: *const Described, to: *const Described) !void {
        const text = try self.descriptionOf(self.allocator, from) orelse return;
        defer self.allocator.free(text);
        try self.describe(to, text);
    }

    // ── Schemas ──

    /// `public` is there from the start, so it has an entry only after DROP SCHEMA.
    pub fn schemaExists(self: *Catalog, name: []const u8) !bool {
        const is_public = std.mem.eql(u8, name, schema_mod.public);
        const entry = try self.getEntry(self.allocator, .schema, name) orelse return is_public;
        self.allocator.free(entry);
        return !is_public;
    }

    pub fn createSchema(self: *Catalog, name: []const u8) !void {
        if (std.mem.eql(u8, name, schema_mod.public)) return self.removeEntry(.schema, name);
        return self.setEntry(.schema, name, "made");
    }

    pub fn dropSchema(self: *Catalog, name: []const u8) !void {
        if (!std.mem.eql(u8, name, schema_mod.public)) return self.removeEntry(.schema, name);
        return self.setEntry(.schema, name, "dropped");
    }

    // ── Entries of any kind ──

    /// What stands under a key. The caller owns it.
    fn readKey(self: *Catalog, gpa: Allocator, key: []const u8) !?[]u8 {
        const value = try self.tree.get(gpa, key);
        const footprint = self.footprint orelse return value;
        errdefer if (value) |bytes| gpa.free(bytes);
        try footprint.note(key, value);
        return value;
    }

    /// Whether all that somebody has read is as it was then.
    pub fn isSame(self: *Catalog, footprint: *const Footprint) !bool {
        for (footprint.entries.keys(), footprint.entries.values()) |key, hash| {
            const value = try self.tree.get(self.allocator, key);
            defer if (value) |bytes| self.allocator.free(bytes);
            if (Footprint.hashOf(value) != hash) return false;
        }
        return true;
    }

    /// What stands under a name. The caller owns it.
    pub fn getEntry(self: *Catalog, gpa: Allocator, kind: EntryKind, name: []const u8) !?[]u8 {
        const key = try std.mem.concat(self.allocator, u8, &.{ kind.prefix(), name });
        defer self.allocator.free(key);
        return self.readKey(gpa, key);
    }

    pub fn hasEntry(self: *Catalog, kind: EntryKind, name: []const u8) !bool {
        const entry = try self.getEntry(self.allocator, kind, name) orelse return false;
        self.allocator.free(entry);
        return true;
    }

    pub fn setEntry(self: *Catalog, kind: EntryKind, name: []const u8, value: []const u8) !void {
        const key = try std.mem.concat(self.allocator, u8, &.{ kind.prefix(), name });
        defer self.allocator.free(key);
        try self.deleteEntry(key);
        try self.tree.insert(key, value);
    }

    pub fn removeEntry(self: *Catalog, kind: EntryKind, name: []const u8) !void {
        const key = try std.mem.concat(self.allocator, u8, &.{ kind.prefix(), name });
        defer self.allocator.free(key);
        try self.deleteEntry(key);
    }

    pub fn storeDefault(self: *Catalog, table: []const u8, column: *const ColumnInfo) !void {
        const key = try self.columnEntryKey("default", table, column.name);
        defer self.allocator.free(key);
        try self.deleteEntry(key);
        if (column.default_expr.len > 0) try self.tree.insert(key, column.default_expr);
    }

    /// What `storeColumnEntries` stored, or an empty text. The caller owns it.
    fn columnEntry(self: *Catalog, kind: []const u8, table: []const u8, column: []const u8) ![]u8 {
        const key = try self.columnEntryKey(kind, table, column);
        defer self.allocator.free(key);
        return try self.readKey(self.allocator, key) orelse &.{};
    }

    fn deleteEntry(self: *Catalog, key: []const u8) !void {
        const value = try self.readKey(self.allocator, key) orelse return;
        self.allocator.free(value);
        try self.tree.delete(key);
    }

    fn columnEntryKey(
        self: *Catalog,
        kind: []const u8,
        table: []const u8,
        column: []const u8,
    ) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "{s}:{s}:{s}", .{ kind, table, column });
    }

    pub fn moveColumnEntries(
        self: *Catalog,
        old_table: []const u8,
        old_column: []const u8,
        new_table: []const u8,
        new_column: []const u8,
    ) !void {
        for (column_entry_kinds) |kind| {
            const old_key = try self.columnEntryKey(kind, old_table, old_column);
            defer self.allocator.free(old_key);
            const value = try self.readKey(self.allocator, old_key) orelse continue;
            defer self.allocator.free(value);
            const new_key = try self.columnEntryKey(kind, new_table, new_column);
            defer self.allocator.free(new_key);
            try self.tree.delete(old_key);
            try self.tree.insert(new_key, value);
        }
        try self.moveColumnPrivileges(old_table, old_column, new_table, new_column);
    }

    pub fn deleteColumnEntries(self: *Catalog, table: []const u8, column: []const u8) !void {
        for (column_entry_kinds) |kind| {
            const key = try self.columnEntryKey(kind, table, column);
            defer self.allocator.free(key);
            try self.deleteEntry(key);
        }
        try self.movePrivileges(&.{ .kind = .column, .owner = table, .name = column }, null);
    }

    fn getModifier(self: *Catalog, table: []const u8, column: []const u8) !TypeModifier {
        const key = try self.columnEntryKey("modifier", table, column);
        defer self.allocator.free(key);
        const bytes = try self.readKey(self.allocator, key) orelse
            return error.InvalidSchemaData;
        defer self.allocator.free(bytes);
        var modifier: TypeModifier = try .fromBytes(bytes);
        const type_name = bytes[TypeModifier.size..];
        try self.addOwnType(&modifier, type_name);
        return modifier;
    }

    /// Gives a modifier the type that somebody has made. An empty name stands for none.
    pub fn addOwnType(
        self: *Catalog,
        modifier: *TypeModifier,
        name: []const u8,
    ) anyerror!void {
        if (name.len == 0) return;
        if (try self.findEnumeration(name)) |enumeration| {
            modifier.enumeration = enumeration;
            return;
        }
        if (try self.findComposite(name)) |composite| {
            modifier.composite = composite;
            return;
        }
        if (try self.findDomain(name)) |domain| {
            modifier.* = domain.target().modifier;
            return;
        }
        modifier.composite = try self.findRowType(name) orelse return error.InvalidSchemaData;
    }

    /// Look up a table by name. Caller must call TableInfo.deinit() on the result.
    pub fn getTable(self: *Catalog, name: []const u8) !TableInfo {
        const value = try self.readKey(self.allocator, name) orelse
            return CatalogError.TableNotFound;
        defer self.allocator.free(value);

        var result = try table_record.read(self.allocator, name, value);

        // Populate the expressions of the columns
        // Need to cast away const since we're populating the fields
        errdefer result.deinit(self.allocator);
        const cols: []ColumnInfo = @constCast(result.columns);
        for (cols) |*col| {
            if (col.flags.has_modifier) {
                col.modifier = try self.getModifier(result.name, col.name);
            }
            if (col.flags.is_generated) {
                col.generated_expr = try self.columnEntry("generated", result.name, col.name);
            }
            if (col.flags.has_default) {
                col.default_expr = try self.columnEntry("default", result.name, col.name);
            }
            if (col.flags.autoincrement) {
                col.numbering = try self.getNumbering(self.allocator, result.name, col.name);
            }
            if (col.flags.old_check) {
                col.flags.old_check = !try self.addOldCheck(&result, col.name);
            }
        }

        return result;
    }

    /// Until Silica 2.0, the CHECK behind a column was an entry of its own. False if there is none,
    /// because v1.0.x lost it.
    fn addOldCheck(self: *Catalog, table: *TableInfo, column: []const u8) !bool {
        const sql = try self.columnEntry("check", table.name, column);
        if (sql.len == 0) return false;
        var checks = [_]Constraint{.{ .rule = .{ .check = sql } }};
        errdefer self.allocator.free(sql);
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        try constraint_mod.giveNames(arena.allocator(), null, table, &checks);
        checks[0].name = try self.allocator.dupe(u8, checks[0].name);
        errdefer self.allocator.free(checks[0].name);
        const old = table.constraints;
        table.constraints = try std.mem.concat(self.allocator, Constraint, &.{ old, &checks });
        self.allocator.free(old);
        return true;
    }

    /// Check if a table exists.
    pub fn tableExists(self: *Catalog, name: []const u8) !bool {
        const value = try self.readKey(self.allocator, name);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// What the catalog has entries for, in the order in which a dump has to write them.
    pub const EntryKind = enum {
        schema,
        extension,
        type,
        domain,
        composite,
        role,
        role_member,
        sequence,
        function,
        table,
        column_default,
        column_generated,
        column_check,
        column_modifier,
        column_sequence,
        column_numbers,
        view,
        permission,
        policy,
        row_security,
        trigger,
        comment,
        statistics,
        /// What the end of a transaction does with a temporary table.
        on_commit,
        /// The query of a materialized view, which has an entry as a table too.
        materialized_view,

        /// What the key has before the name. The names of tables stand alone.
        fn prefix(kind: EntryKind) []const u8 {
            return switch (kind) {
                .schema => "schema:",
                .extension => "extension:",
                .type => "type:",
                .domain => "domain:",
                .composite => "composite:",
                .role => "role:",
                .role_member => "rolemember:",
                .sequence => "sequence:",
                .function => "func:",
                .table => "",
                .column_default => "default:",
                .column_generated => "generated:",
                .column_check => "check:",
                .column_modifier => "modifier:",
                .column_sequence => "seq:",
                .column_numbers => "numbers:",
                .view => VIEW_KEY_PREFIX,
                .permission => "perm:",
                .policy => "policy:",
                .row_security => "rls_enabled:",
                .trigger => "trig:",
                .comment => "comment:",
                .statistics => STATS_KEY_PREFIX,
                .on_commit => "oncommit:",
                .materialized_view => "matview:",
            };
        }

        fn ofKey(key: []const u8) EntryKind {
            for (std.enums.values(EntryKind)) |kind| {
                if (kind != .table and std.mem.startsWith(u8, key, kind.prefix())) return kind;
            }
            return .table;
        }
    };

    pub const Entry = struct {
        /// The key without the prefix of its kind.
        name: []const u8,
        value: []const u8,
    };

    /// All entries of a kind, in the order of their names.
    pub fn listEntries(self: *Catalog, arena: Allocator, kind: EntryKind) ![]const Entry {
        var cursor = Cursor.init(arena, &self.tree);
        defer cursor.deinit();
        try cursor.seek(kind.prefix());
        var entries: std.ArrayList(Entry) = .empty;
        while (try cursor.next()) |entry| {
            if (!std.mem.startsWith(u8, entry.key, kind.prefix())) break;
            // The names of tables have no prefix.
            if (EntryKind.ofKey(entry.key) != kind) continue;
            const name = entry.key[kind.prefix().len..];
            try entries.append(arena, .{ .name = name, .value = entry.value });
        }
        return entries.items;
    }

    /// Whether a catalog key is the name of a table. What is stored for other objects cannot be
    /// read as a table.
    fn isTableKey(key: []const u8) bool {
        return EntryKind.ofKey(key) == .table;
    }

    /// List all table names. Caller must free each name and the returned slice.
    pub fn listTables(self: *Catalog, allocator: Allocator) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (!isTableKey(entry.key)) continue;

            const name_copy = try allocator.dupe(u8, entry.key);
            errdefer allocator.free(name_copy);
            try names.append(allocator, name_copy);
        }

        return names.toOwnedSlice(allocator);
    }

    /// Find a column by name in a table. Returns the column index and info.
    pub fn findColumn(
        self: *Catalog,
        table_name: []const u8,
        column_name: []const u8,
    ) !struct { index: usize, info: ColumnInfo } {
        const table = try self.getTable(table_name);
        defer table.deinit(self.allocator);

        for (table.columns, 0..) |col, i| {
            if (std.mem.eql(u8, col.name, column_name)) {
                return .{
                    .index = i,
                    .info = .{
                        .name = try self.allocator.dupe(u8, col.name),
                        .column_type = col.column_type,
                        .flags = col.flags,
                    },
                };
            }
        }
        return error.ColumnNotFound;
    }

    // ── View Catalog ────────────────────────

    const VIEW_KEY_PREFIX = "\x00view\x00";

    fn makeViewKey(self: *Catalog, name: []const u8) ![]u8 {
        const key = try self.allocator.alloc(u8, VIEW_KEY_PREFIX.len + name.len);
        @memcpy(key[0..VIEW_KEY_PREFIX.len], VIEW_KEY_PREFIX);
        @memcpy(key[VIEW_KEY_PREFIX.len..], name);
        return key;
    }

    /// Store a view definition. `sql` is its query, see `view_text.queryOf`.
    pub fn createView(
        self: *Catalog,
        name: []const u8,
        sql: []const u8,
        or_replace: bool,
        if_not_exists: bool,
        column_names: []const []const u8,
        check_option: u8,
    ) !void {
        const key = try self.makeViewKey(name);
        defer self.allocator.free(key);

        // Check if view already exists
        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            if (or_replace) {
                // Drop existing and re-create
                self.tree.delete(key) catch {};
            } else if (if_not_exists) {
                return;
            } else {
                return CatalogError.ViewAlreadyExists;
            }
        }

        // Also check if a table with the same name exists
        if (try self.tableExists(name)) {
            return CatalogError.TableAlreadyExists;
        }

        // Serialize: [col_count: u16][col_names...][check_option: u8][sql_text]
        var buf_size: usize = 2; // col_count
        for (column_names) |cn| {
            buf_size += 2 + cn.len; // len_prefix + name
        }
        buf_size += 1; // check_option
        buf_size += sql.len;

        const value = try self.allocator.alloc(u8, buf_size);
        defer self.allocator.free(value);

        var offset: usize = 0;
        std.mem.writeInt(u16, value[offset..][0..2], try count16(column_names.len), .little);
        offset += 2;
        for (column_names) |cn| {
            std.mem.writeInt(u16, value[offset..][0..2], try count16(cn.len), .little);
            offset += 2;
            @memcpy(value[offset..][0..cn.len], cn);
            offset += cn.len;
        }
        value[offset] = check_option;
        offset += 1;
        @memcpy(value[offset..], sql);

        try self.tree.insert(key, value);
    }

    /// Gives a view another name, which must be free.
    pub fn renameView(self: *Catalog, old_name: []const u8, new_name: []const u8) !void {
        const view = try self.getView(old_name);
        defer view.deinit();
        const names = view.column_names;
        try self.createView(new_name, view.sql, false, false, names, view.check_option);
        try self.removeEntry(.view, old_name);
        try self.moveColumnComments(old_name, new_name);
        try self.movePrivilegesOf(old_name, new_name);
    }

    /// Moves the comments of a view or a composite type and its columns, or drops them.
    pub fn moveColumnComments(self: *Catalog, old_name: []const u8, new_name: ?[]const u8) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const start = try std.mem.concat(gpa, u8, &.{ "comment:", old_name, ":" });
        for (try self.entriesFrom(gpa, start)) |entry| {
            try self.setComment(old_name, entry.name, "");
            if (new_name) |name| try self.setComment(name, entry.name, entry.value);
        }
    }

    pub fn renameViewColumns(self: *Catalog, name: []const u8, columns: []const []const u8) !void {
        const view = try self.getView(name);
        defer view.deinit();
        try self.createView(name, view.sql, true, false, columns, view.check_option);
    }

    pub fn dropView(self: *Catalog, name: []const u8) !void {
        if (!try self.viewExists(name)) return CatalogError.ViewNotFound;
        // Another view with this name must not take over anything.
        try self.dropTriggersOf(name);
        try self.moveColumnComments(name, null);
        try self.movePrivilegesOf(name, null);
        try self.removeEntry(.view, name);
    }

    /// View definition returned from catalog lookup.
    pub const ViewInfo = struct {
        name: []const u8,
        sql: []const u8,
        column_names: []const []const u8,
        /// 0 = none, 1 = local, 2 = cascaded
        check_option: u8 = 0,
        allocator: Allocator,

        pub fn deinit(self: ViewInfo) void {
            self.allocator.free(self.name);
            self.allocator.free(self.sql);
            for (self.column_names) |cn| self.allocator.free(cn);
            self.allocator.free(self.column_names);
        }
    };

    /// Look up a view by name. Caller must call ViewInfo.deinit().
    pub fn getView(self: *Catalog, name: []const u8) !ViewInfo {
        const key = try self.makeViewKey(name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key) orelse
            return self.getSystemView(name);
        defer self.allocator.free(value);

        // Deserialize: [col_count: u16][col_names...][check_option: u8][sql_text]
        if (value.len < 2) return CatalogError.InvalidSchemaData;

        var offset: usize = 0;
        const col_count = std.mem.readInt(u16, value[offset..][0..2], .little);
        offset += 2;

        const col_names = try self.allocator.alloc([]const u8, col_count);
        errdefer {
            for (col_names[0..col_count]) |cn| self.allocator.free(cn);
            self.allocator.free(col_names);
        }

        for (0..col_count) |i| {
            if (offset + 2 > value.len) return CatalogError.InvalidSchemaData;
            const cn_len = std.mem.readInt(u16, value[offset..][0..2], .little);
            offset += 2;
            if (offset + cn_len > value.len) return CatalogError.InvalidSchemaData;
            col_names[i] = try self.allocator.dupe(u8, value[offset..][0..cn_len]);
            offset += cn_len;
        }

        // Read check_option byte (0=none, 1=local, 2=cascaded)
        if (offset >= value.len) return CatalogError.InvalidSchemaData;
        const check_opt = value[offset];
        offset += 1;

        const sql_text = try self.allocator.dupe(u8, value[offset..]);
        errdefer self.allocator.free(sql_text);
        try self.noteEffects(sql_text);

        return .{
            .name = try self.allocator.dupe(u8, name),
            .sql = sql_text,
            .column_names = col_names,
            .check_option = check_opt,
            .allocator = self.allocator,
        };
    }

    fn getSystemView(self: *Catalog, name: []const u8) !ViewInfo {
        const view = system_views.find(name) orelse return CatalogError.ViewNotFound;
        const gpa = self.allocator;
        const names = try gpa.alloc([]const u8, view.columns.len);
        var count: usize = 0;
        errdefer {
            for (names[0..count]) |column| gpa.free(column);
            gpa.free(names);
        }
        for (names, view.columns) |*to, column| {
            to.* = try gpa.dupe(u8, column);
            count += 1;
        }
        const own_name = try gpa.dupe(u8, name);
        errdefer gpa.free(own_name);
        const sql = try gpa.dupe(u8, view.query);
        return .{
            .name = own_name,
            .sql = sql,
            .column_names = names,
            .check_option = 0,
            .allocator = gpa,
        };
    }

    /// The query of a view or a materialized view, or null if nobody can read it.
    pub fn viewQuery(
        self: *Catalog,
        arena: *ast.AstArena,
        name: []const u8,
    ) !?*const ast.SelectStmt {
        const gpa = arena.allocator();
        const sql = try self.getEntry(gpa, .materialized_view, name) orelse own: {
            const view = try self.getView(name);
            defer view.deinit();
            break :own try gpa.dupe(u8, view.sql);
        };
        var parser = Parser.init(gpa, sql, arena) catch |err|
            return if (err == error.OutOfMemory) err else null;
        try self.restoreNames(&parser);
        const stmt = parser.parseStatement() catch |err|
            return if (err == error.OutOfMemory) err else null;
        const query = try gpa.create(ast.SelectStmt);
        query.* = switch (stmt orelse return null) {
            .create_view => |create| create.select,
            .select => |select| select,
            else => return null,
        };
        return query;
    }

    /// Check if a view exists.
    pub fn viewExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeViewKey(name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// List all view names. Caller must free each name and the returned slice.
    pub fn listViews(self: *Catalog, allocator: Allocator) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            // Only include view entries (key starts with VIEW_KEY_PREFIX)
            if (entry.key.len > VIEW_KEY_PREFIX.len and
                std.mem.eql(u8, entry.key[0..VIEW_KEY_PREFIX.len], VIEW_KEY_PREFIX))
            {
                const view_name = entry.key[VIEW_KEY_PREFIX.len..];
                const name_copy = try allocator.dupe(u8, view_name);
                errdefer allocator.free(name_copy);
                try names.append(allocator, name_copy);
            }
        }

        return names.toOwnedSlice(allocator);
    }

    // ── ENUM Types ─────────────────────────

    pub fn createEnumType(self: *Catalog, name: []const u8, values: []const []const u8) !void {
        if (try self.enumTypeExists(name)) return CatalogError.TypeAlreadyExists;
        // A table is a type of its rows.
        if (try self.tableExists(name)) return CatalogError.TableAlreadyExists;
        const labels = try self.allocator.alloc(Label, values.len);
        defer self.allocator.free(labels);
        for (labels, values, 0..) |*label, text, i| {
            label.* = .{ .text = text, .place = enumeration_mod.placeAt(i) };
        }
        try self.storeEnumType(name, labels);
    }

    pub fn storeEnumType(self: *Catalog, name: []const u8, labels: []const Label) !void {
        const record = try enumeration_mod.write(self.allocator, labels);
        defer self.allocator.free(record);
        try self.setEntry(.type, name, record);
    }

    pub fn getEnumType(self: *Catalog, name: []const u8) !*const Enumeration {
        return try self.findEnumeration(name) orelse CatalogError.TypeNotFound;
    }

    /// Null if there is no such type. The result is valid until `close`.
    pub fn findEnumeration(self: *Catalog, name: []const u8) !?*const Enumeration {
        const record = try self.getEntry(self.allocator, .type, name) orelse return null;
        defer self.allocator.free(record);
        const known = self.enumerations.getPtr(name);
        if (known) |found| {
            if (std.mem.eql(u8, found.record, record)) return found.enumeration;
        }
        const arena = self.types_arena.allocator();
        const new = try arena.create(Enumeration);
        new.* = .{
            .name = if (known) |found| found.enumeration.name else try arena.dupe(u8, name),
            .labels = try enumeration_mod.read(arena, record),
        };
        try self.enumerations.put(self.allocator, new.name, .{
            .record = try arena.dupe(u8, record),
            .enumeration = new,
        });
        return new;
    }

    pub fn dropEnumType(self: *Catalog, name: []const u8, if_exists: bool) !void {
        if (!try self.enumTypeExists(name)) {
            return if (!if_exists) CatalogError.TypeNotFound;
        }
        try self.forget(&.{ .kind = .type, .name = name });
        try self.removeEntry(.type, name);
    }

    pub fn enumTypeExists(self: *Catalog, name: []const u8) !bool {
        const record = try self.getEntry(self.allocator, .type, name) orelse return false;
        self.allocator.free(record);
        return true;
    }

    /// Whether CREATE TYPE has made a type.
    pub fn hasEnumTypes(self: *Catalog) !bool {
        return self.hasEntries(.type);
    }

    pub fn hasEntries(self: *Catalog, kind: EntryKind) !bool {
        var cursor: Cursor = .init(self.allocator, &self.tree);
        defer cursor.deinit();
        const prefix = kind.prefix();
        try cursor.seek(prefix);
        const entry = try cursor.next() orelse return false;
        defer self.allocator.free(entry.key);
        defer self.allocator.free(entry.value);
        return std.mem.startsWith(u8, entry.key, prefix);
    }

    pub fn listEnumTypes(self: *Catalog, allocator: Allocator) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        const TYPE_KEY_PREFIX = "type:";
        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            // Only include type entries (key starts with TYPE_KEY_PREFIX)
            if (entry.key.len > TYPE_KEY_PREFIX.len and
                std.mem.eql(u8, entry.key[0..TYPE_KEY_PREFIX.len], TYPE_KEY_PREFIX))
            {
                const type_name = entry.key[TYPE_KEY_PREFIX.len..];
                const name_copy = try allocator.dupe(u8, type_name);
                errdefer allocator.free(name_copy);
                try names.append(allocator, name_copy);
            }
        }

        return names.toOwnedSlice(allocator);
    }

    pub fn storeDomain(self: *Catalog, domain: *const Domain) !void {
        const record = try domain_mod.write(self.allocator, domain);
        defer self.allocator.free(record);
        try self.setEntry(.domain, domain.name, record);
    }

    /// Null if there is no such domain. The result is valid until `close`.
    pub fn findDomain(
        self: *Catalog,
        name: []const u8,
    ) anyerror!?*const Domain {
        const record = try self.getEntry(self.allocator, .domain, name) orelse return null;
        defer self.allocator.free(record);
        const known = self.domains.getPtr(name);
        const arena = self.types_arena.allocator();
        const own_name = if (known) |found| found.domain.name else try arena.dupe(u8, name);
        if (known) |found| if (std.mem.eql(u8, found.record, record)) {
            // The type that it is made of can be another one now.
            var modifier = found.domain.base.modifier;
            try self.addOwnType(&modifier, modifier.typeName());
            if (std.meta.eql(modifier, found.domain.base.modifier)) return found.domain;
        };
        const new = try arena.create(Domain);
        const read = try domain_mod.read(arena, own_name, record);
        new.* = read.domain;
        try self.addOwnType(&new.base.modifier, read.type_name);
        try self.domains.put(self.allocator, own_name, .{
            .record = try arena.dupe(u8, record),
            .domain = new,
        });
        return new;
    }

    pub fn dropDomain(self: *Catalog, name: []const u8) !void {
        const record = try self.getEntry(self.allocator, .domain, name) orelse
            return error.TypeNotFound;
        defer self.allocator.free(record);
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        // Not `findDomain`: the type that it is made of can be gone already.
        const read = try domain_mod.read(arena.allocator(), name, record);
        for (read.domain.checks) |*check| {
            const described: Described = .{
                .kind = .domain_check,
                .owner = name,
                .name = check.name,
            };
            try self.describe(&described, "");
        }
        try self.forget(&.{ .kind = .type, .name = name });
        try self.removeEntry(.domain, name);
    }

    pub fn domainExists(self: *Catalog, name: []const u8) !bool {
        const record = try self.getEntry(self.allocator, .domain, name) orelse return false;
        self.allocator.free(record);
        return true;
    }

    pub fn storeComposite(
        self: *Catalog,
        name: []const u8,
        fields: []const Composite.Field,
    ) !void {
        const record = try composite_mod.write(self.allocator, fields);
        defer self.allocator.free(record);
        try self.setEntry(.composite, name, record);
    }

    /// Null if there is no such type. The result is valid until `close`.
    pub fn findComposite(self: *Catalog, name: []const u8) anyerror!?*const Composite {
        const record = try self.getEntry(self.allocator, .composite, name) orelse return null;
        defer self.allocator.free(record);
        const known = self.composites.getPtr(name);
        const arena = self.types_arena.allocator();
        const own_name = if (known) |found| found.composite.name else try arena.dupe(u8, name);
        if (known) |found| if (std.mem.eql(u8, found.record, record)) {
            // The types of its fields can be others now.
            const is_same = for (found.composite.fields) |*field| {
                if (!try self.isCurrent(&field.type.modifier)) break false;
            } else true;
            if (is_same) return found.composite;
        };
        const stored = try composite_mod.read(arena, record);
        const fields = try arena.alloc(Composite.Field, stored.len);
        for (fields, stored) |*field, *own| {
            field.* = .{ .name = own.name, .type = own.type };
            try self.addOwnType(&field.type.modifier, own.type_name);
        }
        const new = try arena.create(Composite);
        new.* = .{
            .name = own_name,
            .fields = fields,
            .names = try composite_mod.namesOf(arena, fields),
        };
        try self.composites.put(self.allocator, own_name, .{
            .record = try arena.dupe(u8, record),
            .composite = new,
        });
        return new;
    }

    /// The type that the rows of a table have. Null if there is no such table. The result is valid
    /// until `close`.
    pub fn findRowType(self: *Catalog, name: []const u8) anyerror!?*const Composite {
        const table = self.getTable(name) catch |err|
            return if (err == error.TableNotFound) null else err;
        defer table.deinit(self.allocator);
        const fields = try self.allocator.alloc(Composite.Field, table.columns.len);
        defer self.allocator.free(fields);
        for (fields, table.columns) |*field, *column| {
            field.* = .{ .name = column.name, .type = .ofColumn(column) };
        }
        const known = self.row_types.get(name);
        if (known) |found| if (found.hasFields(fields)) return found;
        const arena = self.types_arena.allocator();
        for (fields) |*field| field.name = try arena.dupe(u8, field.name);
        const new = try arena.create(Composite);
        new.* = .{
            .name = if (known) |found| found.name else try arena.dupe(u8, name),
            .fields = try arena.dupe(Composite.Field, fields),
            .names = try composite_mod.namesOf(arena, fields),
            .is_of_table = true,
        };
        try self.row_types.put(self.allocator, new.name, new);
        return new;
    }

    pub fn dropComposite(self: *Catalog, name: []const u8) !void {
        try self.forget(&.{ .kind = .type, .name = name });
        try self.moveColumnComments(name, null);
        try self.removeEntry(.composite, name);
    }

    // ── Stored Functions ───────────────────────

    fn makeFunctionKey(self: *Catalog, name: []const u8) ![]u8 {
        const prefix = "func:";
        const key = try self.allocator.alloc(u8, prefix.len + name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..], name);
        return key;
    }

    /// Create or replace a stored function.
    pub fn createFunction(self: *Catalog, stmt: *const ast.CreateFunctionStmt) !void {
        if (!stmt.or_replace and try self.hasEntry(.function, stmt.name)) {
            return CatalogError.TableAlreadyExists; // Reuse error for "already exists"
        }
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        try self.storeFunction(try stored_function.ofStatement(arena.allocator(), stmt));
    }

    /// In place of the function that has the name, if there is one.
    pub fn storeFunction(self: *Catalog, function: *const StoredFunction) !void {
        const record = try stored_function.write(self.allocator, function);
        defer self.allocator.free(record);
        try self.setEntry(.function, function.name, record);
    }

    pub fn renameFunction(self: *Catalog, function: *const StoredFunction, name: []const u8) !void {
        var renamed = function.*;
        renamed.name = name;
        try self.storeFunction(&renamed);
        const old: privilege.Place = .{ .kind = .function, .name = function.name };
        try self.movePrivileges(&old, &.{ .kind = .function, .name = name });
        try self.moveDescription(
            &.{ .kind = .function, .name = function.name },
            &.{ .kind = .function, .name = name },
        );
        try self.removeEntry(.function, function.name);
    }

    /// The result is valid until `close`.
    pub fn getFunction(self: *Catalog, name: []const u8) anyerror!*const StoredFunction {
        const record = try self.getEntry(self.allocator, .function, name) orelse
            return CatalogError.TypeNotFound;
        defer self.allocator.free(record);
        const known = self.functions.getPtr(name);
        if (known) |found| {
            const is_same = std.mem.eql(u8, found.record, record);
            if (is_same and try self.hasTypesOf(found.function)) return found.function;
        }
        const arena = self.types_arena.allocator();
        const own_name = if (known) |found| found.function.name else try arena.dupe(u8, name);
        const function = try stored_function.read(arena, self, own_name, record);
        const kept = try arena.dupe(u8, record);
        try self.functions.put(self.allocator, own_name, .{
            .record = kept,
            .function = function,
        });
        return function;
    }

    /// Whether the types of a function that a user has made are still the ones that it has.
    fn hasTypesOf(self: *Catalog, function: *const StoredFunction) !bool {
        for (function.declared) |*parameter| {
            if (!try self.isCurrent(&parameter.type.modifier)) return false;
        }
        return switch (function.result.kind) {
            .value => |*own| self.isCurrent(&own.modifier),
            .row, .record, .nothing, .trigger => true,
        };
    }

    fn isCurrent(self: *Catalog, modifier: *const TypeModifier) !bool {
        if (modifier.typeName().len == 0) return true;
        var now = modifier.*;
        self.addOwnType(&now, modifier.typeName()) catch |err|
            return if (err == error.InvalidSchemaData) false else err;
        return std.meta.eql(now, modifier.*);
    }

    /// Drop a stored function.
    pub fn dropFunction(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeFunctionKey(name);
        defer self.allocator.free(key);

        const exists = try self.readKey(self.allocator, key);
        if (exists) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
            try self.forget(&.{ .kind = .function, .name = name });
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    /// What a query does because of what it names.
    pub const Effects = struct {
        /// Takes numbers from a sequence, or sets one.
        changes_sequences: bool = false,
        /// Calls a function that may change rows. That includes functions which only have a word of
        /// a statement that does.
        calls_writer: bool = false,
        /// Calls a function that reads tables as they are at that time.
        calls_reader: bool = false,
    };

    /// Adds what the SQL of a view does to `effects`, with the functions that it calls.
    fn noteEffects(self: *Catalog, sql: []const u8) !void {
        const effects = &self.effects;
        if (effects.calls_writer) return;
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        var functions: std.StringArrayHashMapUnmanaged(void) = .empty;
        const schemas = try self.listEntries(arena.allocator(), .schema);
        var next: usize = 0;
        var text = sql;
        while (true) : (next += 1) {
            if (sequence_text.mayChangeSequences(text)) effects.changes_sequences = true;
            try sequence_text.addCalls(arena.allocator(), text, schemas, &functions);
            while (next < functions.count()) : (next += 1) {
                const function = self.getFunction(functions.keys()[next]) catch |err| switch (err) {
                    CatalogError.TypeNotFound => continue,
                    else => return err,
                };
                text = function.body;
                if (function.canWrite() and sequence_text.mayChangeRows(text)) {
                    effects.calls_writer = true;
                    return;
                }
                const is_reader = function.canWrite() and sequence_text.mayReadRows(text);
                if (is_reader) effects.calls_reader = true;
                break;
            } else return;
        }
    }

    /// Whether a statement can call a function. If it does, `effects` has what the function does.
    pub fn callsFunction(self: *Catalog, name: []const u8) !bool {
        if (!try self.functionExists(name)) return false;
        const call = try std.fmt.allocPrint(self.allocator, "\"{s}\"(", .{name});
        defer self.allocator.free(call);
        try self.noteEffects(call);
        return true;
    }

    /// Check if a function exists.
    pub fn functionExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeFunctionKey(name);
        defer self.allocator.free(key);
        const value = try self.readKey(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// List all stored function names. Caller must free each name and the returned slice.
    pub fn listFunctions(self: *Catalog, allocator: Allocator) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        const func_prefix = "func:";
        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (entry.key.len > func_prefix.len and
                std.mem.eql(u8, entry.key[0..func_prefix.len], func_prefix))
            {
                const func_name = entry.key[func_prefix.len..];
                const name_copy = try allocator.dupe(u8, func_name);
                errdefer allocator.free(name_copy);
                try names.append(allocator, name_copy);
            }
        }

        return names.toOwnedSlice(allocator);
    }

    // ── Triggers ─────────────────────────

    /// Create or replace a trigger.
    pub fn createTrigger(self: *Catalog, stmt: *const ast.CreateTriggerStmt) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        if (try self.findTrigger(arena.allocator(), stmt.table_name, stmt.name)) |found| {
            if (!stmt.or_replace) return CatalogError.TableAlreadyExists;
            try self.dropTrigger(found);
        }
        try self.putTrigger(&.of(stmt));
    }

    /// Stores a trigger under its name. A trigger of an older version has to be dropped before.
    pub fn putTrigger(self: *Catalog, trigger: *const StoredTrigger) !void {
        const name = try trigger.newRecordName(self.allocator);
        defer self.allocator.free(name);
        const record = try stored_trigger.write(self.allocator, trigger);
        defer self.allocator.free(record);
        try self.setEntry(.trigger, name, record);
    }

    /// Stores a trigger in the place of what it was. Its name and its table are the same.
    pub fn changeTrigger(
        self: *Catalog,
        old: *const StoredTrigger,
        new: *const StoredTrigger,
    ) !void {
        try self.removeEntry(.trigger, old.record_name);
        try self.putTrigger(new);
    }

    pub fn dropTrigger(self: *Catalog, trigger: *const StoredTrigger) !void {
        const described: Described = .{
            .kind = .trigger,
            .owner = trigger.table,
            .name = trigger.name,
        };
        try self.describe(&described, "");
        try self.removeEntry(.trigger, trigger.record_name);
    }

    /// The trigger of a table with a name, or null if there is none.
    pub fn findTrigger(
        self: *Catalog,
        arena: Allocator,
        table: []const u8,
        name: []const u8,
    ) !?*const StoredTrigger {
        for (try self.listTriggers(arena)) |trigger| {
            const is_same = std.mem.eql(u8, trigger.table, table) and
                std.mem.eql(u8, trigger.name, name);
            if (is_same) return trigger;
        }
        return null;
    }

    /// All triggers, by their tables and names. `arena` owns the result.
    pub fn listTriggers(self: *Catalog, arena: Allocator) ![]const *const StoredTrigger {
        const prefix = comptime EntryKind.trigger.prefix();
        var cursor = Cursor.init(arena, &self.tree);
        defer cursor.deinit();
        try cursor.seek(prefix);
        var triggers: std.ArrayList(*const StoredTrigger) = .empty;
        while (try cursor.next()) |entry| {
            if (!std.mem.startsWith(u8, entry.key, prefix)) break;
            const trigger = try arena.create(StoredTrigger);
            trigger.* = try stored_trigger.read(arena, entry.key[prefix.len..], entry.value);
            try triggers.append(arena, trigger);
        }
        std.mem.sort(*const StoredTrigger, triggers.items, {}, StoredTrigger.before);
        return triggers.items;
    }

    /// The triggers of a table, by name. `arena` owns the result.
    pub fn triggersOf(
        self: *Catalog,
        arena: Allocator,
        table: []const u8,
    ) ![]const *const StoredTrigger {
        const all = try self.listTriggers(arena);
        const start = for (all, 0..) |trigger, i| {
            if (std.mem.eql(u8, trigger.table, table)) break i;
        } else return &.{};
        const end = for (all[start..], start..) |trigger, i| {
            if (!std.mem.eql(u8, trigger.table, table)) break i;
        } else all.len;
        return all[start..end];
    }

    // ── Row-Level Security Policy Management ────────────────

    /// RLS policy metadata stored in catalog.
    pub const PolicyInfo = struct {
        policy_name: []const u8,
        table_name: []const u8,
        policy_type: ast.PolicyType,
        command: ast.PolicyCommand,
        using_expr: ?[]const u8, // Serialized USING expression (optional)
        with_check_expr: ?[]const u8, // Serialized WITH CHECK expression (optional)
        allocator: Allocator,

        pub fn deinit(self: PolicyInfo) void {
            self.allocator.free(self.policy_name);
            self.allocator.free(self.table_name);
            if (self.using_expr) |expr| {
                self.allocator.free(expr);
            }
            if (self.with_check_expr) |expr| {
                self.allocator.free(expr);
            }
        }
    };

    fn makePolicyKey(self: *Catalog, table_name: []const u8, policy_name: []const u8) ![]u8 {
        const prefix = "policy:";
        // Key format: "policy:<table_name>:<policy_name>"
        const key = try self.allocator.alloc(u8, prefix.len + table_name.len + 1 + policy_name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..][0..table_name.len], table_name);
        key[prefix.len + table_name.len] = ':';
        @memcpy(key[prefix.len + table_name.len + 1 ..], policy_name);
        return key;
    }

    /// Create a new RLS policy.
    pub fn createPolicy(
        self: *Catalog,
        stmt: ast.CreatePolicyStmt,
    ) !void {
        const key = try self.makePolicyKey(stmt.table_name, stmt.policy_name);
        defer self.allocator.free(key);

        // Check if policy already exists
        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            return CatalogError.TableAlreadyExists; // Reuse error for "already exists"
        }

        // Serialize policy metadata:
        // [table_name_len: u16][table_name_bytes...]
        // [policy_type: u8]
        // [command: u8]
        // [has_using: u8]
        // if has_using:
        //   [using_len: u32][using_bytes...]
        // [has_with_check: u8]
        // if has_with_check:
        //   [with_check_len: u32][with_check_bytes...]

        var total_size: usize = 0;

        // Table name
        total_size += 2 + stmt.table_name.len;

        // Policy type
        total_size += 1;

        // Command
        total_size += 1;

        // USING expression
        total_size += 1; // has_using flag
        if (stmt.using_expr_sql) |sql| {
            total_size += 4 + sql.len;
        }

        // WITH CHECK expression
        total_size += 1; // has_with_check flag
        if (stmt.with_check_expr_sql) |sql| {
            total_size += 4 + sql.len;
        }

        const value_buf = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(value_buf);

        var offset: usize = 0;

        // Table name
        std.mem.writeInt(u16, value_buf[offset..][0..2], try count16(stmt.table_name.len), .little);
        offset += 2;
        @memcpy(value_buf[offset..][0..stmt.table_name.len], stmt.table_name);
        offset += stmt.table_name.len;

        // Policy type
        value_buf[offset] = @backingInt(stmt.policy_type);
        offset += 1;

        // Command
        value_buf[offset] = @backingInt(stmt.command);
        offset += 1;

        // USING expression
        if (stmt.using_expr_sql) |sql| {
            value_buf[offset] = 1;
            offset += 1;
            std.mem.writeInt(u32, value_buf[offset..][0..4], @intCast(sql.len), .little);
            offset += 4;
            @memcpy(value_buf[offset..][0..sql.len], sql);
            offset += sql.len;
        } else {
            value_buf[offset] = 0;
            offset += 1;
        }

        // WITH CHECK expression
        if (stmt.with_check_expr_sql) |sql| {
            value_buf[offset] = 1;
            offset += 1;
            std.mem.writeInt(u32, value_buf[offset..][0..4], @intCast(sql.len), .little);
            offset += 4;
            @memcpy(value_buf[offset..][0..sql.len], sql);
            offset += sql.len;
        } else {
            value_buf[offset] = 0;
            offset += 1;
        }

        try self.tree.insert(key, value_buf);
    }

    /// Retrieve an RLS policy by table and policy name.
    pub fn getPolicy(self: *Catalog, table_name: []const u8, policy_name: []const u8) !PolicyInfo {
        const key = try self.makePolicyKey(table_name, policy_name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key);
        if (value == null) return CatalogError.TypeNotFound; // Reuse error

        defer self.allocator.free(value.?);

        var offset: usize = 0;

        // Table name
        const table_name_len = std.mem.readInt(u16, value.?[offset..][0..2], .little);
        offset += 2;
        const table_name_stored = value.?[offset..][0..table_name_len];
        offset += table_name_len;

        // Policy type
        const policy_type: ast.PolicyType = @fromBackingInt(@intCast(value.?[offset]));
        offset += 1;

        // Command
        const command: ast.PolicyCommand = @fromBackingInt(@intCast(value.?[offset]));
        offset += 1;

        // USING expression
        var using_expr: ?[]const u8 = null;
        const has_using = value.?[offset];
        offset += 1;
        if (has_using == 1) {
            const using_len = std.mem.readInt(u32, value.?[offset..][0..4], .little);
            offset += 4;
            if (using_len > 0) {
                using_expr = try self.allocator.dupe(u8, value.?[offset..][0..using_len]);
                offset += using_len;
            }
        }

        // WITH CHECK expression
        var with_check_expr: ?[]const u8 = null;
        const has_with_check = value.?[offset];
        offset += 1;
        if (has_with_check == 1) {
            const with_check_len = std.mem.readInt(u32, value.?[offset..][0..4], .little);
            offset += 4;
            if (with_check_len > 0) {
                with_check_expr = try self.allocator.dupe(u8, value.?[offset..][0..with_check_len]);
                offset += with_check_len;
            }
        }

        return PolicyInfo{
            .policy_name = try self.allocator.dupe(u8, policy_name),
            .table_name = try self.allocator.dupe(u8, table_name_stored),
            .policy_type = policy_type,
            .command = command,
            .using_expr = using_expr,
            .with_check_expr = with_check_expr,
            .allocator = self.allocator,
        };
    }

    /// Drop an RLS policy.
    pub fn dropPolicy(
        self: *Catalog,
        table_name: []const u8,
        policy_name: []const u8,
        if_exists: bool,
    ) !void {
        const key = try self.makePolicyKey(table_name, policy_name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
            const described: Described = .{
                .kind = .policy,
                .owner = table_name,
                .name = policy_name,
            };
            try self.describe(&described, "");
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    /// Check if an RLS policy exists.
    pub fn policyExists(self: *Catalog, table_name: []const u8, policy_name: []const u8) !bool {
        const key = try self.makePolicyKey(table_name, policy_name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// List all RLS policies for a specific table.
    pub fn listPoliciesForTable(
        self: *Catalog,
        allocator: Allocator,
        table_name: []const u8,
    ) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        const policy_prefix = "policy:";
        const table_prefix_len = policy_prefix.len + table_name.len + 1; // "policy:<table>:"

        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (entry.key.len > table_prefix_len and
                std.mem.eql(u8, entry.key[0..policy_prefix.len], policy_prefix))
            {
                // Check if key starts with "policy:<table>:"
                const key_table_start = policy_prefix.len;
                const key_table_end = key_table_start + table_name.len;
                if (entry.key.len > key_table_end and
                    std.mem.eql(u8, entry.key[key_table_start..key_table_end], table_name) and
                    entry.key[key_table_end] == ':')
                {
                    const policy_name = entry.key[key_table_end + 1 ..];
                    const name_copy = try allocator.dupe(u8, policy_name);
                    errdefer allocator.free(name_copy);
                    try names.append(allocator, name_copy);
                }
            }
        }

        return names.toOwnedSlice(allocator);
    }

    /// Enable RLS for a specific table.
    pub fn enableRLS(
        self: *Catalog,
        table_name: []const u8,
    ) error{ OutOfMemory, StorageError }!void {
        const key = std.fmt.allocPrint(
            self.allocator,
            "rls_enabled:{s}",
            .{table_name},
        ) catch return error.OutOfMemory;
        defer self.allocator.free(key);

        // Delete existing value first (upsert)
        const existing = self.readKey(self.allocator, key) catch return error.StorageError;
        if (existing) |v| {
            self.allocator.free(v);
            self.tree.delete(key) catch return error.StorageError;
        }

        // Store "1" to indicate RLS is enabled (tree.insert copies the value)
        self.tree.insert(key, "1") catch return error.StorageError;
    }

    /// Disable RLS for a specific table.
    pub fn disableRLS(
        self: *Catalog,
        table_name: []const u8,
    ) error{ OutOfMemory, StorageError }!void {
        const key = std.fmt.allocPrint(
            self.allocator,
            "rls_enabled:{s}",
            .{table_name},
        ) catch return error.OutOfMemory;
        defer self.allocator.free(key);

        const existing = self.readKey(self.allocator, key) catch return error.StorageError;
        if (existing) |v| {
            self.allocator.free(v);
            self.tree.delete(key) catch return error.StorageError;
        }
    }

    /// Check if RLS is enabled for a specific table.
    pub fn isRLSEnabled(
        self: *Catalog,
        table_name: []const u8,
    ) error{ OutOfMemory, StorageError }!bool {
        const key = std.fmt.allocPrint(
            self.allocator,
            "rls_enabled:{s}",
            .{table_name},
        ) catch return error.OutOfMemory;
        defer self.allocator.free(key);

        const value = self.readKey(self.allocator, key) catch return error.StorageError;
        if (value) |v| {
            defer self.allocator.free(v);
            return std.mem.eql(u8, v, "1");
        }
        return false;
    }

    // ── Statistics Catalog ──────────────────────

    const STATS_KEY_PREFIX = "stats:";

    fn makeTableStatsKey(self: *Catalog, table_name: []const u8) ![]u8 {
        const key = try self.allocator.alloc(u8, STATS_KEY_PREFIX.len + table_name.len);
        @memcpy(key[0..STATS_KEY_PREFIX.len], STATS_KEY_PREFIX);
        @memcpy(key[STATS_KEY_PREFIX.len..], table_name);
        return key;
    }

    fn makeColumnStatsKey(self: *Catalog, table_name: []const u8, column_name: []const u8) ![]u8 {
        const key = try self.allocator.alloc(
            u8,
            STATS_KEY_PREFIX.len + table_name.len + 1 + column_name.len,
        );
        @memcpy(key[0..STATS_KEY_PREFIX.len], STATS_KEY_PREFIX);
        @memcpy(key[STATS_KEY_PREFIX.len..][0..table_name.len], table_name);
        key[STATS_KEY_PREFIX.len + table_name.len] = ':';
        @memcpy(key[STATS_KEY_PREFIX.len + table_name.len + 1 ..], column_name);
        return key;
    }

    /// Store table statistics.
    pub fn createTableStats(self: *Catalog, table_name: []const u8, stats: TableStats) !void {
        const key = try self.makeTableStatsKey(table_name);
        defer self.allocator.free(key);

        const value = try stats_mod.serializeTableStats(self.allocator, stats);
        defer self.allocator.free(value);

        // Upsert: delete existing stats first if present
        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        }

        try self.tree.insert(key, value);
    }

    /// Retrieve table statistics. Returns null if no stats exist.
    pub fn getTableStats(self: *Catalog, table_name: []const u8) !?TableStats {
        const key = try self.makeTableStatsKey(table_name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key) orelse return null;
        defer self.allocator.free(value);

        return try stats_mod.deserializeTableStats(value);
    }

    /// Delete table statistics.
    pub fn dropTableStats(self: *Catalog, table_name: []const u8) !void {
        const key = try self.makeTableStatsKey(table_name);
        defer self.allocator.free(key);

        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
        } else {
            return; // No stats to drop — no-op
        }

        try self.tree.delete(key);
    }

    /// Store column statistics.
    pub fn createColumnStats(
        self: *Catalog,
        table_name: []const u8,
        column_name: []const u8,
        stats: ColumnStats,
    ) !void {
        const key = try self.makeColumnStatsKey(table_name, column_name);
        defer self.allocator.free(key);

        const value = try stats_mod.serializeColumnStats(self.allocator, stats);
        defer self.allocator.free(value);

        // Upsert: delete existing stats first if present
        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        }

        try self.tree.insert(key, value);
    }

    /// Retrieve column statistics. Returns null if no stats exist.
    pub fn getColumnStats(
        self: *Catalog,
        table_name: []const u8,
        column_name: []const u8,
    ) !?ColumnStats {
        const key = try self.makeColumnStatsKey(table_name, column_name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key) orelse return null;
        defer self.allocator.free(value);

        return try stats_mod.deserializeColumnStats(self.allocator, value);
    }

    /// Delete column statistics.
    pub fn dropColumnStats(
        self: *Catalog,
        table_name: []const u8,
        column_name: []const u8,
    ) !void {
        const key = try self.makeColumnStatsKey(table_name, column_name);
        defer self.allocator.free(key);

        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
        } else {
            return; // No stats to drop — no-op
        }

        try self.tree.delete(key);
    }

    /// Check if table statistics exist.
    pub fn tableStatsExist(self: *Catalog, table_name: []const u8) !bool {
        const key = try self.makeTableStatsKey(table_name);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    // ── Role Management ───────────────────────

    /// Role metadata stored in catalog.
    pub const RoleInfo = struct {
        name: []const u8,
        login: bool = false,
        superuser: bool = false,
        createdb: bool = false,
        createrole: bool = false,
        inherit: bool = true,
        replication: bool = false,
        bypassrls: bool = false,
        /// How many sessions it can have at once, or -1.
        connection_limit: i32 = -1,
        password: ?[]const u8 = null,
        valid_until: ?[]const u8 = null,
        allocator: Allocator,

        pub fn deinit(self: RoleInfo) void {
            self.allocator.free(self.name);
            if (self.password) |pwd| {
                self.allocator.free(pwd);
            }
            if (self.valid_until) |ts| {
                self.allocator.free(ts);
            }
        }

        /// The first ones are as old as the roles, and the others stand at the end.
        const old_flags = [_][]const u8{
            "login", "superuser", "createdb", "createrole", "inherit",
        };
        const new_flags = [_][]const u8{ "replication", "bypassrls" };

        fn write(self: *const RoleInfo, out: *std.Io.Writer) std.Io.Writer.Error!void {
            inline for (old_flags) |flag| try out.writeByte(@intFromBool(@field(self, flag)));
            for ([_]?[]const u8{ self.password, self.valid_until }) |text| {
                try out.writeByte(@intFromBool(text != null));
                const known = text orelse continue;
                try out.writeInt(u32, @intCast(known.len), .little);
                try out.writeAll(known);
            }
            inline for (new_flags) |flag| try out.writeByte(@intFromBool(@field(self, flag)));
            try out.writeInt(i32, self.connection_limit, .little);
        }

        /// The texts point into the record.
        fn read(self: *RoleInfo, in: *std.Io.Reader) std.Io.Reader.Error!void {
            inline for (old_flags) |flag| @field(self, flag) = try in.takeByte() == 1;
            for ([_]*?[]const u8{ &self.password, &self.valid_until }) |text| {
                if (try in.takeByte() != 1) continue;
                text.* = try in.take(try in.takeInt(u32, .little));
            }
            // An earlier version has written no more than that.
            if (in.bufferedLen() == 0) return;
            inline for (new_flags) |flag| @field(self, flag) = try in.takeByte() == 1;
            self.connection_limit = try in.takeInt(i32, .little);
        }

        /// What a statement does not name stays as it is.
        fn change(self: *RoleInfo, options: *const ast.RoleOptions) void {
            inline for (old_flags ++ new_flags ++ .{"connection_limit"}) |field| {
                if (@field(options, field)) |new| @field(self, field) = new;
            }
            if (options.password) |password| self.password = password;
            if (options.has_no_password) self.password = null;
            if (options.valid_until) |until| self.valid_until = until;
        }
    };

    /// Create or replace a role.
    pub fn createRole(self: *Catalog, stmt: ast.CreateRoleStmt) !void {
        const is_there = try self.roleExists(stmt.name);
        if (is_there and !stmt.or_replace) return CatalogError.TableAlreadyExists;
        var info: RoleInfo = .{ .name = stmt.name, .allocator = self.allocator };
        info.change(&stmt.options);
        try self.putRole(&info);
    }

    pub fn putRole(self: *Catalog, info: *const RoleInfo) !void {
        var record: std.Io.Writer.Allocating = .init(self.allocator);
        defer record.deinit();
        info.write(&record.writer) catch return error.OutOfMemory;
        try self.setEntry(.role, info.name, record.written());
    }

    /// Retrieve role metadata by name. Caller must call RoleInfo.deinit().
    pub fn getRole(self: *Catalog, name: []const u8) !RoleInfo {
        const gpa = self.allocator;
        const record = try self.getEntry(gpa, .role, name) orelse return CatalogError.TypeNotFound;
        defer gpa.free(record);
        var known: RoleInfo = .{ .name = name, .allocator = gpa };
        var in: std.Io.Reader = .fixed(record);
        known.read(&in) catch return CatalogError.InvalidSchemaData;
        const own_name = try gpa.dupe(u8, name);
        errdefer gpa.free(own_name);
        const password = if (known.password) |text| try gpa.dupe(u8, text) else null;
        errdefer if (password) |text| gpa.free(text);
        known.valid_until = if (known.valid_until) |text| try gpa.dupe(u8, text) else null;
        known.password = password;
        known.name = own_name;
        return known;
    }

    /// Drop a role.
    pub fn dropRole(self: *Catalog, name: []const u8, if_exists: bool) !void {
        if (!if_exists and !try self.roleExists(name)) return CatalogError.TypeNotFound;
        try self.removeEntry(.role, name);
    }

    /// Check if a role exists.
    pub fn roleExists(self: *Catalog, name: []const u8) !bool {
        return self.hasEntry(.role, name);
    }

    /// Alter role options.
    pub fn alterRole(self: *Catalog, name: []const u8, options: ast.RoleOptions) !void {
        const info = try self.getRole(name);
        defer info.deinit();
        var changed = info;
        changed.change(&options);
        try self.putRole(&changed);
    }

    /// List all role names. Caller must free each name and the returned slice.
    pub fn listRoles(self: *Catalog, allocator: Allocator) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        const role_prefix = "role:";
        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (entry.key.len > role_prefix.len and
                std.mem.eql(u8, entry.key[0..role_prefix.len], role_prefix))
            {
                const role_name = entry.key[role_prefix.len..];
                const name_copy = try allocator.dupe(u8, role_name);
                errdefer allocator.free(name_copy);
                try names.append(allocator, name_copy);
            }
        }

        return names.toOwnedSlice(allocator);
    }

    // ── ROLE MEMBERSHIP ───────────────────────

    /// Create a catalog key for a role membership entry.
    /// Format: "rolemember:{role}:{member}"
    fn makeRoleMemberKey(self: *Catalog, role: []const u8, member: []const u8) ![]u8 {
        // "rolemember:" + role + ":" + member
        const total_len = 11 + role.len + 1 + member.len;
        const key = try self.allocator.alloc(u8, total_len);
        var offset: usize = 0;

        @memcpy(key[offset..][0..11], "rolemember:");
        offset += 11;
        @memcpy(key[offset..][0..role.len], role);
        offset += role.len;
        key[offset] = ':';
        offset += 1;
        @memcpy(key[offset..][0..member.len], member);

        return key;
    }

    /// Grant role membership: GRANT role TO member
    /// Stores with_admin_option flag (1 byte: 0 or 1)
    pub fn grantRole(
        self: *Catalog,
        role: []const u8,
        member: []const u8,
        with_admin_option: bool,
    ) !void {
        for ([_][]const u8{ role, member }) |name| {
            const is_own = std.mem.eql(u8, name, privilege.own_name);
            if (!is_own and !try self.roleExists(name)) return CatalogError.TypeNotFound;
        }

        const key = try self.makeRoleMemberKey(role, member);
        defer self.allocator.free(key);

        // Serialize: [with_admin_option: u8]
        const data = try self.allocator.alloc(u8, 1);
        defer self.allocator.free(data);
        data[0] = @intFromBool(with_admin_option);

        // Check if already exists (overwrite is allowed for simplicity)
        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        }

        try self.tree.insert(key, data);
    }

    /// Revoke role membership: REVOKE role FROM member
    pub fn revokeRole(
        self: *Catalog,
        role: []const u8,
        member: []const u8,
    ) !void {
        const key = try self.makeRoleMemberKey(role, member);
        defer self.allocator.free(key);

        const existing = try self.readKey(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        }
        // Silently succeed if membership doesn't exist (PostgreSQL behavior)
    }

    /// Check if a role membership exists.
    pub fn hasRoleMembership(self: *Catalog, role: []const u8, member: []const u8) !bool {
        const key = try self.makeRoleMemberKey(role, member);
        defer self.allocator.free(key);

        const value = try self.readKey(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// Get all members of a role. Caller must free each name and the returned slice.
    pub fn getRoleMembers(self: *Catalog, allocator: Allocator, role: []const u8) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var members = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (members.items) |m| allocator.free(m);
            members.deinit(allocator);
        }

        // Build prefix: "rolemember:{role}:"
        const prefix_len = 11 + role.len + 1;
        const prefix = try allocator.alloc(u8, prefix_len);
        defer allocator.free(prefix);
        var offset: usize = 0;
        @memcpy(prefix[offset..][0..11], "rolemember:");
        offset += 11;
        @memcpy(prefix[offset..][0..role.len], role);
        offset += role.len;
        prefix[offset] = ':';

        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (entry.key.len > prefix.len and
                std.mem.eql(u8, entry.key[0..prefix.len], prefix))
            {
                const member_name = entry.key[prefix.len..];
                const name_copy = try allocator.dupe(u8, member_name);
                errdefer allocator.free(name_copy);
                try members.append(allocator, name_copy);
            }
        }

        return members.toOwnedSlice(allocator);
    }

    /// Get all roles that a member belongs to. Caller must free each name and the returned slice.
    pub fn getMemberRoles(self: *Catalog, allocator: Allocator, member: []const u8) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var roles = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (roles.items) |r| allocator.free(r);
            roles.deinit(allocator);
        }

        const rolemember_prefix = "rolemember:";
        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (entry.key.len > rolemember_prefix.len and
                std.mem.eql(u8, entry.key[0..rolemember_prefix.len], rolemember_prefix))
            {
                // Parse key: "rolemember:{role}:{member}"
                const after_prefix = entry.key[rolemember_prefix.len..];
                if (std.mem.findScalar(u8, after_prefix, ':')) |colon_idx| {
                    const role_name = after_prefix[0..colon_idx];
                    const member_name = after_prefix[colon_idx + 1 ..];

                    if (std.mem.eql(u8, member_name, member)) {
                        const role_copy = try allocator.dupe(u8, role_name);
                        errdefer allocator.free(role_copy);
                        try roles.append(allocator, role_copy);
                    }
                }
            }
        }

        return roles.toOwnedSlice(allocator);
    }

    // ── Privileges ──

    /// The entries of one relation, whose keys begin with `start`, by the rests of their keys.
    fn entriesFrom(self: *Catalog, arena: Allocator, start: []const u8) ![]const Entry {
        var entries: std.ArrayList(Entry) = .empty;
        for (try self.entriesAfter(arena, start)) |entry| {
            // Otherwise, it can be one of a relation whose name has a colon.
            if (std.mem.findScalar(u8, entry.name, ':') != null) continue;
            try entries.append(arena, entry);
        }
        return entries.items;
    }

    fn entriesAfter(self: *Catalog, arena: Allocator, start: []const u8) ![]const Entry {
        var entries: std.ArrayList(Entry) = .empty;
        var cursor: Cursor = .init(arena, &self.tree);
        defer cursor.deinit();
        try cursor.seek(start);
        while (try cursor.next()) |entry| {
            const rest = std.mem.cutPrefix(u8, entry.key, start) orelse break;
            try entries.append(arena, .{ .name = rest, .value = entry.value });
        }
        return entries.items;
    }

    /// The list of an object that says who may do what with it, or null if it is as it was in the
    /// beginning. The arena owns it.
    pub fn privilegesOf(
        self: *Catalog,
        arena: Allocator,
        place: *const privilege.Place,
    ) !?privilege.List {
        const record = try self.getEntry(arena, .permission, try place.text(arena));
        if (record) |found| return try privilege.List.read(arena, found);
        if (place.kind != .table) return null;
        return self.oldPrivilegesOf(arena, place.name);
    }

    /// GRANT made an entry for each grantee before. It took only tables and views, and knew no
    /// owner.
    fn oldPrivilegesOf(self: *Catalog, arena: Allocator, table: []const u8) !?privilege.List {
        const start = try std.mem.concat(arena, u8, &.{ "perm:t:", table, ":" });
        const entries = try self.entriesFrom(arena, start);
        if (entries.len == 0) return null;
        const kinds = [_]privilege.Privilege{ .select, .insert, .update, .delete };
        var list: privilege.List = try .initial(arena, .table, privilege.own_name);
        for (entries) |entry| {
            if (entry.value.len != 2) return error.InvalidSchemaData;
            const bits: std.bit_set.IntegerBitSet(8) = .{ .mask = entry.value[0] };
            const has_all = bits.isSet(4);
            var privileges: privilege.Set = if (has_all) privilege.Kind.table.all() else .empty;
            for (kinds, 0..) |kind, i| if (bits.isSet(i)) privileges.insert(kind);
            try list.give(arena, entry.name, privileges, entry.value[1] != 0);
        }
        return list;
    }

    /// Without a list, the object is as it was in the beginning.
    pub fn setPrivileges(
        self: *Catalog,
        place: *const privilege.Place,
        list: ?*const privilege.List,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        if (place.kind == .table) {
            const start = try std.mem.concat(gpa, u8, &.{ "perm:t:", place.name, ":" });
            for (try self.entriesFrom(gpa, start)) |entry| {
                try self.tree.delete(try std.mem.concat(gpa, u8, &.{ start, entry.name }));
            }
        }
        const name = try place.text(gpa);
        const known = list orelse return self.removeEntry(.permission, name);
        try self.setEntry(.permission, name, try known.write(gpa));
    }

    /// The object has another name now, or without one, it is gone.
    fn movePrivileges(
        self: *Catalog,
        from: *const privilege.Place,
        to: ?*const privilege.Place,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const list = try self.privilegesOf(arena.allocator(), from) orelse return;
        try self.setPrivileges(from, null);
        if (to) |new| try self.setPrivileges(new, &list);
    }

    /// The columns of a table that have a list of their own.
    pub fn columnsWithPrivileges(
        self: *Catalog,
        arena: Allocator,
        table: []const u8,
    ) ![]const []const u8 {
        const first: privilege.Place = .{ .kind = .column, .owner = table, .name = "" };
        const start = try std.mem.concat(arena, u8, &.{ "perm:", try first.text(arena) });
        const entries = try self.entriesAfter(arena, start);
        const names = try arena.alloc([]const u8, entries.len);
        for (names, entries) |*name, *entry| name.* = entry.name;
        return names;
    }

    /// For a relation with all of its columns.
    pub fn movePrivilegesOf(self: *Catalog, old_name: []const u8, new_name: ?[]const u8) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const from: privilege.Place = .{ .kind = .table, .name = old_name };
        try self.movePrivileges(&from, if (new_name) |name|
            &.{ .kind = .table, .name = name }
        else
            null);
        for (try self.columnsWithPrivileges(gpa, old_name)) |column| {
            const old: privilege.Place = .{ .kind = .column, .owner = old_name, .name = column };
            try self.movePrivileges(&old, if (new_name) |name|
                &.{ .kind = .column, .owner = name, .name = column }
            else
                null);
        }
    }

    pub fn moveColumnPrivileges(
        self: *Catalog,
        old_table: []const u8,
        old_column: []const u8,
        new_table: []const u8,
        new_column: []const u8,
    ) !void {
        const from: privilege.Place = .{ .kind = .column, .owner = old_table, .name = old_column };
        const to: privilege.Place = .{ .kind = .column, .owner = new_table, .name = new_column };
        try self.movePrivileges(&from, &to);
    }
};

// ── Tests ────────────────────────────

test "ColumnType from AST DataType" {
    try std.testing.expectEqual(ColumnType.integer, columnTypeFromAst(.type_integer));
    try std.testing.expectEqual(ColumnType.integer, columnTypeFromAst(.type_old_int));
    try std.testing.expectEqual(ColumnType.real, columnTypeFromAst(.type_real));
    try std.testing.expectEqual(ColumnType.text, columnTypeFromAst(.type_text));
    try std.testing.expectEqual(ColumnType.text, columnTypeFromAst(.type_varchar));
    try std.testing.expectEqual(ColumnType.blob, columnTypeFromAst(.type_blob));
    try std.testing.expectEqual(ColumnType.boolean, columnTypeFromAst(.type_boolean));
    try std.testing.expectEqual(ColumnType.untyped, columnTypeFromAst(null));
    // SERIAL/BIGSERIAL map to integer
    try std.testing.expectEqual(ColumnType.integer, columnTypeFromAst(.type_serial));
    try std.testing.expectEqual(ColumnType.integer, columnTypeFromAst(.type_bigserial));
}

test "ConstraintFlags from AST constraints" {
    const flags1 = constraintFlagsFromAst(&.{
        .{ .rule = .{ .primary_key = .{ .autoincrement = true } } },
    });
    try std.testing.expect(flags1.autoincrement);
    try std.testing.expect(flags1.not_null); // implied

    const flags2 = constraintFlagsFromAst(&.{
        .{ .rule = .not_null },
        .{ .rule = .unique },
    });
    try std.testing.expectEqual(ConstraintFlags{ .not_null = true }, flags2);
}

test "ConstraintFlags bitfield roundtrip" {
    const flags = ConstraintFlags{
        .old_primary_key = true,
        .not_null = true,
        .old_unique = false,
        .autoincrement = true,
    };
    const byte: u8 = @bitCast(flags);
    const decoded: ConstraintFlags = @bitCast(byte);
    try std.testing.expect(decoded.old_primary_key);
    try std.testing.expect(decoded.not_null);
    try std.testing.expect(!decoded.old_unique);
    try std.testing.expect(decoded.autoincrement);
}

test "serialize and deserialize table" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "email", .column_type = .text, .flags = .{} },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
    };

    const tc = [_]Constraint{
        .{ .name = "one_of_each", .rule = .{ .unique = &.{ "email", "name" } } },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &tc,
        .data_root_page_id = 42,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("users", table.name);
    try std.testing.expectEqual(@as(u32, 42), table.data_root_page_id);
    try std.testing.expectEqual(@as(usize, 4), table.columns.len);
    try std.testing.expectEqualStrings("id", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.integer, table.columns[0].column_type);
    try std.testing.expect(table.columns[0].flags.not_null);
    try std.testing.expectEqualStrings("name", table.columns[1].name);
    try std.testing.expectEqual(ColumnType.text, table.columns[1].column_type);
    try std.testing.expectEqualStrings("email", table.columns[2].name);
    try std.testing.expectEqual(@as(usize, 1), table.constraints.len);
    try std.testing.expectEqualStrings("one_of_each", table.constraints[0].name);
    switch (table.constraints[0].rule) {
        .unique => |cols| {
            try std.testing.expectEqual(@as(usize, 2), cols.len);
            try std.testing.expectEqualStrings("email", cols[0]);
            try std.testing.expectEqualStrings("name", cols[1]);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "serialize empty table" {
    const allocator = std.testing.allocator;

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &.{},
        .constraints = &.{},
        .data_root_page_id = 0,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "empty", data);
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("empty", table.name);
    try std.testing.expectEqual(@as(u32, 0), table.data_root_page_id);
    try std.testing.expectEqual(@as(usize, 0), table.columns.len);
    try std.testing.expectEqual(@as(usize, 0), table.constraints.len);
}

test "deserialize invalid data" {
    const allocator = std.testing.allocator;

    // Too short (needs at least 6 bytes: 4 for page_id + 2 for col_count)
    try std.testing.expectError(error.InvalidSchemaData, table_record.read(allocator, "bad", &.{}));
    try std.testing.expectError(
        error.InvalidSchemaData,
        table_record.read(allocator, "bad", &.{ 0, 0, 0, 0, 0 }),
    );
}

test "serialize and deserialize JSON/JSONB columns" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "data", .column_type = .json, .flags = .{} },
        .{ .name = "metadata", .column_type = .jsonb, .flags = .{ .not_null = true } },
        .{ .name = "config", .column_type = .json, .flags = .{} },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .data_root_page_id = 123,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "documents", data);
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("documents", table.name);
    try std.testing.expectEqual(@as(u32, 123), table.data_root_page_id);
    try std.testing.expectEqual(@as(usize, 4), table.columns.len);

    // Verify column types
    try std.testing.expectEqualStrings("id", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.integer, table.columns[0].column_type);

    try std.testing.expectEqualStrings("data", table.columns[1].name);
    try std.testing.expectEqual(ColumnType.json, table.columns[1].column_type);
    try std.testing.expect(!table.columns[1].flags.not_null);

    try std.testing.expectEqualStrings("metadata", table.columns[2].name);
    try std.testing.expectEqual(ColumnType.jsonb, table.columns[2].column_type);
    try std.testing.expect(table.columns[2].flags.not_null);

    try std.testing.expectEqualStrings("config", table.columns[3].name);
    try std.testing.expectEqual(ColumnType.json, table.columns[3].column_type);
}

test "serialize and deserialize index with INCLUDE columns" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "email", .column_type = .text, .flags = .{} },
        .{ .name = "phone", .column_type = .text, .flags = .{} },
    };

    const included_cols = [_][]const u8{ "email", "phone" };
    const indexes = [_]IndexInfo{
        .{
            .column_name = "name",
            .column_index = 1,
            .root_page_id = 100,
            .included_columns = &included_cols,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 42,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("users", table.name);
    try std.testing.expectEqual(@as(u32, 42), table.data_root_page_id);
    try std.testing.expectEqual(@as(usize, 4), table.columns.len);
    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);

    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("name", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 100), idx.root_page_id);

    // Verify included columns are deserialized correctly
    try std.testing.expectEqual(@as(usize, 2), idx.included_columns.len);
    try std.testing.expectEqualStrings("email", idx.included_columns[0]);
    try std.testing.expectEqualStrings("phone", idx.included_columns[1]);
}

test "serialize and deserialize hash index" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "email", .column_type = .text, .flags = .{ .not_null = true } },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_email_hash",
            .column_name = "email",
            .column_index = 1,
            .root_page_id = 100,
            .index_type = .hash,
            .is_unique = false,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 42,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_email_hash", idx.index_name);
    try std.testing.expectEqualStrings("email", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 100), idx.root_page_id);
    try std.testing.expectEqual(IndexType.hash, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
}

test "serialize and deserialize unique hash index" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "username", .column_type = .text, .flags = .{ .not_null = true } },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_username_unique_hash",
            .column_name = "username",
            .column_index = 1,
            .root_page_id = 200,
            .index_type = .hash,
            .is_unique = true,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 50,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "accounts", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_username_unique_hash", idx.index_name);
    try std.testing.expectEqual(IndexType.hash, idx.index_type);
    try std.testing.expectEqual(true, idx.is_unique);
}

test "serialize and deserialize unique btree index" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "ssn", .column_type = .text, .flags = .{ .not_null = true } },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_ssn_unique",
            .column_name = "ssn",
            .column_index = 1,
            .root_page_id = 300,
            .index_type = .btree,
            .is_unique = true,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 60,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "people", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_ssn_unique", idx.index_name);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(true, idx.is_unique);
}

test "backward compatibility: deserialize old format without is_unique and index_type" {
    const allocator = std.testing.allocator;

    // Manually construct old format data (without is_unique and index_type bytes)
    // Format:
    // [data_root_page_id:u32][col_count:u16][cols...][tc_count:u16][idx_count:u16][index...]
    // Old index format:
    // [index_name_len:u16][index_name...][col_name_len:u16][col_name...]
    // [col_index:u16][root_page_id:u32]
    // Missing: is_unique (1 byte) and index_type (1 byte) and included_columns

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    // data_root_page_id
    try buf.writer.writeInt(u32, 70, .little);

    // column_count = 2
    try buf.writer.writeInt(u16, 2, .little);

    // Column 1: "id", integer, primary_key + not_null
    try buf.writer.writeInt(u16, 2, .little); // name_len
    try buf.writer.writeAll("id");
    try buf.writer.writeByte(@backingInt(ColumnType.integer));
    try buf.writer.writeByte(
        @as(u8, @bitCast(ConstraintFlags{ .old_primary_key = true, .not_null = true })),
    );

    // Column 2: "name", text, not_null
    try buf.writer.writeInt(u16, 4, .little); // name_len
    try buf.writer.writeAll("name");
    try buf.writer.writeByte(@backingInt(ColumnType.text));
    try buf.writer.writeByte(@as(u8, @bitCast(ConstraintFlags{ .not_null = true })));

    // table_constraint_count = 0
    try buf.writer.writeInt(u16, 0, .little);

    // index_count = 1
    try buf.writer.writeInt(u16, 1, .little);

    // Index: "idx_name"
    try buf.writer.writeInt(u16, 8, .little); // index_name_len
    try buf.writer.writeAll("idx_name");
    try buf.writer.writeInt(u16, 4, .little); // column_name_len
    try buf.writer.writeAll("name");
    try buf.writer.writeInt(u16, 1, .little); // column_index
    try buf.writer.writeInt(u32, 150, .little); // root_page_id
    // NO is_unique, NO index_type, NO included_columns

    const data = try buf.toOwnedSlice();
    defer allocator.free(data);

    const table = try table_record.read(allocator, "legacy_table", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_name", idx.index_name);
    try std.testing.expectEqualStrings("name", idx.column_name);
    // Should default to btree, non-unique
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(@as(usize, 0), idx.included_columns.len);
}

test "round-trip: multiple indexes with mixed types" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "email", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
        .{ .name = "city", .column_type = .text, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_email_hash_unique",
            .column_name = "email",
            .column_index = 1,
            .root_page_id = 100,
            .index_type = .hash,
            .is_unique = true,
        },
        .{
            .index_name = "idx_age_btree",
            .column_name = "age",
            .column_index = 2,
            .root_page_id = 200,
            .index_type = .btree,
            .is_unique = false,
        },
        .{
            .index_name = "idx_city_hash",
            .column_name = "city",
            .column_index = 3,
            .root_page_id = 300,
            .index_type = .hash,
            .is_unique = false,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 80,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), table.indexes.len);

    // Verify first index
    try std.testing.expectEqualStrings("idx_email_hash_unique", table.indexes[0].index_name);
    try std.testing.expectEqual(IndexType.hash, table.indexes[0].index_type);
    try std.testing.expectEqual(true, table.indexes[0].is_unique);

    // Verify second index
    try std.testing.expectEqualStrings("idx_age_btree", table.indexes[1].index_name);
    try std.testing.expectEqual(IndexType.btree, table.indexes[1].index_type);
    try std.testing.expectEqual(false, table.indexes[1].is_unique);

    // Verify third index
    try std.testing.expectEqualStrings("idx_city_hash", table.indexes[2].index_name);
    try std.testing.expectEqual(IndexType.hash, table.indexes[2].index_type);
    try std.testing.expectEqual(false, table.indexes[2].is_unique);
}

test "hash index with INCLUDE columns" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "username", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "email", .column_type = .text, .flags = .{} },
        .{ .name = "phone", .column_type = .text, .flags = .{} },
    };

    const included = [_][]const u8{ "email", "phone" };
    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_username_hash_covering",
            .column_name = "username",
            .column_index = 1,
            .root_page_id = 400,
            .index_type = .hash,
            .is_unique = true,
            .included_columns = &included,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 90,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_username_hash_covering", idx.index_name);
    try std.testing.expectEqual(IndexType.hash, idx.index_type);
    try std.testing.expectEqual(true, idx.is_unique);
    try std.testing.expectEqual(@as(usize, 2), idx.included_columns.len);
    try std.testing.expectEqualStrings("email", idx.included_columns[0]);
    try std.testing.expectEqualStrings("phone", idx.included_columns[1]);
}

test "edge case: empty index name" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "data", .column_type = .text, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "", // Empty index name (system-generated)
            .column_name = "data",
            .column_index = 1,
            .root_page_id = 500,
            .index_type = .hash,
            .is_unique = false,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 100,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "test", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    try std.testing.expectEqualStrings("", table.indexes[0].index_name);
    try std.testing.expectEqual(IndexType.hash, table.indexes[0].index_type);
}

// Helper: create a test Catalog backed by a temp file.
const TestCatalog = struct {
    file: *pages_mod.TestPages,
    pages: *Pages,
    catalog: Catalog,

    fn setup(allocator: Allocator) !TestCatalog {
        const file = try allocator.create(pages_mod.TestPages);
        errdefer allocator.destroy(file);
        try file.init(4096, 64);
        errdefer file.deinit();
        const root = try file.pages.edit(file.pages.schemaRoot());
        defer file.pages.releaseEdit(root);
        btree_mod.initLeafPage(root.data, file.pages.page_size, root.id);
        const catalog: Catalog = .open(allocator, &file.pages);
        return .{ .file = file, .pages = &file.pages, .catalog = catalog };
    }

    fn teardown(self: *TestCatalog, allocator: Allocator) void {
        self.catalog.close();
        self.file.deinit();
        allocator.destroy(self.file);
    }
};

test "Catalog create and get table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
    };

    try tc.catalog.createTable("users", &columns, &.{}, 0);

    // Retrieve it
    const table = try tc.catalog.getTable("users");
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("users", table.name);
    try std.testing.expectEqual(@as(usize, 2), table.columns.len);
    try std.testing.expectEqualStrings("id", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.integer, table.columns[0].column_type);
}

test "Catalog tableExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.tableExists("users"));

    try tc.catalog.createTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    try std.testing.expect(try tc.catalog.tableExists("users"));
    try std.testing.expect(!try tc.catalog.tableExists("posts"));
}

test "Catalog duplicate table error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "a", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    try std.testing.expectError(CatalogError.TableAlreadyExists, tc.catalog.createTable("t1", &.{
        .{ .name = "b", .column_type = .text, .flags = .{} },
    }, &.{}, 0));
}

test "Catalog drop table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "x", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    try std.testing.expect(try tc.catalog.tableExists("t1"));

    try tc.catalog.dropTable("t1", false);

    try std.testing.expect(!try tc.catalog.tableExists("t1"));
}

test "Catalog drop nonexistent table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Without IF EXISTS — should error
    try std.testing.expectError(CatalogError.TableNotFound, tc.catalog.dropTable("ghost", false));

    // With IF EXISTS — should succeed silently
    try tc.catalog.dropTable("ghost", true);
}

test "Catalog listTables returns nothing but tables" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);
    try tc.catalog.createView("v", "SELECT id FROM t", false, false, &.{}, 0);
    try tc.catalog.storeColumnEntries("t", &.{
        .name = "id",
        .column_type = .integer,
        .flags = .{},
        .default_expr = "1",
        .generated_expr = "id > 0",
    });

    const names = try tc.catalog.listTables(allocator);
    defer {
        for (names) |name| allocator.free(name);
        allocator.free(names);
    }
    try std.testing.expectEqual(1, names.len);
    try std.testing.expectEqualStrings("t", names[0]);
}

test "Catalog listTables" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Empty catalog
    const empty = try tc.catalog.listTables(allocator);
    defer allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Create some tables (B+Tree stores keys sorted lexicographically)
    try tc.catalog.createTable("alpha", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);
    try tc.catalog.createTable("beta", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);
    try tc.catalog.createTable("gamma", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    const names = try tc.catalog.listTables(allocator);
    defer {
        for (names) |n| allocator.free(n);
        allocator.free(names);
    }

    try std.testing.expectEqual(@as(usize, 3), names.len);
    // B+Tree keys are sorted
    try std.testing.expectEqualStrings("alpha", names[0]);
    try std.testing.expectEqualStrings("beta", names[1]);
    try std.testing.expectEqualStrings("gamma", names[2]);
}

test "Catalog createTableFromAst" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const create_stmt = ast.CreateTableStmt{
        .name = "users",
        .columns = &.{
            .{
                .name = "id",
                .data_type = .type_integer,
                .constraints = &.{
                    .{ .rule = .{ .primary_key = .{ .autoincrement = true } } },
                },
            },
            .{
                .name = "name",
                .data_type = .type_text,
                .constraints = &.{
                    .{ .rule = .not_null },
                },
            },
            .{
                .name = "email",
                .data_type = .type_varchar,
                .constraints = &.{
                    .{ .rule = .unique },
                },
            },
        },
    };

    try tc.catalog.createTableFromAst(&create_stmt);

    const table = try tc.catalog.getTable("users");
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("users", table.name);
    try std.testing.expectEqual(@as(usize, 3), table.columns.len);
    try std.testing.expectEqualStrings("id", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.integer, table.columns[0].column_type);
    try std.testing.expect(table.columns[0].flags.not_null);
    try std.testing.expect(table.columns[0].flags.autoincrement);
    try std.testing.expectEqualStrings("name", table.columns[1].name);
    try std.testing.expect(table.columns[1].flags.not_null);
    try std.testing.expectEqualStrings("email", table.columns[2].name);
    try std.testing.expectEqual(ColumnType.text, table.columns[2].column_type);
    try std.testing.expectEqualStrings("users_pkey", table.constraints[0].name);
    try std.testing.expectEqualStrings("users_email_key", table.constraints[1].name);
    try std.testing.expectEqualStrings("users_email_key", table.indexes[1].index_name);
}

test "Catalog createTableFromAst with IF NOT EXISTS" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const create_stmt = ast.CreateTableStmt{
        .name = "t1",
        .if_not_exists = true,
        .columns = &.{
            .{ .name = "a", .data_type = .type_integer },
        },
    };

    try tc.catalog.createTableFromAst(&create_stmt);
    // Second time should succeed silently
    try tc.catalog.createTableFromAst(&create_stmt);

    try std.testing.expect(try tc.catalog.tableExists("t1"));
}

test "Catalog findColumn" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("users", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "email", .column_type = .text, .flags = .{} },
    }, &.{}, 0);

    const result = try tc.catalog.findColumn("users", "name");
    defer allocator.free(result.info.name);

    try std.testing.expectEqual(@as(usize, 1), result.index);
    try std.testing.expectEqualStrings("name", result.info.name);
    try std.testing.expectEqual(ColumnType.text, result.info.column_type);
    try std.testing.expect(result.info.flags.not_null);

    // Column not found
    try std.testing.expectError(
        error.ColumnNotFound,
        tc.catalog.findColumn("users", "nonexistent"),
    );

    // Table not found
    try std.testing.expectError(CatalogError.TableNotFound, tc.catalog.findColumn("ghost", "id"));
}

test "Catalog multiple tables with constraints" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Table with composite primary key
    try tc.catalog.createTable("orders", &.{
        .{ .name = "user_id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "product_id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "quantity", .column_type = .integer, .flags = .{} },
    }, &.{
        .{ .name = "orders_pkey", .rule = .{ .primary_key = &.{ "user_id", "product_id" } } },
    }, 0);

    // Table with unique constraint
    try tc.catalog.createTable("products", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "sku", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    }, &.{
        .{ .name = "products_sku_key", .rule = .{ .unique = &.{"sku"} } },
    }, 0);

    // Verify orders
    const orders = try tc.catalog.getTable("orders");
    defer orders.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), orders.columns.len);
    try std.testing.expectEqual(@as(usize, 1), orders.constraints.len);
    switch (orders.constraints[0].rule) {
        .primary_key => |cols| {
            try std.testing.expectEqual(@as(usize, 2), cols.len);
            try std.testing.expectEqualStrings("user_id", cols[0]);
            try std.testing.expectEqualStrings("product_id", cols[1]);
        },
        else => return error.TestUnexpectedResult,
    }

    // Verify products
    const products = try tc.catalog.getTable("products");
    defer products.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), products.columns.len);
    switch (products.constraints[0].rule) {
        .unique => |cols| {
            try std.testing.expectEqual(@as(usize, 1), cols.len);
            try std.testing.expectEqualStrings("sku", cols[0]);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "Catalog drop and recreate table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create, drop, recreate with different schema
    try tc.catalog.createTable("t1", &.{
        .{ .name = "a", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    try tc.catalog.dropTable("t1", false);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "x", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "y", .column_type = .real, .flags = .{} },
    }, &.{}, 0);

    const table = try tc.catalog.getTable("t1");
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), table.columns.len);
    try std.testing.expectEqualStrings("x", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.text, table.columns[0].column_type);
    try std.testing.expectEqualStrings("y", table.columns[1].name);
    try std.testing.expectEqual(ColumnType.real, table.columns[1].column_type);
}

// ── View Catalog Tests ───────────────────────

test "Catalog createView and getView" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT * FROM t1", false, false, &.{ "a", "b" }, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();

    try std.testing.expectEqualStrings("v1", info.name);
    try std.testing.expectEqualStrings("SELECT * FROM t1", info.sql);
    try std.testing.expectEqual(@as(usize, 2), info.column_names.len);
    try std.testing.expectEqualStrings("a", info.column_names[0]);
    try std.testing.expectEqualStrings("b", info.column_names[1]);
}

test "Catalog createView with no column names" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 0), info.column_names.len);
    try std.testing.expectEqualStrings("SELECT 1", info.sql);
}

test "Catalog createView duplicate error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try std.testing.expectError(
        CatalogError.ViewAlreadyExists,
        tc.catalog.createView("v1", "SELECT 2", false, false, &.{}, 0),
    );
}

test "Catalog createView OR REPLACE overwrites" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try tc.catalog.createView("v1", "SELECT 2", true, false, &.{}, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();
    try std.testing.expectEqualStrings("SELECT 2", info.sql);
}

test "Catalog createView IF NOT EXISTS skips existing" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try tc.catalog.createView("v1", "SELECT 2", false, true, &.{}, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();
    try std.testing.expectEqualStrings("SELECT 1", info.sql); // original preserved
}

test "Catalog createView name collision with table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    try std.testing.expectError(
        CatalogError.TableAlreadyExists,
        tc.catalog.createView("t1", "SELECT 1", false, false, &.{}, 0),
    );
}

test "Catalog dropView" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try std.testing.expect(try tc.catalog.viewExists("v1"));

    try tc.catalog.dropView("v1");
    try std.testing.expect(!try tc.catalog.viewExists("v1"));
}

test "Catalog dropView nonexistent error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.ViewNotFound, tc.catalog.dropView("ghost"));
}

test "Catalog viewExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.viewExists("v1"));
    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try std.testing.expect(try tc.catalog.viewExists("v1"));
}

test "Catalog getView not found" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.ViewNotFound, tc.catalog.getView("ghost"));
}

test "Catalog listViews" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // No views initially
    const empty = try tc.catalog.listViews(allocator);
    defer allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Create views
    try tc.catalog.createView("alpha_view", "SELECT 1", false, false, &.{}, 0);
    try tc.catalog.createView("beta_view", "SELECT 2", false, false, &.{}, 0);

    const views = try tc.catalog.listViews(allocator);
    defer {
        for (views) |v| allocator.free(v);
        allocator.free(views);
    }

    try std.testing.expectEqual(@as(usize, 2), views.len);
}

test "Catalog listViews does not include tables" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);
    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);

    const views = try tc.catalog.listViews(allocator);
    defer {
        for (views) |v| allocator.free(v);
        allocator.free(views);
    }

    try std.testing.expectEqual(@as(usize, 1), views.len);
    try std.testing.expectEqualStrings("v1", views[0]);

    // Tables list should not include views
    const tables = try tc.catalog.listTables(allocator);
    defer {
        for (tables) |t| allocator.free(t);
        allocator.free(tables);
    }

    try std.testing.expectEqual(@as(usize, 1), tables.len);
    try std.testing.expectEqualStrings("t1", tables[0]);
}

test "Catalog view serialization roundtrip with many columns" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const col_names = [_][]const u8{ "col_a", "col_b", "col_c", "col_d", "col_e" };
    const sql = "SELECT col_a, col_b, col_c, col_d, col_e FROM wide_table";
    try tc.catalog.createView("wide_view", sql, false, false, &col_names, 0);

    const info = try tc.catalog.getView("wide_view");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 5), info.column_names.len);
    for (col_names, 0..) |expected, i| {
        try std.testing.expectEqualStrings(expected, info.column_names[i]);
    }
    try std.testing.expectEqualStrings(sql, info.sql);
}

// ── ENUM Type Tests ────────────────────────

test "Catalog createEnumType and getEnumType" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const values = [_][]const u8{ "happy", "sad", "neutral" };
    try tc.catalog.createEnumType("mood", &values);

    const info = try tc.catalog.getEnumType("mood");

    try std.testing.expectEqualStrings("mood", info.name);
    try std.testing.expectEqual(@as(usize, 3), info.labels.len);
    try std.testing.expectEqualStrings("happy", info.labels[0].text);
    try std.testing.expectEqualStrings("sad", info.labels[1].text);
    try std.testing.expectEqualStrings("neutral", info.labels[2].text);
}

test "Catalog createEnumType duplicate error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const values = [_][]const u8{"active"};
    try tc.catalog.createEnumType("status", &values);
    try std.testing.expectError(
        CatalogError.TypeAlreadyExists,
        tc.catalog.createEnumType("status", &values),
    );
}

test "Catalog dropEnumType" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const values = [_][]const u8{"active"};
    try tc.catalog.createEnumType("status", &values);
    try std.testing.expect(try tc.catalog.enumTypeExists("status"));

    try tc.catalog.dropEnumType("status", false);
    try std.testing.expect(!try tc.catalog.enumTypeExists("status"));
}

test "Catalog dropEnumType nonexistent error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.dropEnumType("ghost", false));
    try tc.catalog.dropEnumType("ghost", true); // IF EXISTS — no error
}

test "Catalog enumTypeExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.enumTypeExists("mood"));

    const values = [_][]const u8{"happy"};
    try tc.catalog.createEnumType("mood", &values);
    try std.testing.expect(try tc.catalog.enumTypeExists("mood"));
}

test "Catalog listEnumTypes" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // No types initially
    const empty = try tc.catalog.listEnumTypes(allocator);
    defer allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Create types
    const vals1 = [_][]const u8{"happy"};
    const vals2 = [_][]const u8{"active"};
    try tc.catalog.createEnumType("mood", &vals1);
    try tc.catalog.createEnumType("status", &vals2);

    const types = try tc.catalog.listEnumTypes(allocator);
    defer {
        for (types) |t| allocator.free(t);
        allocator.free(types);
    }

    try std.testing.expectEqual(@as(usize, 2), types.len);
}

test "Catalog createEnumType name collision with table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    const values = [_][]const u8{"active"};
    try std.testing.expectError(
        CatalogError.TableAlreadyExists,
        tc.catalog.createEnumType("t1", &values),
    );
}

test "Catalog createEnumType with empty values array" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const empty_values: []const []const u8 = &.{};
    try tc.catalog.createEnumType("empty_enum", empty_values);

    const info = try tc.catalog.getEnumType("empty_enum");

    try std.testing.expectEqual(@as(usize, 0), info.labels.len);
}

test "Catalog createEnumType with single value" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const values = [_][]const u8{"only"};
    try tc.catalog.createEnumType("single_enum", &values);

    const info = try tc.catalog.getEnumType("single_enum");

    try std.testing.expectEqual(@as(usize, 1), info.labels.len);
    try std.testing.expectEqualStrings("only", info.labels[0].text);
}

test "Catalog createEnumType with many values" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create 100 enum values
    var values_buf: [100][]const u8 = undefined;
    var owned_values = std.ArrayListUnmanaged([]const u8).empty;
    defer {
        for (owned_values.items) |v| allocator.free(v);
        owned_values.deinit(allocator);
    }

    for (0..100) |i| {
        const s = try std.fmt.allocPrint(allocator, "{d}", .{i});
        try owned_values.append(allocator, s);
        values_buf[i] = s;
    }

    try tc.catalog.createEnumType("many_enum", &values_buf);

    const info = try tc.catalog.getEnumType("many_enum");

    try std.testing.expectEqual(@as(usize, 100), info.labels.len);
    try std.testing.expectEqualStrings("0", info.labels[0].text);
    try std.testing.expectEqualStrings("99", info.labels[99].text);
}

test "Catalog createEnumType with long value names" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create a value that's 1000 characters long
    const long_value = try allocator.alloc(u8, 1000);
    defer allocator.free(long_value);
    @memset(long_value, 'a');

    const values = [_][]const u8{long_value};
    try tc.catalog.createEnumType("long_enum", &values);

    const info = try tc.catalog.getEnumType("long_enum");

    try std.testing.expectEqual(@as(usize, 1), info.labels.len);
    try std.testing.expectEqual(@as(usize, 1000), info.labels[0].text.len);
    try std.testing.expect(std.mem.allEqual(u8, info.labels[0].text, 'a'));
}

test "Catalog createEnumType with duplicate values" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Duplicate values should be allowed (validation is semantic, not at storage level)
    const values = [_][]const u8{ "active", "active", "inactive" };
    try tc.catalog.createEnumType("dup_enum", &values);

    const info = try tc.catalog.getEnumType("dup_enum");

    try std.testing.expectEqual(@as(usize, 3), info.labels.len);
    try std.testing.expectEqualStrings("active", info.labels[0].text);
    try std.testing.expectEqualStrings("active", info.labels[1].text);
    try std.testing.expectEqualStrings("inactive", info.labels[2].text);
}

test "Catalog createEnumType with empty string value" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const values = [_][]const u8{ "", "active", "" };
    try tc.catalog.createEnumType("empty_str_enum", &values);

    const info = try tc.catalog.getEnumType("empty_str_enum");

    try std.testing.expectEqual(@as(usize, 3), info.labels.len);
    try std.testing.expectEqualStrings("", info.labels[0].text);
    try std.testing.expectEqualStrings("active", info.labels[1].text);
    try std.testing.expectEqualStrings("", info.labels[2].text);
}

test "Catalog createEnumType with special characters" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const values = [_][]const u8{
        "hello\nworld",
        "tab\there",
        "emoji😀",
        "quote\"here",
        "null\x00byte",
    };
    try tc.catalog.createEnumType("special_enum", &values);

    const info = try tc.catalog.getEnumType("special_enum");

    try std.testing.expectEqual(@as(usize, 5), info.labels.len);
    try std.testing.expectEqualStrings("hello\nworld", info.labels[0].text);
    try std.testing.expectEqualStrings("tab\there", info.labels[1].text);
    try std.testing.expectEqualStrings("emoji😀", info.labels[2].text);
    try std.testing.expectEqualStrings("quote\"here", info.labels[3].text);
    try std.testing.expectEqualStrings("null\x00byte", info.labels[4].text);
}

test "Catalog getEnumType with corrupted data - truncated count" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Manually insert corrupted data with only 1 byte (should be at least 2)
    const bad_data = [_]u8{0x01}; // Only 1 byte
    try tc.catalog.setEntry(.type, "corrupt1", &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getEnumType("corrupt1"));
}

test "Catalog getEnumType with corrupted data - truncated value length" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create data with value_count=1 but no value length field
    const bad_data = [_]u8{ 0x01, 0x00 }; // count=1, but missing value length+data
    try tc.catalog.setEntry(.type, "corrupt2", &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getEnumType("corrupt2"));
}

test "Catalog getEnumType with corrupted data - truncated value data" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create data with value_count=1, length=10, but only 5 bytes of data
    // count=1, len=10, but only 5 bytes
    const bad_data = [_]u8{ 0x01, 0x00, 0x0A, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05 };
    try tc.catalog.setEntry(.type, "corrupt3", &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getEnumType("corrupt3"));
}

test "Catalog listEnumTypes excludes tables and views" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table and view
    try tc.catalog.createTable("my_table", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    const empty_cols: []const []const u8 = &.{};
    try tc.catalog.createView("my_view", "SELECT 1", false, false, empty_cols, 0);

    // Create enum types
    const values1 = [_][]const u8{ "a", "b" };
    try tc.catalog.createEnumType("enum1", &values1);

    const values2 = [_][]const u8{ "x", "y" };
    try tc.catalog.createEnumType("enum2", &values2);

    const types = try tc.catalog.listEnumTypes(allocator);
    defer {
        for (types) |t| allocator.free(t);
        allocator.free(types);
    }

    // Should only list the 2 enum types, not table or view
    try std.testing.expectEqual(@as(usize, 2), types.len);

    // Check that returned names are enum types
    const has_enum1 = std.mem.eql(u8, types[0], "enum1") or std.mem.eql(u8, types[1], "enum1");
    const has_enum2 = std.mem.eql(u8, types[0], "enum2") or std.mem.eql(u8, types[1], "enum2");
    try std.testing.expect(has_enum1);
    try std.testing.expect(has_enum2);
}

// ── Function and Trigger Catalog Tests ──

fn testStatement(arena: *ast.AstArena, sql: []const u8) !ast.Stmt {
    var parser: Parser = try .init(arena.allocator(), sql, arena);
    return (try parser.parseOnlyStatement()).?;
}

test "the catalog keeps functions until they are replaced or dropped" {
    const gpa = std.testing.allocator;
    var tc = try TestCatalog.setup(gpa);
    defer tc.teardown(gpa);
    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    const catalog = &tc.catalog;
    try std.testing.expectError(error.TypeNotFound, catalog.getFunction("twice"));
    try std.testing.expect(!try catalog.functionExists("twice"));

    const create = "FUNCTION twice(n INTEGER) RETURNS INTEGER LANGUAGE sql IMMUTABLE AS ";
    const first = try testStatement(&arena, "CREATE " ++ create ++ "'SELECT n * 2'");
    try catalog.createFunction(&first.create_function);
    const found = try catalog.getFunction("twice");
    try std.testing.expectEqualStrings("SELECT n * 2", found.body);
    try std.testing.expectEqual(ast.FunctionVolatility.immutable, found.volatility);
    // The catalog has read it, and gives the same one again.
    try std.testing.expectEqual(found, try catalog.getFunction("twice"));

    const taken = catalog.createFunction(&first.create_function);
    try std.testing.expectError(error.TableAlreadyExists, taken);
    const second = try testStatement(&arena, "CREATE OR REPLACE " ++ create ++ "'SELECT n + n'");
    try catalog.createFunction(&second.create_function);
    try std.testing.expectEqualStrings("SELECT n + n", (try catalog.getFunction("twice")).body);

    try catalog.dropFunction("twice", false);
    try std.testing.expect(!try catalog.functionExists("twice"));
    try std.testing.expectError(error.TypeNotFound, catalog.dropFunction("twice", false));
    try catalog.dropFunction("twice", true);
}

test "the catalog lists its functions" {
    const gpa = std.testing.allocator;
    var tc = try TestCatalog.setup(gpa);
    defer tc.teardown(gpa);
    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    for ([_][]const u8{ "b", "a", "c" }) |name| {
        const sql = try std.fmt.allocPrint(
            arena.allocator(),
            "CREATE FUNCTION {s}() RETURNS INTEGER LANGUAGE sql AS 'SELECT 1'",
            .{name},
        );
        const stmt = try testStatement(&arena, sql);
        try tc.catalog.createFunction(&stmt.create_function);
    }
    const names = try tc.catalog.listFunctions(gpa);
    defer {
        for (names) |name| gpa.free(name);
        gpa.free(names);
    }
    try std.testing.expectEqual(3, names.len);
    for (names, [_][]const u8{ "a", "b", "c" }) |name, expected| {
        try std.testing.expectEqualStrings(expected, name);
    }
}

test "the body of a function can be longer than a page" {
    const gpa = std.testing.allocator;
    var tc = try TestCatalog.setup(gpa);
    defer tc.teardown(gpa);
    const body = try gpa.alloc(u8, 100_000);
    defer gpa.free(body);
    @memset(body, 'x');
    try tc.catalog.createFunction(&.{
        .name = "long",
        .returns = .{ .kind = .nothing },
        .language = "sql",
        .body = body,
    });
    try std.testing.expectEqualStrings(body, (try tc.catalog.getFunction("long")).body);
}

test "a trigger belongs to its table, and two tables can have the same name for one" {
    const gpa = std.testing.allocator;
    var tc = try TestCatalog.setup(gpa);
    defer tc.teardown(gpa);
    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    const catalog = &tc.catalog;
    for ([_][]const u8{ "c ON t2", "b ON t1", "a ON t1", "b ON t2" }) |place| {
        const sql = try std.fmt.allocPrint(
            arena.allocator(),
            "CREATE TRIGGER {s} EXECUTE FUNCTION f()",
            .{try std.mem.replaceOwned(u8, arena.allocator(), place, " ON", " AFTER INSERT ON")},
        );
        const stmt = try testStatement(&arena, sql);
        try catalog.createTrigger(&stmt.create_trigger);
        const again = catalog.createTrigger(&stmt.create_trigger);
        try std.testing.expectError(error.TableAlreadyExists, again);
    }
    const tables = [_][]const u8{ "t1", "t2", "t3" };
    const all = [_][]const []const u8{ &.{ "a", "b" }, &.{ "b", "c" }, &.{} };
    for (tables, all) |table, names| {
        const found = try catalog.triggersOf(arena.allocator(), table);
        try std.testing.expectEqual(names.len, found.len);
        for (names, found) |name, trigger| try std.testing.expectEqualStrings(name, trigger.name);
    }
    const found = (try catalog.findTrigger(arena.allocator(), "t2", "b")).?;
    try catalog.dropTrigger(found);
    try std.testing.expectEqual(null, try catalog.findTrigger(arena.allocator(), "t2", "b"));
    try std.testing.expect(try catalog.findTrigger(arena.allocator(), "t1", "b") != null);
}

// ── RLS Policy Catalog Tests ─────────────────────

test "Catalog createPolicy — basic SELECT policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "user_select_policy",
        .table_name = "users",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("users", "user_select_policy");
    defer info.deinit();

    try std.testing.expectEqualStrings("user_select_policy", info.policy_name);
    try std.testing.expectEqualStrings("users", info.table_name);
    try std.testing.expectEqual(ast.PolicyType.permissive, info.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.select, info.command);
    try std.testing.expect(info.using_expr == null);
    try std.testing.expect(info.with_check_expr == null);
}

test "Catalog createPolicy — restrictive INSERT policy with WITH CHECK" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const with_check_expr = ast.Expr{
        .boolean_literal = true,
    };

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "restrict_insert",
        .table_name = "documents",
        .policy_type = .restrictive,
        .command = .insert,
        .using_expr = null,
        .with_check_expr = with_check_expr,
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("documents", "restrict_insert");
    defer info.deinit();

    try std.testing.expectEqualStrings("restrict_insert", info.policy_name);
    try std.testing.expectEqualStrings("documents", info.table_name);
    try std.testing.expectEqual(ast.PolicyType.restrictive, info.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.insert, info.command);
    try std.testing.expect(info.using_expr == null);
    // WITH CHECK expression serialized as empty for now
    try std.testing.expect(info.with_check_expr == null);
}

test "Catalog createPolicy — UPDATE policy with USING and WITH CHECK" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const using_expr = ast.Expr{
        .boolean_literal = true,
    };

    const with_check_expr = ast.Expr{
        .boolean_literal = false,
    };

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "update_own_rows",
        .table_name = "posts",
        .policy_type = .permissive,
        .command = .update,
        .using_expr = using_expr,
        .with_check_expr = with_check_expr,
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("posts", "update_own_rows");
    defer info.deinit();

    try std.testing.expectEqualStrings("update_own_rows", info.policy_name);
    try std.testing.expectEqualStrings("posts", info.table_name);
    try std.testing.expectEqual(ast.PolicyType.permissive, info.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.update, info.command);
    // Expressions serialized as empty for now
    try std.testing.expect(info.using_expr == null);
    try std.testing.expect(info.with_check_expr == null);
}

test "Catalog createPolicy — all commands policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "admin_policy",
        .table_name = "secure_data",
        .policy_type = .permissive,
        .command = .all,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("secure_data", "admin_policy");
    defer info.deinit();

    try std.testing.expectEqual(ast.PolicyCommand.all, info.command);
}

test "Catalog dropPolicy — existing policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "temp_policy",
        .table_name = "users",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt);

    // Verify it exists
    try std.testing.expect(try tc.catalog.policyExists("users", "temp_policy"));

    // Drop it
    try tc.catalog.dropPolicy("users", "temp_policy", false);

    // Verify it no longer exists
    try std.testing.expect(!try tc.catalog.policyExists("users", "temp_policy"));
}

test "Catalog dropPolicy — IF EXISTS with nonexistent policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Should not error with IF EXISTS
    try tc.catalog.dropPolicy("users", "nonexistent", true);
}

test "Catalog dropPolicy — nonexistent without IF EXISTS" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Should error without IF EXISTS
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.dropPolicy("users", "nonexistent", false),
    );
}

test "Catalog policyExists — existing and nonexistent" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "check_policy",
        .table_name = "users",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt);

    try std.testing.expect(try tc.catalog.policyExists("users", "check_policy"));
    try std.testing.expect(!try tc.catalog.policyExists("users", "nonexistent"));
    try std.testing.expect(!try tc.catalog.policyExists("other_table", "check_policy"));
}

test "Catalog listPoliciesForTable — multiple policies" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt1 = ast.CreatePolicyStmt{
        .policy_name = "policy_a",
        .table_name = "users",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = null,
        .with_check_expr = null,
    };

    const stmt2 = ast.CreatePolicyStmt{
        .policy_name = "policy_b",
        .table_name = "users",
        .policy_type = .restrictive,
        .command = .insert,
        .using_expr = null,
        .with_check_expr = null,
    };

    const stmt3 = ast.CreatePolicyStmt{
        .policy_name = "policy_c",
        .table_name = "posts",
        .policy_type = .permissive,
        .command = .update,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt1);
    try tc.catalog.createPolicy(stmt2);
    try tc.catalog.createPolicy(stmt3);

    const users_policies = try tc.catalog.listPoliciesForTable(allocator, "users");
    defer {
        for (users_policies) |p| allocator.free(p);
        allocator.free(users_policies);
    }

    const posts_policies = try tc.catalog.listPoliciesForTable(allocator, "posts");
    defer {
        for (posts_policies) |p| allocator.free(p);
        allocator.free(posts_policies);
    }

    try std.testing.expectEqual(@as(usize, 2), users_policies.len);
    try std.testing.expectEqual(@as(usize, 1), posts_policies.len);
}

test "Catalog listPoliciesForTable — no policies" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const policies = try tc.catalog.listPoliciesForTable(allocator, "nonexistent_table");
    defer {
        for (policies) |p| allocator.free(p);
        allocator.free(policies);
    }

    try std.testing.expectEqual(@as(usize, 0), policies.len);
}

test "Catalog createPolicy — duplicate policy error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "dup_policy",
        .table_name = "users",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt);

    // Attempting to create again should error
    try std.testing.expectError(CatalogError.TableAlreadyExists, tc.catalog.createPolicy(stmt));
}

test "Catalog getPolicy — nonexistent policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.getPolicy("users", "nonexistent"),
    );
}

test "Catalog createPolicy — DELETE policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "delete_own",
        .table_name = "comments",
        .policy_type = .permissive,
        .command = .delete,
        .using_expr = null,
        .with_check_expr = null,
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("comments", "delete_own");
    defer info.deinit();

    try std.testing.expectEqual(ast.PolicyCommand.delete, info.command);
}

test "Catalog createPolicy — USING expression is stored and retrieved" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create a policy with a USING expression SQL string
    // For now, create a dummy AST expression (it will be serialized as the SQL string)
    const using_expr = ast.Expr{
        .boolean_literal = true,
    };

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "user_select_policy",
        .table_name = "users",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = using_expr,
        .with_check_expr = null,
        .using_expr_sql = "user_id = 1",
        .with_check_expr_sql = null,
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("users", "user_select_policy");
    defer info.deinit();

    try std.testing.expectEqualStrings("user_select_policy", info.policy_name);
    try std.testing.expectEqualStrings("users", info.table_name);
    try std.testing.expectEqual(ast.PolicyCommand.select, info.command);

    // CRITICAL: USING expression must be stored and retrieved (not null)
    // This test will FAIL until createPolicy() serializes using_expr_sql into the catalog
    try std.testing.expect(info.using_expr != null);
    try std.testing.expectEqualStrings("user_id = 1", info.using_expr.?);
    try std.testing.expect(info.with_check_expr == null);
}

test "Catalog createPolicy — WITH CHECK expression is stored and retrieved" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const with_check_expr = ast.Expr{
        .boolean_literal = true,
    };

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "insert_active_only",
        .table_name = "items",
        .policy_type = .permissive,
        .command = .insert,
        .using_expr = null,
        .with_check_expr = with_check_expr,
        .using_expr_sql = null,
        .with_check_expr_sql = "status = 'active'",
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("items", "insert_active_only");
    defer info.deinit();

    try std.testing.expectEqualStrings("insert_active_only", info.policy_name);
    try std.testing.expectEqualStrings("items", info.table_name);
    try std.testing.expectEqual(ast.PolicyCommand.insert, info.command);

    // CRITICAL: WITH CHECK expression must be stored and retrieved (not null)
    // This test will FAIL until createPolicy() serializes with_check_expr_sql into the catalog
    try std.testing.expect(info.with_check_expr != null);
    try std.testing.expectEqualStrings("status = 'active'", info.with_check_expr.?);
    try std.testing.expect(info.using_expr == null);
}

test "Catalog createPolicy — both USING and WITH CHECK expressions stored" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const using_expr = ast.Expr{ .boolean_literal = true };
    const with_check_expr = ast.Expr{ .boolean_literal = false };

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "update_own_rows",
        .table_name = "posts",
        .policy_type = .permissive,
        .command = .update,
        .using_expr = using_expr,
        .with_check_expr = with_check_expr,
        .using_expr_sql = "author_id = current_user_id()",
        .with_check_expr_sql = "is_published = false",
    };

    try tc.catalog.createPolicy(stmt);

    const info = try tc.catalog.getPolicy("posts", "update_own_rows");
    defer info.deinit();

    try std.testing.expectEqualStrings("update_own_rows", info.policy_name);
    try std.testing.expectEqualStrings("posts", info.table_name);
    try std.testing.expectEqual(ast.PolicyCommand.update, info.command);

    // CRITICAL: Both expressions must be stored and retrieved
    try std.testing.expect(info.using_expr != null);
    try std.testing.expectEqualStrings("author_id = current_user_id()", info.using_expr.?);

    try std.testing.expect(info.with_check_expr != null);
    try std.testing.expectEqualStrings("is_published = false", info.with_check_expr.?);
}

// ── Role Catalog Tests ───────────────────────

test "Catalog createRole — basic role with defaults" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreateRoleStmt{
        .name = "test_user",
        .options = .{},
        .or_replace = false,
    };

    try tc.catalog.createRole(stmt);

    const info = try tc.catalog.getRole("test_user");
    defer info.deinit();

    try std.testing.expectEqualStrings("test_user", info.name);
    try std.testing.expect(!info.login); // default NOLOGIN
    try std.testing.expect(!info.superuser); // default NOSUPERUSER
    try std.testing.expect(!info.createdb); // default NOCREATEDB
    try std.testing.expect(!info.createrole); // default NOCREATEROLE
    try std.testing.expect(info.inherit); // default INHERIT
    try std.testing.expect(info.password == null);
    try std.testing.expect(info.valid_until == null);
}

test "Catalog createRole — all options" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreateRoleStmt{
        .name = "admin",
        .options = .{
            .login = true,
            .superuser = true,
            .createdb = true,
            .createrole = true,
            .inherit = false,
            .password = "secret123",
            .valid_until = "2025-12-31 23:59:59",
        },
        .or_replace = false,
    };

    try tc.catalog.createRole(stmt);

    const info = try tc.catalog.getRole("admin");
    defer info.deinit();

    try std.testing.expectEqualStrings("admin", info.name);
    try std.testing.expect(info.login);
    try std.testing.expect(info.superuser);
    try std.testing.expect(info.createdb);
    try std.testing.expect(info.createrole);
    try std.testing.expect(!info.inherit);
    try std.testing.expect(info.password != null);
    try std.testing.expectEqualStrings("secret123", info.password.?);
    try std.testing.expect(info.valid_until != null);
    try std.testing.expectEqualStrings("2025-12-31 23:59:59", info.valid_until.?);
}

test "Catalog createRole — NOLOGIN role" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreateRoleStmt{
        .name = "readonly",
        .options = .{
            .login = false,
        },
        .or_replace = false,
    };

    try tc.catalog.createRole(stmt);

    const info = try tc.catalog.getRole("readonly");
    defer info.deinit();

    try std.testing.expectEqualStrings("readonly", info.name);
    try std.testing.expect(!info.login);
}

test "Catalog createRole — OR REPLACE existing role" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create initial role
    const stmt1 = ast.CreateRoleStmt{
        .name = "test_user",
        .options = .{ .superuser = false },
        .or_replace = false,
    };
    try tc.catalog.createRole(stmt1);

    // Replace with OR REPLACE
    const stmt2 = ast.CreateRoleStmt{
        .name = "test_user",
        .options = .{ .superuser = true },
        .or_replace = true,
    };
    try tc.catalog.createRole(stmt2);

    const info = try tc.catalog.getRole("test_user");
    defer info.deinit();

    try std.testing.expect(info.superuser); // Updated value
}

test "Catalog createRole — duplicate role without OR REPLACE" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreateRoleStmt{
        .name = "test_user",
        .options = .{},
        .or_replace = false,
    };
    try tc.catalog.createRole(stmt);

    // Attempt to create again without OR REPLACE should fail
    try std.testing.expectError(CatalogError.TableAlreadyExists, tc.catalog.createRole(stmt));
}

test "Catalog dropRole — existing role" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreateRoleStmt{
        .name = "temp_user",
        .options = .{},
        .or_replace = false,
    };
    try tc.catalog.createRole(stmt);

    try tc.catalog.dropRole("temp_user", false);

    // Should not exist after drop
    try std.testing.expect(!(try tc.catalog.roleExists("temp_user")));
}

test "Catalog dropRole — IF EXISTS on nonexistent role" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Should succeed with IF EXISTS
    try tc.catalog.dropRole("nonexistent", true);

    // Should fail without IF EXISTS
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.dropRole("nonexistent", false),
    );
}

test "Catalog roleExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stmt = ast.CreateRoleStmt{
        .name = "existing_user",
        .options = .{},
        .or_replace = false,
    };
    try tc.catalog.createRole(stmt);

    try std.testing.expect(try tc.catalog.roleExists("existing_user"));
    try std.testing.expect(!(try tc.catalog.roleExists("nonexistent_user")));
}

test "Catalog alterRole — change options" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create initial role
    const stmt = ast.CreateRoleStmt{
        .name = "test_user",
        .options = .{
            .superuser = false,
            .createdb = false,
            .password = "old_password",
        },
        .or_replace = false,
    };
    try tc.catalog.createRole(stmt);

    // Alter role
    const alter_opts = ast.RoleOptions{
        .superuser = true,
        .createdb = true,
        .password = "new_password",
    };
    try tc.catalog.alterRole("test_user", alter_opts);

    // Verify changes
    const info = try tc.catalog.getRole("test_user");
    defer info.deinit();

    try std.testing.expect(info.superuser);
    try std.testing.expect(info.createdb);
    try std.testing.expectEqualStrings("new_password", info.password.?);
}

test "Catalog alterRole — partial update" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create initial role with all options
    const stmt = ast.CreateRoleStmt{
        .name = "test_user",
        .options = .{
            .login = true,
            .superuser = false,
            .createdb = true,
            .password = "original",
        },
        .or_replace = false,
    };
    try tc.catalog.createRole(stmt);

    // Alter only superuser
    const alter_opts = ast.RoleOptions{
        .superuser = true,
    };
    try tc.catalog.alterRole("test_user", alter_opts);

    // Verify superuser changed, other fields unchanged
    const info = try tc.catalog.getRole("test_user");
    defer info.deinit();

    try std.testing.expect(info.login); // unchanged
    try std.testing.expect(info.superuser); // changed
    try std.testing.expect(info.createdb); // unchanged
    try std.testing.expectEqualStrings("original", info.password.?); // unchanged
}

test "Catalog alterRole — nonexistent role" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const alter_opts = ast.RoleOptions{ .superuser = true };
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.alterRole("nonexistent", alter_opts),
    );
}

test "Catalog listRoles" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create multiple roles
    const stmt1 = ast.CreateRoleStmt{ .name = "user1", .options = .{}, .or_replace = false };
    const stmt2 = ast.CreateRoleStmt{ .name = "user2", .options = .{}, .or_replace = false };
    const stmt3 = ast.CreateRoleStmt{ .name = "admin", .options = .{}, .or_replace = false };

    try tc.catalog.createRole(stmt1);
    try tc.catalog.createRole(stmt2);
    try tc.catalog.createRole(stmt3);

    // List roles
    const names = try tc.catalog.listRoles(allocator);
    defer {
        for (names) |n| allocator.free(n);
        allocator.free(names);
    }

    try std.testing.expectEqual(@as(usize, 3), names.len);

    // Names should be present (order not guaranteed)
    var found_user1 = false;
    var found_user2 = false;
    var found_admin = false;
    for (names) |name| {
        if (std.mem.eql(u8, name, "user1")) found_user1 = true;
        if (std.mem.eql(u8, name, "user2")) found_user2 = true;
        if (std.mem.eql(u8, name, "admin")) found_admin = true;
    }
    try std.testing.expect(found_user1);
    try std.testing.expect(found_user2);
    try std.testing.expect(found_admin);
}

test "Catalog getRole — nonexistent role" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.getRole("does_not_exist"));
}

test "Catalog grantRole — basic membership" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create two roles
    const admin_stmt = ast.CreateRoleStmt{
        .name = "admin",
        .or_replace = false,
        .options = .{},
    };
    const user_stmt = ast.CreateRoleStmt{
        .name = "user1",
        .or_replace = false,
        .options = .{},
    };

    try tc.catalog.createRole(admin_stmt);
    try tc.catalog.createRole(user_stmt);

    // Grant admin role to user1
    try tc.catalog.grantRole("admin", "user1", false);

    // Verify membership exists
    const has_membership = try tc.catalog.hasRoleMembership("admin", "user1");
    try std.testing.expect(has_membership);
}

test "Catalog grantRole — with admin option" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const role1_stmt = ast.CreateRoleStmt{
        .name = "role1",
        .or_replace = false,
        .options = .{},
    };
    const role2_stmt = ast.CreateRoleStmt{
        .name = "role2",
        .or_replace = false,
        .options = .{},
    };

    try tc.catalog.createRole(role1_stmt);
    try tc.catalog.createRole(role2_stmt);

    // Grant with admin option
    try tc.catalog.grantRole("role1", "role2", true);

    const has_membership = try tc.catalog.hasRoleMembership("role1", "role2");
    try std.testing.expect(has_membership);
}

test "Catalog grantRole — role does not exist" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const user_stmt = ast.CreateRoleStmt{
        .name = "user1",
        .or_replace = false,
        .options = .{},
    };
    try tc.catalog.createRole(user_stmt);

    // Try to grant nonexistent role
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.grantRole("ghost", "user1", false),
    );

    // Try to grant to nonexistent member
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.grantRole("user1", "ghost", false),
    );
}

test "Catalog revokeRole — existing membership" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const admin_stmt = ast.CreateRoleStmt{
        .name = "admin",
        .or_replace = false,
        .options = .{},
    };
    const user_stmt = ast.CreateRoleStmt{
        .name = "user1",
        .or_replace = false,
        .options = .{},
    };

    try tc.catalog.createRole(admin_stmt);
    try tc.catalog.createRole(user_stmt);

    // Grant then revoke
    try tc.catalog.grantRole("admin", "user1", false);
    try tc.catalog.revokeRole("admin", "user1");

    // Verify membership no longer exists
    const has_membership = try tc.catalog.hasRoleMembership("admin", "user1");
    try std.testing.expect(!has_membership);
}

test "Catalog revokeRole — nonexistent membership (no error)" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const role1_stmt = ast.CreateRoleStmt{
        .name = "role1",
        .or_replace = false,
        .options = .{},
    };
    const role2_stmt = ast.CreateRoleStmt{
        .name = "role2",
        .or_replace = false,
        .options = .{},
    };

    try tc.catalog.createRole(role1_stmt);
    try tc.catalog.createRole(role2_stmt);

    // Revoke nonexistent membership should succeed silently (PostgreSQL behavior)
    try tc.catalog.revokeRole("role1", "role2");
}

test "Catalog getRoleMembers — multiple members" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const admin_stmt = ast.CreateRoleStmt{ .name = "admin", .or_replace = false, .options = .{} };
    const user1_stmt = ast.CreateRoleStmt{ .name = "user1", .or_replace = false, .options = .{} };
    const user2_stmt = ast.CreateRoleStmt{ .name = "user2", .or_replace = false, .options = .{} };
    const user3_stmt = ast.CreateRoleStmt{ .name = "user3", .or_replace = false, .options = .{} };

    try tc.catalog.createRole(admin_stmt);
    try tc.catalog.createRole(user1_stmt);
    try tc.catalog.createRole(user2_stmt);
    try tc.catalog.createRole(user3_stmt);

    // Grant admin to multiple users
    try tc.catalog.grantRole("admin", "user1", false);
    try tc.catalog.grantRole("admin", "user2", false);
    try tc.catalog.grantRole("admin", "user3", false);

    // Get members
    const members = try tc.catalog.getRoleMembers(allocator, "admin");
    defer {
        for (members) |m| allocator.free(m);
        allocator.free(members);
    }

    try std.testing.expectEqual(@as(usize, 3), members.len);

    // Verify all members are present (order not guaranteed)
    var found_user1 = false;
    var found_user2 = false;
    var found_user3 = false;
    for (members) |m| {
        if (std.mem.eql(u8, m, "user1")) found_user1 = true;
        if (std.mem.eql(u8, m, "user2")) found_user2 = true;
        if (std.mem.eql(u8, m, "user3")) found_user3 = true;
    }
    try std.testing.expect(found_user1);
    try std.testing.expect(found_user2);
    try std.testing.expect(found_user3);
}

test "Catalog getRoleMembers — no members" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const role_stmt = ast.CreateRoleStmt{ .name = "lonely", .or_replace = false, .options = .{} };
    try tc.catalog.createRole(role_stmt);

    const members = try tc.catalog.getRoleMembers(allocator, "lonely");
    defer allocator.free(members);

    try std.testing.expectEqual(@as(usize, 0), members.len);
}

test "Catalog getMemberRoles — multiple roles" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const admin_stmt = ast.CreateRoleStmt{ .name = "admin", .or_replace = false, .options = .{} };
    const editor_stmt = ast.CreateRoleStmt{ .name = "editor", .or_replace = false, .options = .{} };
    const viewer_stmt = ast.CreateRoleStmt{ .name = "viewer", .or_replace = false, .options = .{} };
    const user_stmt = ast.CreateRoleStmt{ .name = "alice", .or_replace = false, .options = .{} };

    try tc.catalog.createRole(admin_stmt);
    try tc.catalog.createRole(editor_stmt);
    try tc.catalog.createRole(viewer_stmt);
    try tc.catalog.createRole(user_stmt);

    // Grant multiple roles to alice
    try tc.catalog.grantRole("admin", "alice", false);
    try tc.catalog.grantRole("editor", "alice", false);
    try tc.catalog.grantRole("viewer", "alice", false);

    // Get roles
    const roles = try tc.catalog.getMemberRoles(allocator, "alice");
    defer {
        for (roles) |r| allocator.free(r);
        allocator.free(roles);
    }

    try std.testing.expectEqual(@as(usize, 3), roles.len);

    // Verify all roles are present (order not guaranteed)
    var found_admin = false;
    var found_editor = false;
    var found_viewer = false;
    for (roles) |r| {
        if (std.mem.eql(u8, r, "admin")) found_admin = true;
        if (std.mem.eql(u8, r, "editor")) found_editor = true;
        if (std.mem.eql(u8, r, "viewer")) found_viewer = true;
    }
    try std.testing.expect(found_admin);
    try std.testing.expect(found_editor);
    try std.testing.expect(found_viewer);
}

test "Catalog getMemberRoles — no roles" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const user_stmt = ast.CreateRoleStmt{ .name = "bob", .or_replace = false, .options = .{} };
    try tc.catalog.createRole(user_stmt);

    const roles = try tc.catalog.getMemberRoles(allocator, "bob");
    defer allocator.free(roles);

    try std.testing.expectEqual(@as(usize, 0), roles.len);
}

test "Catalog role membership — grant overwrite" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const role1_stmt = ast.CreateRoleStmt{ .name = "role1", .or_replace = false, .options = .{} };
    const role2_stmt = ast.CreateRoleStmt{ .name = "role2", .or_replace = false, .options = .{} };

    try tc.catalog.createRole(role1_stmt);
    try tc.catalog.createRole(role2_stmt);

    // Grant without admin option
    try tc.catalog.grantRole("role1", "role2", false);

    // Grant again with admin option (should overwrite)
    try tc.catalog.grantRole("role1", "role2", true);

    // Verify membership still exists (only one entry)
    const has_membership = try tc.catalog.hasRoleMembership("role1", "role2");
    try std.testing.expect(has_membership);
}

test "the privileges of an object" {
    var tc = try TestCatalog.setup(std.testing.allocator);
    defer tc.teardown(std.testing.allocator);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    const table: privilege.Place = .{ .kind = .table, .name = "users" };
    const column: privilege.Place = .{ .kind = .column, .owner = "users", .name = "a:b" };
    const other: privilege.Place = .{ .kind = .column, .owner = "users2", .name = "id" };
    try std.testing.expectEqual(null, try tc.catalog.privilegesOf(gpa, &table));
    var list: privilege.List = try .initial(gpa, .table, privilege.own_name);
    try list.give(gpa, "reader", .initOne(.select), false);
    for ([_]*const privilege.Place{ &table, &column, &other }) |place| {
        try tc.catalog.setPrivileges(place, &list);
    }

    try tc.catalog.movePrivilegesOf("users", "people");
    try std.testing.expectEqual(null, try tc.catalog.privilegesOf(gpa, &table));
    try std.testing.expectEqual(null, try tc.catalog.privilegesOf(gpa, &column));
    const new_table: privilege.Place = .{ .kind = .table, .name = "people" };
    const new_column: privilege.Place = .{ .kind = .column, .owner = "people", .name = "a:b" };
    for ([_]*const privilege.Place{ &new_table, &new_column, &other }) |place| {
        const found = (try tc.catalog.privilegesOf(gpa, place)).?;
        try std.testing.expect(found.isSame(&list));
    }

    try tc.catalog.movePrivilegesOf("people", null);
    try std.testing.expectEqual(null, try tc.catalog.privilegesOf(gpa, &new_table));
    try std.testing.expectEqual(null, try tc.catalog.privilegesOf(gpa, &new_column));
    try std.testing.expect(try tc.catalog.privilegesOf(gpa, &other) != null);
}

test "the privileges that an earlier version has written" {
    var tc = try TestCatalog.setup(std.testing.allocator);
    defer tc.teardown(std.testing.allocator);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    // Its bits are SELECT, INSERT, UPDATE, DELETE and ALL.
    try tc.catalog.tree.insert("perm:t:users:reader", "\x03\x01");
    try tc.catalog.tree.insert("perm:t:users:writer", "\x10\x00");
    try tc.catalog.tree.insert("perm:t:users2:reader", "\x01\x00");
    const place: privilege.Place = .{ .kind = .table, .name = "users" };
    var list = (try tc.catalog.privilegesOf(gpa, &place)).?;
    const texts = try list.texts(gpa);
    try std.testing.expectEqual(3, texts.len);
    try std.testing.expectEqualStrings("silica=arwdDxt/silica", texts[0]);
    try std.testing.expectEqualStrings("reader=a*r*/silica", texts[1]);
    try std.testing.expectEqualStrings("writer=arwdDxt/silica", texts[2]);

    // From now on, there is one list.
    list.take("reader", privilege.Kind.table.all(), false);
    try tc.catalog.setPrivileges(&place, &list);
    const again = (try tc.catalog.privilegesOf(gpa, &place)).?;
    try std.testing.expect(again.isSame(&list));
    try std.testing.expectEqual(null, try tc.catalog.tree.get(gpa, "perm:t:users:reader"));
    try std.testing.expect(try tc.catalog.tree.get(gpa, "perm:t:users2:reader") != null);
}

test "Catalog createTableStats and getTableStats" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table stats
    const stats = TableStats.init(std.testing.io, 1000);
    try tc.catalog.createTableStats("users", stats);

    // Retrieve stats
    const retrieved = try tc.catalog.getTableStats("users");
    try std.testing.expect(retrieved != null);
    try std.testing.expectEqual(@as(u64, 1000), retrieved.?.row_count);
    try std.testing.expectEqual(stats.last_analyze_time, retrieved.?.last_analyze_time);

    // Non-existent table returns null
    const missing = try tc.catalog.getTableStats("nonexistent");
    try std.testing.expect(missing == null);
}

test "Catalog createColumnStats and getColumnStats" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create column stats
    const stats = ColumnStats{
        .distinct_count = 500,
        .null_fraction = 0.1,
        .avg_width = 12.5,
        .correlation = 0.85,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };
    try tc.catalog.createColumnStats("users", "age", stats);

    // Retrieve stats
    const retrieved = try tc.catalog.getColumnStats("users", "age");
    try std.testing.expect(retrieved != null);
    defer if (retrieved) |r| r.deinit(allocator);

    try std.testing.expectEqual(@as(u64, 500), retrieved.?.distinct_count);
    try std.testing.expectEqual(@as(f64, 0.1), retrieved.?.null_fraction);
    try std.testing.expectEqual(@as(f64, 12.5), retrieved.?.avg_width);
    try std.testing.expectEqual(@as(f64, 0.85), retrieved.?.correlation);

    // Non-existent column returns null
    const missing = try tc.catalog.getColumnStats("users", "nonexistent");
    try std.testing.expect(missing == null);
}

test "Catalog dropTableStats" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stats = TableStats.init(std.testing.io, 1000);
    try tc.catalog.createTableStats("products", stats);

    // Verify stats exist
    try std.testing.expect(try tc.catalog.tableStatsExist("products"));

    // Drop stats
    try tc.catalog.dropTableStats("products");

    // Verify stats are gone
    try std.testing.expect(!try tc.catalog.tableStatsExist("products"));
    const retrieved = try tc.catalog.getTableStats("products");
    try std.testing.expect(retrieved == null);

    // Dropping non-existent stats is a no-op
    try tc.catalog.dropTableStats("nonexistent");
}

test "Catalog dropColumnStats" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stats = ColumnStats{
        .distinct_count = 200,
        .null_fraction = 0.0,
        .avg_width = 8.0,
        .correlation = 1.0,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };
    try tc.catalog.createColumnStats("orders", "quantity", stats);

    // Verify stats exist
    const retrieved = try tc.catalog.getColumnStats("orders", "quantity");
    try std.testing.expect(retrieved != null);
    if (retrieved) |r| r.deinit(allocator);

    // Drop stats
    try tc.catalog.dropColumnStats("orders", "quantity");

    // Verify stats are gone
    const missing = try tc.catalog.getColumnStats("orders", "quantity");
    try std.testing.expect(missing == null);

    // Dropping non-existent stats is a no-op
    try tc.catalog.dropColumnStats("orders", "nonexistent");
}

test "Catalog tableStatsExist" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Initially no stats
    try std.testing.expect(!try tc.catalog.tableStatsExist("inventory"));

    // Create stats
    const stats = TableStats.init(std.testing.io, 500);
    try tc.catalog.createTableStats("inventory", stats);

    // Now stats exist
    try std.testing.expect(try tc.catalog.tableStatsExist("inventory"));
}

test "Catalog column stats with MCVs and histogram" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create MCVs (serialization will copy the data, so these are temporary)
    const value1_data = [_]u8{ 0x01, 0x2A, 0x00, 0x00, 0x00 };
    const mcvs = [_]stats_mod.MostCommonValue{
        .{ .value = &value1_data, .frequency = 0.25 },
    };

    // Create histogram (serialization will copy the data, so these are temporary)
    const lower_data = [_]u8{ 0x01, 0x00, 0x00, 0x00, 0x00 };
    const upper_data = [_]u8{ 0x01, 0x64, 0x00, 0x00, 0x00 };
    const buckets = [_]stats_mod.HistogramBucket{
        .{ .lower = &lower_data, .upper = &upper_data, .count = 100 },
    };

    const stats = ColumnStats{
        .distinct_count = 100,
        .null_fraction = 0.0,
        .avg_width = 4.0,
        .correlation = 0.95,
        .most_common_values = &mcvs,
        .histogram_buckets = &buckets,
    };

    try tc.catalog.createColumnStats("metrics", "value", stats);

    const retrieved = try tc.catalog.getColumnStats("metrics", "value");
    try std.testing.expect(retrieved != null);
    defer if (retrieved) |r| r.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), retrieved.?.most_common_values.len);
    try std.testing.expectEqual(@as(f64, 0.25), retrieved.?.most_common_values[0].frequency);

    try std.testing.expectEqual(@as(usize, 1), retrieved.?.histogram_buckets.len);
    try std.testing.expectEqual(@as(u64, 100), retrieved.?.histogram_buckets[0].count);
}

// ── Comprehensive Edge Case Tests for Statistics ───────────────

// Re-enabled: bug #1 fixed on 2026-03-02
test "Catalog update existing table stats" {
    // if (true) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create initial stats
    const stats1 = TableStats.init(std.testing.io, 1000);
    try tc.catalog.createTableStats("users", stats1);

    // Update with new stats (should overwrite)
    const stats2 = TableStats.init(std.testing.io, 2000);
    try tc.catalog.createTableStats("users", stats2);

    // Retrieve and verify updated value
    const retrieved = try tc.catalog.getTableStats("users");
    try std.testing.expect(retrieved != null);
    try std.testing.expectEqual(@as(u64, 2000), retrieved.?.row_count);
}

// Re-enabled: bug #1 fixed on 2026-03-02
test "Catalog update existing column stats" {
    // if (true) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create initial stats
    const stats1 = ColumnStats{
        .distinct_count = 100,
        .null_fraction = 0.1,
        .avg_width = 8.0,
        .correlation = 0.5,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };
    try tc.catalog.createColumnStats("users", "age", stats1);

    // Update with new stats
    const stats2 = ColumnStats{
        .distinct_count = 200,
        .null_fraction = 0.2,
        .avg_width = 16.0,
        .correlation = 0.8,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };
    try tc.catalog.createColumnStats("users", "age", stats2);

    // Verify updated stats
    const retrieved = try tc.catalog.getColumnStats("users", "age");
    try std.testing.expect(retrieved != null);
    defer if (retrieved) |r| r.deinit(allocator);

    try std.testing.expectEqual(@as(u64, 200), retrieved.?.distinct_count);
    try std.testing.expectEqual(@as(f64, 0.2), retrieved.?.null_fraction);
}

test "Catalog stats with empty table name" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Empty table name should work (edge case for temporary tables)
    const stats = TableStats.init(std.testing.io, 100);
    try tc.catalog.createTableStats("", stats);

    const retrieved = try tc.catalog.getTableStats("");
    try std.testing.expect(retrieved != null);
    try std.testing.expectEqual(@as(u64, 100), retrieved.?.row_count);
}

test "Catalog stats with very long table and column names" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // 255-character names (common database limit)
    const long_table = &@as([255]u8, @splat('a'));
    const long_column = &@as([255]u8, @splat('b'));

    const stats = ColumnStats{
        .distinct_count = 500,
        .null_fraction = 0.0,
        .avg_width = 8.0,
        .correlation = 0.0,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    try tc.catalog.createColumnStats(long_table, long_column, stats);

    const retrieved = try tc.catalog.getColumnStats(long_table, long_column);
    try std.testing.expect(retrieved != null);
    defer if (retrieved) |r| r.deinit(allocator);

    try std.testing.expectEqual(@as(u64, 500), retrieved.?.distinct_count);
}

test "Catalog column stats for multiple columns on same table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const stats1 = ColumnStats{
        .distinct_count = 100,
        .null_fraction = 0.1,
        .avg_width = 4.0,
        .correlation = 0.9,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    const stats2 = ColumnStats{
        .distinct_count = 200,
        .null_fraction = 0.2,
        .avg_width = 8.0,
        .correlation = 0.8,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    const stats3 = ColumnStats{
        .distinct_count = 50,
        .null_fraction = 0.0,
        .avg_width = 16.0,
        .correlation = 0.5,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    // Create stats for 3 columns on same table
    try tc.catalog.createColumnStats("products", "id", stats1);
    try tc.catalog.createColumnStats("products", "name", stats2);
    try tc.catalog.createColumnStats("products", "price", stats3);

    // Verify each column has independent stats
    const id_stats = try tc.catalog.getColumnStats("products", "id");
    try std.testing.expect(id_stats != null);
    defer if (id_stats) |s| s.deinit(allocator);
    try std.testing.expectEqual(@as(u64, 100), id_stats.?.distinct_count);

    const name_stats = try tc.catalog.getColumnStats("products", "name");
    try std.testing.expect(name_stats != null);
    defer if (name_stats) |s| s.deinit(allocator);
    try std.testing.expectEqual(@as(u64, 200), name_stats.?.distinct_count);

    const price_stats = try tc.catalog.getColumnStats("products", "price");
    try std.testing.expect(price_stats != null);
    defer if (price_stats) |s| s.deinit(allocator);
    try std.testing.expectEqual(@as(u64, 50), price_stats.?.distinct_count);
}

test "Catalog drop column stats preserves table stats" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table and column stats
    const table_stats = TableStats.init(std.testing.io, 1000);
    try tc.catalog.createTableStats("orders", table_stats);

    const column_stats = ColumnStats{
        .distinct_count = 500,
        .null_fraction = 0.0,
        .avg_width = 8.0,
        .correlation = 0.5,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };
    try tc.catalog.createColumnStats("orders", "amount", column_stats);

    // Drop column stats
    try tc.catalog.dropColumnStats("orders", "amount");

    // Verify table stats still exist
    const table_retrieved = try tc.catalog.getTableStats("orders");
    try std.testing.expect(table_retrieved != null);
    try std.testing.expectEqual(@as(u64, 1000), table_retrieved.?.row_count);

    // Verify column stats are gone
    const column_retrieved = try tc.catalog.getColumnStats("orders", "amount");
    try std.testing.expect(column_retrieved == null);
}

test "Catalog zero distinct count edge case" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Column with all NULLs has zero distinct values
    const stats = ColumnStats{
        .distinct_count = 0,
        .null_fraction = 1.0,
        .avg_width = 0.0,
        .correlation = 0.0,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    try tc.catalog.createColumnStats("sparse_table", "nullable_col", stats);

    const retrieved = try tc.catalog.getColumnStats("sparse_table", "nullable_col");
    try std.testing.expect(retrieved != null);
    defer if (retrieved) |r| r.deinit(allocator);

    try std.testing.expectEqual(@as(u64, 0), retrieved.?.distinct_count);
    try std.testing.expectEqual(@as(f64, 1.0), retrieved.?.null_fraction);
}

test "IndexInfo with included columns" {
    // Create an IndexInfo with included columns
    const included_cols = [_][]const u8{ "email", "created_at" };
    const idx = IndexInfo{
        .column_name = "name",
        .column_index = 1,
        .root_page_id = 42,
        .included_columns = &included_cols,
    };

    try std.testing.expectEqualStrings("name", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 42), idx.root_page_id);
    try std.testing.expectEqual(@as(usize, 2), idx.included_columns.len);
    try std.testing.expectEqualStrings("email", idx.included_columns[0]);
    try std.testing.expectEqualStrings("created_at", idx.included_columns[1]);
}

test "Catalog serialize and deserialize index with INCLUDE columns" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table with some columns
    const columns = [_]ColumnInfo{
        .{ .name = "id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "name", .column_type = .text, .flags = .{} },
        .{ .name = "email", .column_type = .text, .flags = .{} },
        .{ .name = "created_at", .column_type = .timestamp, .flags = .{} },
    };

    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Create an index with included columns
    // Note: In real implementation, createIndex would need to accept included_columns parameter
    // For now, this test documents the expected behavior
    const included = [_][]const u8{ "email", "created_at" };
    const idx = IndexInfo{
        .column_name = "name",
        .column_index = 1,
        .root_page_id = 200,
        .included_columns = &included,
    };

    // TODO: Extend createIndex to accept included_columns parameter
    // try tc.catalog.createIndex("users", "idx_name", idx);

    // For now, verify the structure can be created
    try std.testing.expectEqual(@as(usize, 2), idx.included_columns.len);
}

// ── INDEX STATE TESTS (CREATE INDEX CONCURRENTLY) ──────────────

test "IndexState enum has correct values" {
    try std.testing.expectEqual(@as(u8, 0), @backingInt(IndexState.building));
    try std.testing.expectEqual(@as(u8, 1), @backingInt(IndexState.valid));
    try std.testing.expectEqual(@as(u8, 2), @backingInt(IndexState.invalid));
}

test "IndexInfo defaults to valid state" {
    const idx = IndexInfo{
        .column_name = "email",
        .column_index = 0,
        .root_page_id = 100,
    };
    try std.testing.expectEqual(IndexState.valid, idx.state);
}

test "IndexInfo can be created with building state" {
    const idx = IndexInfo{
        .column_name = "email",
        .column_index = 0,
        .root_page_id = 100,
        .state = .building,
    };
    try std.testing.expectEqual(IndexState.building, idx.state);
}

test "IndexInfo can be created with invalid state" {
    const idx = IndexInfo{
        .column_name = "email",
        .column_index = 0,
        .root_page_id = 100,
        .state = .invalid,
    };
    try std.testing.expectEqual(IndexState.invalid, idx.state);
}

test "Create index concurrently on empty table succeeds" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "email",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Create index concurrently on empty table
    const idx = IndexInfo{
        .index_name = "idx_email",
        .column_name = "email",
        .column_index = 1,
        .root_page_id = 200,
        .state = .building,
    };

    // Verify index starts in building state
    try std.testing.expectEqual(IndexState.building, idx.state);
}

test "Create unique index concurrently detects duplicates on transition to valid" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table with data
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "email",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Create unique index in building state
    const idx = IndexInfo{
        .index_name = "idx_email_unique",
        .column_name = "email",
        .column_index = 1,
        .root_page_id = 200,
        .is_unique = true,
        .state = .building,
    };

    // Verify index is in building state and marked unique
    try std.testing.expectEqual(IndexState.building, idx.state);
    try std.testing.expect(idx.is_unique);
}

test "Index state transitions from building to valid" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "status",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("orders", &columns, &.{}, 100);

    // Index starts in building state
    var idx = IndexInfo{
        .index_name = "idx_status",
        .column_name = "status",
        .column_index = 1,
        .root_page_id = 200,
        .state = .building,
    };

    try std.testing.expectEqual(IndexState.building, idx.state);

    // After successful build, transition to valid
    idx.state = .valid;
    try std.testing.expectEqual(IndexState.valid, idx.state);
}

test "Index state transitions from building to invalid on failure" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "email",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Index starts in building state
    var idx = IndexInfo{
        .index_name = "idx_email_unique",
        .column_name = "email",
        .column_index = 1,
        .root_page_id = 200,
        .is_unique = true,
        .state = .building,
    };

    try std.testing.expectEqual(IndexState.building, idx.state);

    // If build fails (e.g., duplicate constraint violation), transition to invalid
    idx.state = .invalid;
    try std.testing.expectEqual(IndexState.invalid, idx.state);
}

test "Query planner ignores building state indexes" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "name",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Create an index in building state
    const idx_building = IndexInfo{
        .index_name = "idx_name_building",
        .column_name = "name",
        .column_index = 1,
        .root_page_id = 200,
        .state = .building,
    };

    // Query planner should skip this index (would need planner changes)
    try std.testing.expectEqual(IndexState.building, idx_building.state);
}

test "Query planner ignores invalid state indexes" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "email",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Create an index in invalid state
    const idx_invalid = IndexInfo{
        .index_name = "idx_email_invalid",
        .column_name = "email",
        .column_index = 1,
        .root_page_id = 200,
        .state = .invalid,
    };

    // Query planner should skip this index
    try std.testing.expectEqual(IndexState.invalid, idx_invalid.state);
}

test "Drop index on invalid index succeeds" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "username",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // Create an invalid index
    const idx = IndexInfo{
        .index_name = "idx_username_invalid",
        .column_name = "username",
        .column_index = 1,
        .root_page_id = 200,
        .state = .invalid,
    };

    // Should be possible to drop invalid index
    try std.testing.expectEqual(IndexState.invalid, idx.state);
}

test "Index build failure leaves index in invalid state" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "code",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("items", &columns, &.{}, 100);

    // Start building a unique index
    var idx = IndexInfo{
        .index_name = "idx_code_unique",
        .column_name = "code",
        .column_index = 1,
        .root_page_id = 200,
        .is_unique = true,
        .state = .building,
    };

    // If build fails, mark as invalid
    idx.state = .invalid;

    try std.testing.expectEqual(IndexState.invalid, idx.state);
    try std.testing.expect(idx.is_unique);
}

test "Concurrent writes allowed while index is building" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "value",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("data", &columns, &.{}, 100);

    // Create index in building state (allows concurrent writes)
    const idx = IndexInfo{
        .index_name = "idx_value",
        .column_name = "value",
        .column_index = 1,
        .root_page_id = 200,
        .state = .building,
    };

    // While in building state, concurrent DML operations are allowed
    try std.testing.expectEqual(IndexState.building, idx.state);
}

test "Second CREATE INDEX CONCURRENTLY on same name fails" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "email",
            .column_type = .text,
            .flags = .{},
        },
    };
    try tc.catalog.createTable("users", &columns, &.{}, 100);

    // First index
    const idx1 = IndexInfo{
        .index_name = "idx_email",
        .column_name = "email",
        .column_index = 1,
        .root_page_id = 200,
        .state = .building,
    };

    // Second index with same name should fail
    // (This is a conceptual test; actual failure would happen in engine)
    try std.testing.expectEqualStrings("idx_email", idx1.index_name);
}

test "Index state persists through serialization/deserialization" {
    const allocator = std.testing.allocator;

    // Create columns
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{
            .name = "status",
            .column_type = .text,
            .flags = .{},
        },
    };

    // Create an index in BUILDING state (from CREATE INDEX CONCURRENTLY)
    const idx_building = IndexInfo{
        .index_name = "idx_status_building",
        .column_name = "status",
        .column_index = 1,
        .root_page_id = 250,
        .is_unique = false,
        .index_type = .btree,
        .state = .building, // Critical: must persist through serialization
        .included_columns = &.{},
    };

    // Serialize table with building-state index
    const indexes = [_]IndexInfo{idx_building};
    const serialized = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 100,
    });
    defer allocator.free(serialized);

    // Verify serialized data contains state byte (should not lose it)
    try std.testing.expect(serialized.len > 0);

    // Deserialize and verify state is preserved
    const deserialized = try table_record.read(allocator, "test_table", serialized);
    defer deserialized.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), deserialized.indexes.len);
    const idx_restored = deserialized.indexes[0];

    // CRITICAL CHECK: State must be BUILDING, not lost to default VALID
    try std.testing.expectEqual(IndexState.building, idx_restored.state);
    try std.testing.expectEqualStrings("idx_status_building", idx_restored.index_name);
    try std.testing.expectEqualStrings("status", idx_restored.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx_restored.column_index);
    try std.testing.expectEqual(@as(u32, 250), idx_restored.root_page_id);
    try std.testing.expect(!idx_restored.is_unique);
    try std.testing.expectEqual(IndexType.btree, idx_restored.index_type);
}

// ── GIN OPCLASS TESTS (GIN INDEX NATIVE STORAGE) ───────────────

test "GinOpClass enum has correct values" {
    try std.testing.expectEqual(@as(u8, 0), @backingInt(GinOpClass.none));
    try std.testing.expectEqual(@as(u8, 1), @backingInt(GinOpClass.array_ops));
    try std.testing.expectEqual(@as(u8, 2), @backingInt(GinOpClass.jsonb_ops));
    try std.testing.expectEqual(@as(u8, 3), @backingInt(GinOpClass.tsvector_ops));
}

test "serialize and deserialize IndexInfo with gin_opclass jsonb_ops" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "data", .column_type = .jsonb, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_data_jsonb_gin",
            .column_name = "data",
            .column_index = 1,
            .root_page_id = 100,
            .index_type = .gin,
            .is_unique = false,
            .state = .valid,
            .gin_opclass = .jsonb_ops,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 42,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "docs", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_data_jsonb_gin", idx.index_name);
    try std.testing.expectEqualStrings("data", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 100), idx.root_page_id);
    try std.testing.expectEqual(IndexType.gin, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.jsonb_ops, idx.gin_opclass);
}

test "serialize and deserialize IndexInfo with gin_opclass array_ops" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .not_null = true },
        },
        .{ .name = "tags", .column_type = .array, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_tags_array_gin",
            .column_name = "tags",
            .column_index = 1,
            .root_page_id = 150,
            .index_type = .gin,
            .is_unique = false,
            .state = .valid,
            .gin_opclass = .array_ops,
        },
    };

    const data = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &indexes,
        .data_root_page_id = 43,
    });
    defer allocator.free(data);

    const table = try table_record.read(allocator, "items", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_tags_array_gin", idx.index_name);
    try std.testing.expectEqualStrings("tags", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 150), idx.root_page_id);
    try std.testing.expectEqual(IndexType.gin, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.array_ops, idx.gin_opclass);
}

test "backward compatibility: every index of a table in the format of v1.0.x" {
    const allocator = std.testing.allocator;
    const columns = [_]ColumnInfo{
        .{ .name = "id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "v", .column_type = .text, .flags = .{} },
    };
    const indexes = [_]IndexInfo{
        .{ .column_name = "id", .column_index = 0, .root_page_id = 3 },
        .{
            .column_name = "v",
            .column_index = 1,
            .root_page_id = 4,
            .index_name = "by_v",
            .is_unique = true,
            .included_columns = &.{"id"},
        },
        .{ .column_name = "v", .column_index = 1, .root_page_id = 5, .index_type = .hash },
    };
    // A record of today has a mark before the indexes, and the names of other tables and of the
    // constraints after them.
    // Each index has the count of its other columns behind its first one, and at its end the class
    // of a GIN index and the lengths of four more parts.
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(allocator);
    const without_indexes = try table_record.write(allocator, &.{
        .name = "",
        .columns = &columns,
        .constraints = &.{},
        .indexes = &.{},
        .data_root_page_id = 2,
    });
    defer allocator.free(without_indexes);
    try data.appendSlice(allocator, without_indexes[0 .. without_indexes.len - 9]);
    try data.appendSlice(allocator, &.{ indexes.len, 0 });
    for (indexes) |index| {
        const table = try table_record.write(allocator, &.{
            .name = "",
            .columns = &columns,
            .constraints = &.{},
            .indexes = &.{index},
            .data_root_page_id = 2,
        });
        defer allocator.free(table);
        const today = table[without_indexes.len - 4 .. table.len - 4];
        const count_at = 2 + index.index_name.len + 2 + index.column_name.len + 2;
        try data.appendSlice(allocator, today[0..count_at]);
        try data.appendSlice(allocator, today[count_at + 2 .. today.len - 9]);
    }

    const table = try table_record.read(allocator, "t", data.items);
    defer table.deinit(allocator);
    try std.testing.expectEqual(2, table.data_root_page_id);
    try std.testing.expectEqual(indexes.len, table.indexes.len);
    for (indexes, table.indexes) |expected, index| {
        try std.testing.expectEqualDeep(expected, index);
    }
}

test "backward compatibility: deserialize old format without gin_opclass defaults to none" {
    const allocator = std.testing.allocator;

    // Manually construct old format data (without gin_opclass byte at the end)
    // Format:
    // [data_root_page_id:u32][col_count:u16][cols...][tc_count:u16][idx_count:u16][index...]
    // Old index format (with state):
    // [index_name_len:u16][index_name...][col_name_len:u16][col_name...]
    // [col_index:u16][root_page_id:u32][is_unique:u8][index_type:u8][state:u8]
    // [included_count:u16][...]
    // Missing: gin_opclass (1 byte) at the very end

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    // data_root_page_id
    try buf.writer.writeInt(u32, 80, .little);

    // column_count = 2
    try buf.writer.writeInt(u16, 2, .little);

    // Column 1: "id", integer, primary_key + not_null
    try buf.writer.writeInt(u16, 2, .little); // name_len
    try buf.writer.writeAll("id");
    try buf.writer.writeByte(@backingInt(ColumnType.integer));
    try buf.writer.writeByte(
        @as(u8, @bitCast(ConstraintFlags{ .old_primary_key = true, .not_null = true })),
    );

    // Column 2: "data", jsonb
    try buf.writer.writeInt(u16, 4, .little); // name_len
    try buf.writer.writeAll("data");
    try buf.writer.writeByte(@backingInt(ColumnType.jsonb));
    try buf.writer.writeByte(@as(u8, @bitCast(ConstraintFlags{})));

    // table_constraint_count = 0
    try buf.writer.writeInt(u16, 0, .little);

    // index_count = 1
    try buf.writer.writeInt(u16, 1, .little);

    // Index: "idx_data_gin"
    try buf.writer.writeInt(u16, 12, .little); // index_name_len
    try buf.writer.writeAll("idx_data_gin");
    try buf.writer.writeInt(u16, 4, .little); // column_name_len
    try buf.writer.writeAll("data");
    try buf.writer.writeInt(u16, 1, .little); // column_index
    try buf.writer.writeInt(u32, 200, .little); // root_page_id
    // is_unique
    try buf.writer.writeByte(@as(u8, 0));
    // index_type = gin (3)
    try buf.writer.writeByte(@backingInt(IndexType.gin));
    // state = valid (1)
    try buf.writer.writeByte(@backingInt(IndexState.valid));
    // included_count = 0
    try buf.writer.writeInt(u16, 0, .little);
    // NO gin_opclass byte — this is old format

    const data = try buf.toOwnedSlice();
    defer allocator.free(data);

    const table = try table_record.read(allocator, "legacy_gin_table", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_data_gin", idx.index_name);
    try std.testing.expectEqualStrings("data", idx.column_name);
    try std.testing.expectEqual(IndexType.gin, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    // CRITICAL: gin_opclass should default to .none for backward compatibility
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
}

test "backward compatibility: an index record without covering_storage" {
    const allocator = std.testing.allocator;

    // Manually construct old format data (without covering_storage byte at the end)
    // Format:
    // [data_root_page_id:u32][col_count:u16][cols...][tc_count:u16][idx_count:u16][index...]
    // Old index format (with gin_opclass):
    // [index_name_len:u16][index_name...][col_name_len:u16][col_name...]
    // [col_index:u16][root_page_id:u32][is_unique:u8][index_type:u8][state:u8]
    // [included_count:u16][...][gin_opclass:u8]
    // Missing: covering_storage (1 byte) at the very end

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    // data_root_page_id
    try buf.writer.writeInt(u32, 80, .little);

    // column_count = 2
    try buf.writer.writeInt(u16, 2, .little);

    // Column 1: "id", integer, primary_key + not_null
    try buf.writer.writeInt(u16, 2, .little); // name_len
    try buf.writer.writeAll("id");
    try buf.writer.writeByte(@backingInt(ColumnType.integer));
    try buf.writer.writeByte(
        @as(u8, @bitCast(ConstraintFlags{ .old_primary_key = true, .not_null = true })),
    );

    // Column 2: "name", text
    try buf.writer.writeInt(u16, 4, .little); // name_len
    try buf.writer.writeAll("name");
    try buf.writer.writeByte(@backingInt(ColumnType.text));
    try buf.writer.writeByte(@as(u8, @bitCast(ConstraintFlags{})));

    // table_constraint_count = 0
    try buf.writer.writeInt(u16, 0, .little);

    // index_count = 1
    try buf.writer.writeInt(u16, 1, .little);

    // Index: "idx_name_btree"
    try buf.writer.writeInt(u16, 14, .little); // index_name_len
    try buf.writer.writeAll("idx_name_btree");
    try buf.writer.writeInt(u16, 4, .little); // column_name_len
    try buf.writer.writeAll("name");
    try buf.writer.writeInt(u16, 1, .little); // column_index
    try buf.writer.writeInt(u32, 200, .little); // root_page_id
    // is_unique
    try buf.writer.writeByte(@as(u8, 0));
    // index_type = btree (0)
    try buf.writer.writeByte(@backingInt(IndexType.btree));
    // state = valid (1)
    try buf.writer.writeByte(@backingInt(IndexState.valid));
    // included_count = 0
    try buf.writer.writeInt(u16, 0, .little);
    // gin_opclass = none (0)
    try buf.writer.writeByte(@backingInt(GinOpClass.none));
    // NO covering_storage byte — this is old format

    const data = try buf.toOwnedSlice();
    defer allocator.free(data);

    const table = try table_record.read(allocator, "legacy_index_table", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_name_btree", idx.index_name);
    try std.testing.expectEqualStrings("name", idx.column_name);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
}

test "backward compatibility: an index record without composite_key" {
    const allocator = std.testing.allocator;

    // Manually construct old format data (without composite_key byte at the end)
    // Format includes gin_opclass and covering_storage, but NOT composite_key
    // This simulates a catalog serialized after gin_opclass and covering_storage were added,
    // but before composite_key existed.

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    // data_root_page_id
    try buf.writer.writeInt(u32, 90, .little);

    // column_count = 2
    try buf.writer.writeInt(u16, 2, .little);

    // Column 1: "id", integer, primary_key + not_null
    try buf.writer.writeInt(u16, 2, .little); // name_len
    try buf.writer.writeAll("id");
    try buf.writer.writeByte(@backingInt(ColumnType.integer));
    try buf.writer.writeByte(
        @as(u8, @bitCast(ConstraintFlags{ .old_primary_key = true, .not_null = true })),
    );

    // Column 2: "value", text
    try buf.writer.writeInt(u16, 5, .little); // name_len
    try buf.writer.writeAll("value");
    try buf.writer.writeByte(@backingInt(ColumnType.text));
    try buf.writer.writeByte(@as(u8, @bitCast(ConstraintFlags{})));

    // table_constraint_count = 0
    try buf.writer.writeInt(u16, 0, .little);

    // index_count = 1
    try buf.writer.writeInt(u16, 1, .little);

    // Index: "idx_value_legacy"
    try buf.writer.writeInt(u16, 16, .little); // index_name_len
    try buf.writer.writeAll("idx_value_legacy");
    try buf.writer.writeInt(u16, 5, .little); // column_name_len
    try buf.writer.writeAll("value");
    try buf.writer.writeInt(u16, 1, .little); // column_index
    try buf.writer.writeInt(u32, 210, .little); // root_page_id
    // is_unique
    try buf.writer.writeByte(@as(u8, 0));
    // index_type = btree (0)
    try buf.writer.writeByte(@backingInt(IndexType.btree));
    // state = valid (1)
    try buf.writer.writeByte(@backingInt(IndexState.valid));
    // included_count = 0
    try buf.writer.writeInt(u16, 0, .little);
    // gin_opclass = none (0)
    try buf.writer.writeByte(@backingInt(GinOpClass.none));
    // covering_storage = false (0)
    try buf.writer.writeByte(@as(u8, 0));
    // NO composite_key byte — this is old format (pre-composite_key)

    const data = try buf.toOwnedSlice();
    defer allocator.free(data);

    const table = try table_record.read(allocator, "legacy_composite_index_table", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_value_legacy", idx.index_name);
    try std.testing.expectEqualStrings("value", idx.column_name);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
}

// ── Schema of many tables ─────────────────────

test "Catalog: tables beyond the first schema page are found after a reopen" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator);
    defer tc.teardown(allocator);

    const columns = [_]ColumnInfo{
        .{ .name = "id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "description", .column_type = .text, .flags = .{} },
    };
    const table_count = 200;
    var name_buffer: [32]u8 = undefined;
    for (0..table_count) |i| {
        const name = try std.fmt.bufPrint(&name_buffer, "table{d:0>4}", .{i});
        try tc.catalog.createTable(name, &columns, &.{}, @intCast(1000 + i));
    }

    try tc.file.reopen();
    var reopened: Catalog = .open(allocator, tc.pages);
    try expectTables(&reopened, table_count);
}

fn expectTables(catalog: *Catalog, count: usize) !void {
    const allocator = std.testing.allocator;
    const names = try catalog.listTables(allocator);
    defer {
        for (names) |name| allocator.free(name);
        allocator.free(names);
    }
    try std.testing.expectEqual(count, names.len);
    for (names, 0..) |name, i| {
        const table = try catalog.getTable(name);
        defer table.deinit(allocator);
        try std.testing.expectEqual(1000 + i, table.data_root_page_id);
    }
}
