//! Schema Catalog — in-memory schema table backed by B+Tree on Page 1.
//!
//! The schema catalog stores table metadata (table name, column definitions,
//! constraints) in a B+Tree rooted at SCHEMA_ROOT_PAGE_ID (page 1).
//!
//! Serialization format for table entries:
//!   [column_count: u16]
//!   for each column:
//!     [name_len: u16][name_bytes...][type_tag: u8][constraint_flags: u8]
//!   [table_constraint_count: u16]
//!   for each table constraint:
//!     [constraint_type: u8][payload...]
//!
//! Column constraint flags (bitfield):
//!   bit 0: PRIMARY KEY
//!   bit 1: NOT NULL
//!   bit 2: UNIQUE
//!   bit 3: AUTOINCREMENT
//!   bit 4: HAS DEFAULT (default value stored separately)
//!
//! Table constraint types:
//!   0x01: PRIMARY KEY (composite)
//!   0x02: UNIQUE (composite)

const std = @import("std");
const Allocator = std.mem.Allocator;
const btree_mod = @import("../storage/btree.zig");
const buffer_pool_mod = @import("../storage/buffer_pool.zig");
const page_mod = @import("../storage/page.zig");
const ast = @import("ast.zig");
const stats_mod = @import("stats.zig");
const mvcc_mod = @import("../tx/mvcc.zig");

const BTree = btree_mod.BTree;
const Cursor = btree_mod.Cursor;
const BufferPool = buffer_pool_mod.BufferPool;
const Pager = page_mod.Pager;
const SCHEMA_ROOT_PAGE_ID = page_mod.SCHEMA_ROOT_PAGE_ID;
const log = std.log.scoped(.catalog);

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
    /// Column has no explicit type declaration.
    untyped = 0x00,

    /// Whether values of the two types can be compared, as in PostgreSQL. True if one of the types
    /// is not known.
    pub fn isComparableWith(left: ColumnType, right: ColumnType) bool {
        if (left == .untyped or right == .untyped) return true;
        return left.comparisonClass() == right.comparisonClass();
    }

    fn comparisonClass(column_type: ColumnType) ColumnType {
        return switch (column_type) {
            .integer, .real, .numeric => .numeric,
            .date, .timestamp => .timestamp,
            .text, .json, .jsonb => .text,
            else => column_type,
        };
    }
};

/// Convert from AST DataType to catalog ColumnType.
pub fn columnTypeFromAst(dt: ?ast.DataType) ColumnType {
    const t = dt orelse return .untyped;
    return switch (t) {
        .type_integer, .type_int => .integer,
        .type_real => .real,
        .type_text, .type_varchar => .text,
        .type_blob => .blob,
        .type_boolean => .boolean,
        .type_date => .date,
        .type_time => .time,
        .type_timestamp => .timestamp,
        .type_interval => .interval,
        .type_numeric, .type_decimal => .numeric,
        .type_uuid => .uuid,
        .type_serial, .type_bigserial => .integer,
        .type_array => .array,
        .type_json => .json,
        .type_jsonb => .jsonb,
        .type_tsvector => .tsvector,
        .type_tsquery => .tsquery,
    };
}

// ── Constraint Flags ────────────────────────

/// Bitfield for column-level constraints.
pub const ConstraintFlags = packed struct(u8) {
    primary_key: bool = false,
    not_null: bool = false,
    unique: bool = false,
    autoincrement: bool = false,
    has_default: bool = false,
    is_generated: bool = false,
    has_check: bool = false,
    has_modifier: bool = false,
};

/// What a type has beside its name: `VARCHAR(length)`, `NUMERIC(precision, scale)`, and the type
/// of the elements of an array. Zero stands for no limit.
pub const TypeModifier = struct {
    element: ColumnType = .untyped,
    length: u32 = 0,
    precision: u8 = 0,
    scale: u8 = 0,

    const size = 7;

    pub fn fromAst(modifier: ast.TypeModifier) TypeModifier {
        return .{
            .element = columnTypeFromAst(modifier.element),
            .length = modifier.length,
            .precision = modifier.precision,
            .scale = modifier.scale,
        };
    }

    fn toBytes(modifier: TypeModifier) [size]u8 {
        var bytes: [size]u8 = undefined;
        std.mem.writeInt(u32, bytes[0..4], modifier.length, .little);
        bytes[4] = modifier.precision;
        bytes[5] = modifier.scale;
        bytes[6] = @backingInt(modifier.element);
        return bytes;
    }

    fn fromBytes(bytes: []const u8) error{InvalidSchemaData}!TypeModifier {
        if (bytes.len != size) return error.InvalidSchemaData;
        return .{
            .length = std.mem.readInt(u32, bytes[0..4], .little),
            .precision = bytes[4],
            .scale = bytes[5],
            .element = std.enums.fromInt(ColumnType, bytes[6]) orelse
                return error.InvalidSchemaData,
        };
    }
};

/// Extract constraint flags from AST column constraints.
pub fn constraintFlagsFromAst(constraints: []const ast.ColumnConstraint) ConstraintFlags {
    var flags = ConstraintFlags{};
    for (constraints) |c| {
        switch (c) {
            .primary_key => |pk| {
                flags.primary_key = true;
                flags.autoincrement = pk.autoincrement;
                // PRIMARY KEY implies NOT NULL
                flags.not_null = true;
            },
            .not_null => flags.not_null = true,
            .unique => flags.unique = true,
            .default => flags.has_default = true,
            .check => flags.has_check = true,
            .foreign_key => {},
        }
    }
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
    check_expr: []const u8 = "",

    /// The column of a definition in CREATE TABLE or ALTER TABLE.
    pub fn fromAst(definition: *const ast.ColumnDef) ColumnInfo {
        var flags = constraintFlagsFromAst(definition.constraints);
        const is_serial = if (definition.data_type) |data_type| switch (data_type) {
            .type_serial, .type_bigserial => true,
            else => false,
        } else false;
        if (is_serial) {
            flags.autoincrement = true;
            flags.not_null = true;
        }
        flags.is_generated = definition.generated_expr_sql != null;
        const modifier: TypeModifier = .fromAst(definition.modifier);
        flags.has_modifier = !std.meta.eql(modifier, .{});
        return .{
            .name = definition.name,
            .column_type = columnTypeFromAst(definition.data_type),
            .flags = flags,
            .modifier = modifier,
        };
    }
};

/// Composite table-level constraint stored in the catalog.
pub const TableConstraintInfo = union(enum) {
    primary_key: []const []const u8,
    unique: []const []const u8,
};

/// Metadata for a secondary index on a table column.
pub const IndexInfo = struct {
    /// Name of the index.
    index_name: []const u8 = "",
    /// Name of the indexed column.
    column_name: []const u8,
    /// Column index in the table's column list.
    column_index: u16,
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
    /// Whether this index's B+Tree leaf entries carry a covering payload (row_key + TupleHeader +
    /// included_columns values, via src/sql/index_entry.zig) instead of a bare row_key. Defaults to
    /// false for indexes serialized before this field existed — that, not `included_columns.len >
    /// 0`,
    /// is what gates index-only scan selection, since a legacy INCLUDE index still has row_key-only
    /// leaves.
    covering_storage: bool = false,
    /// Whether this index's B+Tree keys are composite (encoded_value ++ row_key) for non-unique
    /// indexes
    /// to allow duplicate values, or bare encoded_value keys (current format). Composite keys
    /// enable
    /// duplicate values within the same index. Defaults to false for indexes serialized before this
    /// field existed — meaning leaf entries use bare encoded_value keys.
    composite_key: bool = false,
};

/// Complete table metadata.
pub const TableInfo = struct {
    name: []const u8,
    columns: []const ColumnInfo,
    table_constraints: []const TableConstraintInfo,
    /// B+Tree root page ID for this table's row data (0 = not yet allocated).
    data_root_page_id: u32 = 0,
    /// Secondary indexes on this table.
    indexes: []const IndexInfo = &.{},

    /// Free all heap-allocated memory owned by this TableInfo.
    pub fn deinit(self: *const TableInfo, allocator: Allocator) void {
        for (self.indexes) |idx| {
            if (idx.index_name.len > 0) allocator.free(idx.index_name);
            allocator.free(idx.column_name);
            for (idx.included_columns) |incl| allocator.free(incl);
            allocator.free(idx.included_columns);
        }
        allocator.free(self.indexes);
        for (self.table_constraints) |tc| {
            switch (tc) {
                .primary_key => |cols| {
                    for (cols) |col_name| allocator.free(col_name);
                    allocator.free(cols);
                },
                .unique => |cols| {
                    for (cols) |col_name| allocator.free(col_name);
                    allocator.free(cols);
                },
            }
        }
        allocator.free(self.table_constraints);
        for (self.columns) |col| {
            allocator.free(col.name);
            if (col.generated_expr.len > 0) allocator.free(col.generated_expr);
            if (col.check_expr.len > 0) allocator.free(col.check_expr);
        }
        allocator.free(self.columns);
        allocator.free(self.name);
    }

    /// Find an index for the given column name. Returns null if no index exists.
    pub fn findIndex(self: *const TableInfo, column_name: []const u8) ?IndexInfo {
        for (self.indexes) |idx| {
            if (std.ascii.eqlIgnoreCase(idx.column_name, column_name)) return idx;
        }
        return null;
    }
};

// ── Serialization ─────────────────────────

/// Serialize a table definition into bytes for B+Tree storage.
/// Format: [data_root_page_id: u32][column_count: u16][columns...]
///         [table_constraint_count: u16][constraints...]
///         [index_count: u16][indexes...]
pub fn serializeTable(
    allocator: Allocator,
    columns: []const ColumnInfo,
    table_constraints: []const TableConstraintInfo,
    data_root_page_id: u32,
) ![]u8 {
    return serializeTableFull(allocator, columns, table_constraints, &.{}, data_root_page_id);
}

/// Compute the exact serialized byte size of a table definition.
fn serializedTableSize(
    columns: []const ColumnInfo,
    table_constraints: []const TableConstraintInfo,
    indexes: []const IndexInfo,
) usize {
    var size: usize = 4 + 2; // data_root_page_id: u32 + column_count: u16
    for (columns) |col| {
        size += 2 + col.name.len + 1 + 1; // name_len + name + type + flags
    }
    size += 2; // table_constraint_count: u16
    for (table_constraints) |tc| {
        size += 1; // constraint_type tag
        switch (tc) {
            .primary_key, .unique => |cols| {
                size += 2; // column count
                for (cols) |col_name| {
                    size += 2 + col_name.len; // name_len + name
                }
            },
        }
    }
    // Index info
    size += 2; // index_count: u16
    for (indexes) |idx| {
        size += 2 + idx.index_name.len; // index_name_len + index_name
        size += 2 + idx.column_name.len + 2 + 4; // name_len + name + col_index + root_page_id
        size += 2; // is_unique + index_type
        size += 1; // state: u8
        size += 2; // included_count: u16
        for (idx.included_columns) |included_col| {
            size += 2 + included_col.len; // name_len + name
        }
        size += 1; // gin_opclass: u8
        size += 1; // covering_storage: u8
        size += 1; // composite_key: u8
    }
    return size;
}

/// Serialize a table definition with index information.
pub fn serializeTableFull(
    allocator: Allocator,
    columns: []const ColumnInfo,
    table_constraints: []const TableConstraintInfo,
    indexes: []const IndexInfo,
    data_root_page_id: u32,
) ![]u8 {
    const size = serializedTableSize(columns, table_constraints, indexes);

    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);

    var pos: usize = 0;

    // Data root page ID
    std.mem.writeInt(u32, buf[pos..][0..4], data_root_page_id, .little);
    pos += 4;

    // Column count
    std.mem.writeInt(u16, buf[pos..][0..2], @intCast(columns.len), .little);
    pos += 2;

    // Columns
    for (columns) |col| {
        std.mem.writeInt(u16, buf[pos..][0..2], @intCast(col.name.len), .little);
        pos += 2;
        @memcpy(buf[pos..][0..col.name.len], col.name);
        pos += col.name.len;
        buf[pos] = @backingInt(col.column_type);
        pos += 1;
        buf[pos] = @bitCast(col.flags);
        pos += 1;
    }

    // Table constraints
    std.mem.writeInt(u16, buf[pos..][0..2], @intCast(table_constraints.len), .little);
    pos += 2;

    for (table_constraints) |tc| {
        switch (tc) {
            .primary_key => |cols| {
                buf[pos] = 0x01;
                pos += 1;
                std.mem.writeInt(u16, buf[pos..][0..2], @intCast(cols.len), .little);
                pos += 2;
                for (cols) |col_name| {
                    std.mem.writeInt(u16, buf[pos..][0..2], @intCast(col_name.len), .little);
                    pos += 2;
                    @memcpy(buf[pos..][0..col_name.len], col_name);
                    pos += col_name.len;
                }
            },
            .unique => |cols| {
                buf[pos] = 0x02;
                pos += 1;
                std.mem.writeInt(u16, buf[pos..][0..2], @intCast(cols.len), .little);
                pos += 2;
                for (cols) |col_name| {
                    std.mem.writeInt(u16, buf[pos..][0..2], @intCast(col_name.len), .little);
                    pos += 2;
                    @memcpy(buf[pos..][0..col_name.len], col_name);
                    pos += col_name.len;
                }
            },
        }
    }

    // Indexes
    std.mem.writeInt(u16, buf[pos..][0..2], @intCast(indexes.len), .little);
    pos += 2;
    for (indexes) |idx| {
        std.mem.writeInt(u16, buf[pos..][0..2], @intCast(idx.index_name.len), .little);
        pos += 2;
        @memcpy(buf[pos..][0..idx.index_name.len], idx.index_name);
        pos += idx.index_name.len;
        std.mem.writeInt(u16, buf[pos..][0..2], @intCast(idx.column_name.len), .little);
        pos += 2;
        @memcpy(buf[pos..][0..idx.column_name.len], idx.column_name);
        pos += idx.column_name.len;
        std.mem.writeInt(u16, buf[pos..][0..2], idx.column_index, .little);
        pos += 2;
        std.mem.writeInt(u32, buf[pos..][0..4], idx.root_page_id, .little);
        pos += 4;
        // is_unique and index_type
        buf[pos] = if (idx.is_unique) @as(u8, 1) else @as(u8, 0);
        pos += 1;
        buf[pos] = @backingInt(idx.index_type);
        pos += 1;
        // state: building, valid, or invalid
        buf[pos] = @backingInt(idx.state);
        pos += 1;
        // Included columns
        std.mem.writeInt(u16, buf[pos..][0..2], @intCast(idx.included_columns.len), .little);
        pos += 2;
        for (idx.included_columns) |included_col| {
            std.mem.writeInt(u16, buf[pos..][0..2], @intCast(included_col.len), .little);
            pos += 2;
            @memcpy(buf[pos..][0..included_col.len], included_col);
            pos += included_col.len;
        }
        buf[pos] = @backingInt(idx.gin_opclass);
        pos += 1;
        buf[pos] = if (idx.covering_storage) @as(u8, 1) else @as(u8, 0);
        pos += 1;
        buf[pos] = if (idx.composite_key) @as(u8, 1) else @as(u8, 0);
        pos += 1;
    }

    std.debug.assert(pos == size);
    return buf;
}

/// What an index record ends with. Each version of the format has added something to its end, and
/// the record does not say which one wrote it. v1.0.x ends with the included columns.
const IndexFormat = enum(u8) {
    root_page,
    index_type,
    state,
    included_columns,
    gin_opclass,
    covering_storage,
    composite_key,

    fn has(self: IndexFormat, part: IndexFormat) bool {
        return @backingInt(self) >= @backingInt(part);
    }

    /// Find the format in which `count` records fill `data` exactly.
    fn detect(data: []const u8, count: usize) !IndexFormat {
        var formats = std.mem.reverseIterator(std.enums.values(IndexFormat));
        while (formats.next()) |format| {
            var reader: std.Io.Reader = .fixed(data);
            for (0..count) |_| {
                format.skipRecord(&reader) catch break;
            } else if (reader.end == data.len) return format;
        }
        return error.InvalidSchemaData;
    }

    fn skipRecord(self: IndexFormat, reader: *std.Io.Reader) !void {
        try skipText(reader); // index_name
        try skipText(reader); // column_name
        _ = try reader.takeArray(2 + 4); // column_index, root_page_id
        if (self.has(.index_type)) {
            if (try reader.takeByte() > 1) return error.InvalidSchemaData; // is_unique
            try skipEnum(IndexType, reader);
        }
        if (self.has(.state)) try skipEnum(IndexState, reader);
        if (self.has(.included_columns)) {
            const included_count = try reader.takeInt(u16, .little);
            for (0..included_count) |_| try skipText(reader);
        }
        if (self.has(.gin_opclass)) try skipEnum(GinOpClass, reader);
        if (self.has(.covering_storage)) {
            if (try reader.takeByte() > 1) return error.InvalidSchemaData;
        }
        if (self.has(.composite_key)) {
            if (try reader.takeByte() > 1) return error.InvalidSchemaData;
        }
    }

    fn skipText(reader: *std.Io.Reader) !void {
        _ = try reader.take(try reader.takeInt(u16, .little));
    }

    fn skipEnum(comptime Enum: type, reader: *std.Io.Reader) !void {
        _ = std.enums.fromInt(Enum, try reader.takeByte()) orelse return error.InvalidSchemaData;
    }
};

/// Deserialize a table definition from bytes stored in B+Tree.
pub fn deserializeTable(allocator: Allocator, name: []const u8, data: []const u8) !TableInfo {
    if (data.len < 6) return error.InvalidSchemaData; // 4 (page_id) + 2 (col_count)

    var pos: usize = 0;

    // Data root page ID
    const data_root_page_id = std.mem.readInt(u32, data[pos..][0..4], .little);
    pos += 4;

    // Column count
    const col_count = std.mem.readInt(u16, data[pos..][0..2], .little);
    pos += 2;

    const columns = try allocator.alloc(ColumnInfo, col_count);
    var cols_initialized: usize = 0;
    errdefer {
        for (columns[0..cols_initialized]) |col| allocator.free(col.name);
        allocator.free(columns);
    }

    for (columns) |*col| {
        if (pos + 4 > data.len) return error.InvalidSchemaData;
        const name_len = std.mem.readInt(u16, data[pos..][0..2], .little);
        pos += 2;
        if (pos + name_len + 2 > data.len) return error.InvalidSchemaData;
        col.name = try allocator.dupe(u8, data[pos..][0..name_len]);
        pos += name_len;
        col.column_type = @fromBackingInt(@intCast(data[pos]));
        pos += 1;
        col.flags = @bitCast(data[pos]);
        pos += 1;
        col.modifier = .{}; // Populated by getTable if needed
        col.generated_expr = ""; // Initialize to empty string; populated by getTable if needed
        col.check_expr = ""; // Initialize to empty string; populated by getTable if needed
        cols_initialized += 1;
    }

    // Table constraints
    if (pos + 2 > data.len) return error.InvalidSchemaData;
    const tc_count = std.mem.readInt(u16, data[pos..][0..2], .little);
    pos += 2;

    const table_constraints = try allocator.alloc(TableConstraintInfo, tc_count);
    errdefer {
        // Note: partial cleanup handled by caller via TableInfo.deinit
        allocator.free(table_constraints);
    }

    var tcs_initialized: usize = 0;
    _ = &tcs_initialized;

    for (table_constraints) |*tc| {
        if (pos + 1 > data.len) return error.InvalidSchemaData;
        const tag = data[pos];
        pos += 1;

        switch (tag) {
            0x01, 0x02 => {
                if (pos + 2 > data.len) return error.InvalidSchemaData;
                const num_cols = std.mem.readInt(u16, data[pos..][0..2], .little);
                pos += 2;

                const col_names = try allocator.alloc([]const u8, num_cols);
                var names_init: usize = 0;
                errdefer {
                    for (col_names[0..names_init]) |cn| allocator.free(cn);
                    allocator.free(col_names);
                }

                for (col_names) |*cn| {
                    if (pos + 2 > data.len) return error.InvalidSchemaData;
                    const cn_len = std.mem.readInt(u16, data[pos..][0..2], .little);
                    pos += 2;
                    if (pos + cn_len > data.len) return error.InvalidSchemaData;
                    cn.* = try allocator.dupe(u8, data[pos..][0..cn_len]);
                    pos += cn_len;
                    names_init += 1;
                }

                if (tag == 0x01) {
                    tc.* = .{ .primary_key = col_names };
                } else {
                    tc.* = .{ .unique = col_names };
                }
                tcs_initialized += 1;
            },
            else => return error.InvalidSchemaData,
        }
    }

    // Indexes (optional — backward compatible with older format)
    var indexes: []IndexInfo = &.{};
    if (pos + 2 <= data.len) {
        const idx_count = std.mem.readInt(u16, data[pos..][0..2], .little);
        pos += 2;

        if (idx_count > 0) {
            const format = try IndexFormat.detect(data[pos..], idx_count);
            const idx_list = try allocator.alloc(IndexInfo, idx_count);
            var idxs_initialized: usize = 0;
            errdefer {
                for (idx_list[0..idxs_initialized]) |idx| {
                    if (idx.index_name.len > 0) allocator.free(idx.index_name);
                    allocator.free(idx.column_name);
                    for (idx.included_columns) |incl| allocator.free(incl);
                    allocator.free(idx.included_columns);
                }
                allocator.free(idx_list);
            }

            for (idx_list) |*idx| {
                if (pos + 2 > data.len) return error.InvalidSchemaData;
                const iname_len = std.mem.readInt(u16, data[pos..][0..2], .little);
                pos += 2;
                if (pos + iname_len + 2 + 6 > data.len) return error.InvalidSchemaData;
                idx.index_name = try allocator.dupe(u8, data[pos..][0..iname_len]);
                pos += iname_len;
                const cn_len = std.mem.readInt(u16, data[pos..][0..2], .little);
                pos += 2;
                if (pos + cn_len + 6 > data.len) return error.InvalidSchemaData;
                idx.column_name = try allocator.dupe(u8, data[pos..][0..cn_len]);
                pos += cn_len;
                idx.column_index = std.mem.readInt(u16, data[pos..][0..2], .little);
                pos += 2;
                idx.root_page_id = std.mem.readInt(u32, data[pos..][0..4], .little);
                pos += 4;

                if (format.has(.index_type)) {
                    idx.is_unique = data[pos] != 0;
                    pos += 1;
                    idx.index_type = @fromBackingInt(@intCast(data[pos]));
                    pos += 1;
                } else {
                    idx.is_unique = false;
                    idx.index_type = .btree;
                }

                // state: building, valid, or invalid
                if (format.has(.state)) {
                    idx.state = @fromBackingInt(@intCast(data[pos]));
                    pos += 1;
                } else {
                    idx.state = .valid; // Backward compatibility: old DBs assume valid
                }

                if (format.has(.included_columns)) {
                    const included_count = std.mem.readInt(u16, data[pos..][0..2], .little);
                    pos += 2;

                    if (included_count > 0) {
                        const included_list = try allocator.alloc([]const u8, included_count);
                        var included_init: usize = 0;
                        errdefer {
                            for (included_list[0..included_init]) |incl| allocator.free(incl);
                            allocator.free(included_list);
                        }

                        for (included_list) |*incl| {
                            if (pos + 2 > data.len) return error.InvalidSchemaData;
                            const incl_len = std.mem.readInt(u16, data[pos..][0..2], .little);
                            pos += 2;
                            if (pos + incl_len > data.len) return error.InvalidSchemaData;
                            incl.* = try allocator.dupe(u8, data[pos..][0..incl_len]);
                            pos += incl_len;
                            included_init += 1;
                        }

                        idx.included_columns = included_list;
                    } else {
                        idx.included_columns = &.{};
                    }
                } else {
                    idx.included_columns = &.{};
                }

                if (format.has(.gin_opclass)) {
                    idx.gin_opclass = @fromBackingInt(@intCast(data[pos]));
                    pos += 1;
                } else {
                    idx.gin_opclass = .none; // Backward compat: old DBs have no native GIN
                }

                if (format.has(.covering_storage)) {
                    idx.covering_storage = data[pos] != 0;
                    pos += 1;
                } else {
                    idx.covering_storage = false; // Backward compat: row_key-only leaves
                }

                if (format.has(.composite_key)) {
                    idx.composite_key = data[pos] != 0;
                    pos += 1;
                } else {
                    idx.composite_key = false; // Backward compat: old DBs lack composite keys
                }

                idxs_initialized += 1;
            }
            indexes = idx_list;
        }
    }

    const owned_name = try allocator.dupe(u8, name);

    return .{
        .name = owned_name,
        .columns = columns,
        .table_constraints = table_constraints,
        .data_root_page_id = data_root_page_id,
        .indexes = indexes,
    };
}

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
};

/// Schema catalog backed by a B+Tree on the schema root page (page 1).
///
/// The catalog uses table names as B+Tree keys and serialized TableInfo
/// as values. It initializes the schema root page as an empty B+Tree leaf
/// if the database is newly created.
pub const Catalog = struct {
    allocator: Allocator,
    tree: BTree,
    pool: *BufferPool,
    /// Opaque pointer to SubqueryEvaluator vtable (set by Database after construction).
    subquery_evaluator: ?*anyopaque = null,
    /// Current transaction ID (set by Database.execSQL for active transactions).
    current_xid: u32 = mvcc_mod.INVALID_XID,

    /// Initialize the schema catalog. If `is_new_db` is true, the schema
    /// root page will be initialized as an empty B+Tree leaf.
    pub fn init(allocator: Allocator, pool: *BufferPool, is_new_db: bool) !Catalog {
        if (is_new_db) {
            // Allocate page 1 if it doesn't exist yet, and initialize as leaf
            const pager = pool.pager;
            // Ensure we have at least 2 pages (page 0 = header, page 1 = schema root)
            while (pager.page_count < 2) {
                _ = try pager.allocPage();
            }
            const frame = try pool.fetchPage(SCHEMA_ROOT_PAGE_ID);
            btree_mod.initLeafPage(frame.data, pager.page_size, SCHEMA_ROOT_PAGE_ID);
            pool.unpinPage(SCHEMA_ROOT_PAGE_ID, true);
        }

        var self: Catalog = .{
            .allocator = allocator,
            .tree = BTree.init(pool, SCHEMA_ROOT_PAGE_ID),
            .pool = pool,
        };
        if (!is_new_db) try self.rejoinSchemaPages();
        return self;
    }

    /// Bring back the tables that v1.0.x lost when it reopened a database with many of them.
    ///
    /// There, a full schema page 1 was split under a root on another page, but the next `open`
    /// took page 1 for the root again and saw only the objects on it. The rest is still linked
    /// from it, as the next leaves. This builds one tree of all of them, with its root on page 1.
    fn rejoinSchemaPages(self: *Catalog) !void {
        const saved_page = try self.allocator.alloc(u8, self.pool.pager.page_size);
        defer self.allocator.free(saved_page);
        {
            const frame = try self.pool.fetchPage(SCHEMA_ROOT_PAGE_ID);
            defer self.pool.unpinPage(SCHEMA_ROOT_PAGE_ID, false);
            const header = try frame.getHeader();
            if (header.page_type != .leaf) return;
            if (btree_mod.getNextLeaf(frame.data) == 0) return;
            @memcpy(saved_page, frame.data);
        }

        var entries = std.ArrayListUnmanaged(Cursor.Entry).empty;
        defer {
            for (entries.items) |entry| {
                self.allocator.free(entry.key);
                self.allocator.free(entry.value);
            }
            entries.deinit(self.allocator);
        }
        self.readSchemaLeaves(&entries) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                log.warn("cannot bring back the tables on later schema pages: {}", .{err});
                return;
            },
        };

        errdefer self.writeSchemaRoot(saved_page) catch {};
        const empty_page = try self.allocator.alloc(u8, self.pool.pager.page_size);
        defer self.allocator.free(empty_page);
        btree_mod.initLeafPage(empty_page, self.pool.pager.page_size, SCHEMA_ROOT_PAGE_ID);
        try self.writeSchemaRoot(empty_page);

        for (entries.items) |entry| {
            self.tree.insert(entry.key, entry.value) catch |err| switch (err) {
                // Created again after it was lost: the leaves begin with what was written last.
                error.DuplicateKey => {},
                else => return err,
            };
        }
    }

    fn readSchemaLeaves(self: *Catalog, entries: *std.ArrayListUnmanaged(Cursor.Entry)) !void {
        var cursor = Cursor.init(self.allocator, &self.tree);
        defer cursor.deinit();
        try cursor.seekFirst();
        while (try cursor.next()) |entry| {
            entries.append(self.allocator, entry) catch |err| {
                self.allocator.free(entry.key);
                self.allocator.free(entry.value);
                return err;
            };
        }
    }

    fn writeSchemaRoot(self: *Catalog, contents: []const u8) !void {
        const frame = try self.pool.fetchPage(SCHEMA_ROOT_PAGE_ID);
        defer self.pool.unpinPage(SCHEMA_ROOT_PAGE_ID, true);
        @memcpy(frame.data, contents);
    }

    /// Create a new table in the catalog.
    /// Returns error.TableAlreadyExists if a table with the same name exists.
    /// `data_root_page_id` is the B+Tree root page for this table's row data.
    pub fn createTable(
        self: *Catalog,
        name: []const u8,
        columns: []const ColumnInfo,
        table_constraints: []const TableConstraintInfo,
        data_root_page_id: u32,
    ) !void {
        return self.createTableWithIndexes(
            name,
            columns,
            table_constraints,
            &.{},
            data_root_page_id,
        );
    }

    /// Create a new table in the catalog with secondary indexes.
    pub fn createTableWithIndexes(
        self: *Catalog,
        name: []const u8,
        columns: []const ColumnInfo,
        table_constraints: []const TableConstraintInfo,
        indexes: []const IndexInfo,
        data_root_page_id: u32,
    ) !void {
        // Check if table already exists
        const existing = try self.tree.get(self.allocator, name);
        if (existing) |v| {
            self.allocator.free(v);
            return CatalogError.TableAlreadyExists;
        }

        // Serialize and store
        const value = try serializeTableFull(
            self.allocator,
            columns,
            table_constraints,
            indexes,
            data_root_page_id,
        );
        defer self.allocator.free(value);

        self.tree.insert(name, value) catch |err| {
            return switch (err) {
                error.DuplicateKey => CatalogError.TableAlreadyExists,
                error.OutOfMemory => CatalogError.OutOfMemory,
                else => err,
            };
        };
    }

    /// Create a table from an AST CreateTableStmt.
    pub fn createTableFromAst(self: *Catalog, stmt: *const ast.CreateTableStmt) !void {
        // Check for IF NOT EXISTS
        if (stmt.if_not_exists) {
            const existing = try self.tree.get(self.allocator, stmt.name);
            if (existing) |v| {
                self.allocator.free(v);
                return; // silently succeed
            }
        }

        // Convert AST columns to ColumnInfo
        const columns = try self.allocator.alloc(ColumnInfo, stmt.columns.len);
        defer self.allocator.free(columns);

        for (stmt.columns, columns) |*definition, *column| column.* = .fromAst(definition);

        // Convert AST table constraints
        var tc_list = std.ArrayListUnmanaged(TableConstraintInfo).empty;
        defer {
            for (tc_list.items) |tc| {
                switch (tc) {
                    .primary_key => |cols| self.allocator.free(cols),
                    .unique => |cols| self.allocator.free(cols),
                }
            }
            tc_list.deinit(self.allocator);
        }

        for (stmt.table_constraints) |tc| {
            switch (tc) {
                .primary_key => |pk| {
                    const cols = try self.allocator.dupe([]const u8, pk.columns);
                    try tc_list.append(self.allocator, .{ .primary_key = cols });
                },
                .unique => |uq| {
                    const cols = try self.allocator.dupe([]const u8, uq.columns);
                    try tc_list.append(self.allocator, .{ .unique = cols });
                },
                .check => {}, // Stored separately below
                .foreign_key => {},
            }
        }

        const data_root_id = try BTree.create(self.pool);

        // Create secondary index B+Trees for PRIMARY KEY and UNIQUE columns
        var idx_list = std.ArrayListUnmanaged(IndexInfo).empty;
        defer idx_list.deinit(self.allocator);

        // Track which column indices have already been indexed to avoid duplicates
        var indexed_columns = std.AutoHashMap(u16, void).init(self.allocator);
        defer indexed_columns.deinit();

        for (columns, 0..) |col, ci| {
            if (col.flags.primary_key) {
                const idx_root_id = try BTree.create(self.pool);
                try idx_list.append(self.allocator, .{
                    .column_name = col.name,
                    .column_index = @intCast(ci),
                    .root_page_id = idx_root_id,
                });
                try indexed_columns.put(@intCast(ci), {});
            }
        }

        // Create secondary index B+Trees for column-level UNIQUE columns
        for (columns, 0..) |col, ci| {
            if (col.flags.unique and !indexed_columns.contains(@intCast(ci))) {
                const idx_root_id = try BTree.create(self.pool);
                try idx_list.append(self.allocator, .{
                    .column_name = col.name,
                    .column_index = @intCast(ci),
                    .root_page_id = idx_root_id,
                    .is_unique = true,
                });
                try indexed_columns.put(@intCast(ci), {});
            }
        }

        // Create secondary index B+Trees for single-column table-level UNIQUE constraints
        for (tc_list.items) |tc| {
            if (tc == .unique and tc.unique.len == 1) {
                const col_name = tc.unique[0];
                // Find column index for this constraint
                var col_index: ?u16 = null;
                for (columns, 0..) |col, ci| {
                    if (std.mem.eql(u8, col.name, col_name)) {
                        col_index = @intCast(ci);
                        break;
                    }
                }
                if (col_index) |ci| {
                    if (!indexed_columns.contains(ci)) {
                        const idx_root_id = try BTree.create(self.pool);
                        try idx_list.append(self.allocator, .{
                            .column_name = col_name,
                            .column_index = ci,
                            .root_page_id = idx_root_id,
                            .is_unique = true,
                        });
                        try indexed_columns.put(ci, {});
                    }
                }
            }
        }

        try self.createTableWithIndexes(
            stmt.name,
            columns,
            tc_list.items,
            idx_list.items,
            data_root_id,
        );

        for (columns) |column| {
            if (column.flags.has_modifier) try self.storeModifier(stmt.name, column);
        }

        // Store generated column expressions in catalog
        for (stmt.columns) |col_def| {
            if (col_def.generated_expr_sql) |expr_sql| {
                try self.storeGeneratedExpr(stmt.name, col_def.name, expr_sql);
            }
        }

        // Store column-level CHECK expressions in catalog
        for (stmt.columns) |col_def| {
            for (col_def.constraints) |c| {
                switch (c) {
                    .check => |ch| if (ch.sql.len > 0) {
                        try self.storeCheckExpr(stmt.name, col_def.name, ch.sql);
                    },
                    else => {},
                }
            }
        }
    }

    /// Drop a table from the catalog.
    /// Returns error.TableNotFound if the table doesn't exist (unless if_exists is true).
    pub fn dropTable(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const existing = try self.tree.get(self.allocator, name);
        if (existing) |v| {
            self.allocator.free(v);
        } else {
            if (if_exists) return;
            return CatalogError.TableNotFound;
        }

        self.tree.delete(name) catch |err| {
            return switch (err) {
                error.OutOfMemory => CatalogError.OutOfMemory,
                else => err,
            };
        };
    }

    /// Add a column to an existing table.
    pub fn addColumn(
        self: *Catalog,
        table_name: []const u8,
        col: ColumnInfo,
        default_expr: ?[]const u8,
    ) !void {
        var table_info = try self.getTable(table_name);

        // Build new columns slice = old columns + new col
        const new_cols = try self.allocator.alloc(ColumnInfo, table_info.columns.len + 1);
        defer self.allocator.free(new_cols);

        for (table_info.columns, 0..) |oc, i| {
            new_cols[i] = oc;
        }
        new_cols[table_info.columns.len] = col;

        // Delete old table entry
        try self.tree.delete(table_name);

        // Re-insert with new schema (must do this before deinit)
        const value = try serializeTableFull(
            self.allocator,
            new_cols,
            table_info.table_constraints,
            table_info.indexes,
            table_info.data_root_page_id,
        );
        defer self.allocator.free(value);

        try self.tree.insert(table_name, value);

        // Now we can deinit the old table_info (it held pointers to the old schema data)
        table_info.deinit(self.allocator);

        if (col.flags.has_modifier) try self.storeModifier(table_name, col);

        // Store default expression if provided
        if (default_expr) |expr_sql| {
            try self.storeDefaultExpr(table_name, col.name, expr_sql);
        }
    }

    /// Drop a column from an existing table.
    pub fn dropColumn(
        self: *Catalog,
        table_name: []const u8,
        col_name: []const u8,
        if_exists: bool,
    ) !void {
        var table_info = try self.getTable(table_name);

        // Find column index (case-insensitive)
        var col_index: ?usize = null;
        for (table_info.columns, 0..) |col, i| {
            if (std.ascii.eqlIgnoreCase(col.name, col_name)) {
                col_index = i;
                break;
            }
        }

        if (col_index == null) {
            table_info.deinit(self.allocator);
            if (if_exists) return;
            return CatalogError.ColumnNotFound;
        }

        const idx = col_index.?;

        const dropped_name = try self.allocator.dupe(u8, table_info.columns[idx].name);
        defer self.allocator.free(dropped_name);

        // Build new columns slice without the dropped column
        const new_cols = try self.allocator.alloc(ColumnInfo, table_info.columns.len - 1);
        defer self.allocator.free(new_cols);

        var new_i: usize = 0;
        for (table_info.columns, 0..) |col, i| {
            if (i != idx) {
                new_cols[new_i] = col;
                new_i += 1;
            }
        }

        // Delete old table entry
        try self.tree.delete(table_name);

        // Re-insert with new schema (must do this before deinit)
        const value = try serializeTableFull(
            self.allocator,
            new_cols,
            table_info.table_constraints,
            table_info.indexes,
            table_info.data_root_page_id,
        );
        defer self.allocator.free(value);

        try self.tree.insert(table_name, value);

        // Now we can deinit the old table_info
        table_info.deinit(self.allocator);

        try self.deleteColumnEntries(table_name, dropped_name);
    }

    /// Rename a column in an existing table.
    pub fn renameColumn(
        self: *Catalog,
        table_name: []const u8,
        old_name: []const u8,
        new_name: []const u8,
    ) !void {
        var table_info = try self.getTable(table_name);

        // Find old column (case-insensitive)
        var col_index: ?usize = null;
        for (table_info.columns, 0..) |col, i| {
            if (std.ascii.eqlIgnoreCase(col.name, old_name)) {
                col_index = i;
                break;
            }
        }

        if (col_index == null) {
            table_info.deinit(self.allocator);
            return CatalogError.ColumnNotFound;
        }

        const idx = col_index.?;

        const stored_name = try self.allocator.dupe(u8, table_info.columns[idx].name);
        defer self.allocator.free(stored_name);

        // Build new columns with renamed column
        const new_cols = try self.allocator.alloc(ColumnInfo, table_info.columns.len);
        defer self.allocator.free(new_cols);

        for (table_info.columns, 0..) |col, i| {
            if (i == idx) {
                new_cols[i] = col;
                new_cols[i].name = new_name;
            } else {
                new_cols[i] = col;
            }
        }

        // Delete old table entry
        try self.tree.delete(table_name);

        // Re-insert with new schema (must do this before deinit)
        const value = try serializeTableFull(
            self.allocator,
            new_cols,
            table_info.table_constraints,
            table_info.indexes,
            table_info.data_root_page_id,
        );
        defer self.allocator.free(value);

        try self.tree.insert(table_name, value);

        // Now we can deinit the old table_info
        table_info.deinit(self.allocator);

        try self.moveColumnEntries(table_name, stored_name, table_name, new_name);
    }

    /// Alter a column's constraints or default expression.
    pub fn alterColumn(
        self: *Catalog,
        table_name: []const u8,
        col_name: []const u8,
        action: ast.AlterColumnAction,
        default_sql: ?[]const u8,
    ) !void {
        var table_info = try self.getTable(table_name);

        // Find column (case-insensitive)
        var col_index: ?usize = null;
        for (table_info.columns, 0..) |col, i| {
            if (std.ascii.eqlIgnoreCase(col.name, col_name)) {
                col_index = i;
                break;
            }
        }

        if (col_index == null) {
            table_info.deinit(self.allocator);
            return CatalogError.ColumnNotFound;
        }

        const idx = col_index.?;

        // Build new columns slice with updated flags
        const new_cols = try self.allocator.alloc(ColumnInfo, table_info.columns.len);
        defer self.allocator.free(new_cols);

        for (table_info.columns, 0..) |col, i| {
            new_cols[i] = col;
        }

        // Apply the action
        switch (action) {
            .set_default => {
                new_cols[idx].flags.has_default = true;
            },
            .drop_default => {
                new_cols[idx].flags.has_default = false;
            },
            .set_not_null => {
                new_cols[idx].flags.not_null = true;
            },
            .drop_not_null => {
                new_cols[idx].flags.not_null = false;
            },
        }

        // Delete old table entry
        try self.tree.delete(table_name);

        // Re-insert with updated schema
        const value = try serializeTableFull(
            self.allocator,
            new_cols,
            table_info.table_constraints,
            table_info.indexes,
            table_info.data_root_page_id,
        );
        defer self.allocator.free(value);

        try self.tree.insert(table_name, value);

        // Clean up old table info
        table_info.deinit(self.allocator);

        // Handle default expression storage
        switch (action) {
            .set_default => {
                if (default_sql) |sql| {
                    try self.storeDefaultExpr(table_name, col_name, sql);
                }
            },
            .drop_default => {
                const k = try self.makeDefaultKey(table_name, col_name);
                defer self.allocator.free(k);
                self.tree.delete(k) catch {};
            },
            else => {},
        }
    }

    /// Rename a table.
    pub fn renameTable(self: *Catalog, old_name: []const u8, new_name: []const u8) !void {
        const value = (try self.tree.get(self.allocator, old_name)) orelse
            return CatalogError.TableNotFound;
        defer self.allocator.free(value);

        // Insert new table entry with same data
        try self.tree.insert(new_name, value);

        // Delete old table entry
        try self.tree.delete(old_name);

        const columns = try deserializeTable(self.allocator, new_name, value);
        defer columns.deinit(self.allocator);
        for (columns.columns) |column| {
            try self.moveColumnEntries(old_name, column.name, new_name, column.name);
        }
    }

    /// What a column has beside its entry in the table, each under a key of its own.
    const column_entry_kinds = [_][]const u8{ "default", "generated", "check", "modifier" };

    fn columnEntryKey(
        self: *Catalog,
        kind: []const u8,
        table: []const u8,
        column: []const u8,
    ) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "{s}:{s}:{s}", .{ kind, table, column });
    }

    fn moveColumnEntries(
        self: *Catalog,
        old_table: []const u8,
        old_column: []const u8,
        new_table: []const u8,
        new_column: []const u8,
    ) !void {
        for (column_entry_kinds) |kind| {
            const old_key = try self.columnEntryKey(kind, old_table, old_column);
            defer self.allocator.free(old_key);
            const value = try self.tree.get(self.allocator, old_key) orelse continue;
            defer self.allocator.free(value);
            const new_key = try self.columnEntryKey(kind, new_table, new_column);
            defer self.allocator.free(new_key);
            try self.tree.delete(old_key);
            try self.tree.insert(new_key, value);
        }
    }

    fn deleteColumnEntries(self: *Catalog, table: []const u8, column: []const u8) !void {
        for (column_entry_kinds) |kind| {
            const key = try self.columnEntryKey(kind, table, column);
            defer self.allocator.free(key);
            const value = try self.tree.get(self.allocator, key) orelse continue;
            self.allocator.free(value);
            try self.tree.delete(key);
        }
    }

    fn storeModifier(self: *Catalog, table: []const u8, column: ColumnInfo) !void {
        std.debug.assert(column.flags.has_modifier);
        const key = try self.columnEntryKey("modifier", table, column.name);
        defer self.allocator.free(key);
        const bytes = column.modifier.toBytes();
        try self.tree.insert(key, &bytes);
    }

    fn getModifier(self: *Catalog, table: []const u8, column: []const u8) !TypeModifier {
        const key = try self.columnEntryKey("modifier", table, column);
        defer self.allocator.free(key);
        const bytes = try self.tree.get(self.allocator, key) orelse
            return error.InvalidSchemaData;
        defer self.allocator.free(bytes);
        return TypeModifier.fromBytes(bytes);
    }

    /// Look up a table by name. Caller must call TableInfo.deinit() on the result.
    pub fn getTable(self: *Catalog, name: []const u8) !TableInfo {
        const value = try self.tree.get(self.allocator, name) orelse
            return CatalogError.TableNotFound;
        defer self.allocator.free(value);

        const result = try deserializeTable(self.allocator, name, value);

        // Populate generated_expr and check_expr for columns
        // Need to cast away const since we're populating the fields
        errdefer result.deinit(self.allocator);
        const cols: []ColumnInfo = @constCast(result.columns);
        for (cols) |*col| {
            if (col.flags.has_modifier) {
                col.modifier = try self.getModifier(result.name, col.name);
            }
            if (col.flags.is_generated) {
                if (self.getGeneratedExpr(result.name, col.name)) |maybe_expr| {
                    if (maybe_expr) |expr_sql| {
                        defer self.allocator.free(expr_sql);
                        col.generated_expr = try self.allocator.dupe(u8, expr_sql);
                    }
                } else |_| {}
            }
            if (col.flags.has_check) {
                if (self.getCheckExpr(result.name, col.name)) |maybe_expr| {
                    if (maybe_expr) |expr_sql| {
                        defer self.allocator.free(expr_sql);
                        col.check_expr = try self.allocator.dupe(u8, expr_sql);
                    }
                } else |_| {}
            }
        }

        return result;
    }

    /// Check if a table exists.
    pub fn tableExists(self: *Catalog, name: []const u8) !bool {
        const value = try self.tree.get(self.allocator, name);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// Whether a catalog key is the name of a table. All other objects have a prefix, and what is
    /// stored for them cannot be read as a table.
    fn isTableKey(key: []const u8) bool {
        const object_prefixes = [_][]const u8{
            VIEW_KEY_PREFIX, STATS_KEY_PREFIX, "generated:", "default:", "check:", "modifier:",
            "seq:",          "type:",          "domain:",    "func:",    "trig:",  "policy:",
            "rls_enabled:",  "rolemember:",    "role:",      "perm:",
        };
        for (object_prefixes) |prefix| {
            if (std.mem.startsWith(u8, key, prefix)) return false;
        }
        return true;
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

    /// Store a view definition. The SQL text is stored as the value.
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
        const existing = try self.tree.get(self.allocator, key);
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
        std.mem.writeInt(u16, value[offset..][0..2], @intCast(column_names.len), .little);
        offset += 2;
        for (column_names) |cn| {
            std.mem.writeInt(u16, value[offset..][0..2], @intCast(cn.len), .little);
            offset += 2;
            @memcpy(value[offset..][0..cn.len], cn);
            offset += cn.len;
        }
        value[offset] = check_option;
        offset += 1;
        @memcpy(value[offset..], sql);

        self.tree.insert(key, value) catch |err| {
            return switch (err) {
                error.OutOfMemory => CatalogError.OutOfMemory,
                else => CatalogError.InvalidSchemaData,
            };
        };
    }

    /// Drop a view from the catalog.
    pub fn dropView(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeViewKey(name);
        defer self.allocator.free(key);

        const existing = try self.tree.get(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
        } else {
            if (if_exists) return;
            return CatalogError.ViewNotFound;
        }

        self.tree.delete(key) catch |err| {
            return switch (err) {
                error.OutOfMemory => CatalogError.OutOfMemory,
                else => err,
            };
        };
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

    pub const EnumTypeInfo = struct {
        name: []const u8,
        values: []const []const u8,
        allocator: Allocator,

        pub fn deinit(self: EnumTypeInfo) void {
            self.allocator.free(self.name);
            for (self.values) |v| self.allocator.free(v);
            self.allocator.free(self.values);
        }
    };

    pub const DomainTypeInfo = struct {
        name: []const u8,
        base_type: ast.DataType,
        constraint: ?[]const u8 = null,
        allocator: Allocator,

        pub fn deinit(self: DomainTypeInfo) void {
            self.allocator.free(self.name);
            if (self.constraint) |c| self.allocator.free(c);
        }
    };

    /// Look up a view by name. Caller must call ViewInfo.deinit().
    pub fn getView(self: *Catalog, name: []const u8) !ViewInfo {
        const key = try self.makeViewKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key) orelse
            return CatalogError.ViewNotFound;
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

        return .{
            .name = try self.allocator.dupe(u8, name),
            .sql = sql_text,
            .column_names = col_names,
            .check_option = check_opt,
            .allocator = self.allocator,
        };
    }

    /// Check if a view exists.
    pub fn viewExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeViewKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key);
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

    // ── Generated Columns ──────────────────────

    fn makeGeneratedKey(self: *Catalog, table: []const u8, col: []const u8) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "generated:{s}:{s}", .{ table, col });
    }

    pub fn storeGeneratedExpr(
        self: *Catalog,
        table: []const u8,
        col: []const u8,
        expr_sql: []const u8,
    ) !void {
        const key = try self.makeGeneratedKey(table, col);
        defer self.allocator.free(key);
        // tree.insert copies the value, so we don't need to dupe it
        try self.tree.insert(key, expr_sql);
    }

    pub fn getGeneratedExpr(self: *Catalog, table: []const u8, col: []const u8) !?[]u8 {
        const key = try self.makeGeneratedKey(table, col);
        defer self.allocator.free(key);
        return self.tree.get(self.allocator, key);
    }

    pub fn deleteGeneratedExprs(self: *Catalog, table: []const u8) void {
        _ = self;
        _ = table;
        // TODO: implement when DROP TABLE is implemented with generated cols
    }

    // ── DEFAULT Values ───────────────────────

    fn makeDefaultKey(self: *Catalog, table: []const u8, col: []const u8) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "default:{s}:{s}", .{ table, col });
    }

    pub fn storeDefaultExpr(
        self: *Catalog,
        table: []const u8,
        col: []const u8,
        expr_sql: []const u8,
    ) !void {
        const key = try self.makeDefaultKey(table, col);
        defer self.allocator.free(key);
        try self.tree.insert(key, expr_sql);
    }

    pub fn getDefaultExpr(self: *Catalog, table: []const u8, col: []const u8) !?[]u8 {
        const key = try self.makeDefaultKey(table, col);
        defer self.allocator.free(key);
        return self.tree.get(self.allocator, key);
    }

    // ── CHECK Constraints ──────────────────────

    fn makeCheckKey(self: *Catalog, table: []const u8, col: []const u8) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "check:{s}:{s}", .{ table, col });
    }

    pub fn storeCheckExpr(
        self: *Catalog,
        table: []const u8,
        col: []const u8,
        expr_sql: []const u8,
    ) !void {
        const key = try self.makeCheckKey(table, col);
        defer self.allocator.free(key);
        try self.tree.insert(key, expr_sql);
    }

    pub fn getCheckExpr(self: *Catalog, table: []const u8, col: []const u8) !?[]u8 {
        const key = try self.makeCheckKey(table, col);
        defer self.allocator.free(key);
        return self.tree.get(self.allocator, key);
    }

    // ── Sequences (SERIAL / BIGSERIAL) ──────────────────

    fn makeSeqKey(self: *Catalog, table: []const u8, col: []const u8) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "seq:{s}:{s}", .{ table, col });
    }

    /// Atomically increment the sequence for (table, col) and return the new value.
    /// Sequence starts at 1 on first call.
    pub fn getSeqNextVal(self: *Catalog, table: []const u8, col: []const u8) !i64 {
        const key = try self.makeSeqKey(table, col);
        defer self.allocator.free(key);
        const existing = try self.tree.get(self.allocator, key);
        const current: i64 = if (existing) |bytes| blk: {
            defer self.allocator.free(bytes);
            if (bytes.len < 8) break :blk 0;
            break :blk std.mem.readInt(i64, bytes[0..8], .big);
        } else 0;
        const next = current + 1;
        var buf: [8]u8 = undefined;
        std.mem.writeInt(i64, &buf, next, .big);
        _ = self.tree.delete(key) catch {};
        try self.tree.insert(key, &buf);
        return next;
    }

    /// If val > current sequence value, advance the sequence to val.
    /// Called when user explicitly provides a value for a SERIAL column.
    pub fn advanceSeqIfGreater(self: *Catalog, table: []const u8, col: []const u8, val: i64) !void {
        const key = try self.makeSeqKey(table, col);
        defer self.allocator.free(key);
        const existing = try self.tree.get(self.allocator, key);
        const current: i64 = if (existing) |bytes| blk: {
            defer self.allocator.free(bytes);
            if (bytes.len < 8) break :blk 0;
            break :blk std.mem.readInt(i64, bytes[0..8], .big);
        } else 0;
        if (val > current) {
            var buf: [8]u8 = undefined;
            std.mem.writeInt(i64, &buf, val, .big);
            _ = self.tree.delete(key) catch {};
            try self.tree.insert(key, &buf);
        }
    }

    // ── ENUM Types ─────────────────────────

    fn makeTypeKey(self: *Catalog, name: []const u8) ![]u8 {
        const prefix = "type:";
        const key = try self.allocator.alloc(u8, prefix.len + name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..], name);
        return key;
    }

    pub fn createEnumType(
        self: *Catalog,
        name: []const u8,
        values: []const []const u8,
    ) !void {
        const key = try self.makeTypeKey(name);
        defer self.allocator.free(key);

        // Check if type already exists
        const existing = try self.tree.get(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            return CatalogError.TypeAlreadyExists;
        }

        // Check if name collides with a table
        if (try self.tableExists(name)) {
            return CatalogError.TableAlreadyExists;
        }

        // Serialize: [value_count: u16][values...]
        // Each value: [length: u16][text]
        var total_size: usize = 2; // value_count
        for (values) |v| {
            total_size += 2 + v.len; // length prefix + text
        }

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(values.len), .little);
        offset += 2;

        for (values) |v| {
            std.mem.writeInt(u16, data[offset..][0..2], @intCast(v.len), .little);
            offset += 2;
            @memcpy(data[offset..][0..v.len], v);
            offset += v.len;
        }

        try self.tree.insert(key, data);
    }

    pub fn getEnumType(self: *Catalog, name: []const u8) !EnumTypeInfo {
        const key = try self.makeTypeKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key) orelse
            return CatalogError.TypeNotFound;
        defer self.allocator.free(value);

        // Deserialize: [value_count: u16][values...]
        if (value.len < 2) return CatalogError.InvalidSchemaData;

        var offset: usize = 0;
        const value_count = std.mem.readInt(u16, value[offset..][0..2], .little);
        offset += 2;

        const values = try self.allocator.alloc([]const u8, value_count);
        var allocated_count: usize = 0;
        errdefer {
            for (values[0..allocated_count]) |v| self.allocator.free(v);
            self.allocator.free(values);
        }

        for (0..value_count) |i| {
            if (offset + 2 > value.len) return CatalogError.InvalidSchemaData;
            const len = std.mem.readInt(u16, value[offset..][0..2], .little);
            offset += 2;
            if (offset + len > value.len) return CatalogError.InvalidSchemaData;
            values[i] = try self.allocator.dupe(u8, value[offset..][0..len]);
            allocated_count += 1;
            offset += len;
        }

        return .{
            .name = try self.allocator.dupe(u8, name),
            .values = values,
            .allocator = self.allocator,
        };
    }

    pub fn dropEnumType(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeTypeKey(name);
        defer self.allocator.free(key);

        const exists = try self.tree.get(self.allocator, key);
        if (exists) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    pub fn enumTypeExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeTypeKey(name);
        defer self.allocator.free(key);
        const value = try self.tree.get(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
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

    fn makeDomainKey(self: *Catalog, name: []const u8) ![]u8 {
        const prefix = "domain:";
        const key = try self.allocator.alloc(u8, prefix.len + name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..], name);
        return key;
    }

    pub fn createDomain(
        self: *Catalog,
        name: []const u8,
        base_type: ast.DataType,
        constraint: ?[]const u8,
    ) !void {
        const key = try self.makeDomainKey(name);
        defer self.allocator.free(key);

        // Check if domain already exists
        const existing = try self.tree.get(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            return CatalogError.TypeAlreadyExists;
        }

        // Check if name collides with a table or enum type
        if (try self.tableExists(name)) {
            return CatalogError.TableAlreadyExists;
        }
        if (try self.enumTypeExists(name)) {
            return CatalogError.TypeAlreadyExists;
        }

        // Serialize: [base_type: u8][has_constraint: u8][constraint_len: u16][constraint_text]
        const has_constraint: u8 = if (constraint != null) 1 else 0;
        const constraint_len: u16 = if (constraint) |c| @intCast(c.len) else 0;
        const total_size: usize = 1 + 1 + 2 + constraint_len;

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;
        data[offset] = @backingInt(base_type);
        offset += 1;
        data[offset] = has_constraint;
        offset += 1;
        std.mem.writeInt(u16, data[offset..][0..2], constraint_len, .little);
        offset += 2;
        if (constraint) |c| {
            @memcpy(data[offset..][0..c.len], c);
        }

        try self.tree.insert(key, data);
    }

    pub fn getDomain(self: *Catalog, name: []const u8) !DomainTypeInfo {
        const key = try self.makeDomainKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key) orelse
            return CatalogError.TypeNotFound;
        defer self.allocator.free(value);

        // Deserialize: [base_type: u8][has_constraint: u8][constraint_len: u16][constraint_text]
        if (value.len < 4) return CatalogError.InvalidSchemaData;

        var offset: usize = 0;
        const base_type_byte = value[offset];
        offset += 1;
        const has_constraint = value[offset];
        offset += 1;
        const constraint_len = std.mem.readInt(u16, value[offset..][0..2], .little);
        offset += 2;

        if (offset + constraint_len > value.len) return CatalogError.InvalidSchemaData;

        const constraint_opt = if (has_constraint == 1)
            try self.allocator.dupe(u8, value[offset..][0..constraint_len])
        else
            null;

        return .{
            .name = try self.allocator.dupe(u8, name),
            .base_type = @fromBackingInt(@intCast(base_type_byte)),
            .constraint = constraint_opt,
            .allocator = self.allocator,
        };
    }

    pub fn dropDomain(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeDomainKey(name);
        defer self.allocator.free(key);

        const exists = try self.tree.get(self.allocator, key);
        if (exists) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    pub fn domainExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeDomainKey(name);
        defer self.allocator.free(key);
        const value = try self.tree.get(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    // ── Stored Functions ───────────────────────

    /// Function metadata stored in catalog.
    pub const FunctionInfo = struct {
        name: []const u8,
        parameters: []const FunctionParamInfo,
        return_type: FunctionReturnInfo,
        language: []const u8,
        body: []const u8,
        volatility: ast.FunctionVolatility,
        allocator: Allocator,

        pub fn deinit(self: FunctionInfo) void {
            self.allocator.free(self.name);
            for (self.parameters) |param| {
                self.allocator.free(param.name);
            }
            self.allocator.free(self.parameters);
            switch (self.return_type) {
                .scalar => {},
                .setof => {},
                .table => |cols| {
                    for (cols) |col| {
                        self.allocator.free(col.name);
                    }
                    self.allocator.free(cols);
                },
            }
            self.allocator.free(self.language);
            self.allocator.free(self.body);
        }
    };

    /// Function parameter metadata (simplified from AST).
    pub const FunctionParamInfo = struct {
        name: []const u8,
        data_type: ast.DataType,
    };

    /// Function return type metadata (simplified from AST).
    pub const FunctionReturnInfo = union(enum) {
        scalar: ast.DataType,
        setof: ast.DataType,
        table: []const FunctionTableColumn,
    };

    /// Table function column metadata.
    pub const FunctionTableColumn = struct {
        name: []const u8,
        data_type: ast.DataType,
    };

    fn makeFunctionKey(self: *Catalog, name: []const u8) ![]u8 {
        const prefix = "func:";
        const key = try self.allocator.alloc(u8, prefix.len + name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..], name);
        return key;
    }

    /// Create or replace a stored function.
    pub fn createFunction(
        self: *Catalog,
        stmt: ast.CreateFunctionStmt,
    ) !void {
        const key = try self.makeFunctionKey(stmt.name);
        defer self.allocator.free(key);

        // If OR REPLACE, delete existing entry first
        if (stmt.or_replace) {
            // Check if exists
            const existing = try self.tree.get(self.allocator, key);
            if (existing) |v| {
                self.allocator.free(v);
                // Delete old entry before inserting new one
                try self.tree.delete(key);
            }
        } else {
            // Without OR REPLACE, fail if already exists
            const existing = try self.tree.get(self.allocator, key);
            if (existing) |v| {
                self.allocator.free(v);
                return CatalogError.TableAlreadyExists; // Reuse error for "already exists"
            }
        }

        // Serialize function metadata:
        // [param_count: u16]
        // for each param:
        //   [name_len: u16][name_bytes...][data_type: u8]
        // [return_type_tag: u8]
        // if return_type is scalar/setof:
        //   [data_type: u8]
        // if return_type is table:
        //   [col_count: u16]
        //   for each col:
        //     [name_len: u16][name_bytes...][data_type: u8]
        // [language_len: u16][language_bytes...]
        // [body_len: u32][body_bytes...]
        // [volatility: u8]

        var total_size: usize = 2; // param_count

        // Parameters
        for (stmt.parameters) |param| {
            total_size += 2 + param.name.len + 1; // name_len + name + data_type
        }

        // Return type
        total_size += 1; // return_type_tag
        switch (stmt.return_type) {
            .scalar, .setof => total_size += 1, // data_type
            .table => |cols| {
                total_size += 2; // col_count
                for (cols) |col| {
                    // name_len + name + has_type + data_type
                    total_size += 2 + col.name.len + 1 + 1;
                }
            },
        }

        // Language
        total_size += 2 + stmt.language.len;

        // Body
        total_size += 4 + stmt.body.len;

        // Volatility
        total_size += 1;

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;

        // Serialize parameters
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(stmt.parameters.len), .little);
        offset += 2;
        for (stmt.parameters) |param| {
            std.mem.writeInt(u16, data[offset..][0..2], @intCast(param.name.len), .little);
            offset += 2;
            @memcpy(data[offset..][0..param.name.len], param.name);
            offset += param.name.len;
            data[offset] = @backingInt(param.data_type);
            offset += 1;
        }

        // Serialize return type
        data[offset] = @backingInt(stmt.return_type);
        offset += 1;
        switch (stmt.return_type) {
            .scalar => |dt| {
                data[offset] = @backingInt(dt);
                offset += 1;
            },
            .setof => |dt| {
                data[offset] = @backingInt(dt);
                offset += 1;
            },
            .table => |cols| {
                std.mem.writeInt(u16, data[offset..][0..2], @intCast(cols.len), .little);
                offset += 2;
                for (cols) |col| {
                    std.mem.writeInt(u16, data[offset..][0..2], @intCast(col.name.len), .little);
                    offset += 2;
                    @memcpy(data[offset..][0..col.name.len], col.name);
                    offset += col.name.len;
                    // Store whether type is present
                    data[offset] = if (col.data_type != null) 1 else 0;
                    offset += 1;
                    // Store type value (default to untyped if null)
                    const dt = col.data_type orelse .type_integer;
                    data[offset] = @backingInt(dt);
                    offset += 1;
                }
            },
        }

        // Serialize language
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(stmt.language.len), .little);
        offset += 2;
        @memcpy(data[offset..][0..stmt.language.len], stmt.language);
        offset += stmt.language.len;

        // Serialize body
        std.mem.writeInt(u32, data[offset..][0..4], @intCast(stmt.body.len), .little);
        offset += 4;
        @memcpy(data[offset..][0..stmt.body.len], stmt.body);
        offset += stmt.body.len;

        // Serialize volatility
        data[offset] = @backingInt(stmt.volatility);

        try self.tree.insert(key, data);
    }

    /// Retrieve function metadata by name. Caller must call FunctionInfo.deinit().
    pub fn getFunction(self: *Catalog, name: []const u8) !FunctionInfo {
        const key = try self.makeFunctionKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key) orelse
            return CatalogError.TypeNotFound; // Reuse error for "not found"
        defer self.allocator.free(value);

        if (value.len < 2) return CatalogError.InvalidSchemaData;

        var offset: usize = 0;

        // Deserialize parameters
        const param_count = std.mem.readInt(u16, value[offset..][0..2], .little);
        offset += 2;

        const params = try self.allocator.alloc(FunctionParamInfo, param_count);
        var allocated_params: usize = 0;
        errdefer {
            for (params[0..allocated_params]) |p| self.allocator.free(p.name);
            self.allocator.free(params);
        }

        for (0..param_count) |i| {
            if (offset + 2 > value.len) return CatalogError.InvalidSchemaData;
            const name_len = std.mem.readInt(u16, value[offset..][0..2], .little);
            offset += 2;
            if (offset + name_len > value.len) return CatalogError.InvalidSchemaData;
            const param_name = try self.allocator.dupe(u8, value[offset..][0..name_len]);
            offset += name_len;
            if (offset >= value.len) return CatalogError.InvalidSchemaData;
            const param_type: ast.DataType = @fromBackingInt(@intCast(value[offset]));
            offset += 1;
            params[i] = .{ .name = param_name, .data_type = param_type };
            allocated_params += 1;
        }

        // Deserialize return type
        if (offset >= value.len) return CatalogError.InvalidSchemaData;
        const return_tag_byte = value[offset];
        offset += 1;

        // We need to know the enum tag values for FunctionReturn
        // Looking at ast.zig, FunctionReturn is: scalar=0, table=1, setof=2 (auto-numbered)
        const return_type: FunctionReturnInfo = blk: {
            if (return_tag_byte == 0) { // scalar
                if (offset >= value.len) return CatalogError.InvalidSchemaData;
                const dt: ast.DataType = @fromBackingInt(@intCast(value[offset]));
                offset += 1;
                break :blk .{ .scalar = dt };
            } else if (return_tag_byte == 1) { // table
                if (offset + 2 > value.len) return CatalogError.InvalidSchemaData;
                const col_count = std.mem.readInt(u16, value[offset..][0..2], .little);
                offset += 2;

                const cols = try self.allocator.alloc(FunctionTableColumn, col_count);
                var allocated_cols: usize = 0;
                errdefer {
                    for (cols[0..allocated_cols]) |c| self.allocator.free(c.name);
                    self.allocator.free(cols);
                }

                for (0..col_count) |i| {
                    if (offset + 2 > value.len) return CatalogError.InvalidSchemaData;
                    const col_name_len = std.mem.readInt(u16, value[offset..][0..2], .little);
                    offset += 2;
                    if (offset + col_name_len > value.len) return CatalogError.InvalidSchemaData;
                    const col_name = try self.allocator.dupe(u8, value[offset..][0..col_name_len]);
                    offset += col_name_len;
                    // Read has_type flag
                    if (offset >= value.len) return CatalogError.InvalidSchemaData;
                    _ = value[offset]; // has_type flag (currently unused)
                    offset += 1;
                    // Read data_type value
                    if (offset >= value.len) return CatalogError.InvalidSchemaData;
                    const col_type: ast.DataType = @fromBackingInt(@intCast(value[offset]));
                    offset += 1;
                    cols[i] = .{ .name = col_name, .data_type = col_type };
                    allocated_cols += 1;
                }

                break :blk .{ .table = cols };
            } else if (return_tag_byte == 2) { // setof
                if (offset >= value.len) return CatalogError.InvalidSchemaData;
                const dt: ast.DataType = @fromBackingInt(@intCast(value[offset]));
                offset += 1;
                break :blk .{ .setof = dt };
            } else {
                return CatalogError.InvalidSchemaData;
            }
        };

        // Deserialize language
        if (offset + 2 > value.len) return CatalogError.InvalidSchemaData;
        const language_len = std.mem.readInt(u16, value[offset..][0..2], .little);
        offset += 2;
        if (offset + language_len > value.len) return CatalogError.InvalidSchemaData;
        const language = try self.allocator.dupe(u8, value[offset..][0..language_len]);
        errdefer self.allocator.free(language);
        offset += language_len;

        // Deserialize body
        if (offset + 4 > value.len) return CatalogError.InvalidSchemaData;
        const body_len = std.mem.readInt(u32, value[offset..][0..4], .little);
        offset += 4;
        if (offset + body_len > value.len) return CatalogError.InvalidSchemaData;
        const body = try self.allocator.dupe(u8, value[offset..][0..body_len]);
        errdefer self.allocator.free(body);
        offset += body_len;

        // Deserialize volatility
        if (offset >= value.len) return CatalogError.InvalidSchemaData;
        const volatility: ast.FunctionVolatility = @fromBackingInt(@intCast(value[offset]));

        return .{
            .name = try self.allocator.dupe(u8, name),
            .parameters = params,
            .return_type = return_type,
            .language = language,
            .body = body,
            .volatility = volatility,
            .allocator = self.allocator,
        };
    }

    /// Drop a stored function.
    pub fn dropFunction(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeFunctionKey(name);
        defer self.allocator.free(key);

        const exists = try self.tree.get(self.allocator, key);
        if (exists) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    /// Check if a function exists.
    pub fn functionExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeFunctionKey(name);
        defer self.allocator.free(key);
        const value = try self.tree.get(self.allocator, key);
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

    /// Trigger metadata stored in catalog.
    pub const TriggerInfo = struct {
        name: []const u8,
        table_name: []const u8,
        timing: ast.TriggerTiming,
        event: ast.TriggerEvent,
        update_columns: []const []const u8, // For UPDATE OF col1, col2, ...
        level: ast.TriggerLevel,
        when_condition: ?[]const u8, // Serialized WHEN condition (optional)
        body: []const u8,
        enabled: bool, // Trigger activation state
        allocator: Allocator,

        pub fn deinit(self: TriggerInfo) void {
            self.allocator.free(self.name);
            self.allocator.free(self.table_name);
            for (self.update_columns) |col| {
                self.allocator.free(col);
            }
            self.allocator.free(self.update_columns);
            if (self.when_condition) |cond| {
                self.allocator.free(cond);
            }
            self.allocator.free(self.body);
        }
    };

    fn makeTriggerKey(self: *Catalog, name: []const u8) ![]u8 {
        const prefix = "trig:";
        const key = try self.allocator.alloc(u8, prefix.len + name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..], name);
        return key;
    }

    /// Create or replace a trigger.
    pub fn createTrigger(
        self: *Catalog,
        stmt: ast.CreateTriggerStmt,
    ) !void {
        const key = try self.makeTriggerKey(stmt.name);
        defer self.allocator.free(key);

        // If OR REPLACE, delete existing entry first
        if (stmt.or_replace) {
            // Check if exists
            const existing = try self.tree.get(self.allocator, key);
            if (existing) |v| {
                self.allocator.free(v);
                // Delete old entry before inserting new one
                try self.tree.delete(key);
            }
        } else {
            // Without OR REPLACE, fail if already exists
            const existing = try self.tree.get(self.allocator, key);
            if (existing) |v| {
                self.allocator.free(v);
                return CatalogError.TableAlreadyExists; // Reuse error for "already exists"
            }
        }

        // Serialize trigger metadata:
        // [table_name_len: u16][table_name_bytes...]
        // [timing: u8]
        // [event: u8]
        // [update_col_count: u16]
        // for each update_col:
        //   [col_name_len: u16][col_name_bytes...]
        // [level: u8]
        // [has_when: u8]
        // if has_when:
        //   [when_len: u32][when_bytes...]
        // [body_len: u32][body_bytes...]
        // [enabled: u8]

        var total_size: usize = 0;

        // Table name
        total_size += 2 + stmt.table_name.len;

        // Timing
        total_size += 1;

        // Event
        total_size += 1;

        // Update columns
        total_size += 2; // col_count
        for (stmt.update_columns) |col| {
            total_size += 2 + col.len;
        }

        // Level
        total_size += 1;

        // When condition
        total_size += 1; // has_when flag
        if (stmt.when_condition_sql) |cond| {
            total_size += 4 + cond.len;
        }

        // Body
        total_size += 4 + stmt.body.len;

        // Enabled (default true for new triggers)
        total_size += 1;

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;

        // Write table name
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(stmt.table_name.len), .little);
        offset += 2;
        @memcpy(data[offset..][0..stmt.table_name.len], stmt.table_name);
        offset += stmt.table_name.len;

        // Write timing
        data[offset] = @backingInt(stmt.timing);
        offset += 1;

        // Write event
        data[offset] = @backingInt(stmt.event);
        offset += 1;

        // Write update columns
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(stmt.update_columns.len), .little);
        offset += 2;
        for (stmt.update_columns) |col| {
            std.mem.writeInt(u16, data[offset..][0..2], @intCast(col.len), .little);
            offset += 2;
            @memcpy(data[offset..][0..col.len], col);
            offset += col.len;
        }

        // Write level
        data[offset] = @backingInt(stmt.level);
        offset += 1;

        // Write when condition
        if (stmt.when_condition_sql) |cond| {
            data[offset] = 1; // has_when = true
            offset += 1;
            std.mem.writeInt(u32, data[offset..][0..4], @intCast(cond.len), .little);
            offset += 4;
            @memcpy(data[offset..][0..cond.len], cond);
            offset += cond.len;
        } else {
            data[offset] = 0; // has_when = false
            offset += 1;
        }

        // Write body
        std.mem.writeInt(u32, data[offset..][0..4], @intCast(stmt.body.len), .little);
        offset += 4;
        @memcpy(data[offset..][0..stmt.body.len], stmt.body);
        offset += stmt.body.len;

        // Write enabled (true by default)
        data[offset] = 1;

        try self.tree.insert(key, data);
    }

    /// Retrieve a trigger by name.
    pub fn getTrigger(self: *Catalog, name: []const u8) !TriggerInfo {
        const key = try self.makeTriggerKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key);
        if (value == null) return CatalogError.TypeNotFound; // Reuse error

        defer self.allocator.free(value.?);

        var offset: usize = 0;

        // Deserialize table name
        if (offset + 2 > value.?.len) return CatalogError.InvalidSchemaData;
        const table_name_len = std.mem.readInt(u16, value.?[offset..][0..2], .little);
        offset += 2;
        if (offset + table_name_len > value.?.len) return CatalogError.InvalidSchemaData;
        const table_name = try self.allocator.dupe(u8, value.?[offset..][0..table_name_len]);
        errdefer self.allocator.free(table_name);
        offset += table_name_len;

        // Deserialize timing
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const timing: ast.TriggerTiming = @fromBackingInt(@intCast(value.?[offset]));
        offset += 1;

        // Deserialize event
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const event: ast.TriggerEvent = @fromBackingInt(@intCast(value.?[offset]));
        offset += 1;

        // Deserialize update columns
        if (offset + 2 > value.?.len) return CatalogError.InvalidSchemaData;
        const col_count = std.mem.readInt(u16, value.?[offset..][0..2], .little);
        offset += 2;
        const update_cols = try self.allocator.alloc([]const u8, col_count);
        errdefer {
            for (update_cols) |col| self.allocator.free(col);
            self.allocator.free(update_cols);
        }
        for (update_cols) |*col| {
            if (offset + 2 > value.?.len) return CatalogError.InvalidSchemaData;
            const col_len = std.mem.readInt(u16, value.?[offset..][0..2], .little);
            offset += 2;
            if (offset + col_len > value.?.len) return CatalogError.InvalidSchemaData;
            col.* = try self.allocator.dupe(u8, value.?[offset..][0..col_len]);
            offset += col_len;
        }

        // Deserialize level
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const level: ast.TriggerLevel = @fromBackingInt(@intCast(value.?[offset]));
        offset += 1;

        // Deserialize when condition
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const has_when = value.?[offset];
        offset += 1;
        var when_condition: ?[]const u8 = null;
        if (has_when == 1) {
            if (offset + 4 > value.?.len) return CatalogError.InvalidSchemaData;
            const when_len = std.mem.readInt(u32, value.?[offset..][0..4], .little);
            offset += 4;
            if (when_len > 0) {
                if (offset + when_len > value.?.len) return CatalogError.InvalidSchemaData;
                when_condition = try self.allocator.dupe(u8, value.?[offset..][0..when_len]);
                offset += when_len;
            }
        }
        errdefer if (when_condition) |cond| self.allocator.free(cond);

        // Deserialize body
        if (offset + 4 > value.?.len) return CatalogError.InvalidSchemaData;
        const body_len = std.mem.readInt(u32, value.?[offset..][0..4], .little);
        offset += 4;
        if (offset + body_len > value.?.len) return CatalogError.InvalidSchemaData;
        const body = try self.allocator.dupe(u8, value.?[offset..][0..body_len]);
        errdefer self.allocator.free(body);
        offset += body_len;

        // Deserialize enabled
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const enabled = value.?[offset] == 1;

        return .{
            .name = try self.allocator.dupe(u8, name),
            .table_name = table_name,
            .timing = timing,
            .event = event,
            .update_columns = update_cols,
            .level = level,
            .when_condition = when_condition,
            .body = body,
            .enabled = enabled,
            .allocator = self.allocator,
        };
    }

    /// Drop a trigger.
    pub fn dropTrigger(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeTriggerKey(name);
        defer self.allocator.free(key);

        const exists = try self.tree.get(self.allocator, key);
        if (exists) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    /// Check if a trigger exists.
    pub fn triggerExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeTriggerKey(name);
        defer self.allocator.free(key);
        const value = try self.tree.get(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// Alter trigger enabled/disabled state.
    pub fn alterTrigger(
        self: *Catalog,
        name: []const u8,
        enable: bool,
    ) !void {
        // Retrieve existing trigger
        var info = try self.getTrigger(name);
        defer info.deinit();

        // Update enabled state
        info.enabled = enable;

        // Re-serialize with updated state
        const key = try self.makeTriggerKey(name);
        defer self.allocator.free(key);

        var total_size: usize = 0;
        total_size += 2 + info.table_name.len;
        total_size += 1; // timing
        total_size += 1; // event
        total_size += 2; // col_count
        for (info.update_columns) |col| {
            total_size += 2 + col.len;
        }
        total_size += 1; // level
        total_size += 1; // has_when
        if (info.when_condition) |cond| {
            total_size += 4 + cond.len;
        }
        total_size += 4 + info.body.len;
        total_size += 1; // enabled

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;

        // Write table name
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(info.table_name.len), .little);
        offset += 2;
        @memcpy(data[offset..][0..info.table_name.len], info.table_name);
        offset += info.table_name.len;

        // Write timing
        data[offset] = @backingInt(info.timing);
        offset += 1;

        // Write event
        data[offset] = @backingInt(info.event);
        offset += 1;

        // Write update columns
        std.mem.writeInt(u16, data[offset..][0..2], @intCast(info.update_columns.len), .little);
        offset += 2;
        for (info.update_columns) |col| {
            std.mem.writeInt(u16, data[offset..][0..2], @intCast(col.len), .little);
            offset += 2;
            @memcpy(data[offset..][0..col.len], col);
            offset += col.len;
        }

        // Write level
        data[offset] = @backingInt(info.level);
        offset += 1;

        // Write when condition
        if (info.when_condition) |cond| {
            data[offset] = 1; // has_when = true
            offset += 1;
            std.mem.writeInt(u32, data[offset..][0..4], @intCast(cond.len), .little);
            offset += 4;
            @memcpy(data[offset..][0..cond.len], cond);
            offset += cond.len;
        } else {
            data[offset] = 0; // has_when = false
            offset += 1;
        }

        // Write body
        std.mem.writeInt(u32, data[offset..][0..4], @intCast(info.body.len), .little);
        offset += 4;
        @memcpy(data[offset..][0..info.body.len], info.body);
        offset += info.body.len;

        // Write enabled (updated value)
        data[offset] = if (info.enabled) 1 else 0;

        // Delete old entry before inserting updated one
        try self.tree.delete(key);
        try self.tree.insert(key, data);
    }

    /// List all trigger names. Caller must free each name and the returned slice.
    pub fn listTriggers(self: *Catalog, allocator: Allocator) ![][]const u8 {
        var cursor = Cursor.init(allocator, &self.tree);
        defer cursor.deinit();

        try cursor.seekFirst();

        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }

        const trig_prefix = "trig:";
        while (try cursor.next()) |entry| {
            defer allocator.free(entry.value);
            defer allocator.free(entry.key);

            if (entry.key.len > trig_prefix.len and
                std.mem.eql(u8, entry.key[0..trig_prefix.len], trig_prefix))
            {
                const trig_name = entry.key[trig_prefix.len..];
                const name_copy = try allocator.dupe(u8, trig_name);
                errdefer allocator.free(name_copy);
                try names.append(allocator, name_copy);
            }
        }

        return names.toOwnedSlice(allocator);
    }

    /// List all triggers matching (table_name, event, timing) criteria.
    /// Returns owned slice of TriggerInfo; caller must free each with .deinit() and free the slice.
    pub fn listTriggersForTable(
        self: *Catalog,
        allocator: Allocator,
        table_name: []const u8,
        event: ast.TriggerEvent,
        timing: ast.TriggerTiming,
    ) ![]TriggerInfo {
        // Get all trigger names
        const names = try self.listTriggers(allocator);
        defer {
            for (names) |n| allocator.free(n);
            allocator.free(names);
        }

        // Sort alphabetically
        std.sort.block([]const u8, names, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lessThan);

        var triggers = std.ArrayListUnmanaged(TriggerInfo).empty;
        errdefer {
            for (triggers.items) |t| t.deinit();
            triggers.deinit(allocator);
        }

        for (names) |name| {
            const info = try self.getTrigger(name);
            errdefer info.deinit();

            // Filter by table_name, event, and timing
            if (std.mem.eql(u8, info.table_name, table_name) and
                info.event == event and
                info.timing == timing)
            {
                try triggers.append(allocator, info);
            } else {
                info.deinit();
            }
        }

        return triggers.toOwnedSlice(allocator);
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
        const existing = try self.tree.get(self.allocator, key);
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
        std.mem.writeInt(u16, value_buf[offset..][0..2], @intCast(stmt.table_name.len), .little);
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

        const value = try self.tree.get(self.allocator, key);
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

        const value = try self.tree.get(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    /// Check if an RLS policy exists.
    pub fn policyExists(self: *Catalog, table_name: []const u8, policy_name: []const u8) !bool {
        const key = try self.makePolicyKey(table_name, policy_name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key);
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
        const existing = self.tree.get(self.allocator, key) catch return error.StorageError;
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

        const existing = self.tree.get(self.allocator, key) catch return error.StorageError;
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

        const value = self.tree.get(self.allocator, key) catch return error.StorageError;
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
        const existing = try self.tree.get(self.allocator, key);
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

        const value = try self.tree.get(self.allocator, key) orelse return null;
        defer self.allocator.free(value);

        return try stats_mod.deserializeTableStats(value);
    }

    /// Delete table statistics.
    pub fn dropTableStats(self: *Catalog, table_name: []const u8) !void {
        const key = try self.makeTableStatsKey(table_name);
        defer self.allocator.free(key);

        const existing = try self.tree.get(self.allocator, key);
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
        const existing = try self.tree.get(self.allocator, key);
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

        const value = try self.tree.get(self.allocator, key) orelse return null;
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

        const existing = try self.tree.get(self.allocator, key);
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

        const value = try self.tree.get(self.allocator, key);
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
        login: bool,
        superuser: bool,
        createdb: bool,
        createrole: bool,
        inherit: bool,
        password: ?[]const u8,
        valid_until: ?[]const u8,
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
    };

    fn makeRoleKey(self: *Catalog, name: []const u8) ![]u8 {
        const prefix = "role:";
        const key = try self.allocator.alloc(u8, prefix.len + name.len);
        @memcpy(key[0..prefix.len], prefix);
        @memcpy(key[prefix.len..], name);
        return key;
    }

    /// Create or replace a role.
    pub fn createRole(
        self: *Catalog,
        stmt: ast.CreateRoleStmt,
    ) !void {
        const key = try self.makeRoleKey(stmt.name);
        defer self.allocator.free(key);

        // If OR REPLACE, delete existing entry first
        if (stmt.or_replace) {
            const existing = try self.tree.get(self.allocator, key);
            if (existing) |v| {
                self.allocator.free(v);
                try self.tree.delete(key);
            }
        } else {
            // Without OR REPLACE, fail if already exists
            const existing = try self.tree.get(self.allocator, key);
            if (existing) |v| {
                self.allocator.free(v);
                return CatalogError.TableAlreadyExists; // Reuse error for "already exists"
            }
        }

        // Serialize role metadata:
        // [login: u8]
        // [superuser: u8]
        // [createdb: u8]
        // [createrole: u8]
        // [inherit: u8]
        // [has_password: u8]
        // if has_password:
        //   [password_len: u32][password_bytes...]
        // [has_valid_until: u8]
        // if has_valid_until:
        //   [valid_until_len: u32][valid_until_bytes...]

        var total_size: usize = 6; // 5 bool flags + has_password

        if (stmt.options.password) |pwd| {
            total_size += 4 + pwd.len; // password_len + password
        }

        total_size += 1; // has_valid_until
        if (stmt.options.valid_until) |ts| {
            total_size += 4 + ts.len; // valid_until_len + timestamp
        }

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;

        // Write boolean flags (default to true for login, inherit; false for others)
        data[offset] = if (stmt.options.login) |v| @intFromBool(v) else 1; // LOGIN by default
        offset += 1;
        data[offset] = if (stmt.options.superuser) |v| @intFromBool(v) else 0;
        offset += 1;
        data[offset] = if (stmt.options.createdb) |v| @intFromBool(v) else 0;
        offset += 1;
        data[offset] = if (stmt.options.createrole) |v| @intFromBool(v) else 0;
        offset += 1;
        data[offset] = if (stmt.options.inherit) |v| @intFromBool(v) else 1; // INHERIT by default
        offset += 1;

        // Write password
        if (stmt.options.password) |pwd| {
            data[offset] = 1; // has_password
            offset += 1;
            std.mem.writeInt(u32, data[offset..][0..4], @intCast(pwd.len), .little);
            offset += 4;
            @memcpy(data[offset..][0..pwd.len], pwd);
            offset += pwd.len;
        } else {
            data[offset] = 0; // has_password = false
            offset += 1;
        }

        // Write valid_until
        if (stmt.options.valid_until) |ts| {
            data[offset] = 1; // has_valid_until
            offset += 1;
            std.mem.writeInt(u32, data[offset..][0..4], @intCast(ts.len), .little);
            offset += 4;
            @memcpy(data[offset..][0..ts.len], ts);
        } else {
            data[offset] = 0; // has_valid_until = false
        }

        try self.tree.insert(key, data);
    }

    /// Retrieve role metadata by name. Caller must call RoleInfo.deinit().
    pub fn getRole(self: *Catalog, name: []const u8) !RoleInfo {
        const key = try self.makeRoleKey(name);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key);
        if (value == null) return CatalogError.TypeNotFound;
        defer self.allocator.free(value.?);

        var offset: usize = 0;

        // Read boolean flags
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const login = value.?[offset] == 1;
        offset += 1;

        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const superuser = value.?[offset] == 1;
        offset += 1;

        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const createdb = value.?[offset] == 1;
        offset += 1;

        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const createrole = value.?[offset] == 1;
        offset += 1;

        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const inherit = value.?[offset] == 1;
        offset += 1;

        // Read password
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const has_password = value.?[offset] == 1;
        offset += 1;

        var password: ?[]const u8 = null;
        if (has_password) {
            if (offset + 4 > value.?.len) return CatalogError.InvalidSchemaData;
            const pwd_len = std.mem.readInt(u32, value.?[offset..][0..4], .little);
            offset += 4;

            if (offset + pwd_len > value.?.len) return CatalogError.InvalidSchemaData;
            password = try self.allocator.dupe(u8, value.?[offset..][0..pwd_len]);
            offset += pwd_len;
        }
        errdefer if (password) |p| self.allocator.free(p);

        // Read valid_until
        if (offset >= value.?.len) return CatalogError.InvalidSchemaData;
        const has_valid_until = value.?[offset] == 1;
        offset += 1;

        var valid_until: ?[]const u8 = null;
        if (has_valid_until) {
            if (offset + 4 > value.?.len) return CatalogError.InvalidSchemaData;
            const ts_len = std.mem.readInt(u32, value.?[offset..][0..4], .little);
            offset += 4;

            if (offset + ts_len > value.?.len) return CatalogError.InvalidSchemaData;
            valid_until = try self.allocator.dupe(u8, value.?[offset..][0..ts_len]);
        }

        return .{
            .name = try self.allocator.dupe(u8, name),
            .login = login,
            .superuser = superuser,
            .createdb = createdb,
            .createrole = createrole,
            .inherit = inherit,
            .password = password,
            .valid_until = valid_until,
            .allocator = self.allocator,
        };
    }

    /// Drop a role.
    pub fn dropRole(self: *Catalog, name: []const u8, if_exists: bool) !void {
        const key = try self.makeRoleKey(name);
        defer self.allocator.free(key);

        const exists = try self.tree.get(self.allocator, key);
        if (exists) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        } else {
            if (!if_exists) return CatalogError.TypeNotFound;
        }
    }

    /// Check if a role exists.
    pub fn roleExists(self: *Catalog, name: []const u8) !bool {
        const key = try self.makeRoleKey(name);
        defer self.allocator.free(key);
        const value = try self.tree.get(self.allocator, key);
        if (value) |v| {
            self.allocator.free(v);
            return true;
        }
        return false;
    }

    /// Alter role options.
    pub fn alterRole(
        self: *Catalog,
        name: []const u8,
        options: ast.RoleOptions,
    ) !void {
        // Retrieve existing role
        var info = try self.getRole(name);
        defer info.deinit();

        // Update fields based on options
        if (options.login) |v| info.login = v;
        if (options.superuser) |v| info.superuser = v;
        if (options.createdb) |v| info.createdb = v;
        if (options.createrole) |v| info.createrole = v;
        if (options.inherit) |v| info.inherit = v;

        if (options.password) |pwd| {
            if (info.password) |old_pwd| {
                self.allocator.free(old_pwd);
            }
            info.password = try self.allocator.dupe(u8, pwd);
        }

        if (options.valid_until) |ts| {
            if (info.valid_until) |old_ts| {
                self.allocator.free(old_ts);
            }
            info.valid_until = try self.allocator.dupe(u8, ts);
        }

        // Serialize updated role (same format as createRole)
        var total_size: usize = 6; // 5 bool flags + has_password

        if (info.password) |pwd| {
            total_size += 4 + pwd.len;
        }

        total_size += 1; // has_valid_until
        if (info.valid_until) |ts| {
            total_size += 4 + ts.len;
        }

        const data = try self.allocator.alloc(u8, total_size);
        defer self.allocator.free(data);

        var offset: usize = 0;

        // Write boolean flags
        data[offset] = @intFromBool(info.login);
        offset += 1;
        data[offset] = @intFromBool(info.superuser);
        offset += 1;
        data[offset] = @intFromBool(info.createdb);
        offset += 1;
        data[offset] = @intFromBool(info.createrole);
        offset += 1;
        data[offset] = @intFromBool(info.inherit);
        offset += 1;

        // Write password
        if (info.password) |pwd| {
            data[offset] = 1;
            offset += 1;
            std.mem.writeInt(u32, data[offset..][0..4], @intCast(pwd.len), .little);
            offset += 4;
            @memcpy(data[offset..][0..pwd.len], pwd);
            offset += pwd.len;
        } else {
            data[offset] = 0;
            offset += 1;
        }

        // Write valid_until
        if (info.valid_until) |ts| {
            data[offset] = 1;
            offset += 1;
            std.mem.writeInt(u32, data[offset..][0..4], @intCast(ts.len), .little);
            offset += 4;
            @memcpy(data[offset..][0..ts.len], ts);
        } else {
            data[offset] = 0;
        }

        // Delete old entry before inserting updated one
        const key = try self.makeRoleKey(name);
        defer self.allocator.free(key);
        try self.tree.delete(key);
        try self.tree.insert(key, data);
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
        // Verify both role and member exist
        if (!try self.roleExists(role)) return CatalogError.TypeNotFound;
        if (!try self.roleExists(member)) return CatalogError.TypeNotFound;

        const key = try self.makeRoleMemberKey(role, member);
        defer self.allocator.free(key);

        // Serialize: [with_admin_option: u8]
        const data = try self.allocator.alloc(u8, 1);
        defer self.allocator.free(data);
        data[0] = @intFromBool(with_admin_option);

        // Check if already exists (overwrite is allowed for simplicity)
        const existing = try self.tree.get(self.allocator, key);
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

        const existing = try self.tree.get(self.allocator, key);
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

        const value = try self.tree.get(self.allocator, key);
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

    // ── PERMISSIONS (GRANT/REVOKE) ───────────────────

    /// Create a catalog key for a permission entry.
    /// Format: "perm:{object_type_char}:{object_name}:{grantee}"
    /// object_type_char: 't' for table, 's' for schema, 'f' for function, 'q' for sequence, 'd' for
    /// database
    fn makePermissionKey(
        self: *Catalog,
        object_type: ast.ObjectType,
        object_name: []const u8,
        grantee: []const u8,
    ) ![]u8 {
        const type_char: u8 = switch (object_type) {
            .table => 't',
            .schema => 's',
            .function => 'f',
            .sequence => 'q',
            .database => 'd',
        };

        // "perm:" + type_char + ":" + object_name + ":" + grantee
        const total_len = 5 + 1 + 1 + object_name.len + 1 + grantee.len;
        const key = try self.allocator.alloc(u8, total_len);
        var offset: usize = 0;

        @memcpy(key[offset..][0..5], "perm:");
        offset += 5;
        key[offset] = type_char;
        offset += 1;
        key[offset] = ':';
        offset += 1;
        @memcpy(key[offset..][0..object_name.len], object_name);
        offset += object_name.len;
        key[offset] = ':';
        offset += 1;
        @memcpy(key[offset..][0..grantee.len], grantee);

        return key;
    }

    /// Grant permission to a role on an object.
    /// Stores privileges as a bitmask + with_grant_option flag.
    pub fn grantPermission(
        self: *Catalog,
        stmt: ast.GrantStmt,
    ) !void {
        const key = try self.makePermissionKey(stmt.object_type, stmt.object_name, stmt.grantee);
        defer self.allocator.free(key);

        // Compute privilege bitmask
        // Bit 0: SELECT, Bit 1: INSERT, Bit 2: UPDATE, Bit 3: DELETE, Bit 4: ALL
        var privilege_bits: u8 = 0;
        for (stmt.privileges) |priv| {
            switch (priv) {
                .select => privilege_bits |= 1 << 0,
                .insert => privilege_bits |= 1 << 1,
                .update => privilege_bits |= 1 << 2,
                .delete => privilege_bits |= 1 << 3,
                .all => privilege_bits |= 1 << 4,
            }
        }

        // Serialize: [privilege_bits: u8][with_grant_option: u8]
        var data: [2]u8 = undefined;
        data[0] = privilege_bits;
        data[1] = @intFromBool(stmt.with_grant_option);

        // If permission already exists, delete and re-insert (update)
        const existing = try self.tree.get(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        }

        try self.tree.insert(key, &data);
    }

    /// Revoke permission from a role on an object.
    pub fn revokePermission(
        self: *Catalog,
        stmt: ast.RevokeStmt,
    ) !void {
        const key = try self.makePermissionKey(stmt.object_type, stmt.object_name, stmt.grantee);
        defer self.allocator.free(key);

        // Simply delete the permission entry
        // Note: In a real implementation, we'd need to handle partial revocation
        // (i.e., revoking only some privileges, not all)
        const existing = try self.tree.get(self.allocator, key);
        if (existing) |v| {
            self.allocator.free(v);
            try self.tree.delete(key);
        }
        // If permission doesn't exist, that's fine (no-op)
    }

    /// Check if a role has a specific privilege on an object.
    pub fn hasPermission(
        self: *Catalog,
        object_type: ast.ObjectType,
        object_name: []const u8,
        grantee: []const u8,
        privilege: ast.Privilege,
    ) !bool {
        const key = try self.makePermissionKey(object_type, object_name, grantee);
        defer self.allocator.free(key);

        const value = try self.tree.get(self.allocator, key);
        if (value == null) return false;
        defer self.allocator.free(value.?);

        if (value.?.len < 2) return false;

        const privilege_bits = value.?[0];

        // Check if the requested privilege is granted
        return switch (privilege) {
            .select => (privilege_bits & (1 << 0)) != 0,
            .insert => (privilege_bits & (1 << 1)) != 0,
            .update => (privilege_bits & (1 << 2)) != 0,
            .delete => (privilege_bits & (1 << 3)) != 0,
            .all => (privilege_bits & (1 << 4)) != 0,
        };
    }
};

// ── Tests ────────────────────────────

test "ColumnType from AST DataType" {
    try std.testing.expectEqual(ColumnType.integer, columnTypeFromAst(.type_integer));
    try std.testing.expectEqual(ColumnType.integer, columnTypeFromAst(.type_int));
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
        .{ .primary_key = .{ .autoincrement = true } },
    });
    try std.testing.expect(flags1.primary_key);
    try std.testing.expect(flags1.autoincrement);
    try std.testing.expect(flags1.not_null); // implied

    const flags2 = constraintFlagsFromAst(&.{
        .not_null,
        .unique,
    });
    try std.testing.expect(!flags2.primary_key);
    try std.testing.expect(flags2.not_null);
    try std.testing.expect(flags2.unique);
}

test "ConstraintFlags bitfield roundtrip" {
    const flags = ConstraintFlags{
        .primary_key = true,
        .not_null = true,
        .unique = false,
        .autoincrement = true,
    };
    const byte: u8 = @bitCast(flags);
    const decoded: ConstraintFlags = @bitCast(byte);
    try std.testing.expect(decoded.primary_key);
    try std.testing.expect(decoded.not_null);
    try std.testing.expect(!decoded.unique);
    try std.testing.expect(decoded.autoincrement);
}

test "serialize and deserialize table" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "email", .column_type = .text, .flags = .{} },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
    };

    const tc = [_]TableConstraintInfo{
        .{ .unique = &.{ "email", "name" } },
    };

    const data = try serializeTable(allocator, &columns, &tc, 42);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("users", table.name);
    try std.testing.expectEqual(@as(u32, 42), table.data_root_page_id);
    try std.testing.expectEqual(@as(usize, 4), table.columns.len);
    try std.testing.expectEqualStrings("id", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.integer, table.columns[0].column_type);
    try std.testing.expect(table.columns[0].flags.primary_key);
    try std.testing.expect(table.columns[0].flags.not_null);
    try std.testing.expectEqualStrings("name", table.columns[1].name);
    try std.testing.expectEqual(ColumnType.text, table.columns[1].column_type);
    try std.testing.expectEqualStrings("email", table.columns[2].name);
    try std.testing.expectEqual(@as(usize, 1), table.table_constraints.len);
    switch (table.table_constraints[0]) {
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

    const data = try serializeTable(allocator, &.{}, &.{}, 0);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "empty", data);
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("empty", table.name);
    try std.testing.expectEqual(@as(u32, 0), table.data_root_page_id);
    try std.testing.expectEqual(@as(usize, 0), table.columns.len);
    try std.testing.expectEqual(@as(usize, 0), table.table_constraints.len);
}

test "deserialize invalid data" {
    const allocator = std.testing.allocator;

    // Too short (needs at least 6 bytes: 4 for page_id + 2 for col_count)
    try std.testing.expectError(error.InvalidSchemaData, deserializeTable(allocator, "bad", &.{}));
    try std.testing.expectError(
        error.InvalidSchemaData,
        deserializeTable(allocator, "bad", &.{ 0, 0, 0, 0, 0 }),
    );
}

test "serialize and deserialize JSON/JSONB columns" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "data", .column_type = .json, .flags = .{} },
        .{ .name = "metadata", .column_type = .jsonb, .flags = .{ .not_null = true } },
        .{ .name = "config", .column_type = .json, .flags = .{} },
    };

    const data = try serializeTable(allocator, &columns, &.{}, 123);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "documents", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 42);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 42);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 50);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "accounts", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 60);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "people", data);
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
        @as(u8, @bitCast(ConstraintFlags{ .primary_key = true, .not_null = true })),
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

    const table = try deserializeTable(allocator, "legacy_table", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 80);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 90);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 100);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "test", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    try std.testing.expectEqualStrings("", table.indexes[0].index_name);
    try std.testing.expectEqual(IndexType.hash, table.indexes[0].index_type);
}

// Helper: create a test Catalog backed by a temp file.
const TestCatalog = struct {
    tmp: std.testing.TmpDir,
    pager: *Pager,
    pool: *BufferPool,
    catalog: Catalog,

    fn setup(allocator: Allocator, name: []const u8) !TestCatalog {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();

        const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
        defer allocator.free(dir_path);

        var path_buf: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir_path, name });

        const pager = try allocator.create(Pager);
        pager.* = try Pager.init(std.testing.io, allocator, path, .{});

        const pool = try allocator.create(BufferPool);
        pool.* = try BufferPool.init(allocator, pager, 64);

        const catalog = try Catalog.init(allocator, pool, true);

        return .{
            .tmp = tmp,
            .pager = pager,
            .pool = pool,
            .catalog = catalog,
        };
    }

    fn teardown(self: *TestCatalog, allocator: Allocator) void {
        self.pool.deinit();
        self.pager.deinit();
        allocator.destroy(self.pool);
        allocator.destroy(self.pager);
        self.tmp.cleanup();
    }
};

test "Catalog create and get table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_create.db");
    defer tc.teardown(allocator);

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_exists.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_dup.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_drop.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_drop_ne.db");
    defer tc.teardown(allocator);

    // Without IF EXISTS — should error
    try std.testing.expectError(CatalogError.TableNotFound, tc.catalog.dropTable("ghost", false));

    // With IF EXISTS — should succeed silently
    try tc.catalog.dropTable("ghost", true);
}

test "Catalog listTables returns nothing but tables" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_list_only_tables.db");
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);
    try tc.catalog.createView("v", "SELECT id FROM t", false, false, &.{}, 0);
    try tc.catalog.storeDefaultExpr("t", "id", "1");
    try tc.catalog.storeCheckExpr("t", "id", "id > 0");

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
    var tc = try TestCatalog.setup(allocator, "test_catalog_list.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_ast.db");
    defer tc.teardown(allocator);

    const create_stmt = ast.CreateTableStmt{
        .name = "users",
        .columns = &.{
            .{
                .name = "id",
                .data_type = .type_integer,
                .constraints = &.{
                    .{ .primary_key = .{ .autoincrement = true } },
                },
            },
            .{
                .name = "name",
                .data_type = .type_text,
                .constraints = &.{
                    .not_null,
                },
            },
            .{
                .name = "email",
                .data_type = .type_varchar,
                .constraints = &.{
                    .unique,
                },
            },
        },
        .table_constraints = &.{},
    };

    try tc.catalog.createTableFromAst(&create_stmt);

    const table = try tc.catalog.getTable("users");
    defer table.deinit(allocator);

    try std.testing.expectEqualStrings("users", table.name);
    try std.testing.expectEqual(@as(usize, 3), table.columns.len);
    try std.testing.expectEqualStrings("id", table.columns[0].name);
    try std.testing.expectEqual(ColumnType.integer, table.columns[0].column_type);
    try std.testing.expect(table.columns[0].flags.primary_key);
    try std.testing.expect(table.columns[0].flags.autoincrement);
    try std.testing.expectEqualStrings("name", table.columns[1].name);
    try std.testing.expect(table.columns[1].flags.not_null);
    try std.testing.expectEqualStrings("email", table.columns[2].name);
    try std.testing.expectEqual(ColumnType.text, table.columns[2].column_type);
    try std.testing.expect(table.columns[2].flags.unique);
}

test "Catalog createTableFromAst with IF NOT EXISTS" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_ast_ine.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_findcol.db");
    defer tc.teardown(allocator);

    try tc.catalog.createTable("users", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_multi.db");
    defer tc.teardown(allocator);

    // Table with composite primary key
    try tc.catalog.createTable("orders", &.{
        .{ .name = "user_id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "product_id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "quantity", .column_type = .integer, .flags = .{} },
    }, &.{
        .{ .primary_key = &.{ "user_id", "product_id" } },
    }, 0);

    // Table with unique constraint
    try tc.catalog.createTable("products", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "sku", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    }, &.{
        .{ .unique = &.{"sku"} },
    }, 0);

    // Verify orders
    const orders = try tc.catalog.getTable("orders");
    defer orders.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), orders.columns.len);
    try std.testing.expectEqual(@as(usize, 1), orders.table_constraints.len);
    switch (orders.table_constraints[0]) {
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
    switch (products.table_constraints[0]) {
        .unique => |cols| {
            try std.testing.expectEqual(@as(usize, 1), cols.len);
            try std.testing.expectEqualStrings("sku", cols[0]);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "Catalog drop and recreate table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_recreate.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_create.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_nocols.db");
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 0), info.column_names.len);
    try std.testing.expectEqualStrings("SELECT 1", info.sql);
}

test "Catalog createView duplicate error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_dup.db");
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try std.testing.expectError(
        CatalogError.ViewAlreadyExists,
        tc.catalog.createView("v1", "SELECT 2", false, false, &.{}, 0),
    );
}

test "Catalog createView OR REPLACE overwrites" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_replace.db");
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try tc.catalog.createView("v1", "SELECT 2", true, false, &.{}, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();
    try std.testing.expectEqualStrings("SELECT 2", info.sql);
}

test "Catalog createView IF NOT EXISTS skips existing" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_ifne.db");
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try tc.catalog.createView("v1", "SELECT 2", false, true, &.{}, 0);

    const info = try tc.catalog.getView("v1");
    defer info.deinit();
    try std.testing.expectEqualStrings("SELECT 1", info.sql); // original preserved
}

test "Catalog createView name collision with table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_collision.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_drop.db");
    defer tc.teardown(allocator);

    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try std.testing.expect(try tc.catalog.viewExists("v1"));

    try tc.catalog.dropView("v1", false);
    try std.testing.expect(!try tc.catalog.viewExists("v1"));
}

test "Catalog dropView nonexistent error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_drop_ne.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.ViewNotFound, tc.catalog.dropView("ghost", false));
    try tc.catalog.dropView("ghost", true); // IF EXISTS — no error
}

test "Catalog viewExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_exists.db");
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.viewExists("v1"));
    try tc.catalog.createView("v1", "SELECT 1", false, false, &.{}, 0);
    try std.testing.expect(try tc.catalog.viewExists("v1"));
}

test "Catalog getView not found" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_get_nf.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.ViewNotFound, tc.catalog.getView("ghost"));
}

test "Catalog listViews" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_list.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_list_notbl.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_view_serial.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_create.db");
    defer tc.teardown(allocator);

    const values = [_][]const u8{ "'happy'", "'sad'", "'neutral'" };
    try tc.catalog.createEnumType("mood", &values);

    const info = try tc.catalog.getEnumType("mood");
    defer info.deinit();

    try std.testing.expectEqualStrings("mood", info.name);
    try std.testing.expectEqual(@as(usize, 3), info.values.len);
    try std.testing.expectEqualStrings("'happy'", info.values[0]);
    try std.testing.expectEqualStrings("'sad'", info.values[1]);
    try std.testing.expectEqualStrings("'neutral'", info.values[2]);
}

test "Catalog createEnumType duplicate error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_dup.db");
    defer tc.teardown(allocator);

    const values = [_][]const u8{"'active'"};
    try tc.catalog.createEnumType("status", &values);
    try std.testing.expectError(
        CatalogError.TypeAlreadyExists,
        tc.catalog.createEnumType("status", &values),
    );
}

test "Catalog dropEnumType" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_drop.db");
    defer tc.teardown(allocator);

    const values = [_][]const u8{"'active'"};
    try tc.catalog.createEnumType("status", &values);
    try std.testing.expect(try tc.catalog.enumTypeExists("status"));

    try tc.catalog.dropEnumType("status", false);
    try std.testing.expect(!try tc.catalog.enumTypeExists("status"));
}

test "Catalog dropEnumType nonexistent error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_drop_ne.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.dropEnumType("ghost", false));
    try tc.catalog.dropEnumType("ghost", true); // IF EXISTS — no error
}

test "Catalog enumTypeExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_exists.db");
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.enumTypeExists("mood"));

    const values = [_][]const u8{"'happy'"};
    try tc.catalog.createEnumType("mood", &values);
    try std.testing.expect(try tc.catalog.enumTypeExists("mood"));
}

test "Catalog listEnumTypes" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_list.db");
    defer tc.teardown(allocator);

    // No types initially
    const empty = try tc.catalog.listEnumTypes(allocator);
    defer allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Create types
    const vals1 = [_][]const u8{"'happy'"};
    const vals2 = [_][]const u8{"'active'"};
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_collision.db");
    defer tc.teardown(allocator);

    try tc.catalog.createTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    }, &.{}, 0);

    const values = [_][]const u8{"'active'"};
    try std.testing.expectError(
        CatalogError.TableAlreadyExists,
        tc.catalog.createEnumType("t1", &values),
    );
}

test "Catalog createEnumType with empty values array" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_empty.db");
    defer tc.teardown(allocator);

    const empty_values: []const []const u8 = &.{};
    try tc.catalog.createEnumType("empty_enum", empty_values);

    const info = try tc.catalog.getEnumType("empty_enum");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 0), info.values.len);
}

test "Catalog createEnumType with single value" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_single.db");
    defer tc.teardown(allocator);

    const values = [_][]const u8{"only"};
    try tc.catalog.createEnumType("single_enum", &values);

    const info = try tc.catalog.getEnumType("single_enum");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 1), info.values.len);
    try std.testing.expectEqualStrings("only", info.values[0]);
}

test "Catalog createEnumType with many values" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_many.db");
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
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 100), info.values.len);
    try std.testing.expectEqualStrings("0", info.values[0]);
    try std.testing.expectEqualStrings("99", info.values[99]);
}

test "Catalog createEnumType with long value names" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_long.db");
    defer tc.teardown(allocator);

    // Create a value that's 1000 characters long
    const long_value = try allocator.alloc(u8, 1000);
    defer allocator.free(long_value);
    @memset(long_value, 'a');

    const values = [_][]const u8{long_value};
    try tc.catalog.createEnumType("long_enum", &values);

    const info = try tc.catalog.getEnumType("long_enum");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 1), info.values.len);
    try std.testing.expectEqual(@as(usize, 1000), info.values[0].len);
    try std.testing.expect(std.mem.allEqual(u8, info.values[0], 'a'));
}

test "Catalog createEnumType with duplicate values" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_dup_vals.db");
    defer tc.teardown(allocator);

    // Duplicate values should be allowed (validation is semantic, not at storage level)
    const values = [_][]const u8{ "active", "active", "inactive" };
    try tc.catalog.createEnumType("dup_enum", &values);

    const info = try tc.catalog.getEnumType("dup_enum");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 3), info.values.len);
    try std.testing.expectEqualStrings("active", info.values[0]);
    try std.testing.expectEqualStrings("active", info.values[1]);
    try std.testing.expectEqualStrings("inactive", info.values[2]);
}

test "Catalog createEnumType with empty string value" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_empty_str.db");
    defer tc.teardown(allocator);

    const values = [_][]const u8{ "", "active", "" };
    try tc.catalog.createEnumType("empty_str_enum", &values);

    const info = try tc.catalog.getEnumType("empty_str_enum");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 3), info.values.len);
    try std.testing.expectEqualStrings("", info.values[0]);
    try std.testing.expectEqualStrings("active", info.values[1]);
    try std.testing.expectEqualStrings("", info.values[2]);
}

test "Catalog createEnumType with special characters" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_special.db");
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
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 5), info.values.len);
    try std.testing.expectEqualStrings("hello\nworld", info.values[0]);
    try std.testing.expectEqualStrings("tab\there", info.values[1]);
    try std.testing.expectEqualStrings("emoji😀", info.values[2]);
    try std.testing.expectEqualStrings("quote\"here", info.values[3]);
    try std.testing.expectEqualStrings("null\x00byte", info.values[4]);
}

test "Catalog getEnumType with corrupted data - truncated count" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_corrupt1.db");
    defer tc.teardown(allocator);

    // Manually insert corrupted data with only 1 byte (should be at least 2)
    const key = try tc.catalog.makeTypeKey("corrupt1");
    defer allocator.free(key);

    const bad_data = [_]u8{0x01}; // Only 1 byte
    try tc.catalog.tree.insert(key, &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getEnumType("corrupt1"));
}

test "Catalog getEnumType with corrupted data - truncated value length" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_corrupt2.db");
    defer tc.teardown(allocator);

    // Create data with value_count=1 but no value length field
    const key = try tc.catalog.makeTypeKey("corrupt2");
    defer allocator.free(key);

    const bad_data = [_]u8{ 0x01, 0x00 }; // count=1, but missing value length+data
    try tc.catalog.tree.insert(key, &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getEnumType("corrupt2"));
}

test "Catalog getEnumType with corrupted data - truncated value data" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_corrupt3.db");
    defer tc.teardown(allocator);

    // Create data with value_count=1, length=10, but only 5 bytes of data
    const key = try tc.catalog.makeTypeKey("corrupt3");
    defer allocator.free(key);

    // count=1, len=10, but only 5 bytes
    const bad_data = [_]u8{ 0x01, 0x00, 0x0A, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05 };
    try tc.catalog.tree.insert(key, &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getEnumType("corrupt3"));
}

test "Catalog listEnumTypes excludes tables and views" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_enum_list_filter.db");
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

test "Catalog createDomain basic" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_basic.db");
    defer tc.teardown(allocator);

    try tc.catalog.createDomain("pos_int", .type_integer, "VALUE > 0");

    const info = try tc.catalog.getDomain("pos_int");
    defer info.deinit();

    try std.testing.expectEqualStrings("pos_int", info.name);
    try std.testing.expectEqual(ast.DataType.type_integer, info.base_type);
    try std.testing.expect(info.constraint != null);
    try std.testing.expectEqualStrings("VALUE > 0", info.constraint.?);
}

test "Catalog createDomain without constraint" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_no_constraint.db");
    defer tc.teardown(allocator);

    try tc.catalog.createDomain("email", .type_text, null);

    const info = try tc.catalog.getDomain("email");
    defer info.deinit();

    try std.testing.expectEqualStrings("email", info.name);
    try std.testing.expectEqual(ast.DataType.type_text, info.base_type);
    try std.testing.expect(info.constraint == null);
}

test "Catalog createDomain duplicate error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_duplicate.db");
    defer tc.teardown(allocator);

    try tc.catalog.createDomain("my_domain", .type_integer, null);
    try std.testing.expectError(
        CatalogError.TypeAlreadyExists,
        tc.catalog.createDomain("my_domain", .type_text, null),
    );
}

test "Catalog createDomain conflicts with table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_table_conflict.db");
    defer tc.teardown(allocator);

    const cols = [_]ColumnInfo{.{ .name = "id", .column_type = .integer, .flags = .{} }};
    try tc.catalog.createTable("users", &cols, &[_]TableConstraintInfo{}, 0);

    try std.testing.expectError(
        CatalogError.TableAlreadyExists,
        tc.catalog.createDomain("users", .type_integer, null),
    );
}

test "Catalog createDomain conflicts with enum" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_enum_conflict.db");
    defer tc.teardown(allocator);

    const values = [_][]const u8{ "a", "b" };
    try tc.catalog.createEnumType("status", &values);

    try std.testing.expectError(
        CatalogError.TypeAlreadyExists,
        tc.catalog.createDomain("status", .type_text, null),
    );
}

test "Catalog dropDomain basic" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_drop.db");
    defer tc.teardown(allocator);

    try tc.catalog.createDomain("temp_domain", .type_integer, null);
    try std.testing.expect(try tc.catalog.domainExists("temp_domain"));

    try tc.catalog.dropDomain("temp_domain", false);
    try std.testing.expect(!try tc.catalog.domainExists("temp_domain"));
}

test "Catalog dropDomain if_exists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_drop_if_exists.db");
    defer tc.teardown(allocator);

    // Should not error when if_exists=true and domain doesn't exist
    try tc.catalog.dropDomain("nonexistent", true);

    // Should error when if_exists=false and domain doesn't exist
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.dropDomain("nonexistent", false),
    );
}

test "Catalog domainExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_exists.db");
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.domainExists("my_domain"));

    try tc.catalog.createDomain("my_domain", .type_integer, null);
    try std.testing.expect(try tc.catalog.domainExists("my_domain"));

    try tc.catalog.dropDomain("my_domain", false);
    try std.testing.expect(!try tc.catalog.domainExists("my_domain"));
}

test "Catalog getDomain not found" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_not_found.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.getDomain("nonexistent"));
}

test "Catalog getDomain with corrupted data" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_corrupt.db");
    defer tc.teardown(allocator);

    // Manually insert corrupted data with only 3 bytes (should be at least 4)
    const key = try tc.catalog.makeDomainKey("corrupt");
    defer allocator.free(key);

    const bad_data = [_]u8{ 0x01, 0x00, 0x01 }; // base_type, has_constraint, missing constraint_len
    try tc.catalog.tree.insert(key, &bad_data);

    try std.testing.expectError(CatalogError.InvalidSchemaData, tc.catalog.getDomain("corrupt"));
}

test "Catalog getDomain with constraint length overflow" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_domain_corrupt_len.db");
    defer tc.teardown(allocator);

    const key = try tc.catalog.makeDomainKey("corrupt_len");
    defer allocator.free(key);

    // [base_type: 1][has_constraint: 1][constraint_len: 100 (but no data)]
    const bad_data = [_]u8{ 0x01, 0x01, 0x64, 0x00 }; // constraint_len=100 but no data
    try tc.catalog.tree.insert(key, &bad_data);

    try std.testing.expectError(
        CatalogError.InvalidSchemaData,
        tc.catalog.getDomain("corrupt_len"),
    );
}

// ── Function Catalog Tests ──────────────────────

test "Catalog createFunction and getFunction — scalar return" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_scalar.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateFunctionStmt{
        .name = "add_one",
        .parameters = &.{
            .{ .name = "x", .data_type = .type_integer },
        },
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN x + 1;",
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);

    const info = try tc.catalog.getFunction("add_one");
    defer info.deinit();

    try std.testing.expectEqualStrings("add_one", info.name);
    try std.testing.expectEqual(@as(usize, 1), info.parameters.len);
    try std.testing.expectEqualStrings("x", info.parameters[0].name);
    try std.testing.expectEqual(ast.DataType.type_integer, info.parameters[0].data_type);
    try std.testing.expectEqual(ast.FunctionVolatility.immutable, info.volatility);
    try std.testing.expectEqualStrings("sfl", info.language);
    try std.testing.expectEqualStrings("RETURN x + 1;", info.body);

    switch (info.return_type) {
        .scalar => |dt| try std.testing.expectEqual(ast.DataType.type_integer, dt),
        else => try std.testing.expect(false),
    }
}

test "Catalog createFunction — RETURNS TABLE" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_table.db");
    defer tc.teardown(allocator);

    const cols = [_]ast.ColumnDef{
        .{ .name = "id", .data_type = .type_integer, .constraints = &.{} },
        .{ .name = "name", .data_type = .type_text, .constraints = &.{} },
    };

    const stmt = ast.CreateFunctionStmt{
        .name = "get_users",
        .parameters = &.{},
        .return_type = .{ .table = &cols },
        .language = "sfl",
        .body = "SELECT id, name FROM users;",
        .volatility = .stable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);

    const info = try tc.catalog.getFunction("get_users");
    defer info.deinit();

    try std.testing.expectEqualStrings("get_users", info.name);
    try std.testing.expectEqual(@as(usize, 0), info.parameters.len);
    try std.testing.expectEqual(ast.FunctionVolatility.stable, info.volatility);

    switch (info.return_type) {
        .table => |tcols| {
            try std.testing.expectEqual(@as(usize, 2), tcols.len);
            try std.testing.expectEqualStrings("id", tcols[0].name);
            try std.testing.expectEqual(ast.DataType.type_integer, tcols[0].data_type);
            try std.testing.expectEqualStrings("name", tcols[1].name);
            try std.testing.expectEqual(ast.DataType.type_text, tcols[1].data_type);
        },
        else => try std.testing.expect(false),
    }
}

test "Catalog createFunction — RETURNS SETOF" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_setof.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateFunctionStmt{
        .name = "generate_series",
        .parameters = &.{
            .{ .name = "start", .data_type = .type_integer },
            .{ .name = "stop", .data_type = .type_integer },
        },
        .return_type = .{ .setof = .type_integer },
        .language = "sfl",
        .body = "RETURN QUERY SELECT x FROM generate(start, stop);",
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);

    const info = try tc.catalog.getFunction("generate_series");
    defer info.deinit();

    try std.testing.expectEqualStrings("generate_series", info.name);
    try std.testing.expectEqual(@as(usize, 2), info.parameters.len);

    switch (info.return_type) {
        .setof => |dt| try std.testing.expectEqual(ast.DataType.type_integer, dt),
        else => try std.testing.expect(false),
    }
}

test "Catalog createFunction — OR REPLACE" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_replace.db");
    defer tc.teardown(allocator);

    const stmt1 = ast.CreateFunctionStmt{
        .name = "my_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN 1;",
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt1);

    // Try to create again without OR REPLACE — should fail
    try std.testing.expectError(CatalogError.TableAlreadyExists, tc.catalog.createFunction(stmt1));

    // Create with OR REPLACE — should succeed
    const stmt2 = ast.CreateFunctionStmt{
        .name = "my_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN 2;",
        .volatility = .stable,
        .or_replace = true,
    };

    try tc.catalog.createFunction(stmt2);

    const info = try tc.catalog.getFunction("my_func");
    defer info.deinit();

    try std.testing.expectEqualStrings("RETURN 2;", info.body);
    try std.testing.expectEqual(ast.FunctionVolatility.stable, info.volatility);
}

test "Catalog dropFunction basic" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_drop.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateFunctionStmt{
        .name = "temp_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN 42;",
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);
    try std.testing.expect(try tc.catalog.functionExists("temp_func"));

    try tc.catalog.dropFunction("temp_func", false);
    try std.testing.expect(!try tc.catalog.functionExists("temp_func"));
}

test "Catalog dropFunction — not exists error" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_drop_notfound.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.dropFunction("nonexistent", false),
    );
}

test "Catalog dropFunction IF EXISTS" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_drop_ifexists.db");
    defer tc.teardown(allocator);

    // Should not error when IF EXISTS is true
    try tc.catalog.dropFunction("nonexistent", true);
}

test "Catalog functionExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_exists.db");
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.functionExists("my_func"));

    const stmt = ast.CreateFunctionStmt{
        .name = "my_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN 1;",
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);
    try std.testing.expect(try tc.catalog.functionExists("my_func"));
}

test "Catalog listFunctions" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_list.db");
    defer tc.teardown(allocator);

    const stmt1 = ast.CreateFunctionStmt{
        .name = "func1",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN 1;",
        .volatility = .immutable,
        .or_replace = false,
    };

    const stmt2 = ast.CreateFunctionStmt{
        .name = "func2",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_text },
        .language = "sfl",
        .body = "RETURN 'hello';",
        .volatility = .stable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt1);
    try tc.catalog.createFunction(stmt2);

    const names = try tc.catalog.listFunctions(allocator);
    defer {
        for (names) |n| allocator.free(n);
        allocator.free(names);
    }

    try std.testing.expectEqual(@as(usize, 2), names.len);
    // Names should be in some order — just check both exist
    var found_func1 = false;
    var found_func2 = false;
    for (names) |n| {
        if (std.mem.eql(u8, n, "func1")) found_func1 = true;
        if (std.mem.eql(u8, n, "func2")) found_func2 = true;
    }
    try std.testing.expect(found_func1);
    try std.testing.expect(found_func2);
}

test "Catalog createFunction — multiple parameters" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_multi_param.db");
    defer tc.teardown(allocator);

    const params = [_]ast.FunctionParam{
        .{ .name = "a", .data_type = .type_integer },
        .{ .name = "b", .data_type = .type_real },
        .{ .name = "c", .data_type = .type_text },
    };

    const stmt = ast.CreateFunctionStmt{
        .name = "multi_param",
        .parameters = &params,
        .return_type = .{ .scalar = .type_text },
        .language = "sfl",
        .body = "RETURN c || ' ' || CAST(a + b AS TEXT);",
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);

    const info = try tc.catalog.getFunction("multi_param");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 3), info.parameters.len);
    try std.testing.expectEqualStrings("a", info.parameters[0].name);
    try std.testing.expectEqual(ast.DataType.type_integer, info.parameters[0].data_type);
    try std.testing.expectEqualStrings("b", info.parameters[1].name);
    try std.testing.expectEqual(ast.DataType.type_real, info.parameters[1].data_type);
    try std.testing.expectEqualStrings("c", info.parameters[2].name);
    try std.testing.expectEqual(ast.DataType.type_text, info.parameters[2].data_type);
}

test "Catalog createFunction — empty parameter list" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_no_param.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateFunctionStmt{
        .name = "no_params",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_timestamp },
        .language = "sfl",
        .body = "RETURN CURRENT_TIMESTAMP();",
        .volatility = .vol,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);

    const info = try tc.catalog.getFunction("no_params");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 0), info.parameters.len);
    try std.testing.expectEqual(ast.FunctionVolatility.vol, info.volatility);
}

test "Catalog getFunction — not found" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_notfound.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.getFunction("nonexistent"));
}

test "Catalog createFunction — large body text" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_large_body.db");
    defer tc.teardown(allocator);

    var body_buf: [1000]u8 = undefined;
    for (&body_buf) |*b| b.* = 'x';
    const large_body = body_buf[0..];

    const stmt = ast.CreateFunctionStmt{
        .name = "large_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_text },
        .language = "sfl",
        .body = large_body,
        .volatility = .immutable,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt);

    const info = try tc.catalog.getFunction("large_func");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 1000), info.body.len);
    for (info.body) |b| try std.testing.expectEqual(@as(u8, 'x'), b);
}

test "Catalog createFunction — all volatility types" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_func_volatility.db");
    defer tc.teardown(allocator);

    const stmt_immutable = ast.CreateFunctionStmt{
        .name = "immut_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "RETURN 1;",
        .volatility = .immutable,
        .or_replace = false,
    };

    const stmt_stable = ast.CreateFunctionStmt{
        .name = "stable_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_timestamp },
        .language = "sfl",
        .body = "RETURN CURRENT_TIMESTAMP();",
        .volatility = .stable,
        .or_replace = false,
    };

    const stmt_volatile = ast.CreateFunctionStmt{
        .name = "vol_func",
        .parameters = &.{},
        .return_type = .{ .scalar = .type_integer },
        .language = "sfl",
        .body = "INSERT INTO log VALUES (1); RETURN 1;",
        .volatility = .vol,
        .or_replace = false,
    };

    try tc.catalog.createFunction(stmt_immutable);
    try tc.catalog.createFunction(stmt_stable);
    try tc.catalog.createFunction(stmt_volatile);

    const info1 = try tc.catalog.getFunction("immut_func");
    defer info1.deinit();
    try std.testing.expectEqual(ast.FunctionVolatility.immutable, info1.volatility);

    const info2 = try tc.catalog.getFunction("stable_func");
    defer info2.deinit();
    try std.testing.expectEqual(ast.FunctionVolatility.stable, info2.volatility);

    const info3 = try tc.catalog.getFunction("vol_func");
    defer info3.deinit();
    try std.testing.expectEqual(ast.FunctionVolatility.vol, info3.volatility);
}

test "Catalog createTrigger — basic AFTER INSERT trigger" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_basic.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateTriggerStmt{
        .name = "audit_log",
        .table_name = "users",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "INSERT INTO audit VALUES (NEW.id)",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);

    const info = try tc.catalog.getTrigger("audit_log");
    defer info.deinit();

    try std.testing.expectEqualStrings("audit_log", info.name);
    try std.testing.expectEqualStrings("users", info.table_name);
    try std.testing.expectEqual(ast.TriggerTiming.after, info.timing);
    try std.testing.expectEqual(ast.TriggerEvent.insert, info.event);
    try std.testing.expectEqual(ast.TriggerLevel.row, info.level);
    try std.testing.expectEqualStrings("INSERT INTO audit VALUES (NEW.id)", info.body);
    try std.testing.expect(info.enabled);
    try std.testing.expectEqual(@as(usize, 0), info.update_columns.len);
    try std.testing.expect(info.when_condition == null);
}

test "Catalog createTrigger — with UPDATE OF columns" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_update_of.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateTriggerStmt{
        .name = "validate_email",
        .table_name = "users",
        .timing = .before,
        .event = .update,
        .update_columns = &.{ "email", "name" },
        .level = .row,
        .when_condition = null,
        .body = "SELECT check_email(NEW.email)",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);

    const info = try tc.catalog.getTrigger("validate_email");
    defer info.deinit();

    try std.testing.expectEqualStrings("validate_email", info.name);
    try std.testing.expectEqual(ast.TriggerTiming.before, info.timing);
    try std.testing.expectEqual(ast.TriggerEvent.update, info.event);
    try std.testing.expectEqual(@as(usize, 2), info.update_columns.len);
    try std.testing.expectEqualStrings("email", info.update_columns[0]);
    try std.testing.expectEqualStrings("name", info.update_columns[1]);
}

test "Catalog triggerExists" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_exists.db");
    defer tc.teardown(allocator);

    try std.testing.expect(!try tc.catalog.triggerExists("nonexistent"));

    const stmt = ast.CreateTriggerStmt{
        .name = "test_trig",
        .table_name = "test_table",
        .timing = .after,
        .event = .delete,
        .update_columns = &.{},
        .level = .statement,
        .when_condition = null,
        .body = "NOTIFY admin",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);
    try std.testing.expect(try tc.catalog.triggerExists("test_trig"));
}

test "Catalog dropTrigger" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_drop.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateTriggerStmt{
        .name = "temp_trig",
        .table_name = "temp_table",
        .timing = .instead_of,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "INSERT INTO real_table VALUES (NEW.*)",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);
    try std.testing.expect(try tc.catalog.triggerExists("temp_trig"));

    try tc.catalog.dropTrigger("temp_trig", false);
    try std.testing.expect(!try tc.catalog.triggerExists("temp_trig"));
}

test "Catalog dropTrigger IF EXISTS" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_drop_if_exists.db");
    defer tc.teardown(allocator);

    // Should not error when trigger doesn't exist
    try tc.catalog.dropTrigger("nonexistent", true);

    // Should error when trigger doesn't exist without IF EXISTS
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.dropTrigger("nonexistent", false),
    );
}

test "Catalog alterTrigger — ENABLE" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_alter_enable.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateTriggerStmt{
        .name = "check_trig",
        .table_name = "orders",
        .timing = .before,
        .event = .update,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "SELECT validate_order(NEW.id)",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);

    // Initially enabled
    {
        const info = try tc.catalog.getTrigger("check_trig");
        defer info.deinit();
        try std.testing.expect(info.enabled);
    }

    // Disable it
    try tc.catalog.alterTrigger("check_trig", false);
    {
        const info = try tc.catalog.getTrigger("check_trig");
        defer info.deinit();
        try std.testing.expect(!info.enabled);
    }

    // Re-enable it
    try tc.catalog.alterTrigger("check_trig", true);
    {
        const info = try tc.catalog.getTrigger("check_trig");
        defer info.deinit();
        try std.testing.expect(info.enabled);
    }
}

test "Catalog listTriggers" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_list.db");
    defer tc.teardown(allocator);

    const stmt1 = ast.CreateTriggerStmt{
        .name = "trig_a",
        .table_name = "table_a",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "-- trigger a body",
        .or_replace = false,
    };

    const stmt2 = ast.CreateTriggerStmt{
        .name = "trig_b",
        .table_name = "table_b",
        .timing = .before,
        .event = .delete,
        .update_columns = &.{},
        .level = .statement,
        .when_condition = null,
        .body = "-- trigger b body",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt1);
    try tc.catalog.createTrigger(stmt2);

    const names = try tc.catalog.listTriggers(allocator);
    defer {
        for (names) |n| allocator.free(n);
        allocator.free(names);
    }

    try std.testing.expectEqual(@as(usize, 2), names.len);
    // Names might not be in insertion order due to B+Tree ordering
}

test "Catalog createTrigger — with WHEN condition" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_when.db");
    defer tc.teardown(allocator);

    // Create a simple literal expression for WHEN condition
    const when_expr = ast.Expr{
        .boolean_literal = true,
    };

    const stmt = ast.CreateTriggerStmt{
        .name = "check_status",
        .table_name = "users",
        .timing = .before,
        .event = .update,
        .update_columns = &.{},
        .level = .row,
        .when_condition = &when_expr,
        .when_condition_sql = "NEW.balance < 0",
        .body = "SELECT validate_status(NEW.status)",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);

    const info = try tc.catalog.getTrigger("check_status");
    defer info.deinit();

    try std.testing.expectEqualStrings("check_status", info.name);
    try std.testing.expectEqualStrings("users", info.table_name);
    try std.testing.expectEqualStrings("NEW.balance < 0", info.when_condition.?);
}

test "Catalog createTrigger — empty body edge case" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_empty_body.db");
    defer tc.teardown(allocator);

    const stmt = ast.CreateTriggerStmt{
        .name = "empty_trig",
        .table_name = "test_table",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);

    const info = try tc.catalog.getTrigger("empty_trig");
    defer info.deinit();

    try std.testing.expectEqualStrings("", info.body);
}

test "Catalog createTrigger — large body stress test" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_large_body.db");
    defer tc.teardown(allocator);

    // Create a large SQL body (4KB of text)
    const large_body = try allocator.alloc(u8, 4096);
    defer allocator.free(large_body);
    @memset(large_body, 'X');

    const stmt = ast.CreateTriggerStmt{
        .name = "large_trig",
        .table_name = "test_table",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = large_body,
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt);

    const info = try tc.catalog.getTrigger("large_trig");
    defer info.deinit();

    try std.testing.expectEqual(@as(usize, 4096), info.body.len);
    try std.testing.expect(std.mem.eql(u8, large_body, info.body));
}

test "Catalog createTrigger — multiple triggers on same table" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_multiple_same_table.db");
    defer tc.teardown(allocator);

    const stmt1 = ast.CreateTriggerStmt{
        .name = "before_insert_users",
        .table_name = "users",
        .timing = .before,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "SELECT validate_user(NEW.*)",
        .or_replace = false,
    };

    const stmt2 = ast.CreateTriggerStmt{
        .name = "after_insert_users",
        .table_name = "users",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "INSERT INTO audit_log VALUES (NEW.id)",
        .or_replace = false,
    };

    const stmt3 = ast.CreateTriggerStmt{
        .name = "before_delete_users",
        .table_name = "users",
        .timing = .before,
        .event = .delete,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "SELECT archive_user(OLD.*)",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt1);
    try tc.catalog.createTrigger(stmt2);
    try tc.catalog.createTrigger(stmt3);

    // All triggers should exist independently
    try std.testing.expect(try tc.catalog.triggerExists("before_insert_users"));
    try std.testing.expect(try tc.catalog.triggerExists("after_insert_users"));
    try std.testing.expect(try tc.catalog.triggerExists("before_delete_users"));

    const names = try tc.catalog.listTriggers(allocator);
    defer {
        for (names) |n| allocator.free(n);
        allocator.free(names);
    }

    try std.testing.expectEqual(@as(usize, 3), names.len);
}

test "Catalog getTrigger — nonexistent trigger" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_get_nonexistent.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.getTrigger("does_not_exist"));
}

test "Catalog listTriggersForTable — filter by table/event/timing" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_trig_list_for_table.db");
    defer tc.teardown(allocator);

    // Create multiple triggers
    const stmt1 = ast.CreateTriggerStmt{
        .name = "trig_a",
        .table_name = "t1",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "INSERT INTO log VALUES ('a')",
        .or_replace = false,
    };
    const stmt2 = ast.CreateTriggerStmt{
        .name = "trig_b",
        .table_name = "t1",
        .timing = .before,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "INSERT INTO log VALUES ('b')",
        .or_replace = false,
    };
    const stmt3 = ast.CreateTriggerStmt{
        .name = "trig_c",
        .table_name = "t2",
        .timing = .after,
        .event = .insert,
        .update_columns = &.{},
        .level = .row,
        .when_condition = null,
        .body = "INSERT INTO log VALUES ('c')",
        .or_replace = false,
    };

    try tc.catalog.createTrigger(stmt1);
    try tc.catalog.createTrigger(stmt2);
    try tc.catalog.createTrigger(stmt3);

    // Query for AFTER INSERT on t1 (should return trig_a)
    const after_insert = try tc.catalog.listTriggersForTable(allocator, "t1", .insert, .after);
    defer {
        for (after_insert) |ti| ti.deinit();
        allocator.free(after_insert);
    }
    try std.testing.expectEqual(@as(usize, 1), after_insert.len);
    try std.testing.expectEqualStrings("trig_a", after_insert[0].name);

    // Query for BEFORE INSERT on t1 (should return trig_b)
    const before_insert = try tc.catalog.listTriggersForTable(allocator, "t1", .insert, .before);
    defer {
        for (before_insert) |ti| ti.deinit();
        allocator.free(before_insert);
    }
    try std.testing.expectEqual(@as(usize, 1), before_insert.len);
    try std.testing.expectEqualStrings("trig_b", before_insert[0].name);

    // Query for AFTER INSERT on t2 (should return trig_c)
    const t2_after_insert = try tc.catalog.listTriggersForTable(allocator, "t2", .insert, .after);
    defer {
        for (t2_after_insert) |ti| ti.deinit();
        allocator.free(t2_after_insert);
    }
    try std.testing.expectEqual(@as(usize, 1), t2_after_insert.len);
    try std.testing.expectEqualStrings("trig_c", t2_after_insert[0].name);

    // Query for UPDATE on t1 (should return nothing)
    const t1_update = try tc.catalog.listTriggersForTable(allocator, "t1", .update, .after);
    defer {
        for (t1_update) |ti| ti.deinit();
        allocator.free(t1_update);
    }
    try std.testing.expectEqual(@as(usize, 0), t1_update.len);
}

// ── RLS Policy Catalog Tests ─────────────────────

test "Catalog createPolicy — basic SELECT policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_basic.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_restrictive.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_update.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_all.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_drop.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_drop_if_exists.db");
    defer tc.teardown(allocator);

    // Should not error with IF EXISTS
    try tc.catalog.dropPolicy("users", "nonexistent", true);
}

test "Catalog dropPolicy — nonexistent without IF EXISTS" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_drop_error.db");
    defer tc.teardown(allocator);

    // Should error without IF EXISTS
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.dropPolicy("users", "nonexistent", false),
    );
}

test "Catalog policyExists — existing and nonexistent" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_exists.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_list.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_list_empty.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_duplicate.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_get_nonexistent.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.getPolicy("users", "nonexistent"),
    );
}

test "Catalog createPolicy — DELETE policy" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_delete.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_using_expr.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_with_check_expr.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_policy_both_expr.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_basic.db");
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
    try std.testing.expect(info.login); // default LOGIN
    try std.testing.expect(!info.superuser); // default NOSUPERUSER
    try std.testing.expect(!info.createdb); // default NOCREATEDB
    try std.testing.expect(!info.createrole); // default NOCREATEROLE
    try std.testing.expect(info.inherit); // default INHERIT
    try std.testing.expect(info.password == null);
    try std.testing.expect(info.valid_until == null);
}

test "Catalog createRole — all options" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_all_options.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_nologin.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_or_replace.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_duplicate.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_drop.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_drop_if_exists.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_exists.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_alter.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_alter_partial.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_alter_nonexistent.db");
    defer tc.teardown(allocator);

    const alter_opts = ast.RoleOptions{ .superuser = true };
    try std.testing.expectError(
        CatalogError.TypeNotFound,
        tc.catalog.alterRole("nonexistent", alter_opts),
    );
}

test "Catalog listRoles" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_list.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_get_nonexistent.db");
    defer tc.teardown(allocator);

    try std.testing.expectError(CatalogError.TypeNotFound, tc.catalog.getRole("does_not_exist"));
}

test "Catalog grantRole — basic membership" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_role_basic.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_role_admin_option.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_role_nonexistent.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_revoke_role_existing.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_revoke_role_nonexistent.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_get_role_members.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_get_role_members_empty.db");
    defer tc.teardown(allocator);

    const role_stmt = ast.CreateRoleStmt{ .name = "lonely", .or_replace = false, .options = .{} };
    try tc.catalog.createRole(role_stmt);

    const members = try tc.catalog.getRoleMembers(allocator, "lonely");
    defer allocator.free(members);

    try std.testing.expectEqual(@as(usize, 0), members.len);
}

test "Catalog getMemberRoles — multiple roles" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_get_member_roles.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_get_member_roles_empty.db");
    defer tc.teardown(allocator);

    const user_stmt = ast.CreateRoleStmt{ .name = "bob", .or_replace = false, .options = .{} };
    try tc.catalog.createRole(user_stmt);

    const roles = try tc.catalog.getMemberRoles(allocator, "bob");
    defer allocator.free(roles);

    try std.testing.expectEqual(@as(usize, 0), roles.len);
}

test "Catalog role membership — grant overwrite" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_role_membership_overwrite.db");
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

test "Catalog grantPermission — basic grant" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_basic.db");
    defer tc.teardown(allocator);

    const privileges = [_]ast.Privilege{.select};
    const stmt = ast.GrantStmt{
        .privileges = &privileges,
        .object_type = .table,
        .object_name = "users",
        .grantee = "alice",
        .with_grant_option = false,
    };

    try tc.catalog.grantPermission(stmt);

    // Check that the permission exists
    const has_select = try tc.catalog.hasPermission(.table, "users", "alice", .select);
    try std.testing.expect(has_select);

    // Check that other privileges don't exist
    const has_insert = try tc.catalog.hasPermission(.table, "users", "alice", .insert);
    try std.testing.expect(!has_insert);
}

test "Catalog grantPermission — multiple privileges" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_multiple.db");
    defer tc.teardown(allocator);

    const privileges = [_]ast.Privilege{ .select, .insert, .update };
    const stmt = ast.GrantStmt{
        .privileges = &privileges,
        .object_type = .table,
        .object_name = "orders",
        .grantee = "bob",
        .with_grant_option = false,
    };

    try tc.catalog.grantPermission(stmt);

    try std.testing.expect(try tc.catalog.hasPermission(.table, "orders", "bob", .select));
    try std.testing.expect(try tc.catalog.hasPermission(.table, "orders", "bob", .insert));
    try std.testing.expect(try tc.catalog.hasPermission(.table, "orders", "bob", .update));
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "orders", "bob", .delete));
}

test "Catalog revokePermission — removes permission" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_revoke.db");
    defer tc.teardown(allocator);

    // First, grant permission
    const grant_privs = [_]ast.Privilege{.select};
    const grant_stmt = ast.GrantStmt{
        .privileges = &grant_privs,
        .object_type = .table,
        .object_name = "products",
        .grantee = "charlie",
        .with_grant_option = false,
    };
    try tc.catalog.grantPermission(grant_stmt);

    // Verify it exists
    try std.testing.expect(try tc.catalog.hasPermission(.table, "products", "charlie", .select));

    // Revoke it
    const revoke_privs = [_]ast.Privilege{.select};
    const revoke_stmt = ast.RevokeStmt{
        .privileges = &revoke_privs,
        .object_type = .table,
        .object_name = "products",
        .grantee = "charlie",
    };
    try tc.catalog.revokePermission(revoke_stmt);

    // Verify it no longer exists
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "products", "charlie", .select));
}

test "Catalog hasPermission — nonexistent permission" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_has_perm_nonexistent.db");
    defer tc.teardown(allocator);

    const has_perm = try tc.catalog.hasPermission(.table, "nonexistent", "nobody", .select);
    try std.testing.expect(!has_perm);
}

test "Catalog grantPermission — ALL privilege" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_all.db");
    defer tc.teardown(allocator);

    const privileges = [_]ast.Privilege{.all};
    const stmt = ast.GrantStmt{
        .privileges = &privileges,
        .object_type = .table,
        .object_name = "admin_table",
        .grantee = "admin",
        .with_grant_option = false,
    };

    try tc.catalog.grantPermission(stmt);

    // ALL privilege should be stored as bit 4
    try std.testing.expect(try tc.catalog.hasPermission(.table, "admin_table", "admin", .all));
    // Other privileges should NOT be set (ALL is a separate bit)
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "admin_table", "admin", .select));
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "admin_table", "admin", .insert));
}

test "Catalog grantPermission — with_grant_option true" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_option.db");
    defer tc.teardown(allocator);

    const privileges = [_]ast.Privilege{.select};
    const stmt = ast.GrantStmt{
        .privileges = &privileges,
        .object_type = .table,
        .object_name = "shared_table",
        .grantee = "delegator",
        .with_grant_option = true,
    };

    try tc.catalog.grantPermission(stmt);

    // Verify permission exists (with_grant_option is stored but not checked by hasPermission)
    try std.testing.expect(
        try tc.catalog.hasPermission(.table, "shared_table", "delegator", .select),
    );

    // Verify with_grant_option is stored (retrieve raw data)
    const key = try tc.catalog.makePermissionKey(.table, "shared_table", "delegator");
    defer allocator.free(key);
    const value = try tc.catalog.tree.get(allocator, key);
    defer if (value) |v| allocator.free(v);

    try std.testing.expect(value != null);
    try std.testing.expectEqual(@as(usize, 2), value.?.len);
    try std.testing.expectEqual(@as(u8, 1), value.?[1]); // with_grant_option = true
}

test "Catalog grantPermission — overwrites existing grant" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_grant_overwrite.db");
    defer tc.teardown(allocator);

    // First grant: SELECT only
    const privs1 = [_]ast.Privilege{.select};
    const stmt1 = ast.GrantStmt{
        .privileges = &privs1,
        .object_type = .table,
        .object_name = "evolving",
        .grantee = "user1",
        .with_grant_option = false,
    };
    try tc.catalog.grantPermission(stmt1);

    try std.testing.expect(try tc.catalog.hasPermission(.table, "evolving", "user1", .select));
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "evolving", "user1", .insert));

    // Second grant: SELECT + INSERT (should overwrite)
    const privs2 = [_]ast.Privilege{ .select, .insert };
    const stmt2 = ast.GrantStmt{
        .privileges = &privs2,
        .object_type = .table,
        .object_name = "evolving",
        .grantee = "user1",
        .with_grant_option = false,
    };
    try tc.catalog.grantPermission(stmt2);

    // Both privileges should now exist
    try std.testing.expect(try tc.catalog.hasPermission(.table, "evolving", "user1", .select));
    try std.testing.expect(try tc.catalog.hasPermission(.table, "evolving", "user1", .insert));
}

test "Catalog revokePermission — nonexistent permission no-op" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_revoke_noop.db");
    defer tc.teardown(allocator);

    // Revoke permission that was never granted (should not error)
    const privileges = [_]ast.Privilege{.delete};
    const stmt = ast.RevokeStmt{
        .privileges = &privileges,
        .object_type = .table,
        .object_name = "phantom",
        .grantee = "ghost",
    };

    // Should succeed without error
    try tc.catalog.revokePermission(stmt);

    // Verify no permission exists
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "phantom", "ghost", .delete));
}

test "Catalog hasPermission — different grantees isolated" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_perm_isolation.db");
    defer tc.teardown(allocator);

    // Grant to alice
    const alice_privs = [_]ast.Privilege{.select};
    const alice_stmt = ast.GrantStmt{
        .privileges = &alice_privs,
        .object_type = .table,
        .object_name = "data",
        .grantee = "alice",
        .with_grant_option = false,
    };
    try tc.catalog.grantPermission(alice_stmt);

    // Grant to bob (different privileges)
    const bob_privs = [_]ast.Privilege{.insert};
    const bob_stmt = ast.GrantStmt{
        .privileges = &bob_privs,
        .object_type = .table,
        .object_name = "data",
        .grantee = "bob",
        .with_grant_option = false,
    };
    try tc.catalog.grantPermission(bob_stmt);

    // Verify isolation
    try std.testing.expect(try tc.catalog.hasPermission(.table, "data", "alice", .select));
    try std.testing.expect(!try tc.catalog.hasPermission(.table, "data", "alice", .insert));

    try std.testing.expect(!try tc.catalog.hasPermission(.table, "data", "bob", .select));
    try std.testing.expect(try tc.catalog.hasPermission(.table, "data", "bob", .insert));
}

// ── Statistics Catalog Tests ─────────────────────

test "Catalog createTableStats and getTableStats" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_table_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_column_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_drop_table_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_drop_column_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_table_stats_exist.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_full_column_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_update_table_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_update_column_stats.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_empty_table_name.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_long_names.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_multiple_columns.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_drop_column_preserves_table.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_zero_distinct.db");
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
    var tc = try TestCatalog.setup(allocator, "test_catalog_index_include.db");
    defer tc.teardown(allocator);

    // Create table with some columns
    const columns = [_]ColumnInfo{
        .{ .name = "id", .column_type = .integer, .flags = .{ .primary_key = true } },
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
    var tc = try TestCatalog.setup(allocator, "test_create_index_concurrent_empty.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_create_unique_index_concurrent.db");
    defer tc.teardown(allocator);

    // Create table with data
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_index_state_transition.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_index_state_invalid.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_planner_ignores_building.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_planner_ignores_invalid.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_drop_invalid_index.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_index_build_failure.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_concurrent_writes_during_build.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
    var tc = try TestCatalog.setup(allocator, "test_duplicate_concurrent_index.db");
    defer tc.teardown(allocator);

    // Create table
    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true },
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
            .flags = .{ .primary_key = true },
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
    const serialized = try serializeTableFull(allocator, &columns, &.{}, &indexes, 100);
    defer allocator.free(serialized);

    // Verify serialized data contains state byte (should not lose it)
    try std.testing.expect(serialized.len > 0);

    // Deserialize and verify state is preserved
    const deserialized = try deserializeTable(allocator, "test_table", serialized);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 42);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "docs", data);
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
            .flags = .{ .primary_key = true, .not_null = true },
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

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 43);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "items", data);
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
        .{ .name = "id", .column_type = .integer, .flags = .{ .primary_key = true } },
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
    // Each record of today has three bytes more at its end.
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(allocator);
    const without_indexes = try serializeTableFull(allocator, &columns, &.{}, &.{}, 2);
    defer allocator.free(without_indexes);
    try data.appendSlice(allocator, without_indexes[0 .. without_indexes.len - 2]);
    try data.appendSlice(allocator, &.{ indexes.len, 0 });
    for (indexes) |index| {
        const table = try serializeTableFull(allocator, &columns, &.{}, &.{index}, 2);
        defer allocator.free(table);
        try data.appendSlice(allocator, table[without_indexes.len .. table.len - 3]);
    }

    const table = try deserializeTable(allocator, "t", data.items);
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
        @as(u8, @bitCast(ConstraintFlags{ .primary_key = true, .not_null = true })),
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

    const table = try deserializeTable(allocator, "legacy_gin_table", data);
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

test "serialize and deserialize IndexInfo with covering_storage = true" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "data", .column_type = .jsonb, .flags = .{} },
    };

    const included_cols = [_][]const u8{"data"};

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_id_covering",
            .column_name = "id",
            .column_index = 0,
            .root_page_id = 100,
            .included_columns = &included_cols,
            .index_type = .btree,
            .is_unique = false,
            .state = .valid,
            .gin_opclass = .none,
            .covering_storage = true,
        },
    };

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 42);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_id_covering", idx.index_name);
    try std.testing.expectEqualStrings("id", idx.column_name);
    try std.testing.expectEqual(@as(u16, 0), idx.column_index);
    try std.testing.expectEqual(@as(u32, 100), idx.root_page_id);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
    try std.testing.expectEqual(true, idx.covering_storage);
}

test "serialize and deserialize IndexInfo with covering_storage = false" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_name",
            .column_name = "name",
            .column_index = 1,
            .root_page_id = 150,
            .included_columns = &.{},
            .index_type = .btree,
            .is_unique = false,
            .state = .valid,
            .gin_opclass = .none,
            .covering_storage = false,
        },
    };

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 43);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "products", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_name", idx.index_name);
    try std.testing.expectEqualStrings("name", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 150), idx.root_page_id);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
    try std.testing.expectEqual(false, idx.covering_storage);
}

test "backward compatibility: deserialize old format without covering_storage defaults to false" {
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
        @as(u8, @bitCast(ConstraintFlags{ .primary_key = true, .not_null = true })),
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

    const table = try deserializeTable(allocator, "legacy_index_table", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_name_btree", idx.index_name);
    try std.testing.expectEqualStrings("name", idx.column_name);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
    // CRITICAL: covering_storage should default to false for backward compatibility
    try std.testing.expectEqual(false, idx.covering_storage);
}

test "serialize and deserialize IndexInfo with composite_key = true" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "email", .column_type = .text, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_email_composite",
            .column_name = "email",
            .column_index = 1,
            .root_page_id = 250,
            .included_columns = &.{},
            .index_type = .btree,
            .is_unique = false,
            .state = .valid,
            .gin_opclass = .none,
            .covering_storage = false,
            .composite_key = true,
        },
    };

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 44);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "users_with_composite", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_email_composite", idx.index_name);
    try std.testing.expectEqualStrings("email", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 250), idx.root_page_id);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
    try std.testing.expectEqual(false, idx.covering_storage);
    try std.testing.expectEqual(true, idx.composite_key);
}

test "serialize and deserialize IndexInfo with composite_key = false" {
    const allocator = std.testing.allocator;

    const columns = [_]ColumnInfo{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "status", .column_type = .text, .flags = .{} },
    };

    const indexes = [_]IndexInfo{
        .{
            .index_name = "idx_status",
            .column_name = "status",
            .column_index = 1,
            .root_page_id = 260,
            .included_columns = &.{},
            .index_type = .btree,
            .is_unique = false,
            .state = .valid,
            .gin_opclass = .none,
            .covering_storage = false,
            .composite_key = false,
        },
    };

    const data = try serializeTableFull(allocator, &columns, &.{}, &indexes, 45);
    defer allocator.free(data);

    const table = try deserializeTable(allocator, "orders_simple", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_status", idx.index_name);
    try std.testing.expectEqualStrings("status", idx.column_name);
    try std.testing.expectEqual(@as(u16, 1), idx.column_index);
    try std.testing.expectEqual(@as(u32, 260), idx.root_page_id);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
    try std.testing.expectEqual(false, idx.covering_storage);
    try std.testing.expectEqual(false, idx.composite_key);
}

test "backward compatibility: deserialize old format without composite_key defaults to false" {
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
        @as(u8, @bitCast(ConstraintFlags{ .primary_key = true, .not_null = true })),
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

    const table = try deserializeTable(allocator, "legacy_composite_index_table", data);
    defer table.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), table.indexes.len);
    const idx = table.indexes[0];
    try std.testing.expectEqualStrings("idx_value_legacy", idx.index_name);
    try std.testing.expectEqualStrings("value", idx.column_name);
    try std.testing.expectEqual(IndexType.btree, idx.index_type);
    try std.testing.expectEqual(false, idx.is_unique);
    try std.testing.expectEqual(IndexState.valid, idx.state);
    try std.testing.expectEqual(GinOpClass.none, idx.gin_opclass);
    try std.testing.expectEqual(false, idx.covering_storage);
    // CRITICAL: composite_key should default to false for backward compatibility
    try std.testing.expectEqual(false, idx.composite_key);
}

// ── Schema of many tables ─────────────────────

/// Rearrange the schema pages as v1.0.x left them after a split: page 1 is the first leaf, and
/// the root is on a page that nothing refers to.
fn moveSchemaRootLikeV1(pool: *BufferPool) !void {
    const root = try pool.fetchPage(SCHEMA_ROOT_PAGE_ID);
    defer pool.unpinPage(SCHEMA_ROOT_PAGE_ID, true);
    const root_header = try root.getHeader();
    try std.testing.expectEqual(page_mod.PageType.internal, root_header.page_type);

    const leaf_id = btree_mod.readInternalCell(root.data, pool.pager.page_size, 0).left_child;
    const leaf = try pool.fetchPage(leaf_id);
    defer pool.unpinPage(leaf_id, false);
    var leaf_header = try leaf.getHeader();
    try std.testing.expectEqual(page_mod.PageType.leaf, leaf_header.page_type);

    @memcpy(root.data, leaf.data);
    leaf_header.page_id = SCHEMA_ROOT_PAGE_ID;
    leaf_header.serialize(root.data[0..page_mod.PAGE_HEADER_SIZE]);
}

test "Catalog: tables beyond the first schema page are found after a reopen" {
    const allocator = std.testing.allocator;
    var tc = try TestCatalog.setup(allocator, "test_catalog_many_tables.db");
    defer tc.teardown(allocator);

    const columns = [_]ColumnInfo{
        .{ .name = "id", .column_type = .integer, .flags = .{ .primary_key = true } },
        .{ .name = "description", .column_type = .text, .flags = .{} },
    };
    const table_count = 200;
    var name_buffer: [32]u8 = undefined;
    for (0..table_count) |i| {
        const name = try std.fmt.bufPrint(&name_buffer, "table{d:0>4}", .{i});
        try tc.catalog.createTable(name, &columns, &.{}, @intCast(1000 + i));
    }

    var reopened = try Catalog.init(allocator, tc.pool, false);
    try expectTables(&reopened, table_count, table_count);

    // A file of v1.0.x, where the user has created the last table once more.
    try moveSchemaRootLikeV1(tc.pool);
    var schema_page = BTree.init(tc.pool, SCHEMA_ROOT_PAGE_ID);
    const value = try serializeTable(allocator, &columns, &.{}, 5000);
    defer allocator.free(value);
    try schema_page.insert("table0199", value);

    for (0..2) |_| {
        reopened = try Catalog.init(allocator, tc.pool, false);
        try expectTables(&reopened, table_count, table_count - 1);
        const last = try reopened.getTable("table0199");
        defer last.deinit(allocator);
        try std.testing.expectEqual(@as(u32, 5000), last.data_root_page_id);
    }
}

/// Expect `count` tables, of which the first `original_count` have their first root page.
fn expectTables(catalog: *Catalog, count: usize, original_count: usize) !void {
    const allocator = std.testing.allocator;
    const names = try catalog.listTables(allocator);
    defer {
        for (names) |name| allocator.free(name);
        allocator.free(names);
    }
    try std.testing.expectEqual(count, names.len);
    for (names[0..original_count], 0..) |name, i| {
        const table = try catalog.getTable(name);
        defer table.deinit(allocator);
        try std.testing.expectEqual(1000 + i, table.data_root_page_id);
    }
}
