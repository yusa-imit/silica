//! The record of a table in the catalog: its columns, its constraints and its indexes.
//!
//! Numbers are little-endian, and a text has its length (u16) before it.
//!
//!   root page of the rows: u32
//!   count: u16, columns: name, type: u8, flags: u8
//!   count: u16, constraints: tag: u8, and what the tag asks for
//!   0xffff: u16, version: u8, count: u16, indexes
//!   count: u16, names of the tables with a foreign key to this one: from version 2 on
//!   count: u16, names of the constraints: from version 3 on
//!   flags of each constraint: u8, from version 4 on
//!
//! From version 5 on, an index ends with its expressions, its condition, and the order and the
//! operator class of each column. Version 6 is for materialized views alone, and ends with a byte
//! that says whether it has the rows of its query. Version 7 is for partitioned tables and their
//! partitions, and ends with these:
//!
//!   strategy: u8, or 0 for a table that is not partitioned
//!   the key, as an index of it, if there is a strategy
//!   the name of its parent, or an empty one
//!   for each index the name of the index of the parent that it is a part of, or an empty one
//!
//! Older records have the count of the indexes at once, and indexes of one column. Before version
//! 3, PRIMARY KEY and UNIQUE behind a column are flags of the column, and the indexes of all keys
//! have no name.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Reader = std.Io.Reader;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const ColumnType = catalog.ColumnType;
const Constraint = catalog.Constraint;
const constraint_mod = @import("constraint.zig");
const GinOpClass = catalog.GinOpClass;
const IndexInfo = catalog.IndexInfo;
const IndexState = catalog.IndexState;
const IndexType = catalog.IndexType;
const Partitioning = @import("partition.zig").Partitioning;
const TableInfo = catalog.TableInfo;
const TypeModifier = catalog.TypeModifier;

const versioned_mark = 0xffff;
const version_now = 5;
const version_of_view = 6;
const version_of_partitions = 7;

const ConstraintTag = enum(u8) {
    primary_key = 1,
    unique = 2,
    check = 3,
    foreign_key = 4,
    exclusion = 5,
};

pub const ReadError = error{ OutOfMemory, InvalidSchemaData };

/// In the number of an ON DELETE action: the columns that it changes come behind the actions.
const cleared_mark: u8 = 0x80;
/// Another one there: `MATCH FULL`.
const full_mark: u8 = 0x40;

// ── Writing ──

pub const WriteError = error{ OutOfMemory, DefinitionTooLarge };

/// The caller owns the record. `table.name` is not in it.
pub fn write(gpa: Allocator, table: *const TableInfo) WriteError![]u8 {
    var buffer: Writer.Allocating = .init(gpa);
    errdefer buffer.deinit();
    writeTable(&buffer.writer, table) catch |err| return switch (err) {
        // An Allocating writer can only fail for lack of memory.
        error.WriteFailed => error.OutOfMemory,
        error.DefinitionTooLarge => error.DefinitionTooLarge,
    };
    return buffer.toOwnedSlice();
}

/// The length of a text or a list, for which the entries of the catalog have 16 bits.
pub fn count16(count: usize) error{DefinitionTooLarge}!u16 {
    return std.math.cast(u16, count) orelse error.DefinitionTooLarge;
}

const PartError = Writer.Error || error{DefinitionTooLarge};

fn writeTable(out: *Writer, table: *const TableInfo) PartError!void {
    try out.writeInt(u32, table.data_root_page_id, .little);
    try writeCount(out, table.columns.len);
    for (table.columns) |*column| {
        try writeText(out, column.name);
        try out.writeByte(typeByte(column));
        try out.writeByte(@bitCast(column.flags));
    }
    try writeCount(out, table.constraints.len);
    for (table.constraints) |constraint| switch (constraint.rule) {
        inline .primary_key, .unique, .exclusion => |names, tag| {
            try out.writeByte(@backingInt(@field(ConstraintTag, @tagName(tag))));
            try writeNames(out, names);
        },
        .check => |sql| {
            try out.writeByte(@backingInt(ConstraintTag.check));
            try writeText(out, sql);
        },
        .foreign_key => |*key| {
            try out.writeByte(@backingInt(ConstraintTag.foreign_key));
            try writeNames(out, key.columns);
            try writeText(out, key.parent);
            try writeNames(out, key.parent_columns);
            const has_columns = key.cleared_columns.len > 0;
            const marks = (if (has_columns) cleared_mark else 0) |
                (if (key.is_full) full_mark else 0);
            try out.writeByte(@backingInt(key.on_delete) | marks);
            try out.writeByte(@backingInt(key.on_update));
            if (has_columns) try writeNames(out, key.cleared_columns);
        },
    };
    try out.writeInt(u16, versioned_mark, .little);
    const has_partitions = table.isPartitioned() or table.isPartition();
    try out.writeByte(if (table.isView())
        version_of_view
    else if (has_partitions)
        version_of_partitions
    else
        version_now);
    try writeCount(out, table.indexes.len + table.idle_indexes.len);
    for (table.indexLists()) |indexes| for (indexes) |*index| try writeIndex(out, index);
    try writeNames(out, table.children);
    try writeCount(out, table.constraints.len);
    for (table.constraints) |constraint| try writeText(out, constraint.name);
    for (table.constraints) |constraint| try out.writeByte(@bitCast(constraint.flags));
    if (table.is_filled) |is_filled| try out.writeByte(@intFromBool(is_filled));
    if (has_partitions) try writePartitioning(out, table);
}

fn writePartitioning(out: *Writer, table: *const TableInfo) PartError!void {
    if (table.partitioning) |*partitioning| {
        try out.writeByte(@backingInt(partitioning.strategy));
        var key = partitioning.key;
        key.index_name = ""; // It has the name of the table, see `read`.
        try writeIndex(out, &key);
    } else try out.writeByte(0);
    try writeText(out, table.parent);
    for (table.indexLists()) |indexes| {
        for (indexes) |*index| try writeText(out, index.parent);
    }
}

/// The bytes for the types that are a `ColumnType` and something more. The others are the number of
/// their `ColumnType`.
const TypeByte = enum(u8) { integer = 0x13, smallint = 0x14, character = 0x15, record = 0x1A };

comptime {
    for (@typeInfo(TypeByte).@"enum".field_values) |byte| {
        const other = std.enums.fromInt(ColumnType, byte) orelse continue;
        std.debug.assert(other == .record); // It has a byte of its own.
    }
}

fn typeByte(column: *const ColumnInfo) u8 {
    if (column.column_type == .integer) switch (column.modifier.precision) {
        2 => return @backingInt(TypeByte.smallint),
        4 => return @backingInt(TypeByte.integer),
        // As all of them were until Silica 2.0. The catalog has another entry for the others.
        else => {},
    };
    const is_text = column.column_type == .text;
    if (is_text and column.modifier.precision == TypeModifier.character) {
        return @backingInt(TypeByte.character);
    }
    if (column.column_type == .record) return @backingInt(TypeByte.record);
    return @backingInt(column.column_type);
}

/// What a record says about the values that can be in an index twice. It was a `bool` once.
const Unique = packed struct(u8) {
    is: bool,
    are_nulls_equal: bool,
    _: u6 = 0,
};

fn writeIndex(out: *Writer, index: *const IndexInfo) PartError!void {
    try writeText(out, index.index_name);
    try writeText(out, index.column_name);
    try out.writeInt(u16, index.column_index, .little);
    try writeCount(out, index.other_columns.len);
    for (index.other_columns) |place| try out.writeInt(u16, place, .little);
    try out.writeInt(u32, index.root_page_id, .little);
    const unique: Unique = .{ .is = index.is_unique, .are_nulls_equal = index.are_nulls_equal };
    try out.writeByte(@bitCast(unique));
    try out.writeByte(@backingInt(index.index_type));
    try out.writeByte(@backingInt(index.state));
    try writeNames(out, index.included_columns);
    try out.writeByte(@backingInt(index.gin_opclass));
    try writeNames(out, index.expressions);
    try writeText(out, index.condition);
    try writeCount(out, index.orders.len);
    for (index.orders) |order| try out.writeByte(@bitCast(order));
    try writeNames(out, index.classes);
}

fn writeCount(out: *Writer, count: usize) PartError!void {
    try out.writeInt(u16, try count16(count), .little);
}

fn writeText(out: *Writer, text: []const u8) PartError!void {
    try writeCount(out, text.len);
    try out.writeAll(text);
}

fn writeNames(out: *Writer, names: []const []const u8) PartError!void {
    try writeCount(out, names.len);
    for (names) |name| try writeText(out, name);
}

// ── Reading ──

/// The columns have only what the record says about them. The catalog keeps the rest beside it.
pub fn read(gpa: Allocator, name: []const u8, data: []const u8) ReadError!TableInfo {
    var record: Record = .{ .gpa = gpa, .in = .fixed(data) };
    errdefer record.free();
    readParts(&record, name) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidSchemaData,
    };
    const root_page_id = record.root_page_id;
    const own_name = try gpa.dupe(u8, name);
    errdefer gpa.free(own_name);
    const columns = try record.columns.toOwnedSlice(gpa);
    errdefer {
        for (columns) |column| gpa.free(column.name);
        gpa.free(columns);
    }
    const constraints = try record.constraints.toOwnedSlice(gpa);
    errdefer {
        for (constraints) |*constraint| constraint.deinit(gpa);
        gpa.free(constraints);
    }
    const children = record.children;
    record.children = &.{};
    errdefer record.freeNames(children);
    // No index can have the name.
    if (record.partitioning) |*own| own.key.index_name = try gpa.dupe(u8, name);
    const partitioning = record.partitioning;
    record.partitioning = null;
    errdefer if (partitioning) |*own| own.deinit(gpa);
    const parent = record.parent;
    record.parent = "";
    errdefer gpa.free(parent);
    const idle_indexes = try record.takeIdleIndexes();
    errdefer {
        for (idle_indexes) |*index| index.deinit(gpa);
        gpa.free(idle_indexes);
    }
    return .{
        .name = own_name,
        .columns = columns,
        .constraints = constraints,
        .data_root_page_id = root_page_id,
        .indexes = try record.indexes.toOwnedSlice(gpa),
        .idle_indexes = idle_indexes,
        .children = children,
        .is_filled = record.is_filled,
        .partitioning = partitioning,
        .parent = parent,
    };
}

fn readParts(record: *Record, table_name: []const u8) !void {
    try record.readParts();
    if (record.version < 3) try record.nameConstraints(table_name);
}

const Record = struct {
    gpa: Allocator,
    in: Reader,
    /// Zero for a record without one.
    version: u8 = 0,
    root_page_id: u32 = 0,
    columns: std.ArrayList(ColumnInfo) = .empty,
    constraints: std.ArrayList(Constraint) = .empty,
    indexes: std.ArrayList(IndexInfo) = .empty,
    children: []const []const u8 = &.{},
    is_filled: ?bool = null,
    partitioning: ?Partitioning = null,
    parent: []const u8 = "",

    const Error = ReadError || Reader.Error;

    fn free(self: *Record) void {
        for (self.columns.items) |column| self.gpa.free(column.name);
        self.columns.deinit(self.gpa);
        for (self.constraints.items) |*constraint| constraint.deinit(self.gpa);
        self.constraints.deinit(self.gpa);
        for (self.indexes.items) |*index| index.deinit(self.gpa);
        self.indexes.deinit(self.gpa);
        self.freeNames(self.children);
        if (self.partitioning) |*partitioning| partitioning.deinit(self.gpa);
        self.gpa.free(self.parent);
    }

    fn freeNames(self: *Record, list: []const []const u8) void {
        for (list) |name| self.gpa.free(name);
        self.gpa.free(list);
    }

    fn readParts(self: *Record) Error!void {
        self.root_page_id = try self.in.takeInt(u32, .little);
        for (0..try self.count()) |_| {
            const column = try self.columns.addOne(self.gpa);
            errdefer _ = self.columns.pop();
            column.* = .{
                .name = try self.text(),
                .column_type = .untyped,
                .flags = .{},
            };
            errdefer self.gpa.free(column.name);
            try self.takeType(column);
            column.flags = @bitCast(try self.in.takeByte());
        }
        for (0..try self.count()) |_| {
            try self.constraints.ensureUnusedCapacity(self.gpa, 1);
            self.constraints.appendAssumeCapacity(.{
                .rule = switch (try self.takeEnum(ConstraintTag)) {
                    .primary_key => .{ .primary_key = try self.names() },
                    .unique => .{ .unique = try self.names() },
                    .check => .{ .check = try self.text() },
                    .foreign_key => .{ .foreign_key = try self.foreignKey() },
                    .exclusion => .{ .exclusion = try self.names() },
                },
            });
        }
        // The first records had no indexes.
        if (self.in.end == self.in.seek) return;
        try self.readIndexes();
        if (self.in.end != self.in.seek) return error.InvalidSchemaData;
    }

    fn readIndexes(self: *Record) Error!void {
        const first = try self.count();
        if (first != versioned_mark) {
            if (first == 0) return;
            const format: OldFormat = try .detect(self.in.buffered(), first);
            for (0..first) |_| try self.readIndex(format);
            return;
        }
        self.version = try self.in.takeByte();
        if (self.version == 0 or self.version > version_of_partitions) {
            return error.InvalidSchemaData;
        }
        for (0..try self.count()) |_| try self.readIndex(null);
        if (self.version > 1) self.children = try self.names();
        if (self.version > 2) {
            if (try self.count() != self.constraints.items.len) return error.InvalidSchemaData;
            for (self.constraints.items) |*constraint| constraint.name = try self.text();
        }
        if (self.version > 3) {
            for (self.constraints.items) |*constraint| {
                constraint.flags = @bitCast(try self.in.takeByte());
                if (constraint.flags._ != 0) return error.InvalidSchemaData;
            }
        }
        if (self.version == version_of_view) self.is_filled = switch (try self.in.takeByte()) {
            0 => false,
            1 => true,
            else => return error.InvalidSchemaData,
        };
        if (self.version == version_of_partitions) try self.readPartitioning();
        var has_idle = false;
        for (self.indexes.items) |*index| {
            if (index.index_type.hasEntries()) {
                if (has_idle) return error.InvalidSchemaData;
            } else has_idle = true;
        }
    }

    /// The record has them behind the others.
    fn takeIdleIndexes(self: *Record) Allocator.Error![]const IndexInfo {
        const indexes = &self.indexes;
        const first = for (indexes.items, 0..) |*index, i| {
            if (!index.index_type.hasEntries()) break i;
        } else return &.{};
        const idle = try self.gpa.dupe(IndexInfo, indexes.items[first..]);
        indexes.shrinkRetainingCapacity(first);
        return idle;
    }

    fn readPartitioning(self: *Record) Error!void {
        const strategy = try self.in.takeByte();
        if (strategy != 0) {
            const known = std.enums.fromInt(ast.PartitionStrategy, strategy) orelse
                return error.InvalidSchemaData;
            self.partitioning = .{ .strategy = known, .key = try self.takeIndex(null) };
        }
        self.parent = try self.text();
        for (self.indexes.items) |*index| index.parent = try self.text();
    }

    /// The constraints as they are since version 3: also those behind a column, all with a name,
    /// and no two keys for the same columns. The index of a key gets its name.
    fn nameConstraints(self: *Record, table_name: []const u8) !void {
        var arena_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const columns = self.columns.items;
        var list: constraint_mod.List = .{ .arena = arena };
        for (columns) |*column| {
            const own = try arena.dupe([]const u8, &.{column.name});
            if (column.flags.old_primary_key) try list.addOld(.{ .primary_key = own });
            if (column.flags.old_unique) try list.addOld(.{ .unique = own });
            column.flags.old_primary_key = false;
            column.flags.old_unique = false;
        }
        for (self.constraints.items) |*old| try list.addOld(old.rule);

        var named: TableInfo = .{ .name = table_name, .columns = columns, .constraints = &.{} };
        named.indexes = self.indexes.items;
        try constraint_mod.giveNames(arena, null, &named, list.items.items);
        for (list.items.items) |*constraint| {
            const key = try constraint_mod.indexOf(arena, &named, constraint) orelse continue;
            for (self.indexes.items) |*index| {
                if (index.index_name.len > 0 or !index.hasSameColumns(&key)) continue;
                index.index_name = try self.gpa.dupe(u8, key.index_name);
                index.is_unique = true; // v1.0.x did not say so for a PRIMARY KEY.
                break;
            }
        }
        try self.replaceConstraints(list.items.items);
    }

    fn replaceConstraints(self: *Record, new: []const Constraint) Allocator.Error!void {
        var copies: std.ArrayList(Constraint) = .empty;
        errdefer {
            for (copies.items) |*constraint| constraint.deinit(self.gpa);
            copies.deinit(self.gpa);
        }
        try copies.ensureTotalCapacity(self.gpa, new.len);
        for (new) |*constraint| copies.appendAssumeCapacity(try constraint.dupe(self.gpa));
        for (self.constraints.items) |*constraint| constraint.deinit(self.gpa);
        self.constraints.deinit(self.gpa);
        self.constraints = copies;
    }

    fn foreignKey(self: *Record) Error!catalog.ForeignKey {
        const columns = try self.names();
        errdefer self.freeNames(columns);
        const parent = try self.text();
        errdefer self.gpa.free(parent);
        const parent_columns = try self.names();
        errdefer self.freeNames(parent_columns);
        const action = try self.in.takeByte();
        const number = action & ~(cleared_mark | full_mark);
        const on_delete = std.enums.fromInt(ast.ForeignKeyAction, number) orelse
            return error.InvalidSchemaData;
        const on_update = try self.takeEnum(ast.ForeignKeyAction);
        return .{
            .columns = columns,
            .parent = parent,
            .parent_columns = parent_columns,
            .is_full = action & full_mark != 0,
            .on_delete = on_delete,
            .on_update = on_update,
            .cleared_columns = if (action & cleared_mark != 0) try self.names() else &.{},
        };
    }

    /// `old` is null for a record of today.
    fn readIndex(self: *Record, old: ?OldFormat) Error!void {
        try self.indexes.ensureUnusedCapacity(self.gpa, 1);
        self.indexes.appendAssumeCapacity(try self.takeIndex(old));
    }

    fn takeIndex(self: *Record, old: ?OldFormat) Error!IndexInfo {
        var index: IndexInfo = .{ .column_name = "", .column_index = 0, .root_page_id = 0 };
        errdefer index.deinit(self.gpa);
        index.index_name = try self.text();
        index.column_name = try self.text();
        index.column_index = try self.in.takeInt(u16, .little);
        if (old == null) index.other_columns = try self.places();
        index.root_page_id = try self.in.takeInt(u32, .little);
        const format = old orelse .composite_key;
        if (format.has(.index_type)) {
            const unique: Unique = @bitCast(try self.in.takeByte());
            if (unique._ != 0) return error.InvalidSchemaData;
            index.is_unique = unique.is;
            index.are_nulls_equal = unique.are_nulls_equal;
            index.index_type = try self.takeEnum(IndexType);
        }
        if (format.has(.state)) index.state = try self.takeEnum(IndexState);
        if (format.has(.included_columns)) index.included_columns = try self.names();
        if (format.has(.gin_opclass)) index.gin_opclass = try self.takeEnum(GinOpClass);
        if (old != null and format.has(.covering_storage)) _ = try self.in.takeByte();
        if (old != null and format.has(.composite_key)) _ = try self.in.takeByte();
        if (old == null and self.version > 4) try self.readIndexRules(&index);
        return index;
    }

    fn readIndexRules(self: *Record, index: *IndexInfo) Error!void {
        index.expressions = try self.names();
        index.condition = try self.text();
        const orders = try self.gpa.alloc(IndexInfo.Order, try self.count());
        index.orders = orders;
        for (orders) |*order| {
            order.* = @bitCast(try self.in.takeByte());
            if (order._ != 0) return error.InvalidSchemaData;
        }
        index.classes = try self.names();
        var expression_count: usize = 0;
        for (0..index.columnCount()) |i| {
            const is_expression = index.placeAt(i) == IndexInfo.expression_place;
            expression_count += @intFromBool(is_expression);
        }
        if (expression_count != index.expressions.len) return error.InvalidSchemaData;
    }

    fn count(self: *Record) Error!u16 {
        return self.in.takeInt(u16, .little);
    }

    fn takeType(self: *Record, column: *ColumnInfo) Error!void {
        const byte = try self.in.takeByte();
        if (std.enums.fromInt(TypeByte, byte)) |found| {
            column.column_type = switch (found) {
                .integer, .smallint => .integer,
                .character => .text,
                .record => .record,
            };
            column.modifier.precision = switch (found) {
                .integer => 4,
                .smallint => 2,
                .character => TypeModifier.character,
                .record => 0,
            };
        } else {
            column.column_type = std.enums.fromInt(ColumnType, byte) orelse
                return error.InvalidSchemaData;
        }
    }

    fn takeEnum(self: *Record, comptime Enum: type) Error!Enum {
        return std.enums.fromInt(Enum, try self.in.takeByte()) orelse error.InvalidSchemaData;
    }

    fn text(self: *Record) Error![]const u8 {
        return self.gpa.dupe(u8, try self.in.take(try self.count()));
    }

    fn names(self: *Record) Error![]const []const u8 {
        var list: std.ArrayList([]const u8) = .empty;
        errdefer {
            for (list.items) |name| self.gpa.free(name);
            list.deinit(self.gpa);
        }
        for (0..try self.count()) |_| {
            try list.ensureUnusedCapacity(self.gpa, 1);
            list.appendAssumeCapacity(try self.text());
        }
        return list.toOwnedSlice(self.gpa);
    }

    fn places(self: *Record) Error![]const u16 {
        const list = try self.gpa.alloc(u16, try self.count());
        errdefer self.gpa.free(list);
        for (list) |*place| place.* = try self.in.takeInt(u16, .little);
        return list;
    }
};

/// What an index in an old record ends with. Each version of the format has added something to its
/// end, and the record does not say which one wrote it. v1.0.x ends with the included columns.
const OldFormat = enum(u8) {
    root_page,
    index_type,
    state,
    included_columns,
    gin_opclass,
    covering_storage,
    composite_key,

    fn has(self: OldFormat, part: OldFormat) bool {
        return @backingInt(self) >= @backingInt(part);
    }

    /// Find the format in which `count` indexes fill `data` exactly.
    fn detect(data: []const u8, count: usize) error{InvalidSchemaData}!OldFormat {
        var formats = std.mem.reverseIterator(std.enums.values(OldFormat));
        while (formats.next()) |format| {
            var reader: Reader = .fixed(data);
            for (0..count) |_| {
                format.skipIndex(&reader) catch break;
            } else if (reader.seek == data.len) return format;
        }
        return error.InvalidSchemaData;
    }

    fn skipIndex(self: OldFormat, reader: *Reader) !void {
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

    fn skipText(reader: *Reader) !void {
        _ = try reader.take(try reader.takeInt(u16, .little));
    }

    fn skipEnum(comptime Enum: type, reader: *Reader) !void {
        _ = std.enums.fromInt(Enum, try reader.takeByte()) orelse return error.InvalidSchemaData;
    }
};
