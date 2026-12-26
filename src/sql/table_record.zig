//! The record of a table in the catalog: its columns, its constraints and its indexes.
//!
//! Numbers are little-endian, and a text has its length (u16) before it.
//!
//!   root page of the rows: u32
//!   count: u16, columns: name, type: u8, flags: u8
//!   count: u16, constraints: tag: u8, and what the tag asks for
//!   0xffff: u16, version: u8, count: u16, indexes
//!   count: u16, names of the tables with a foreign key to this one: from version 2 on
//!
//! Older records have the count of the indexes at once, and indexes of one column.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Reader = std.Io.Reader;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const ColumnType = catalog.ColumnType;
const GinOpClass = catalog.GinOpClass;
const IndexInfo = catalog.IndexInfo;
const IndexState = catalog.IndexState;
const IndexType = catalog.IndexType;
const TableConstraintInfo = catalog.TableConstraintInfo;
const TableInfo = catalog.TableInfo;

const versioned_mark = 0xffff;
const version_now = 2;

const ConstraintTag = enum(u8) { primary_key = 1, unique = 2, check = 3, foreign_key = 4 };

pub const ReadError = error{ OutOfMemory, InvalidSchemaData };

// ── Writing ──

/// The caller owns the record. `table.name` is not in it.
pub fn write(gpa: Allocator, table: *const TableInfo) Allocator.Error![]u8 {
    var buffer: Writer.Allocating = .init(gpa);
    errdefer buffer.deinit();
    // An Allocating writer can only fail for lack of memory.
    writeTable(&buffer.writer, table) catch return error.OutOfMemory;
    return buffer.toOwnedSlice();
}

fn writeTable(out: *Writer, table: *const TableInfo) Writer.Error!void {
    try out.writeInt(u32, table.data_root_page_id, .little);
    try writeCount(out, table.columns.len);
    for (table.columns) |*column| {
        try writeText(out, column.name);
        try out.writeByte(@backingInt(column.column_type));
        try out.writeByte(@bitCast(column.flags));
    }
    try writeCount(out, table.table_constraints.len);
    for (table.table_constraints) |constraint| switch (constraint) {
        inline .primary_key, .unique => |names, tag| {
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
            try out.writeByte(@backingInt(key.on_delete));
            try out.writeByte(@backingInt(key.on_update));
        },
    };
    try out.writeInt(u16, versioned_mark, .little);
    try out.writeByte(version_now);
    try writeCount(out, table.indexes.len);
    for (table.indexes) |*index| try writeIndex(out, index);
    try writeNames(out, table.children);
}

fn writeIndex(out: *Writer, index: *const IndexInfo) Writer.Error!void {
    try writeText(out, index.index_name);
    try writeText(out, index.column_name);
    try out.writeInt(u16, index.column_index, .little);
    try writeCount(out, index.other_columns.len);
    for (index.other_columns) |place| try out.writeInt(u16, place, .little);
    try out.writeInt(u32, index.root_page_id, .little);
    try out.writeByte(@intFromBool(index.is_unique));
    try out.writeByte(@backingInt(index.index_type));
    try out.writeByte(@backingInt(index.state));
    try writeNames(out, index.included_columns);
    try out.writeByte(@backingInt(index.gin_opclass));
}

fn writeCount(out: *Writer, count: usize) Writer.Error!void {
    try out.writeInt(u16, @intCast(count), .little);
}

fn writeText(out: *Writer, text: []const u8) Writer.Error!void {
    try writeCount(out, text.len);
    try out.writeAll(text);
}

fn writeNames(out: *Writer, names: []const []const u8) Writer.Error!void {
    try writeCount(out, names.len);
    for (names) |name| try writeText(out, name);
}

// ── Reading ──

/// The columns have only what the record says about them. The catalog keeps the rest beside it.
pub fn read(gpa: Allocator, name: []const u8, data: []const u8) ReadError!TableInfo {
    var record: Record = .{ .gpa = gpa, .in = .fixed(data) };
    errdefer record.free();
    record.readParts() catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidSchemaData, error.EndOfStream, error.ReadFailed => error.InvalidSchemaData,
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
    return .{
        .name = own_name,
        .columns = columns,
        .table_constraints = constraints,
        .data_root_page_id = root_page_id,
        .indexes = try record.indexes.toOwnedSlice(gpa),
        .children = children,
    };
}

const Record = struct {
    gpa: Allocator,
    in: Reader,
    root_page_id: u32 = 0,
    columns: std.ArrayList(ColumnInfo) = .empty,
    constraints: std.ArrayList(TableConstraintInfo) = .empty,
    indexes: std.ArrayList(IndexInfo) = .empty,
    children: []const []const u8 = &.{},

    const Error = ReadError || Reader.Error;

    fn free(self: *Record) void {
        for (self.columns.items) |column| self.gpa.free(column.name);
        self.columns.deinit(self.gpa);
        for (self.constraints.items) |*constraint| constraint.deinit(self.gpa);
        self.constraints.deinit(self.gpa);
        for (self.indexes.items) |*index| index.deinit(self.gpa);
        self.indexes.deinit(self.gpa);
        self.freeNames(self.children);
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
            column.column_type = try self.takeEnum(ColumnType);
            column.flags = @bitCast(try self.in.takeByte());
        }
        for (0..try self.count()) |_| {
            try self.constraints.ensureUnusedCapacity(self.gpa, 1);
            self.constraints.appendAssumeCapacity(switch (try self.takeEnum(ConstraintTag)) {
                .primary_key => .{ .primary_key = try self.names() },
                .unique => .{ .unique = try self.names() },
                .check => .{ .check = try self.text() },
                .foreign_key => .{ .foreign_key = try self.foreignKey() },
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
        const version = try self.in.takeByte();
        if (version == 0 or version > version_now) return error.InvalidSchemaData;
        for (0..try self.count()) |_| try self.readIndex(null);
        if (version > 1) self.children = try self.names();
    }

    fn foreignKey(self: *Record) Error!catalog.ForeignKey {
        const columns = try self.names();
        errdefer self.freeNames(columns);
        const parent = try self.text();
        errdefer self.gpa.free(parent);
        const parent_columns = try self.names();
        errdefer self.freeNames(parent_columns);
        return .{
            .columns = columns,
            .parent = parent,
            .parent_columns = parent_columns,
            .on_delete = try self.takeEnum(ast.ForeignKeyAction),
            .on_update = try self.takeEnum(ast.ForeignKeyAction),
        };
    }

    /// `old` is null for a record of today.
    fn readIndex(self: *Record, old: ?OldFormat) Error!void {
        try self.indexes.ensureUnusedCapacity(self.gpa, 1);
        var index: IndexInfo = .{ .column_name = "", .column_index = 0, .root_page_id = 0 };
        errdefer index.deinit(self.gpa);
        index.index_name = try self.text();
        index.column_name = try self.text();
        index.column_index = try self.in.takeInt(u16, .little);
        if (old == null) index.other_columns = try self.places();
        index.root_page_id = try self.in.takeInt(u32, .little);
        const format = old orelse .composite_key;
        if (format.has(.index_type)) {
            index.is_unique = try self.in.takeByte() != 0;
            index.index_type = try self.takeEnum(IndexType);
        }
        if (format.has(.state)) index.state = try self.takeEnum(IndexState);
        if (format.has(.included_columns)) index.included_columns = try self.names();
        if (format.has(.gin_opclass)) index.gin_opclass = try self.takeEnum(GinOpClass);
        if (old != null and format.has(.covering_storage)) _ = try self.in.takeByte();
        if (old != null and format.has(.composite_key)) _ = try self.in.takeByte();
        self.indexes.appendAssumeCapacity(index);
    }

    fn count(self: *Record) Error!u16 {
        return self.in.takeInt(u16, .little);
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
