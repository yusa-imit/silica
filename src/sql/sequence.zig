//! Sequences: each gives one number after the other, and none twice.
//!
//! CREATE SEQUENCE makes one. A column that numbers its rows, which is a SERIAL, an AUTOINCREMENT
//! or an identity column, has one too. It goes with the column.
//!
//! Only one transaction changes something at a time, so a number that it takes is a change as any
//! other. But a number stays taken if the statement fails or the transaction is taken back. A
//! statement that failed because a row has its number already would get the same one again.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Reader = std.Io.Reader;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const access = @import("access.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog_mod = @import("catalog.zig");
const Catalog = catalog_mod.Catalog;
const ColumnInfo = catalog_mod.ColumnInfo;
const constraint_mod = @import("constraint.zig");
const default_privilege = @import("default_privilege.zig");
const enum_type = @import("enum_type.zig");
const grant = @import("grant.zig");
const ownership = @import("ownership.zig");
const privilege = @import("privilege.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const foreign_key = @import("foreign_key.zig");
const index_names = @import("index_names.zig");
const inside = @import("inside.zig");
const notice = @import("notice.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const Options = ast.SequenceOptions;
const Owner = ast.SequenceOwner;
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const sequence_text = @import("sequence_text.zig");
const Session = @import("sequence_session.zig").Session;
const TableInfo = catalog_mod.TableInfo;
const view_text = @import("view_text.zig");

/// What the catalog has under the name of a sequence.
pub const Sequence = struct {
    /// Stays when the name changes, and no other sequence ever has it.
    id: u64,
    type: ast.SequenceType = .bigint,
    increment: i64 = 1,
    min: i64 = 1,
    max: i64 = std.math.maxInt(i64),
    start: i64 = 1,
    cycles: bool = false,
    /// The last number that it gave, or the first one that it will give.
    last: i64 = 1,
    is_called: bool = false,
    /// It goes when this column goes.
    owner: ?Owner = null,

    const version_now = 1;
    const Flags = packed struct(u8) { cycles: bool, is_called: bool, has_owner: bool, _: u5 = 0 };

    pub fn write(self: *const Sequence, gpa: Allocator) Allocator.Error![]u8 {
        var buffer: Writer.Allocating = .init(gpa);
        errdefer buffer.deinit();
        // An Allocating writer can only fail for lack of memory.
        self.writeTo(&buffer.writer) catch return error.OutOfMemory;
        return buffer.toOwnedSlice();
    }

    fn writeTo(self: *const Sequence, out: *Writer) Writer.Error!void {
        const flags: Flags = .{
            .cycles = self.cycles,
            .is_called = self.is_called,
            .has_owner = self.owner != null,
        };
        try out.writeAll(&.{ version_now, @backingInt(self.type), @bitCast(flags) });
        try out.writeInt(u64, self.id, .little);
        for ([_]i64{ self.increment, self.min, self.max, self.start, self.last }) |number| {
            try out.writeInt(i64, number, .little);
        }
        const owner = self.owner orelse return;
        for ([_][]const u8{ owner.table, owner.column }) |name| {
            try out.writeInt(u16, @intCast(name.len), .little);
            try out.writeAll(name);
        }
    }

    /// The names of the owner are parts of `data`.
    pub fn read(data: []const u8) error{InvalidSchemaData}!Sequence {
        var in: Reader = .fixed(data);
        return readFrom(&in) catch error.InvalidSchemaData;
    }

    fn readFrom(in: *Reader) !Sequence {
        const start = try in.takeArray(3);
        if (start[0] != version_now) return error.InvalidSchemaData;
        const flags: Flags = @bitCast(start[2]);
        var self: Sequence = .{
            .id = try in.takeInt(u64, .little),
            .type = std.enums.fromInt(ast.SequenceType, start[1]) orelse
                return error.InvalidSchemaData,
            .cycles = flags.cycles,
            .is_called = flags.is_called,
        };
        const numbers = [_]*i64{ &self.increment, &self.min, &self.max, &self.start, &self.last };
        for (numbers) |number| number.* = try in.takeInt(i64, .little);
        if (flags.has_owner) {
            const table = try in.take(try in.takeInt(u16, .little));
            self.owner = .{ .table = table, .column = try in.take(try in.takeInt(u16, .little)) };
        }
        return self;
    }

    /// The number that comes next. Null if there is none.
    pub fn next(self: *const Sequence) ?i64 {
        if (!self.is_called) return self.last;
        const sum, const has_overflow = @addWithOverflow(self.last, self.increment);
        const goes_up = self.increment > 0;
        if (has_overflow == 0 and sum <= self.max and sum >= self.min) return sum;
        if (!self.cycles) return null;
        return if (goes_up) self.min else self.max;
    }

    /// Whether `number` comes after the last one that the sequence gave.
    fn isAhead(self: *const Sequence, number: i64) bool {
        if (number < self.min or number > self.max) return false;
        if (!self.is_called and number == self.last) return true;
        return if (self.increment > 0) number > self.last else number < self.last;
    }
};

pub const Function = enum { nextval, currval, lastval, setval, pg_get_serial_sequence };

// ── The names of sequences ──

/// A sequence with its name. The names of its owner are parts of `data`.
const Found = struct { name: []const u8, sequence: Sequence, data: []const u8 };

fn find(db: *Database, gpa: Allocator, name: []const u8) EngineError!?Found {
    const data = db.catalog.getEntry(gpa, .sequence, name) catch |err|
        return Database.catalogError(err);
    const own = data orelse return findOld(db, gpa, name);
    const sequence = Sequence.read(own) catch |err| return Database.catalogError(err);
    return .{ .name = name, .sequence = sequence, .data = own };
}

fn store(db: *Database, name: []const u8, sequence: *const Sequence) EngineError!void {
    const data = try sequence.write(db.allocator);
    defer db.allocator.free(data);
    db.catalog.setEntry(.sequence, name, data) catch |err| return Database.catalogError(err);
}

fn remove(db: *Database, name: []const u8, sequence: *const Sequence) EngineError!void {
    db.catalog.removeEntry(.sequence, name) catch |err| return Database.catalogError(err);
    db.catalog.setComment(name, "", "") catch |err| return Database.catalogError(err);
    db.catalog.movePrivilegesOf(name, null) catch |err| return Database.catalogError(err);
    db.sequences.forget(sequence.id);
}

/// All sequences that have a name of their own, in the order of these.
pub fn list(db: *Database, arena: Allocator) EngineError![]const Found {
    const entries = db.catalog.listEntries(arena, .sequence) catch |err|
        return Database.catalogError(err);
    const all = try arena.alloc(Found, entries.len);
    for (all, entries) |*found, entry| {
        const sequence = Sequence.read(entry.value) catch |err| return Database.catalogError(err);
        found.* = .{ .name = entry.name, .sequence = sequence, .data = entry.value };
    }
    return all;
}

/// Until Silica 2.0, the counter of a column had no name. It gets one when somebody needs it. This
/// finds the column by the name that it would get.
fn findOld(db: *Database, gpa: Allocator, name: []const u8) EngineError!?Found {
    if (!std.mem.endsWith(u8, name, "_seq")) return null;
    const can_be = index_names.hasUnnamedNumbers(&db.catalog, gpa) catch |err|
        return Database.catalogError(err);
    if (!can_be or try constraint_mod.isTableOrIndex(db, name)) return null;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const tables = db.catalog.listTables(arena.allocator()) catch |err|
        return Database.catalogError(err);
    for (tables) |table_name| {
        if (std.mem.eql(u8, table_name, db.sequences.new_table)) continue;
        const table = db.catalog.getTable(table_name) catch continue; // Damaged.
        defer table.deinit(db.allocator);
        for (table.columns) |*column| {
            if (!column.flags.autoincrement or column.numbering.sequence.len > 0) continue;
            const made = try madeName(arena.allocator(), table.name, column.name, 0);
            if (!std.mem.eql(u8, made, name)) continue;
            const sequence = try ofOldColumn(db, table.name, column.name);
            const data = try sequence.write(gpa);
            errdefer gpa.free(data);
            const own = Sequence.read(data) catch unreachable; // SAFETY: It is from `write`.
            if (db.pages.is_writing) try giveName(db, &table, column, name, &own);
            return .{ .name = name, .sequence = own, .data = data };
        }
    }
    return null;
}

/// Whether it is the name that the numbers of a column get when somebody asks for them. Until then
/// a column of an earlier version has them without a name. As `peek`, but it needs no statement.
pub fn isOfOldColumn(catalog: *Catalog, gpa: Allocator, name: []const u8) !bool {
    if (!std.mem.endsWith(u8, std.mem.trimEnd(u8, name, "0123456789"), "_seq")) return false;
    if (!try index_names.hasUnnamedNumbers(catalog, gpa)) return false;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (try catalog.listTables(arena)) |table_name| {
        const table = catalog.getTable(table_name) catch continue; // Damaged.
        defer table.deinit(catalog.allocator);
        for (table.columns) |*column| {
            if (!column.flags.autoincrement or column.numbering.sequence.len > 0) continue;
            var number: usize = 0;
            while (true) : (number += 1) {
                const made = try madeName(arena, table.name, column.name, number);
                if (std.mem.eql(u8, made, name)) return true;
                if (!try isTaken(catalog, arena, made)) break;
            }
        }
    }
    return false;
}

fn isTaken(catalog: *Catalog, arena: Allocator, name: []const u8) !bool {
    if (try catalog.hasEntry(.sequence, name)) return true;
    if (try catalog.tableExists(name) or try catalog.viewExists(name)) return true;
    return try index_names.tableOf(catalog, arena, name) != null;
}

/// The names in it are `table` and `column`. It has the same ID each time, because a rollback can
/// take the name back that it gets.
fn ofOldColumn(db: *Database, table: []const u8, column: []const u8) EngineError!Sequence {
    const last = db.catalog.oldCounter(table, column) catch |err| return Database.catalogError(err);
    var id: std.hash.Wyhash = .init(0);
    for ([_][]const u8{ table, column }) |name| {
        id.update(std.mem.asBytes(&name.len));
        id.update(name);
    }
    var sequence: Sequence = .{
        .id = id.final(),
        .owner = .{ .table = table, .column = column },
    };
    if (last) |number| {
        if (number >= sequence.min) {
            sequence.last = number;
            sequence.is_called = true;
        }
    }
    return sequence;
}

/// Writes down which sequence a column takes its numbers from, and the sequence.
fn giveName(
    db: *Database,
    table: *const TableInfo,
    column: *const ColumnInfo,
    name: []const u8,
    sequence: *const Sequence,
) EngineError!void {
    try store(db, name, sequence);
    try setNumbering(db, table.name, column.name, .{
        .identity = column.numbering.identity,
        .sequence = name,
    });
}

fn setNumbering(
    db: *Database,
    table: []const u8,
    column: []const u8,
    numbering: catalog_mod.Numbering,
) EngineError!void {
    db.catalog.setNumbering(table, column, numbering) catch |err|
        return Database.catalogError(err);
}

/// The sequence of a column that numbers its rows. If it is one that has no name yet and the
/// statement can write, it gets one.
fn ofColumn(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
) EngineError!Found {
    if (try namedOf(db, gpa, table, column)) |found| return found;
    const found = try peek(db, gpa, table, column);
    if (db.pages.is_writing) try giveName(db, table, column, found.name, &found.sequence);
    return found;
}

/// The name of the sequence that a column takes its numbers from.
pub fn nameOf(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
) EngineError![]const u8 {
    return (try ofColumn(db, gpa, table, column)).name;
}

/// As `ofColumn`, but it changes nothing.
pub fn peek(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
) EngineError!Found {
    if (try namedOf(db, gpa, table, column)) |found| return found;
    const sequence = try ofOldColumn(db, table.name, column.name);
    // `freeName` would take the usual name for the one of this column, and so for one in use.
    const usual = try madeName(gpa, table.name, column.name, 0);
    const other = db.catalog.getEntry(gpa, .sequence, usual) catch |err|
        return Database.catalogError(err);
    const is_free = other == null and !try constraint_mod.isTableOrIndex(db, usual);
    const name = if (is_free) usual else try freeName(db, gpa, table.name, column.name);
    return .{ .name = name, .sequence = sequence, .data = "" };
}

fn namedOf(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
) EngineError!?Found {
    assert(column.flags.autoincrement);
    // The statement that has given the column a name can have read the table before that.
    const numbering = if (column.numbering.sequence.len > 0)
        column.numbering
    else
        db.catalog.getNumbering(gpa, table.name, column.name) catch |err|
            return Database.catalogError(err);
    if (numbering.sequence.len == 0) return null;
    return try find(db, gpa, numbering.sequence) orelse
        Database.catalogError(error.InvalidSchemaData);
}

/// The name that PostgreSQL makes for the sequence of a column, with the schema of the table.
pub fn madeName(
    arena: Allocator,
    table: []const u8,
    column: []const u8,
    number: usize,
) Allocator.Error![]const u8 {
    const own_table = schema.ownName(table);
    const name = try constraint_mod.joinedName(arena, own_table, column, "seq", number);
    return schema.beside(arena, table, name);
}

fn freeName(
    db: *Database,
    arena: Allocator,
    table: []const u8,
    column: []const u8,
) EngineError![]const u8 {
    var number: usize = 0;
    while (true) : (number += 1) {
        const name = try madeName(arena, table, column, number);
        if (db.sequences.isReserved(name)) continue;
        if (!try constraint_mod.isRelation(db, name)) return name;
    }
}

/// Whether there is a sequence with the name. Tables, views and indexes cannot have it too.
pub fn exists(db: *Database, name: []const u8) EngineError!bool {
    const found = try find(db, db.allocator, name) orelse return false;
    db.allocator.free(found.data);
    return true;
}

fn newId(db: *Database) u64 {
    return (std.Random.IoSource{ .io = db.io }).interface().int(u64);
}

/// There is none with the name.
fn noSequence(db: *Database, name: []const u8) EngineError {
    if (try constraint_mod.isRelation(db, name)) {
        const own = schema.ownName(name);
        return db.refuse("42809", name, "\"{s}\" is not a sequence", .{own});
    }
    return db.noTable(name);
}

// ── Options ──

/// What a sequence is like if nobody says more than the type and the increment.
pub fn plain(sequence_type: ast.SequenceType, increment: i64) Sequence {
    const lowest, const highest = limitsOf(sequence_type);
    const goes_up = increment > 0;
    return .{
        .id = 0,
        .type = sequence_type,
        .increment = increment,
        .min = if (goes_up) 1 else lowest,
        .max = if (goes_up) highest else -1,
        .start = if (goes_up) 1 else -1,
    };
}

/// The type of the sequence for a column of a type.
pub fn typeFor(column: cast.Target) ast.SequenceType {
    assert(column.column_type == .integer);
    return switch (column.modifier.precision) {
        2 => .smallint,
        4 => .integer,
        else => .bigint,
    };
}

fn limitsOf(sequence_type: ast.SequenceType) struct { i64, i64 } {
    return switch (sequence_type) {
        inline else => |tag| limits: {
            const Int = switch (tag) {
                .smallint => i16,
                .integer => i32,
                .bigint => i64,
            };
            break :limits .{ std.math.minInt(Int), std.math.maxInt(Int) };
        },
    };
}

/// Changes what the options name, in the order of PostgreSQL. A new sequence gets the rest as well.
fn apply(
    db: *Database,
    sequence: *Sequence,
    options: *const Options,
    is_new: bool,
) EngineError!void {
    const old_min, const old_max = limitsOf(sequence.type);
    var resets_min = false;
    var resets_max = false;
    if (options.type) |new| {
        // Limits that nobody has chosen are those of the type.
        resets_min = !is_new and sequence.min == old_min;
        resets_max = !is_new and sequence.max == old_max;
        sequence.type = new;
    }
    if (options.increment) |increment| {
        if (increment == 0) return db.refuse("22023", "", "INCREMENT must not be zero", .{});
        sequence.increment = increment;
    }
    if (options.cycles) |cycles| sequence.cycles = cycles;

    const lowest, const highest = limitsOf(sequence.type);
    const goes_up = sequence.increment > 0;
    const max: Options.Bound = options.max orelse
        if (is_new or resets_max) .none else .{ .value = sequence.max };
    sequence.max = switch (max) {
        .value => |value| value,
        .none => if (goes_up or resets_max) highest else -1,
    };
    const min: Options.Bound = options.min orelse
        if (is_new or resets_min) .none else .{ .value = sequence.min };
    sequence.min = switch (min) {
        .value => |value| value,
        .none => if (!goes_up or resets_min) lowest else 1,
    };
    if (sequence.max < lowest or sequence.max > highest) {
        return outsideType(db, "MAXVALUE", sequence.max, sequence.type);
    }
    if (sequence.min < lowest or sequence.min > highest) {
        return outsideType(db, "MINVALUE", sequence.min, sequence.type);
    }
    if (sequence.min >= sequence.max) {
        const text = "MINVALUE ({d}) must be less than MAXVALUE ({d})";
        return db.refuse("22023", "", text, .{ sequence.min, sequence.max });
    }

    if (options.start) |start| {
        sequence.start = start;
    } else if (is_new) {
        sequence.start = if (goes_up) sequence.min else sequence.max;
    }
    try checkLimits(db, sequence, "START", sequence.start);
    if (options.restart != null or is_new) {
        const restart = options.restart orelse .at_start;
        sequence.last = if (restart == .at) restart.at else sequence.start;
        sequence.is_called = false;
    }
    try checkLimits(db, sequence, "RESTART", sequence.last);
    // All numbers are in the database at once, so there is nothing to keep for later.
    if (options.cache) |count| if (count < 1) {
        return db.refuse("22023", "", "CACHE ({d}) must be greater than zero", .{count});
    };
}

fn outsideType(
    db: *Database,
    what: []const u8,
    value: i64,
    sequence_type: ast.SequenceType,
) EngineError {
    const text = "{s} ({d}) is out of range for sequence data type {t}";
    return db.refuse("22023", "", text, .{ what, value, sequence_type });
}

fn checkLimits(
    db: *Database,
    sequence: *const Sequence,
    what: []const u8,
    value: i64,
) EngineError!void {
    if (value < sequence.min) {
        const text = "{s} value ({d}) cannot be less than MINVALUE ({d})";
        return db.refuse("22023", "", text, .{ what, value, sequence.min });
    }
    if (value > sequence.max) {
        const text = "{s} value ({d}) cannot be greater than MAXVALUE ({d})";
        return db.refuse("22023", "", text, .{ what, value, sequence.max });
    }
}

// ── CREATE, ALTER and DROP SEQUENCE ──

pub fn create(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CreateSequenceStmt,
) EngineError!void {
    if (try constraint_mod.isRelation(db, stmt.name)) {
        return db.checkTaken(stmt.name, stmt.if_not_exists);
    }
    try enum_type.checkTableName(db, stmt.name);
    var sequence: Sequence = .{ .id = newId(db) };
    try apply(db, &sequence, &stmt.options, true);
    if (stmt.options.owner) |owner| {
        try setOwner(db, arena, &sequence, owner, db.catalog.user.current);
    }
    try storeAltered(db, stmt.name, &sequence);
    try default_privilege.apply(db, &.{ .kind = .sequence, .name = stmt.name });
}

/// `role` is the one that the sequence belongs to.
fn setOwner(
    db: *Database,
    arena: Allocator,
    sequence: *Sequence,
    owner: Options.Owner,
    role: []const u8,
) EngineError!void {
    if (owner == .none) {
        sequence.owner = null;
        return;
    }
    const names = owner.column;
    const table = try db.openTable(names.table);
    defer table.deinit(db.allocator);
    if (table.columnIndex(names.column) == null) return db.noColumn(names.table, names.column);
    const place: privilege.Place = .{ .kind = .table, .name = names.table };
    if (!std.mem.eql(u8, try grant.ownerOf(db, arena, &place), role)) {
        const text = "sequence must have same owner as table it is linked to";
        return db.refuse("55000", names.table, text, .{});
    }
    sequence.owner = names;
}

pub fn alter(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterSequenceStmt,
) EngineError!void {
    var found = try find(db, arena, stmt.name) orelse {
        const is_other = try constraint_mod.isRelation(db, stmt.name);
        if (is_other or !stmt.if_exists) return noSequence(db, stmt.name);
        return schema.tellMissing(db, "relation", stmt.name);
    };
    switch (stmt.change) {
        .rename_to => |name| try rename(db, arena, &found, name),
        .move_to => |name| {
            if (found.sequence.owner) |owner| {
                const why = "cannot move an owned sequence into another schema";
                const err = db.refuse("0A000", "", why, .{});
                const detail = "Sequence \"{s}\" is linked to table \"{s}\".";
                const names = .{ schema.ownName(found.name), schema.ownName(owner.table) };
                db.detail.explain(detail, names);
                return err;
            }
            if (!std.mem.eql(u8, found.name, name)) try changeSchema(db, arena, &found, name);
        },
        .options => |*options| {
            if (options.owner) |owner| {
                try checkOwnerCanChange(db, arena, &found);
                const place: privilege.Place = .{ .kind = .sequence, .name = found.name };
                const role = try grant.ownerOf(db, arena, &place);
                try setOwner(db, arena, &found.sequence, owner, role);
            }
            try apply(db, &found.sequence, options, false);
            try storeAltered(db, found.name, &found.sequence);
        },
    }
}

/// The sequence of an identity column belongs to it as long as there is one.
fn checkOwnerCanChange(db: *Database, arena: Allocator, found: *const Found) EngineError!void {
    const owner = found.sequence.owner orelse return;
    const numbering = db.catalog.getNumbering(arena, owner.table, owner.column) catch |err|
        return Database.catalogError(err);
    if (numbering.identity == null or !std.mem.eql(u8, numbering.sequence, found.name)) return;
    const err = db.refuse("0A000", "", "cannot change ownership of identity sequence", .{});
    const detail = "Sequence \"{s}\" is linked to table \"{s}\".";
    db.detail.explain(detail, .{ schema.ownName(found.name), schema.ownName(owner.table) });
    return err;
}

fn changeSchema(
    db: *Database,
    arena: Allocator,
    found: *const Found,
    new_name: []const u8,
) EngineError!void {
    if (try constraint_mod.isRelation(db, new_name)) return schema.isTaken(db, new_name);
    try rename(db, arena, found, new_name);
}

/// The sequences that belong to a table get its schema.
pub fn moveOf(db: *Database, arena: Allocator, table: []const u8) EngineError!void {
    for (try list(db, arena)) |*found| {
        const owner = found.sequence.owner orelse continue;
        if (!std.mem.eql(u8, owner.table, table)) continue;
        const name = try schema.beside(arena, table, schema.ownName(found.name));
        if (!std.mem.eql(u8, name, found.name)) try changeSchema(db, arena, found, name);
    }
}

fn rename(
    db: *Database,
    arena: Allocator,
    found: *const Found,
    new_name: []const u8,
) EngineError!void {
    if (try constraint_mod.isRelation(db, new_name)) return db.tableExists(new_name);
    var tree: ast.AstArena = .init(db.allocator);
    defer tree.deinit();
    const texts: view_text.Renaming = try .ofTable(db, &tree, found.name, new_name);
    for (try usersOf(db, arena, found.name)) |user| switch (user.kind) {
        .identity, .serial => try setNumbering(db, user.table, user.column, .{
            .identity = user.identity,
            .sequence = new_name,
        }),
        .default => {
            const table = try db.openTable(user.table);
            defer table.deinit(db.allocator);
            var column = table.columns[table.columnIndex(user.column).?];
            column.default_expr =
                try sequence_text.renamed(arena, column.default_expr, found.name, new_name);
            db.catalog.storeDefault(table.name, &column) catch |err|
                return Database.catalogError(err);
        },
    };
    db.catalog.removeEntry(.sequence, found.name) catch |err| return Database.catalogError(err);
    db.catalog.moveComment(found.name, new_name) catch |err| return Database.catalogError(err);
    db.catalog.movePrivilegesOf(found.name, new_name) catch |err|
        return Database.catalogError(err);
    try storeAltered(db, new_name, &found.sequence);
    try texts.finish();
}

pub fn drop(db: *Database, arena: Allocator, stmt: *const ast.DropSequenceStmt) EngineError!void {
    var all: std.ArrayList(Found) = .empty;
    for (stmt.names) |name| {
        if (try find(db, arena, name)) |found| {
            try all.append(arena, found);
        } else if (try constraint_mod.isRelation(db, name)) {
            return noSequence(db, name);
        } else if (stmt.if_exists) {
            try schema.tellMissing(db, "sequence", name);
        } else {
            try schema.checkThere(db, schema.split(name).schema);
            const text = "sequence \"{s}\" does not exist";
            return db.fail(EngineError.TableNotFound, name, text, .{schema.ownName(name)});
        }
    }
    for (all.items) |*found| {
        const users = try usersOf(db, arena, found.name);
        for (users) |user| {
            if (user.kind == .identity) return neededByIdentity(db, found.name, user);
        }
        if (users.len > 0) {
            const name = found.name;
            if (!stmt.cascade) return neededByDefault(db, "sequence", name, name, users);
            for (users) |user| try dropDefault(db, arena, user);
        }
        try dropReaders(db, "sequence", found.name, found.name, stmt.cascade);
        try remove(db, found.name, &found.sequence);
    }
}

// ── What uses a sequence ──

/// A column whose rows get numbers of a sequence.
const User = struct {
    table: []const u8,
    column: []const u8,
    kind: enum { identity, serial, default },
    identity: ?ast.Identity,
};

fn usersOf(db: *Database, arena: Allocator, name: []const u8) EngineError![]const User {
    var users: std.ArrayList(User) = .empty;
    const tables = db.catalog.listTables(arena) catch |err| return Database.catalogError(err);
    for (tables) |table_name| {
        const table = db.catalog.getTable(table_name) catch |err| switch (err) {
            error.InvalidSchemaData => continue, // A damaged table has no DEFAULT to keep.
            else => return Database.catalogError(err),
        };
        defer table.deinit(db.allocator);
        for (table.columns) |*column| {
            const numbering = column.numbering;
            const has_number = column.flags.autoincrement and
                std.mem.eql(u8, numbering.sequence, name);
            if (!has_number and !sequence_text.names(column.default_expr, name)) continue;
            try users.append(arena, .{
                .table = table_name,
                .column = try arena.dupe(u8, column.name),
                .kind = if (!has_number)
                    .default
                else if (numbering.identity == null) .serial else .identity,
                .identity = numbering.identity,
            });
        }
    }
    return users.items;
}

fn neededByIdentity(db: *Database, name: []const u8, user: User) EngineError {
    const text = "cannot drop sequence {s} because column {s} of table {s} requires it";
    const err = db.refuse("2BP01", name, text, .{ name, user.column, user.table });
    const hint = "You can drop column {s} of table {s} instead.";
    db.detail.suggest(hint, .{ user.column, user.table });
    return err;
}

/// `kind` and `what` say what the statement wants to drop.
fn neededByDefault(
    db: *Database,
    kind: []const u8,
    what: []const u8,
    name: []const u8,
    users: []const User,
) EngineError {
    const text = "cannot drop {s} {s} because other objects depend on it";
    const err = db.refuse("2BP01", what, text, .{ kind, what });
    const detail = "default value for column {s} of table {s} depends on sequence {s}";
    db.detail.explain(detail, .{ users[0].column, users[0].table, name });
    db.detail.suggest("Use DROP ... CASCADE to drop the dependent objects too.", .{});
    return err;
}

/// Drops the views that read a sequence for a CASCADE, or says that there are some.
fn dropReaders(
    db: *Database,
    kind: []const u8,
    what: []const u8,
    name: []const u8,
    cascade: bool,
) EngineError!void {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var names: std.ArrayList([]const u8) = .empty;
    for (try relation.viewsOf(db, &arena)) |*view| {
        if (view.reads(name)) try names.append(gpa, view.name);
    }
    if (names.items.len == 0) return;
    if (!cascade) {
        const text = "cannot drop {s} {s} because other objects depend on it";
        const err = db.refuse("2BP01", what, text, .{ kind, schema.ownName(what) });
        const view = schema.shown(names.items[0]);
        db.detail.explain("view {f} depends on sequence {f}", .{ view, schema.shown(name) });
        db.detail.suggest("Use DROP ... CASCADE to drop the dependent objects too.", .{});
        return err;
    }
    for (names.items) |view| {
        const shown = schema.shown(view);
        try notice.tellCascade(db, try std.fmt.allocPrint(gpa, "view {f}", .{shown}));
    }
    try relation.dropViews(db, &arena, names.items);
}

/// The column goes on without the numbers.
fn dropDefault(db: *Database, arena: Allocator, user: User) EngineError!void {
    const what = "default value for column {s} of table {f}";
    const args = .{ user.column, schema.shown(user.table) };
    try notice.tellCascade(db, try std.fmt.allocPrint(arena, what, args));
    const table = try db.openTable(user.table);
    defer table.deinit(db.allocator);
    const columns = try db.allocator.dupe(ColumnInfo, table.columns);
    defer db.allocator.free(columns);
    const column = &columns[table.columnIndex(user.column).?];
    if (user.kind == .default) {
        column.default_expr = "";
        column.flags.has_default = false;
    } else {
        column.flags.autoincrement = false;
        column.numbering = .{};
    }
    var altered = table;
    altered.columns = columns;
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    db.catalog.storeColumnEntries(table.name, column) catch |err|
        return Database.catalogError(err);
}

// ── The sequences of tables ──

/// Refuse a definition of a column whose numbers make no sense.
pub fn checkColumn(
    db: *Database,
    table: []const u8,
    definition: *const ast.ColumnDef,
) EngineError!void {
    const identity = &(definition.identity orelse return);
    const name = definition.name;
    const is_serial = if (definition.data_type) |data_type| switch (data_type) {
        .type_smallserial, .type_serial, .type_bigserial => true,
        else => false,
    } else false;
    const has_default = for (definition.constraints) |constraint| {
        if (constraint.rule == .default) break true;
    } else false;
    if (is_serial or has_default) {
        const text = "both default and identity specified for column \"{s}\" of table \"{s}\"";
        return db.refuse("42601", name, text, .{ name, schema.ownName(table) });
    }
    const column: ColumnInfo = .fromAst(definition);
    if (!canCount(.ofColumn(&column))) return wrongType(db, name);
    if (identity.options.owner == null) return;
    return db.refuse("42601", "", "the sequence of an identity column belongs to it", .{});
}

/// Whether an identity column can have the type.
pub fn canCount(target: cast.Target) bool {
    return target.column_type == .integer and target.objectType() == null and
        target.modifier.domain == null;
}

pub fn wrongType(db: *Database, column: []const u8) EngineError {
    const text = "identity column type must be smallint, integer, or bigint";
    return db.refuse("22023", column, text, .{});
}

/// Makes the sequences of the columns of a new table.
pub fn addToTable(
    db: *Database,
    arena: Allocator,
    table: []const u8,
    definitions: []const ast.ColumnDef,
) EngineError!void {
    db.sequences.new_table = table;
    db.sequences.new_columns = definitions;
    defer {
        db.sequences.new_table = "";
        db.sequences.new_columns = &.{};
    }
    for (definitions) |*definition| {
        const column: ColumnInfo = .fromAst(definition);
        if (!column.flags.autoincrement) continue;
        const numbering = try addToColumn(db, arena, table, &column, definition.identity);
        try setNumbering(db, table, column.name, numbering);
    }
}

/// Makes the sequence of a new column. `arena` owns the name.
pub fn addToColumn(
    db: *Database,
    arena: Allocator,
    table: []const u8,
    column: *const ColumnInfo,
    identity: ?ast.IdentityColumn,
) EngineError!catalog_mod.Numbering {
    const options: Options = if (identity) |own| own.options else .{};
    if (options.name) |name| {
        if (try constraint_mod.isRelation(db, name)) return db.tableExists(name);
    }
    const name = options.name orelse try freeName(db, arena, table, column.name);
    var sequence: Sequence = .{
        .id = newId(db),
        .owner = .{ .table = table, .column = column.name },
        .type = typeFor(.ofColumn(column)),
    };
    try apply(db, &sequence, &options, true);
    try storeAltered(db, name, &sequence);
    const place: privilege.Place = .{ .kind = .sequence, .name = name };
    try default_privilege.apply(db, &place);
    // The one who alters a table does not have to be the one that it belongs to.
    if (db.catalog.tableExists(table) catch |err| return Database.catalogError(err)) {
        const own: privilege.Place = .{ .kind = .table, .name = table };
        try ownership.change(db, arena, &place, try grant.ownerOf(db, arena, &own));
    }
    return .{ .identity = if (identity) |own| own.kind else null, .sequence = name };
}

/// The table that a sequence goes with, if there is one.
pub fn tableOf(db: *Database, arena: Allocator, name: []const u8) EngineError!?[]const u8 {
    const found = try find(db, arena, name) orelse return null;
    return if (found.sequence.owner) |owner| owner.table else null;
}

/// Those that go with a table.
pub fn namesOf(db: *Database, arena: Allocator, table: []const u8) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (try list(db, arena)) |*found| {
        const owner = found.sequence.owner orelse continue;
        if (std.mem.eql(u8, owner.table, table)) try names.append(arena, found.name);
    }
    return names.items;
}

/// Drops the sequences that go with some tables, or with a column of one.
pub fn dropOf(
    db: *Database,
    arena: Allocator,
    tables: []const []const u8,
    /// Null for all.
    column: ?[]const u8,
    cascade: bool,
) EngineError!void {
    for (try list(db, arena)) |*found| {
        const owner = found.sequence.owner orelse continue;
        if (!foreign_key.hasTable(tables, owner.table)) continue;
        if (column) |only| if (!std.ascii.eqlIgnoreCase(owner.column, only)) continue;
        var others: std.ArrayList(User) = .empty;
        for (try usersOf(db, arena, found.name)) |user| {
            const goes_too = foreign_key.hasTable(tables, user.table) and
                (column == null or std.ascii.eqlIgnoreCase(user.column, column.?));
            if (!goes_too) try others.append(arena, user);
        }
        if (others.items.len > 0) {
            if (!cascade) {
                const kind = if (column == null) "table" else "column";
                const what = if (column) |name|
                    try std.fmt.allocPrint(arena, "{s} of table {s}", .{ name, owner.table })
                else
                    owner.table;
                return neededByDefault(db, kind, what, found.name, others.items);
            }
            for (others.items) |user| try dropDefault(db, arena, user);
        }
        const kind, const what = if (column == null)
            .{ "table", owner.table }
        else
            .{ "column", owner.column };
        try dropReaders(db, kind, what, found.name, cascade);
        try remove(db, found.name, &found.sequence);
    }
}

/// The table, or one of its columns, has another name now. Empty names of columns stand for the
/// table itself.
pub fn renameOwner(db: *Database, arena: Allocator, old: Owner, new: Owner) EngineError!void {
    for (try list(db, arena)) |found| {
        var sequence = found.sequence;
        const owner = sequence.owner orelse continue;
        if (!std.mem.eql(u8, owner.table, old.table)) continue;
        if (old.column.len > 0 and !std.ascii.eqlIgnoreCase(owner.column, old.column)) continue;
        sequence.owner = .{
            .table = new.table,
            .column = if (new.column.len > 0) new.column else owner.column,
        };
        try store(db, found.name, &sequence);
    }
}

/// TRUNCATE ... RESTART IDENTITY
pub fn restartOf(db: *Database, arena: Allocator, table: *const TableInfo) EngineError!void {
    // Counters without a name get one.
    for (table.columns) |*column| {
        if (column.flags.autoincrement) _ = try ofColumn(db, arena, table, column);
    }
    for (try list(db, arena)) |found| {
        var sequence = found.sequence;
        const owner = sequence.owner orelse continue;
        if (!std.mem.eql(u8, owner.table, table.name)) continue;
        sequence.last = sequence.start;
        sequence.is_called = false;
        try storeAltered(db, found.name, &sequence);
    }
}

// ── ALTER COLUMN ──

pub fn addIdentity(
    db: *Database,
    arena: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
    identity: *const ast.IdentityColumn,
) EngineError!catalog_mod.Numbering {
    if (!canCount(.ofColumn(column))) return wrongType(db, column.name);
    const names = .{ column.name, schema.ownName(table.name) };
    if (!column.flags.not_null) {
        const text = "column \"{s}\" of relation \"{s}\" must be declared NOT NULL before " ++
            "identity can be added";
        return db.refuse("55000", column.name, text, names);
    }
    if (column.numbering.identity != null) {
        const text = "column \"{s}\" of relation \"{s}\" is already an identity column";
        return db.refuse("55000", column.name, text, names);
    }
    if (column.flags.has_default or column.flags.autoincrement) {
        const text = "column \"{s}\" of relation \"{s}\" already has a default value";
        return db.refuse("55000", column.name, text, names);
    }
    if (column.flags.is_generated) {
        const text = "column \"{s}\" of relation \"{s}\" is a generated column";
        return db.refuse("42601", column.name, text, names);
    }
    return addToColumn(db, arena, table.name, column, identity.*);
}

pub fn notIdentity(db: *Database, table: []const u8, column: []const u8) EngineError {
    const text = "column \"{s}\" of relation \"{s}\" is not an identity column";
    return db.refuse("55000", column, text, .{ column, schema.ownName(table) });
}

/// `SET GENERATED`, `SET` with options and `RESTART`. These two also work for a SERIAL column.
pub fn alterColumn(
    db: *Database,
    arena: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
    kind: ?ast.Identity,
    options: *const Options,
) EngineError!catalog_mod.Numbering {
    const is_identity = column.numbering.identity != null;
    if (!column.flags.autoincrement or (kind != null and !is_identity)) {
        return notIdentity(db, table.name, column.name);
    }
    if (options.owner != null) {
        return db.refuse("42601", "", "the sequence of a column belongs to it", .{});
    }
    var found = try ofColumn(db, arena, table, column);
    try apply(db, &found.sequence, options, false);
    try storeAltered(db, found.name, &found.sequence);
    if (options.name) |name| if (!std.mem.eql(u8, name, found.name)) {
        try rename(db, arena, &found, name);
        found.name = name;
    };
    return .{ .identity = kind orelse column.numbering.identity, .sequence = found.name };
}

/// The column ends to be an identity column, and its sequence goes.
pub fn dropIdentity(
    db: *Database,
    arena: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
) EngineError!void {
    const found = try ofColumn(db, arena, table, column);
    try remove(db, found.name, &found.sequence);
}

// ── Numbers ──

/// Takes the next number of a sequence.
fn take(db: *Database, found: *Found) EngineError!i64 {
    const sequence = &found.sequence;
    const number = sequence.next() orelse {
        const goes_up = sequence.increment > 0;
        const text = "nextval: reached {s} value of sequence \"{s}\" ({d})";
        const which = if (goes_up) "maximum" else "minimum";
        const limit = if (goes_up) sequence.max else sequence.min;
        const names = .{ which, found.name, limit };
        return db.failAs("2200H", EngineError.ValueOutOfRange, "", text, names);
    };
    sequence.last = number;
    sequence.is_called = true;
    try move(db, found);
    try db.sequences.keep(db.allocator, sequence.id, number, .newest);
    return number;
}

/// Stores where the sequence is now.
fn move(db: *Database, found: *const Found) EngineError!void {
    const sequence = &found.sequence;
    try store(db, found.name, sequence);
    try db.sequences.noteMoved(db.allocator, placeOf(found.name, sequence));
}

/// Stores a sequence that is new or altered. If that is taken back, the sequence is where it was.
fn storeAltered(db: *Database, name: []const u8, sequence: *const Sequence) EngineError!void {
    try store(db, name, sequence);
    try db.sequences.noteAltered(db.allocator, placeOf(name, sequence));
}

fn placeOf(name: []const u8, sequence: *const Sequence) Session.Moved {
    return .{
        .id = sequence.id,
        .name = name,
        .last = sequence.last,
        .is_called = sequence.is_called,
        .since = null,
    };
}

/// Moves the sequences to where the transaction had them, after changes of it are taken back.
pub fn moveAgain(db: *Database) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const session = &db.sequences;
    for (session.moved.items, 0..) |*moved, i| {
        if (session.isOver(i)) continue;
        const found = try find(db, arena.allocator(), moved.name) orelse continue;
        var sequence = found.sequence;
        if (sequence.id != moved.id) continue;
        if (sequence.last == moved.last and sequence.is_called == moved.is_called) continue;
        sequence.last = moved.last;
        sequence.is_called = moved.is_called;
        try store(db, found.name, &sequence);
    }
}

/// The value of a column that numbers its rows, for a new row that has none for it.
pub fn numberFor(
    db: *Database,
    table: *const TableInfo,
    column: *const ColumnInfo,
) EngineError!Value {
    // A sequence is where its last number has left it, whatever the statement reads.
    const outer = inside.readNow(db);
    defer db.pages.source = outer;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    var found = try ofColumn(db, arena.allocator(), table, column);
    // As in PostgreSQL, an identity column needs no privilege for its sequence.
    if (column.isSerial()) {
        const any: privilege.Set = .initMany(&.{ .usage, .update });
        try access.checkSequence(db, arena.allocator(), found.name, any);
    }
    return .{ .integer = try take(db, &found) };
}

/// A SERIAL column that gets a value of the statement goes on behind it, and a NULL stands for the
/// next number.
pub fn fillSerial(
    db: *Database,
    table: *const TableInfo,
    column: *const ColumnInfo,
    value: *Value,
) EngineError!void {
    if (value.* == .null_value) {
        value.* = try numberFor(db, table, column);
        return;
    }
    if (value.* != .integer) return;
    const outer = inside.readNow(db);
    defer db.pages.source = outer;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    var found = try ofColumn(db, arena.allocator(), table, column);
    if (!found.sequence.isAhead(value.integer)) return;
    found.sequence.last = value.integer;
    found.sequence.is_called = true;
    // If the row is taken back, the numbers go on where they were.
    try storeAltered(db, found.name, &found.sequence);
}

/// Refuse the values that a statement has for columns that are GENERATED ALWAYS.
/// `targets` are the places of the columns that it names.
pub fn checkInserted(
    db: *Database,
    target: *const Database.WriteTarget,
    targets: []const u16,
    rows: []const []const *const ast.Expr,
    has_query: bool,
) EngineError!void {
    const table = &target.table;
    for (targets, 0..) |place, i| {
        const column = &table.columns[place];
        const is_generated = column.flags.is_generated;
        const is_always = column.numbering.identity == .always and target.overriding == .nothing;
        if (!is_generated and !is_always) continue;
        const has_value = for (rows) |row| {
            if (i < row.len and row[i].* != .column_default) break true;
        } else has_query;
        if (!has_value) continue;
        const text = "cannot insert a non-DEFAULT value into column \"{s}\"";
        const err = takesNoValue(db, column, text);
        if (is_generated) return err;
        db.detail.suggest("Use OVERRIDING SYSTEM VALUE to override.", .{});
        return err;
    }
}

/// As `checkInserted`, for SET.
pub fn checkAssigned(
    db: *Database,
    table: *const TableInfo,
    place: u16,
    value: *const ast.Expr,
) EngineError!void {
    const column = &table.columns[place];
    if (value.* == .column_default) return;
    if (column.numbering.identity != .always and !column.flags.is_generated) return;
    const text = "column \"{s}\" can only be updated to DEFAULT";
    return takesNoValue(db, column, text);
}

/// `text` has the place of the name.
fn takesNoValue(
    db: *Database,
    column: *const ColumnInfo,
    comptime text: []const u8,
) EngineError {
    const name = column.name;
    if (column.flags.is_generated) {
        const err = db.fail(EngineError.GeneratedColumnViolation, name, text, .{name});
        db.detail.explain("Column \"{s}\" is a generated column.", .{name});
        return err;
    }
    const err = db.refuse("428C9", name, text, .{name});
    const detail = "Column \"{s}\" is an identity column defined as GENERATED ALWAYS.";
    db.detail.explain(detail, .{name});
    return err;
}

// ── Functions ──

pub fn call(
    db: *Database,
    gpa: Allocator,
    function: Function,
    arguments: []const Value,
) EvalError!Value {
    for (arguments) |argument| if (argument == .null_value) return .null_value;
    const outer = inside.readNow(db);
    defer db.pages.source = outer;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    return answer(db, arena.allocator(), gpa, function, arguments) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidArgument => error.InvalidArgument,
        error.PermissionDenied => error.PermissionDenied,
        else => {
            // An expression has no error of its own for a name that is not there.
            db.detail.rename(err, error.InvalidArgument);
            return if (err == error.StorageError) error.StorageError else error.InvalidArgument;
        },
    };
}

fn answer(
    db: *Database,
    arena: Allocator,
    gpa: Allocator,
    function: Function,
    arguments: []const Value,
) EngineError!Value {
    if (function == .lastval) return .{ .integer = db.sequences.newest() orelse {
        const text = "lastval is not yet defined in this session";
        return db.refuse("55000", "", text, .{});
    } };
    if (function == .pg_get_serial_sequence) {
        return serialSequence(db, arena, gpa, arguments[0].text, arguments[1].text);
    }
    var found = try findNamed(db, arena, arguments[0].text);
    if (db.sequences.is_trial) return .{ .integer = found.sequence.last };
    try access.checkSequence(db, arena, found.name, switch (function) {
        .nextval => .initMany(&.{ .usage, .update }),
        .setval => .initOne(.update),
        else => .initMany(&.{ .usage, .select }),
    });
    switch (function) {
        .lastval, .pg_get_serial_sequence => unreachable, // SAFETY: Both have returned.
        .currval => return .{ .integer = db.sequences.last(found.sequence.id) orelse {
            const text = "currval of sequence \"{s}\" is not yet defined in this session";
            return db.refuse("55000", "", text, .{found.name});
        } },
        .nextval => {
            try checkCanWrite(db, function);
            return .{ .integer = try take(db, &found) };
        },
        .setval => {
            try checkCanWrite(db, function);
            const is_called = arguments.len < 3 or arguments[2].boolean;
            return .{ .integer = try set(db, &found, arguments[1].integer, is_called) };
        },
    }
}

/// A statement that only reads learns too late from a function of the database that it needs one of
/// these.
fn checkCanWrite(db: *Database, function: Function) EngineError!void {
    if (db.pages.is_writing) return;
    const text = "{t}() has to be called by the statement itself, or by a view or a function " ++
        "that it names";
    return db.refuse("0A000", "", text, .{function});
}

fn set(db: *Database, found: *Found, number: i64, is_called: bool) EngineError!i64 {
    const sequence = &found.sequence;
    if (number < sequence.min or number > sequence.max) {
        const text = "setval: value {d} is out of bounds for sequence \"{s}\" ({d}..{d})";
        return db.refuse("22003", "", text, .{ number, found.name, sequence.min, sequence.max });
    }
    sequence.last = number;
    sequence.is_called = is_called;
    try move(db, found);
    if (is_called) try db.sequences.keep(db.allocator, sequence.id, number, .older);
    return number;
}

/// The sequence that a text names, as in `nextval('public.numbers')`.
fn findNamed(db: *Database, arena: Allocator, text: []const u8) EngineError!Found {
    const path = db.pathKey();
    const version = db.pages.schemaVersion();
    if (db.sequences.nameFor(text, path, version)) |name| {
        if (try find(db, arena, name)) |found| return found;
    }
    const name = try sequence_text.parseName(arena, text) orelse
        return db.refuse("42602", "", "invalid name syntax", .{});
    const full = try schema.findRelation(db, arena, &name) orelse
        return db.refuse("42P01", "", "relation \"{f}\" does not exist", .{name});
    const found = try find(db, arena, full) orelse
        return db.refuse("42809", "", "\"{s}\" is not a sequence", .{name.own});
    try db.sequences.keepName(db.allocator, text, path, version, full);
    return found;
}

/// The sequence that goes with a column, as a text for `nextval`, or NULL.
fn serialSequence(
    db: *Database,
    arena: Allocator,
    gpa: Allocator,
    table_text: []const u8,
    column_name: []const u8,
) EngineError!Value {
    const name = try sequence_text.parseName(arena, table_text) orelse
        return db.refuse("42602", "", "invalid name syntax", .{});
    const table_name = try schema.findRelation(db, arena, &name) orelse
        return db.refuse("42P01", "", "relation \"{f}\" does not exist", .{name});
    const table = try db.openTable(table_name);
    defer table.deinit(db.allocator);
    const column = for (table.columns) |*column| {
        if (std.mem.eql(u8, column.name, column_name)) break column;
    } else return db.noColumn(table.name, column_name);
    const sequence = if (column.flags.autoincrement and column.numbering.sequence.len == 0)
        (try ofColumn(db, arena, &table, column)).name
    else for (try list(db, arena)) |other| {
        const owner = other.sequence.owner orelse continue;
        const is_owner = std.mem.eql(u8, owner.table, table.name) and
            std.ascii.eqlIgnoreCase(owner.column, column.name);
        if (is_owner) break other.name;
    } else return .null_value;
    return .{ .text = try std.fmt.allocPrint(gpa, "{f}", .{schema.split(sequence)}) };
}
