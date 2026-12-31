//! Which table has the index with a name.
//!
//! The definition of a table has those of its indexes, so whoever knows only the name of an index
//! would have to read all tables. Each CREATE does that, because its name must not be taken. So the
//! catalog has an entry for each index, with the name of its table.
//!
//! A file of Silica 2.0 has none of these entries. It gets them when a table changes the next time.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Catalog = @import("catalog.zig").Catalog;
const Numbering = @import("catalog.zig").Numbering;
const TableInfo = @import("catalog.zig").TableInfo;
const table_record = @import("table_record.zig");

/// It stands before all others and says that they are there.
const mark = "";

/// What the entry `mark` says besides: whether each column that numbers its rows has the name of
/// its sequence. Those of Silica 1 have none until somebody asks for it.
const all_numbers_named = "1";
const some_numbers_unnamed = "0";

pub fn hasUnnamedNumbers(catalog: *Catalog, gpa: Allocator) !bool {
    const value = try catalog.getEntry(gpa, .index, mark) orelse return true;
    defer gpa.free(value);
    return !std.mem.eql(u8, value, all_numbers_named);
}

/// The name of the table that has the index, or null if there is no such index. The caller owns it.
pub fn tableOf(catalog: *Catalog, gpa: Allocator, index: []const u8) !?[]u8 {
    if (index.len == 0) return null;
    if (try catalog.hasEntry(.index, mark)) return catalog.getEntry(gpa, .index, index);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    for (try catalog.listEntries(arena.allocator(), .table)) |entry| {
        const table = try read(arena.allocator(), &entry) orelse continue;
        if (table.hasIndex(index)) return try gpa.dupe(u8, entry.name);
    }
    return null;
}

/// The definition of a table without what its columns have beside it, which may not be there yet.
/// Null if it is damaged.
fn read(arena: Allocator, entry: *const Catalog.Entry) !?TableInfo {
    return table_record.read(arena, entry.name, entry.value) catch |err|
        if (err == error.InvalidSchemaData) null else err;
}

/// For a table that has just become `new`. Null stands for no table.
pub fn change(catalog: *Catalog, old: ?*const TableInfo, new: ?*const TableInfo) !void {
    if (!try catalog.hasEntry(.index, mark)) {
        // The sequences of a new table get their names right after it.
        return writeAll(catalog, if (old == null) new.?.name else null);
    }
    if (old) |table| for (table.indexLists()) |indexes| for (indexes) |*index| {
        const stays = new != null and new.?.hasIndex(index.index_name);
        if (!stays) try remove(catalog, index.index_name, table.name);
    };
    const table = new orelse return;
    const has_old = old != null and std.mem.eql(u8, old.?.name, table.name);
    for (table.indexLists()) |indexes| for (indexes) |*index| {
        const is_known = has_old and old.?.hasIndex(index.index_name);
        if (!is_known) try catalog.setEntry(.index, index.index_name, table.name);
    };
}

fn remove(catalog: *Catalog, index: []const u8, table: []const u8) !void {
    const gpa = catalog.allocator;
    const owner = try catalog.getEntry(gpa, .index, index) orelse return;
    defer gpa.free(owner);
    if (std.mem.eql(u8, owner, table)) try catalog.removeEntry(.index, index);
}

fn writeAll(catalog: *Catalog, new_table: ?[]const u8) !void {
    var value: []const u8 = all_numbers_named;
    var arena: std.heap.ArenaAllocator = .init(catalog.allocator);
    defer arena.deinit();
    for (try catalog.listEntries(arena.allocator(), .table)) |entry| {
        const table = try read(arena.allocator(), &entry) orelse continue;
        for (table.indexLists()) |indexes| for (indexes) |*index| {
            try catalog.setEntry(.index, index.index_name, entry.name);
        };
        if (new_table != null and std.mem.eql(u8, new_table.?, entry.name)) continue;
        for (table.columns) |*column| {
            if (!column.flags.autoincrement) continue;
            const own = catalog.getNumbering(arena.allocator(), entry.name, column.name);
            const numbering = own catch |err| switch (err) {
                error.InvalidSchemaData => Numbering{},
                else => return err,
            };
            if (numbering.sequence.len == 0) value = some_numbers_unnamed;
        }
    }
    try catalog.setEntry(.index, mark, value);
}

// ── Tests ────────────────────────────

const testing = std.testing;
const inside = @import("inside.zig");
const Session = @import("answer_test.zig").Session;

test "the name of an index is known wherever its table goes" {
    var session: Session = try .init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, v INTEGER)",
        "CREATE INDEX i ON a (v)",
        "ALTER TABLE a RENAME TO b",
        "CREATE SCHEMA app",
        "ALTER INDEX i RENAME TO j",
    });
    defer session.deinit();
    try session.expectError(error.TableNotFound, "ALTER INDEX i RENAME TO k");
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE j (id INTEGER)");
    try session.run("ALTER TABLE b SET SCHEMA app");
    try session.run("CREATE TABLE j (id INTEGER)");
    try session.run("DROP INDEX app.j");
    try session.run("CREATE TABLE app.j (id INTEGER)");
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE app.a_pkey (id INTEGER)");
    try session.run("BEGIN");
    try session.run("DROP TABLE app.b");
    try session.run("CREATE TABLE app.a_pkey (id INTEGER)");
    try session.run("ROLLBACK");
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE app.a_pkey (id INTEGER)");
}

test "the first table of a database can have columns of types that somebody made" {
    var session: Session = try .init(&.{
        "CREATE TYPE mood AS ENUM ('sad', 'ok')",
        "CREATE TABLE a (id SERIAL PRIMARY KEY, m mood DEFAULT 'ok')",
    });
    defer session.deinit();
    try testing.expect(try session.db.catalog.hasEntry(.index, "a_pkey"));
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE a_pkey (id INTEGER)");
}

test "two indexes can have names that differ in the case of a letter" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER, b INTEGER)",
        "CREATE INDEX \"Ix\" ON t (a)",
        "CREATE INDEX ix ON t (b)",
    });
    defer session.deinit();
    try session.run("DROP INDEX ix");
    try session.expect("SELECT indexname FROM pg_indexes WHERE tablename = 't'", "Ix");
}

test "a file without the entries gets them with the next change of a table" {
    var session: Session = try .init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, v INTEGER)",
        "CREATE INDEX i ON a (v)",
        "BEGIN",
        "INSERT INTO a VALUES (1, 2)",
    });
    defer session.deinit();
    const catalog = &session.db.catalog;
    const outer = inside.readNow(&session.db);
    for ([_][]const u8{ mark, "a_pkey", "i" }) |name| try catalog.removeEntry(.index, name);
    session.db.pages.source = outer;
    try session.run("COMMIT");

    try session.expectError(error.TableAlreadyExists, "CREATE TABLE i (id INTEGER)");
    try testing.expect(!try catalog.hasEntry(.index, "i"));
    try session.run("CREATE TABLE c (id INTEGER UNIQUE)");
    for ([_][]const u8{ mark, "a_pkey", "i", "c_id_key" }) |name| {
        try testing.expect(try catalog.hasEntry(.index, name));
    }
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE i (id INTEGER)");
}
