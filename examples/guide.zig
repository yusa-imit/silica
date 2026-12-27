//! The code of docs/GETTING_STARTED.md. `docs_test.zig` checks that the guide shows it as it is here.

const std = @import("std");
const silica = @import("silica");

const testing = std.testing;

/// Moves an amount from one account to another: both updates are saved, or neither is.
fn transfer(db: *silica.Database, from: i64, to: i64, amount: i64) !void {
    try execute(db, "BEGIN", &.{});
    errdefer execute(db, "ROLLBACK", &.{}) catch {};
    const move = "UPDATE accounts SET balance = balance + $1 WHERE id = $2";
    try execute(db, move, &.{ .{ .integer = -amount }, .{ .integer = from } });
    try execute(db, move, &.{ .{ .integer = amount }, .{ .integer = to } });
    try execute(db, "COMMIT", &.{});
}

/// Runs a statement whose rows do not matter, with a value for each of its parameters.
fn execute(db: *silica.Database, sql: []const u8, parameters: []const silica.Value) !void {
    var statement = try db.prepare(db.allocator, sql);
    defer statement.close();
    for (parameters, 0..) |parameter, i| try statement.bind(i, parameter);
    var result = try statement.execute();
    result.close(db.allocator);
}

/// The names of the accounts with at least `balance`. The caller frees each and the slice.
fn namesFrom(gpa: std.mem.Allocator, db: *silica.Database, balance: i64) ![]const []const u8 {
    // Other threads cannot use the database until all rows are read
    const held = db.acquire();
    defer held.release();
    var statement = try held.prepare(gpa, "SELECT name FROM accounts WHERE balance >= $1 ORDER BY id");
    defer statement.close();
    try statement.bind(0, .{ .integer = balance });
    var result = try held.execute(&statement);
    defer result.close(gpa);

    var names: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (names.items) |name| gpa.free(name);
        names.deinit(gpa);
    }
    while (try result.rows.?.next()) |next| {
        var row = next;
        defer row.deinit();
        // The values of a row are gone after `deinit`
        const name = try gpa.dupe(u8, row.values[0].text);
        errdefer gpa.free(name);
        try names.append(gpa, name);
    }
    return names.toOwnedSlice(gpa);
}

/// Runs a statement and prints why it has failed.
fn tryStatement(db: *silica.Database, sql: []const u8) !void {
    var result = db.exec(sql) catch |err| {
        const why = db.failure(err);
        std.debug.print("{s}: {s}\n", .{ why.sqlstate, why.message });
        return err;
    };
    result.close(db.allocator);
}

test "a statement tells why it fails" {
    var db = try silica.Database.open(testing.io, testing.allocator, ":memory:", .{});
    defer db.close();
    try tryStatement(&db, "CREATE TABLE accounts (id INTEGER PRIMARY KEY)");
    const sql = "SELECT nme FROM accounts";
    const err = error.AnalysisError;
    try testing.expectError(err, db.exec(sql));
    try testing.expectEqualStrings("column \"nme\" does not exist", db.failure(err).message);
    try testing.expectEqualStrings("nme FROM accounts", sql[db.failure(err).position.?..]);
}

test "money moves as a whole or not at all" {
    const gpa = testing.allocator;
    var db = try silica.Database.open(testing.io, gpa, ":memory:", .{});
    defer db.close();
    try execute(&db, "CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT, " ++
        "balance INTEGER CHECK (balance >= 0))", &.{});
    try execute(&db, "INSERT INTO accounts VALUES (1, 'Alice', 100), (2, 'Bob', 0)", &.{});

    try transfer(&db, 1, 2, 60);
    try testing.expectError(error.CheckConstraintViolation, transfer(&db, 1, 2, 60));
    try expectNames(&db, 40, &.{ "Alice", "Bob" });
    try expectNames(&db, 41, &.{"Bob"});
    try expectNames(&db, 61, &.{});
}

fn expectNames(db: *silica.Database, balance: i64, expected: []const []const u8) !void {
    const gpa = testing.allocator;
    const names = try namesFrom(gpa, db, balance);
    defer gpa.free(names);
    defer for (names) |name| gpa.free(name);
    try testing.expectEqual(expected.len, names.len);
    for (expected, names) |want, name| try testing.expectEqualStrings(want, name);
}
