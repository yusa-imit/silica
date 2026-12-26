//! A database in a program. The README shows this file.

const std = @import("std");
const silica = @import("silica");

pub fn main(init: std.process.Init) !void {
    var buffer: [256]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buffer);
    try printUsers(init.io, init.gpa, "myapp.db", &stdout.interface);
    try stdout.interface.flush();
}

/// Opens the database at `path`, and makes it if there is none.
fn printUsers(io: std.Io, gpa: std.mem.Allocator, path: []const u8, out: *std.Io.Writer) !void {
    var db = try silica.Database.open(io, gpa, path, .{});
    defer db.close();
    try run(&db, "CREATE TABLE IF NOT EXISTS users (id SERIAL PRIMARY KEY, name TEXT NOT NULL)");

    // A value goes in as a parameter, never as a part of the text of the statement
    var insert = try db.prepare(gpa, "INSERT INTO users (name) VALUES ($1)");
    defer insert.close();
    for ([_][]const u8{ "Alice", "Bob" }) |name| {
        try insert.bind(0, .{ .text = name });
        var result = try insert.execute();
        result.close(gpa);
    }

    var users = try db.exec("SELECT id, name FROM users ORDER BY id");
    defer users.close(gpa);
    while (try users.rows.?.next()) |next| {
        var row = next;
        defer row.deinit();
        try out.print("{d} {s}\n", .{ row.values[0].integer, row.values[1].text });
    }
}

/// For a statement whose result does not matter. It can still fail.
fn run(db: *silica.Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(db.allocator);
}

test "the example works" {
    var buffer: [256]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    try printUsers(std.testing.io, std.testing.allocator, ":memory:", &out);
    try std.testing.expectEqualStrings("1 Alice\n2 Bob\n", out.buffered());
}
