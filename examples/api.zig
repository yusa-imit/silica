//! The code of docs/API_REFERENCE.md. `docs_test.zig` checks that the page shows it as it is here.

const std = @import("std");
const silica = @import("silica");

const testing = std.testing;

/// Prints each row of a query with the names of its columns.
fn printRows(gpa: std.mem.Allocator, db: *silica.Database, sql: []const u8, out: *std.Io.Writer) !void {
    var result = try db.exec(sql);
    defer result.close(gpa);
    const rows = result.rows orelse return out.print("{d} rows changed\n", .{result.rows_affected});
    while (try rows.next()) |next| {
        var row = next;
        defer row.deinit();
        for (row.columns, row.values) |name, value| {
            try out.print("{s} = ", .{name});
            try printValue(value, out);
            try out.writeAll("\n");
        }
    }
}

fn printValue(value: silica.Value, out: *std.Io.Writer) !void {
    switch (value) {
        .null_value => try out.writeAll("NULL"),
        .integer => |number| try out.print("{d}", .{number}),
        .real => |number| try out.print("{d}", .{number}),
        .text => |text| try out.writeAll(text),
        .boolean => |is_true| try out.print("{}", .{is_true}),
        .date => |days| try out.print("{d} days since 1970", .{days}),
        else => try out.print("a {t}", .{value}),
    }
}

/// Adds rows with one statement that is read once, all of them or none.
fn addLines(gpa: std.mem.Allocator, db: *silica.Database, lines: []const []const u8) !void {
    try db.beginTransaction(.read_committed);
    errdefer db.rollbackTransaction() catch {};
    var insert = try db.prepare(gpa, "INSERT INTO log (line, length) VALUES ($1, $2)");
    defer insert.close();
    for (lines) |line| {
        try insert.bind(0, .{ .text = line });
        try insert.bind(1, .{ .integer = @intCast(line.len) });
        var result = try insert.execute();
        result.close(gpa);
    }
    try db.commitTransaction();
}

/// Adds one to a counter. Runs again if somebody else was faster.
fn addOne(gpa: std.mem.Allocator, db: *silica.Database) !void {
    while (true) {
        addOneOnce(gpa, db) catch |err| switch (err) {
            error.SerializationFailure => continue,
            else => return err,
        };
        return;
    }
}

fn addOneOnce(gpa: std.mem.Allocator, db: *silica.Database) !void {
    try db.beginTransaction(.repeatable_read);
    errdefer db.rollbackTransaction() catch {};
    var result = try db.exec("UPDATE counter SET n = n + 1");
    result.close(gpa);
    try db.commitTransaction();
}

/// Reads a CSV file into a table, and gives the number of its rows.
fn load(db: *silica.Database, file: *std.Io.Reader) !u64 {
    return db.copyFrom("COPY log (line, length) FROM STDIN WITH (FORMAT csv, HEADER)", file);
}

/// Does each job as soon as somebody says that there is one.
fn work(arena: std.mem.Allocator, db: *silica.Database, out: *std.Io.Writer) !void {
    var result = try db.exec("LISTEN jobs");
    result.close(db.allocator);
    while (try db.awaitNotification(arena, .none)) |received| {
        if (std.mem.eql(u8, received.payload, "stop")) return;
        try out.print("{s}\n", .{received.payload});
    }
}

fn run(db: *silica.Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(db.allocator);
}

test "rows, values and transactions" {
    const gpa = testing.allocator;
    var db = try silica.Database.open(testing.io, gpa, ":memory:", .{});
    defer db.close();
    try run(&db, "CREATE TABLE log (line TEXT PRIMARY KEY, length INTEGER)");
    try addLines(gpa, &db, &.{ "one", "three" });
    try testing.expectError(error.UniqueConstraintViolation, addLines(gpa, &db, &.{ "two", "one" }));

    var file: std.Io.Reader = .fixed("line,length\n\"a, b\",\n");
    try testing.expectEqual(1, try load(&db, &file));

    var buffer: [256]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    try printRows(gpa, &db, "SELECT line, length, DATE '1970-01-02' AS d FROM log ORDER BY line", &out);
    try printRows(gpa, &db, "UPDATE log SET length = 4 WHERE length IS NULL", &out);
    try testing.expectEqualStrings(
        \\line = a, b
        \\length = NULL
        \\d = 1 days since 1970
        \\line = one
        \\length = 3
        \\d = 1 days since 1970
        \\line = three
        \\length = 5
        \\d = 1 days since 1970
        \\1 rows changed
        \\
    , out.buffered());
}

test "a session hears another one" {
    const gpa = testing.allocator;
    var db = try silica.Database.open(testing.io, gpa, ":memory:", .{});
    defer db.close();
    var other = try db.openSession(gpa, .{});
    defer other.close();
    try run(&db, "CREATE TABLE counter (n INTEGER)");
    try run(&db, "INSERT INTO counter VALUES (0)");
    try addOne(gpa, &other);

    // What is said before anybody listens is lost, so the session listens first.
    try run(&db, "LISTEN jobs");
    try run(&other, "NOTIFY jobs, 'clean the kitchen'");
    try run(&other, "NOTIFY jobs, 'stop'");
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var buffer: [256]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    try work(arena.allocator(), &db, &out);
    try printRows(gpa, &db, "SELECT n FROM counter", &out);
    try testing.expectEqualStrings("clean the kitchen\nn = 1\n", out.buffered());
}

fn addForever(io: std.Io, added: *i64) !void {
    var db = try silica.Database.open(io, testing.allocator, "program.db", .{});
    defer db.close();
    try run(&db, "CREATE TABLE IF NOT EXISTS log (id SERIAL PRIMARY KEY)");
    while (true) : (added.* += 1) try run(&db, "INSERT INTO log DEFAULT VALUES");
}

fn countAdded(io: std.Io) !i64 {
    var db = try silica.Database.open(io, testing.allocator, "program.db", .{});
    defer db.close();
    var result = try db.exec("SELECT count(*) FROM log");
    defer result.close(testing.allocator);
    var row = (try result.rows.?.next()).?;
    defer row.deinit();
    return row.values[0].integer;
}

test "what was added is there after a power cut" {
    testing.log_level = .err; // The database warns of each commit that fails.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const machine = try silica.testing.Machine.create(testing.allocator, testing.io, tmp.dir, 17);
    defer machine.destroy();

    var added: i64 = 0; // What the program has promised
    machine.cutPowerAfter(100); // changes of files: writes, syncs, new files
    addForever(machine.io(), &added) catch |err| if (!machine.isOff()) return err;
    try machine.restart();
    try testing.expect(try countAdded(machine.io()) >= added);
}
