//! One session of a database in a process of its own, for tests of what a reopen finds.
//!
//! Usage: session DATABASE SCRIPT [nowal] [kill] [cache=PAGES] [log=PAGES] [page=BYTES]
//!
//! Runs the statements of the script, one per line, and prints one line for each:
//! `ok <rows affected>`, `err <error>` or `rows <value>|<value>;<value>|<value>`.
//! A line is written before the next statement starts.
//! With `kill`, the process ends without closing the database.
//!
//! Two sessions inside one process are not enough. Silica keeps some state per process, and a
//! test that opens a file twice in a row can pass although a second program would find it broken.

const builtin = @import("builtin");
const std = @import("std");
const silica = @import("silica");
const Database = silica.engine.Database;
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) return error.MissingArgument;

    var options: silica.engine.OpenOptions = .{};
    var is_killed = false;
    for (args[3..]) |arg| {
        if (std.mem.eql(u8, arg, "nowal")) {
            options.wal_mode = false;
        } else if (std.mem.eql(u8, arg, "kill")) {
            is_killed = true;
        } else if (std.mem.startsWith(u8, arg, "cache=")) {
            options.cache_size = try std.fmt.parseInt(u32, arg["cache=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "log=")) {
            options.write_back_pages = try std.fmt.parseInt(u32, arg["log=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "page=")) {
            options.page_size = try std.fmt.parseInt(u32, arg["page=".len..], 10);
        } else return error.UnknownArgument;
    }

    var output_buffer: [64 * 1024]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &output_buffer);
    const script =
        try Io.Dir.cwd().readFileAlloc(io, args[2], init.arena.allocator(), .unlimited);

    // As the shell. The allocator that finds mistakes keeps the memory between the rows of a large
    // result, until Linux has no room for another mapping.
    const gpa = if (builtin.mode == .debug) init.gpa else std.heap.smp_allocator;
    var db = try Database.open(io, gpa, args[1], options);
    var statements = std.mem.tokenizeScalar(u8, script, '\n');
    while (statements.next()) |sql| {
        try execute(&db, gpa, sql, &stdout.interface);
        try stdout.interface.flush();
    }

    if (is_killed) std.process.exit(0);
    db.close();
}

fn execute(
    db: *Database,
    allocator: std.mem.Allocator,
    sql: []const u8,
    output: *Io.Writer,
) !void {
    var result = db.exec(sql) catch |err| return output.print("err {t}\n", .{err});
    defer result.close(allocator);

    const rows = result.rows orelse return output.print("ok {d}\n", .{result.rows_affected});
    try output.writeAll("rows ");
    var is_first = true;
    while (true) {
        var row = rows.next() catch |err| {
            try output.print("err {t}", .{err});
            break;
        } orelse break;
        defer row.deinit();
        if (!is_first) try output.writeByte(';');
        is_first = false;
        for (row.values, 0..) |value, i| {
            if (i > 0) try output.writeByte('|');
            try printValue(allocator, value, output);
        }
    }
    try output.writeByte('\n');
}

fn printValue(
    allocator: std.mem.Allocator,
    value: silica.executor.Value,
    output: *Io.Writer,
) !void {
    const text = switch (value) {
        .null_value => return output.writeAll("NULL"),
        // As in PostgreSQL.
        .boolean => |is_true| return output.writeByte(if (is_true) 't' else 'f'),
        else => try silica.cast.format(allocator, value),
    };
    defer allocator.free(text);
    try output.writeAll(text);
}
