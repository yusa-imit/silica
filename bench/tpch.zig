//! `zig build tpch`: how long 22 questions about sales take, which are those of TPC-H.
//!
//! The tables are smaller and simpler ones, so the times are none of TPC-H.

const std = @import("std");
const Io = std.Io;

const silica = @import("silica");
const Database = silica.engine.Database;
const StatementIterator = silica.tokenizer.StatementIterator;

const common = @import("common.zig");

/// The best of so many runs counts, as the first one also reads the pages.
const runs_max = 3;

pub fn main(init: std.process.Init) !void {
    var own: common.TemporaryFile = try .open(init.io, init.gpa, "tpch.db", .{});
    defer own.close();
    const start = Io.Clock.awake.now(init.io);
    var tables: StatementIterator = .init(@embedFile("tpch_tables.sql"));
    while (tables.next()) |sql| try common.run(&own.db, sql);
    std.debug.print("Tables: {d:.0} ms\n\n", .{millisecondsSince(init.io, start)});
    std.debug.print("Query   Rows        ms\n", .{});

    var total_ms: f64 = 0;
    var number: u32 = 1;
    var queries: StatementIterator = .init(@embedFile("tpch_queries.sql"));
    while (queries.next()) |sql| : (number += 1) {
        const rows, const best_ms = try measure(init.io, &own.db, sql);
        std.debug.print("{d:5} {d:6} {d:9.2}\n", .{ number, rows, best_ms });
        total_ms += best_ms;
    }
    std.debug.print("  all        {d:9.2}\n", .{total_ms});
}

/// How many rows a query gives, and how many milliseconds it takes to get all of them.
fn measure(io: Io, db: *Database, sql: []const u8) !struct { u64, f64 } {
    var rows: u64 = 0;
    var best_ms: f64 = std.math.inf(f64);
    for (0..runs_max) |_| {
        const start = Io.Clock.awake.now(io);
        var result = try db.exec(sql);
        defer result.close(db.allocator);
        rows = try common.countRows(&result);
        best_ms = @min(best_ms, millisecondsSince(io, start));
    }
    return .{ rows, best_ms };
}

fn millisecondsSince(io: Io, start: Io.Timestamp) f64 {
    const elapsed = start.durationTo(Io.Clock.awake.now(io));
    return @as(f64, @floatFromInt(elapsed.toNanoseconds())) / std.time.ns_per_ms;
}
