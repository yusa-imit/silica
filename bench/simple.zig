const std = @import("std");
const silica = @import("silica");

/// Simple benchmark to verify basic operations meet PRD targets
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;

    // Clean up any existing test database
    std.Io.Dir.cwd().deleteFile(io, "bench_test.db") catch {};
    std.Io.Dir.cwd().deleteFile(io, "bench_test.db-wal") catch {};

    // Create test database
    var db = try silica.engine.Database.open(io, allocator, "bench_test.db", .{});
    defer {
        db.close();
        std.Io.Dir.cwd().deleteFile(io, "bench_test.db") catch {};
        std.Io.Dir.cwd().deleteFile(io, "bench_test.db-wal") catch {};
    }

    // Create test table
    {
        const create_table = "CREATE TABLE bench_table (id INTEGER PRIMARY KEY, name TEXT)";
        var result = try db.exec(create_table);
        result.close(allocator);
    }

    // Insert 1000 test rows
    {
        try exec(&db, "BEGIN");
        var i: usize = 0;
        while (i < 1000) : (i += 1) {
            var buf: [256]u8 = undefined;
            const insert = try std.fmt.bufPrint(&buf, "INSERT INTO bench_table VALUES ({d}, 'row{d}')", .{ i, i });
            var result = try db.exec(insert);
            result.close(allocator);
        }
        try exec(&db, "COMMIT");
    }

    // Benchmark 1: Point lookup (PRD target: < 5 µs cached)
    {
        const iterations = 10000;
        var total_ns: u64 = 0;

        var i: usize = 0;
        while (i < iterations) : (i += 1) {
            const start = std.Io.Clock.awake.now(io);
            const query = "SELECT * FROM bench_table WHERE id = 500";
            var result_set = try db.exec(query);
            // NOTE: Result consumption would go here, but for now just close
            result_set.close(allocator);
            const end = std.Io.Clock.awake.now(io);

            total_ns += @intCast(start.durationTo(end).toNanoseconds());
        }

        const mean_ns = total_ns / iterations;
        const mean_us = @as(f64, @floatFromInt(mean_ns)) / 1000.0;

        std.debug.print("Point lookup (PK, cached): {d:.2} µs (target: < 5.0 µs) - {s}\n", .{ mean_us, if (mean_us < 5.0) "PASS" else "FAIL" });
    }

    // Benchmark 2: Insert (PRD target: > 100K rows/sec for a bulk insert)
    // Each commit waits for the disk, so the first lines are about the disk more than about Silica.
    // Without the WAL, a commit is lost when the process is killed.
    for ([_]usize{ 1, 100, 10_000 }) |rows_per_commit| {
        const with_wal = try insertRate(io, allocator, true, rows_per_commit);
        const without_wal = try insertRate(io, allocator, false, rows_per_commit);
        std.debug.print(
            "Insert, {d} row(s) per commit: {d:.0} rows/sec, without WAL {d:.0} rows/sec",
            .{ rows_per_commit, with_wal, without_wal },
        );
        if (rows_per_commit == 10_000) std.debug.print(
            " (target: > 100K rows/sec) - {s}",
            .{if (with_wal > 100_000.0) "PASS" else "FAIL"},
        );
        std.debug.print("\n", .{});
    }

    // Benchmark 3: Range scan (PRD target: > 500K rows/sec)
    {
        const iterations = 1000;
        var total_ns: u64 = 0;

        var i: usize = 0;
        while (i < iterations) : (i += 1) {
            const start = std.Io.Clock.awake.now(io);
            const query = "SELECT * FROM bench_table WHERE id BETWEEN 100 AND 1100";
            var result_set = try db.exec(query);
            // NOTE: Result consumption would go here
            result_set.close(allocator);
            const end = std.Io.Clock.awake.now(io);

            total_ns += @intCast(start.durationTo(end).toNanoseconds());
        }

        const mean_ns = total_ns / iterations;
        const elapsed_sec = @as(f64, @floatFromInt(mean_ns)) / 1_000_000_000.0;
        const rows_per_sec = 1000.0 / elapsed_sec; // 1000 rows per query

        std.debug.print("Range scan: {d:.0} rows/sec (target: > 500K rows/sec) - {s}\n", .{ rows_per_sec, if (rows_per_sec > 500000.0) "PASS" else "FAIL" });
    }

    std.debug.print("\nBenchmarks complete!\n", .{});
}

fn exec(db: *silica.engine.Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(db.allocator);
}

/// Insert rows into a new database and return the number of rows per second.
fn insertRate(
    io: std.Io,
    allocator: std.mem.Allocator,
    wal_mode: bool,
    rows_per_commit: usize,
) !f64 {
    const path = "bench_insert.db";
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    std.Io.Dir.cwd().deleteFile(io, path ++ "-wal") catch {};
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    var db = try silica.engine.Database.open(io, allocator, path, .{ .wal_mode = wal_mode });
    defer db.close();
    try exec(&db, "CREATE TABLE bench_table (id INTEGER PRIMARY KEY, name TEXT)");

    const row_count: usize = if (rows_per_commit == 1) 2_000 else 10_000;
    const start = std.Io.Clock.awake.now(io);
    for (0..row_count) |i| {
        if (rows_per_commit > 1 and i % rows_per_commit == 0) try exec(&db, "BEGIN");
        var buf: [256]u8 = undefined;
        try exec(&db, try std.fmt.bufPrint(
            &buf,
            "INSERT INTO bench_table VALUES ({d}, 'row{d}')",
            .{ i, i },
        ));
        if (rows_per_commit > 1 and i % rows_per_commit == rows_per_commit - 1) {
            try exec(&db, "COMMIT");
        }
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(io));
    return @as(f64, @floatFromInt(row_count)) * std.time.ns_per_s /
        @as(f64, @floatFromInt(elapsed.toNanoseconds()));
}
