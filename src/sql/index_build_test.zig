//! New indexes for tables that have rows already.

const std = @import("std");

const Session = @import("answer_test.zig").Session;
const expectIndexesMatchTable = @import("index_check.zig").expectIndexesMatchTable;

test "an index gets the entries of all rows, however much memory it may use" {
    for ([_][]const u8{ "64kB", "64MB" }) |memory| {
        errdefer std.log.err("{s}", .{memory});
        var session: Session = try .init(&.{
            "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT, c INTEGER[])",
            // Values that come in no order, some of them more than once or longer than a key.
            \\INSERT INTO t SELECT i, (i * 7919) % 1000, CASE WHEN i % 10 = 0 THEN NULL
            \\ELSE repeat(md5(i::TEXT), 1 + (i % 50) / 49 * 40) END, ARRAY[i % 90, i % 90, i / 3]
            \\FROM generate_series(1, 2000) AS i
            ,
        });
        defer session.deinit();
        const set = "SELECT set_config('maintenance_work_mem', '{s}', false)";
        var buffer: [100]u8 = undefined;
        try session.expect(try std.fmt.bufPrint(&buffer, set, .{memory}), memory);
        for ([_][]const u8{
            "CREATE INDEX ON t (a)",
            "CREATE INDEX ON t (b DESC, a) WHERE id % 3 = 0",
            "CREATE UNIQUE INDEX ON t (b)",
            "CREATE UNIQUE INDEX ON t (a, id) INCLUDE (b)",
            "CREATE INDEX ON t (lower(b))",
            "CREATE INDEX ON t USING gin (c)",
        }) |sql| try session.run(sql);
        try std.testing.expectEqual(2000, try expectIndexesMatchTable(&session.db, "t"));
        try session.run("REINDEX TABLE t");
        try std.testing.expectEqual(2000, try expectIndexesMatchTable(&session.db, "t"));
        try session.expect("SELECT count(*) FROM t WHERE a = 7", "2");
        try session.expect("SELECT count(*) FROM t WHERE c @> ARRAY[3, 31]", "1");

        // Rows go on where the index ends, and into the middle of it.
        try session.run("INSERT INTO t VALUES (2001, 2000, 'z'), (2002, 5, 'm')");
        const twice = "INSERT INTO t VALUES (0, 0, 'm')";
        try session.expectError(error.UniqueConstraintViolation, twice);
        try std.testing.expectEqual(2002, try expectIndexesMatchTable(&session.db, "t"));
    }
}

test "a unique index says which values are there twice" {
    for ([_][]const u8{ "64kB", "64MB" }) |memory| {
        errdefer std.log.err("{s}", .{memory});
        var session: Session = try .init(&.{
            "CREATE TABLE t (a INTEGER, b TEXT)",
            "INSERT INTO t SELECT i, md5(i::TEXT) FROM generate_series(1, 4000) AS i",
            "INSERT INTO t VALUES (5000, NULL), (5001, NULL), (2, 'x')",
        });
        defer session.deinit();
        const set = "SELECT set_config('maintenance_work_mem', '{s}', false)";
        var buffer: [100]u8 = undefined;
        try session.expect(try std.fmt.bufPrint(&buffer, set, .{memory}), memory);
        try session.run("CREATE UNIQUE INDEX ON t (b)");
        const failure = try session.failureOf("CREATE UNIQUE INDEX u ON t (a)");
        try std.testing.expectEqualStrings("23505", failure.sqlstate);
        const text = "could not create unique index \"u\"";
        try std.testing.expectEqualStrings(text, failure.message);
        try std.testing.expectEqualStrings("Key (a)=(2) is duplicated.", failure.detail);
        // Nothing of it is left.
        try session.run("INSERT INTO t VALUES (2, 'y')");
        try session.run("CREATE INDEX u ON t (a)");
        try session.expect("SELECT count(*) FROM t WHERE a = 2", "3");
    }
}
