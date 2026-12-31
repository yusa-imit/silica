//! Opening files that older versions of Silica have written.
//!
//! The files in `testdata` were copied while the old version still had them open, so they are what
//! a killed process leaves: commits that are only in the log, and a transaction without an end.
//!
//! `v1` is from the source at b4a7ae1, which writes the format of v1.0.1. The indexes for UNIQUE,
//! which v1.0.1 did not make, were switched off. `v2` is from cab26cf, the last commit with that
//! format; no release has it. `v2_0_0` was closed, so it has no log. Its format is the present one,
//! but its tables have no names for their constraints, and the counters of their columns no names
//! either: those are in `v2_0_0_numbers`.

const std = @import("std");
const answer_test = @import("answer_test.zig");
const database_files = @import("../storage/database_files.zig");
const engine = @import("engine.zig");
const file_info = @import("../storage/file_info.zig");
const index_check = @import("index_check.zig");
const FaultyDisk = @import("../tx/faulty_disk.zig").FaultyDisk;
const Database = engine.Database;
const Io = std.Io;
const Session = answer_test.Session;
const allocator = std.testing.allocator;
const io = std.testing.io;

const OldFiles = struct { database: []const u8, wal: ?[]const u8 = null };
const v1: OldFiles = .{
    .database = @embedFile("testdata/v1.bin"),
    .wal = @embedFile("testdata/v1_wal.bin"),
};
const v2: OldFiles = .{
    .database = @embedFile("testdata/v2.bin"),
    .wal = @embedFile("testdata/v2_wal.bin"),
};
const v2_0_0: OldFiles = .{ .database = @embedFile("testdata/v2_0_0.bin") };
const v2_0_0_numbers: OldFiles = .{ .database = @embedFile("testdata/v2_0_0_numbers.bin") };
const v2_0_0_types: OldFiles = .{ .database = @embedFile("testdata/v2_0_0_types.bin") };

/// A directory with an old database in it.
const Fixture = struct {
    tmp: std.testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    path: []const u8,
    kept_path: []const u8,

    fn init(files: OldFiles) !Fixture {
        std.testing.log_level = .err; // An upgrade tells what it finds as a warning.
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        var arena: std.heap.ArenaAllocator = .init(allocator);
        errdefer arena.deinit();
        const directory = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
        const path = try std.fs.path.join(arena.allocator(), &.{ directory, "old.db" });
        // An arena that was copied does not free what the first one takes after that.
        const kept_path = try std.mem.concat(arena.allocator(), u8, &.{ path, "-v1" });
        const self: Fixture = .{
            .tmp = tmp,
            .arena = arena,
            .path = path,
            .kept_path = kept_path,
        };
        try self.writeOldFiles(files);
        return self;
    }

    fn deinit(self: *Fixture) void {
        self.arena.deinit();
        self.tmp.cleanup();
    }

    fn writeOldFiles(self: *const Fixture, files: OldFiles) !void {
        try self.tmp.dir.writeFile(io, .{ .sub_path = "old.db", .data = files.database });
        if (files.wal) |wal| {
            try self.tmp.dir.writeFile(io, .{ .sub_path = "old.db-wal", .data = wal });
        }
    }

    fn open(self: *const Fixture) !Session {
        return .{ .db = try Database.open(io, allocator, self.path, .{ .cache_size = 64 }) };
    }

    fn fileCount(self: *const Fixture) !usize {
        var count: usize = 0;
        var entries = self.tmp.dir.iterate();
        while (try entries.next(io)) |entry| {
            // An old log whose header is damaged is set aside, also when nothing in it is needed.
            if (!std.mem.endsWith(u8, entry.name, "-wal.bak")) count += 1;
        }
        return count;
    }
};

fn expectIndexes(session: *Session, table_name: []const u8, count: usize) !void {
    const table = try session.db.catalog.getTable(table_name);
    defer table.deinit(allocator);
    try std.testing.expectEqual(count, table.indexes.len);
    _ = try index_check.expectIndexesMatchTable(&session.db, table_name);
}

fn expectV1(session: *Session) !void {
    // The values have the types of their columns, unless something would be lost. In v1.0.x, '1'
    // and 1 were two values of an INTEGER column: of that row, only the key stays as it was.
    try session.expect("SELECT typeof(id), CAST(id AS TEXT), typeof(d), CAST(d AS TEXT), " ++
        "typeof(b), CAST(b AS TEXT), r FROM types", "integer|1|date|2024-01-31|boolean|true|5;" ++
        "integer|2|date|2024-01-31|null|NULL|0.5;" ++
        "text|1|date|2024-01-31|integer|7|7;" ++
        "integer|4|text|?|boolean|true|2");
    try session.expect("SELECT r FROM types WHERE id = 2 AND d = '2024-01-31'", "0.5");
    try session.expect("SELECT count(*) FROM types WHERE d = '2024-01-31'", "3");
    try session.expect("SELECT d FROM types WHERE r = 5", "2024-01-31");
    try session.expect("SELECT * FROM numbers ORDER BY id", "1|1.5|a|{1,2};2|2|b|{2};3|1.50|a|{3}");
    try session.expect("SELECT id FROM numbers WHERE n = 1.5 ORDER BY id", "1;3");
    try session.expect("SELECT id FROM numbers WHERE tags @> ARRAY[2] ORDER BY id", "1;2");
    try session.expect("SELECT * FROM documents ORDER BY id", "1|{\"a\": [1.0], \"b\": 1}|" ++
        "{\"b\":1};2|[10, 2]| 1 ;3|NULL|NULL");
    try session.expect("SELECT id FROM documents WHERE b = '{\"b\":1,\"a\":[1]}'", "1");

    // Rows on many pages, and none that was deleted, changed or taken back.
    try session.expect("SELECT count(*), sum(id), max(length(v)) FROM rows", "175|189092|3000");
    try session.expect("SELECT v FROM rows WHERE id = 2", "changed");
    try session.expect("SELECT v FROM rows WHERE id = 1198", "row 198");
    try session.expect("SELECT count(*) FROM rows WHERE n = 6", "0");
    try session.expect("SELECT id FROM small ORDER BY id", "1;2;3");

    // What was only in the log, but not the transaction that did not end.
    try session.expect("SELECT * FROM last ORDER BY id", "1;2");
    try session.expect("SELECT * FROM audit", "9");

    // The schema has two pages, and v1.0.x found only the entries of the first one after a split.
    for (0..12) |i| {
        var buffer: [64]u8 = undefined;
        const sql = try std.fmt.bufPrint(&buffer, "SELECT count(*) FROM filler_{d}", .{i});
        try session.expect(sql, "0");
    }

    // Constraints that nothing kept have indexes, with the rows that break them.
    try expectIndexes(session, "types", 3);
    try expectIndexes(session, "numbers", 4);
    try expectIndexes(session, "constraints", 3);
    try expectIndexes(session, "pairs", 2);
    try expectIndexes(session, "rows", 1);
    try session.expect("SELECT * FROM constraints ORDER BY id", "1|1|x|5;2|1|x|5;3|1|NULL|6");
    try session.expect("SELECT * FROM pairs ORDER BY n, b", "1|1|1;1|2|1;1|1|2;NULL|5|2");
}

test "a file of v1.0.x opens with everything that is in it" {
    var fixture = try Fixture.init(v1);
    defer fixture.deinit();
    for (0..2) |_| {
        var session = try fixture.open();
        defer session.deinit();
        try expectV1(&session);
    }
    // The new file and the old one, without a log.
    try std.testing.expectEqual(2, try fixture.fileCount());

    // The old file is as good as before.
    try database_files.delete(fixture.path);
    try Io.Dir.cwd().rename(fixture.kept_path, Io.Dir.cwd(), fixture.path, io);
    var session = try fixture.open();
    defer session.deinit();
    try expectV1(&session);
}

test "a file of v1.0.x keeps its constraints after it was opened" {
    var fixture = try Fixture.init(v1);
    defer fixture.deinit();
    var session = try fixture.open();
    defer session.deinit();
    for ([_][]const u8{
        "INSERT INTO constraints VALUES (4, 1, 'x', 7)",
        "INSERT INTO constraints VALUES (4, 2, 'x', 6)",
        "INSERT INTO pairs VALUES (1, 2, 9)",
        "INSERT INTO numbers VALUES (4, 1.500, 'c', NULL)",
        "INSERT INTO rows VALUES (1198, '', 0)",
        // There are rows with the same value, and it does not forget them.
        "REINDEX TABLE numbers",
    }) |sql| try session.expectError(error.UniqueConstraintViolation, sql);
    try session.expectError(error.ConstraintViolation, "INSERT INTO pairs VALUES (3, NULL, 9)");
    try session.run("DELETE FROM numbers WHERE id = 3");
    try session.run("REINDEX TABLE numbers");

    try session.run("DELETE FROM pairs WHERE n = 1");
    try session.expect("SELECT * FROM audit", "9;1;1");
    // v1.0.x stored that there is a DEFAULT, but not which one.
    try session.run("INSERT INTO defaults (id) VALUES (1)");
    try session.run("ALTER TABLE defaults ALTER COLUMN n SET DEFAULT 4");
    try session.run("INSERT INTO defaults (id) VALUES (2)");
    try session.expect("SELECT * FROM defaults ORDER BY id", "1|NULL;2|4");
    try expectIndexes(&session, "pairs", 2);
}

fn expectV2(session: *Session) !void {
    try session.expect("SELECT id, n, d, length(s), tags FROM t ORDER BY id", "1|1.50|" ++
        "2024-01-31|1|{1,2};2|2|NULL|1500|{2};3|3|NULL|1|NULL");
    try session.expect("SELECT s, n FROM t WHERE s = 'a'", "a|1.50");
    try session.expect("SELECT id FROM t WHERE tags @> ARRAY[2] ORDER BY id", "1;2");
    try session.expect("SELECT * FROM child ORDER BY id", "1;2");
    try expectIndexes(session, "t", 4);
}

test "a file between v1.0.x and the present format opens with everything that is in it" {
    var fixture = try Fixture.init(v2);
    defer fixture.deinit();
    for (0..2) |_| {
        var session = try fixture.open();
        defer session.deinit();
        try expectV2(&session);
        try session.expectError(
            error.ForeignKeyViolation,
            "INSERT INTO child VALUES (9)",
        );
    }
}

fn expectConstraintNames(session: *Session, table_name: []const u8, wanted: []const u8) !void {
    const table = try session.db.catalog.getTable(table_name);
    defer table.deinit(allocator);
    var names: std.Io.Writer.Allocating = .init(allocator);
    defer names.deinit();
    for (table.constraints, 0..) |*constraint, i| {
        if (i > 0) try names.writer.writeAll("|");
        try names.writer.writeAll(constraint.name);
    }
    try std.testing.expectEqualStrings(wanted, names.written());
}

test "a file of v2.0.0 has the version of this one after the first change" {
    var fixture = try Fixture.init(v2_0_0);
    defer fixture.deinit();
    for ([_]u32{ 3, 3, file_info.format_version, file_info.format_version }, 0..) |version, i| {
        var session = try fixture.open();
        defer session.deinit();
        // Who only looks can go back.
        try session.expect("SELECT count(*) >= 0 FROM shop", "t");
        const facts = try session.db.storage.facts(io);
        try std.testing.expectEqual(version, facts.format_version);
        if (i == 1) try session.run("CREATE TABLE own (id INTEGER)");
    }
}

test "the constraints of a file of v2.0.0 have the names that they would get today" {
    var fixture = try Fixture.init(v2_0_0);
    defer fixture.deinit();
    for (0..2) |round| {
        var session = try fixture.open();
        defer session.deinit();
        try expectConstraintNames(&session, "shop", "shop_pkey|shop_code_key|shop_Up To_key|" ++
            "shop_a_b_key|shop_check|shop_check1|shop_code_check");
        try expectConstraintNames(&session, "sale", "sale_pkey|sale_shop_fkey|sale_code_fkey");
        try expectConstraintNames(&session, "late", "late_pkey|late_n_check");
        try expectIndexes(&session, "shop", 5);
        try expectIndexes(&session, "sale", 2);
        for ([_]struct { []const u8, []const u8 }{
            .{ "INSERT INTO shop VALUES (1, 'z', 3, 4, 8)", "shop_pkey" },
            .{ "INSERT INTO shop VALUES (3, 'x', 3, 4, 8)", "shop_code_key" },
            .{ "INSERT INTO shop VALUES (3, 'z', 1, 2, 8)", "shop_a_b_key" },
            .{ "INSERT INTO shop VALUES (3, 'z', 3, 4, 7)", "shop_Up To_key" },
            .{ "INSERT INTO shop VALUES (3, 'z', 3, 3, 8)", "shop_check" },
            .{ "INSERT INTO sale VALUES (1, 2, 'x')", "sale_id" },
            .{ "INSERT INTO sale VALUES (4, 9, 'x')", "sale_shop_fkey" },
            .{ "DELETE FROM plan WHERE id = 1", "plan_follows_fkey" },
            .{ "INSERT INTO late VALUES (2, 0)", "late_n_check" },
        }) |case| {
            const sql, const constraint = case;
            const failure = try session.failureOf(sql);
            try std.testing.expectEqualStrings(constraint, failure.object.constraint);
        }
        // Another record of the same table.
        if (round == 0) try session.run("CREATE INDEX shop_a ON shop (a)");
        if (round == 0) try session.run("DROP INDEX shop_b");
    }
    // It was not copied.
    try std.testing.expectError(error.FileNotFound, fixture.tmp.dir.access(io, "old.db-v1", .{}));

    var session = try fixture.open();
    defer session.deinit();
    try session.run("ALTER TABLE shop DROP CONSTRAINT shop_a_b_key");
    try session.run("INSERT INTO shop VALUES (3, 'z', 1, 2, 8)");
    // A name stays when the table gets another one.
    try session.run("ALTER TABLE shop RENAME TO store");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO store VALUES (4, 'w', 1, 2, 8)",
    );
    try expectConstraintNames(&session, "store", "shop_pkey|shop_code_key|shop_Up To_key|" ++
        "shop_check|shop_check1|shop_code_check");
    try session.run("INSERT INTO store VALUES (3, 'v', 1, 2, 9) ON CONFLICT ON CONSTRAINT " ++
        "shop_pkey DO UPDATE SET code = excluded.code");
    try session.expect("SELECT code FROM store WHERE id = 3", "v");
}

// Made with:
//     CREATE TABLE a (id SERIAL PRIMARY KEY, x TEXT);
//     INSERT INTO a (x) VALUES ('a'), ('b'), ('c');
//     DELETE FROM a WHERE id = 3;
//     CREATE TABLE b (id INTEGER PRIMARY KEY AUTOINCREMENT, n SERIAL);
//     INSERT INTO b VALUES (100, 7);
//     CREATE TABLE "Two words" ("Id" SERIAL, x TEXT);
//     CREATE TABLE a_id_seq (x INTEGER);
test "the counters of a file of v2.0.0 are sequences, and go on" {
    var fixture = try Fixture.init(v2_0_0_numbers);
    defer fixture.deinit();
    const names = "SELECT pg_get_serial_sequence('a', 'id'), pg_get_serial_sequence('b', 'id'), " ++
        "pg_get_serial_sequence('b', 'n'), pg_get_serial_sequence('\"Two words\"', 'Id')";
    // The table a_id_seq was there first.
    const wanted = "public.a_id_seq1|public.b_id_seq|public.b_n_seq|public.\"Two words_Id_seq\"";
    {
        var session = try fixture.open();
        defer session.deinit();
        try session.expect(names, wanted);
        try session.expectError(
            error.UniqueConstraintViolation,
            "INSERT INTO b VALUES (DEFAULT, 1), (100, 1)",
        );
        try session.expect("INSERT INTO a (x) VALUES ('d') RETURNING id", "4");
        // The one that failed has taken 101.
        try session.expect("INSERT INTO b DEFAULT VALUES RETURNING id, n", "102|8");
        try session.expect("SELECT nextval('b_n_seq')", "9");
        try session.expect("INSERT INTO \"Two words\" (x) VALUES ('a') RETURNING \"Id\"", "1");
    }
    var session = try fixture.open();
    defer session.deinit();
    try session.expect(names, wanted);
    try session.run("ALTER SEQUENCE a_id_seq1 RENAME TO numbers");
    try session.run("ALTER TABLE b DROP COLUMN n");
    try session.expect("INSERT INTO a (x) VALUES ('e') RETURNING id", "5");
    try session.expect("SELECT nextval('numbers'), nextval('b_id_seq')", "6|103");
    try session.expectError(error.InvalidArgument, "SELECT nextval('b_n_seq')");
}

// Made with:
//     CREATE TYPE Mood AS ENUM ('sad', 'ok', 'it''s');
//     CREATE TYPE color AS ENUM ('red');
//     CREATE TABLE t (id INTEGER PRIMARY KEY, x TEXT);
//     INSERT INTO t VALUES (1, 'ok'), (2, 'it''s');
test "columns can have the types of a file of v2.0.0" {
    var fixture = try Fixture.init(v2_0_0_types);
    defer fixture.deinit();
    {
        var session = try fixture.open();
        defer session.deinit();
        try session.expect("SELECT enum_range(NULL::Mood)", "{sad,ok,it's}");
        try session.run("ALTER TABLE t ALTER COLUMN x TYPE Mood USING x::Mood, ADD COLUMN c color");
        try session.run("ALTER TYPE Mood ADD VALUE 'fine' AFTER 'ok'");
        try session.run("INSERT INTO t VALUES (3, 'sad', 'red'), (4, 'fine', NULL)");
        try session.expectError(error.InvalidValue, "INSERT INTO t VALUES (5, 'nope')");
    }
    var session = try fixture.open();
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY x", "3|sad|red;1|ok|NULL;4|fine|NULL;2|it's|NULL");
    try session.expect("SELECT id FROM t WHERE x > 'ok' ORDER BY id", "2;4");
    try session.expectError(error.TableNotFound, "DROP TYPE nope");
    try session.run("DROP TYPE Mood CASCADE");
    try session.expect("SELECT * FROM t WHERE id = 3", "3|red");
}

test "when the disk fails during an upgrade, the old file stays and the next one succeeds" {
    var disk: FaultyDisk = .init();
    defer disk.deinit();
    const broken_io = disk.io();
    for ([_]bool{ true, false }) |has_links| {
        var fixture = try Fixture.init(v2);
        defer fixture.deinit();
        disk.has_links = has_links;

        var skip_count: usize = 0;
        while (true) : (skip_count += 1) {
            errdefer std.log.err("after {d} changes", .{skip_count});
            Io.Dir.cwd().deleteFile(io, fixture.kept_path) catch {};
            try database_files.delete(fixture.path);
            try fixture.writeOldFiles(v2);
            // Nothing works from there on, so what is left is also what a killed process leaves.
            disk.failNext(skip_count, std.math.maxInt(usize));
            if (Database.open(broken_io, allocator, fixture.path, .{ .cache_size = 64 })) |db| {
                var opened = db;
                const has_failed = disk.hasFailed();
                disk.heal();
                opened.close();
                if (!has_failed) break;
            } else |_| {}
            disk.heal();
            var session = try fixture.open();
            defer session.deinit();
            try expectV2(&session);
            const kept = try fixture.tmp.dir.readFileAlloc(io, "old.db-v1", allocator, .unlimited);
            defer allocator.free(kept);
            try std.testing.expect(std.mem.startsWith(u8, kept, "SLCA"));
        }
        try std.testing.expect(skip_count > 30);
        try std.testing.expectEqual(2, try fixture.fileCount());
    }
}

test "an upgrade does not replace a file that has the name for the old one" {
    var fixture = try Fixture.init(v2);
    defer fixture.deinit();
    try fixture.tmp.dir.writeFile(io, .{ .sub_path = "old.db-v1", .data = "something else" });
    try std.testing.expectError(error.PathAlreadyExists, fixture.open());
    try std.testing.expectEqual(2, try fixture.fileCount());

    try Io.Dir.cwd().deleteFile(io, fixture.kept_path);
    var session = try fixture.open();
    defer session.deinit();
    try expectV2(&session);
}
