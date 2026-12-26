//! What a database contains after it was closed and opened again, with each session in a new
//! process. See `session.zig` for why.

const std = @import("std");
const session_exe = @import("options").session_exe;
const Io = std.Io;
const allocator = std.testing.allocator;
const io = std.testing.io;

const Fixture = struct {
    tmp: std.testing.TmpDir,
    dir_path: [:0]u8,

    fn init() !Fixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        return .{ .tmp = tmp, .dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator) };
    }

    fn deinit(self: *Fixture) void {
        allocator.free(self.dir_path);
        self.tmp.cleanup();
    }

    /// Run a script in a new process and expect its output: one line per statement.
    fn session(
        self: *Fixture,
        options: []const []const u8,
        script: []const u8,
        expected: []const u8,
    ) !void {
        const output = try self.run(options, script);
        defer allocator.free(output);
        try std.testing.expectEqualStrings(expected, std.mem.trimEnd(u8, output, "\n"));
    }

    /// Run a script of which only the last line of the output matters.
    fn sessionLast(
        self: *Fixture,
        options: []const []const u8,
        script: []const u8,
        expected: []const u8,
    ) !void {
        const output = try self.run(options, script);
        defer allocator.free(output);
        const lines = std.mem.trimEnd(u8, output, "\n");
        const last = if (std.mem.findScalarLast(u8, lines, '\n')) |i| lines[i + 1 ..] else lines;
        try std.testing.expectEqualStrings(expected, last);
    }

    /// Caller owns the returned output.
    fn run(self: *Fixture, options: []const []const u8, script: []const u8) ![]u8 {
        try self.tmp.dir.writeFile(io, .{ .sub_path = "script.sql", .data = script });
        const script_path = try std.fs.path.join(allocator, &.{ self.dir_path, "script.sql" });
        defer allocator.free(script_path);
        const database_path = try std.fs.path.join(allocator, &.{ self.dir_path, "test.db" });
        defer allocator.free(database_path);

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(allocator);
        try argv.appendSlice(allocator, &.{ session_exe, database_path, script_path });
        try argv.appendSlice(allocator, options);

        const result = try std.process.run(allocator, io, .{
            .argv = argv.items,
            .timeout = .{ .duration = .{ .raw = .fromSeconds(120), .clock = .awake } },
        });
        defer allocator.free(result.stderr);
        errdefer allocator.free(result.stdout);
        if (!std.meta.eql(result.term, .{ .exited = 0 })) {
            std.debug.print("{any}\n{s}\n{s}\n", .{ result.term, result.stdout, result.stderr });
            return error.SessionFailed;
        }
        return result.stdout;
    }
};

/// A script with one line per number, for tests that need many statements.
const Script = struct {
    text: std.ArrayList(u8) = .empty,

    fn deinit(self: *Script) void {
        self.text.deinit(allocator);
    }

    fn add(self: *Script, comptime format: []const u8, args: anytype) !void {
        try self.text.print(allocator, format ++ "\n", args);
    }

    /// One INSERT with a row per number.
    fn addInsert(self: *Script, first: usize, last: usize) !void {
        try self.text.appendSlice(allocator, "INSERT INTO t VALUES ");
        for (first..last + 1) |i| {
            if (i > first) try self.text.appendSlice(allocator, ", ");
            try self.text.print(allocator, "({d}, 'some text to fill the pages')", .{i});
        }
        try self.text.append(allocator, '\n');
    }

    /// `{d}` in the format is the number.
    fn addForEach(self: *Script, comptime format: []const u8, first: usize, last: usize) !void {
        for (first..last + 1) |i| try self.add(format, .{i});
    }
};

// ── Transaction IDs ─────────────────────────────

test "DELETE and UPDATE change rows that another process has written" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var setup: Script = .{};
    defer setup.deinit();
    try setup.add("CREATE TABLE t (id INTEGER, v TEXT)", .{});
    try setup.addForEach("INSERT INTO t VALUES ({d}, 'old')", 1, 5);
    try setup.add("SELECT count(*) FROM t", .{});
    try fixture.sessionLast(&.{}, setup.text.items, "rows 5");

    try fixture.session(&.{},
        \\DELETE FROM t WHERE id = 5
        \\UPDATE t SET v = 'new' WHERE id = 4
        \\BEGIN
        \\SELECT id, v FROM t
        \\COMMIT
    ,
        \\ok 1
        \\ok 1
        \\ok 0
        \\rows 1|old;2|old;3|old;4|new
        \\ok 0
    );
    try fixture.session(&.{}, "SELECT id, v FROM t", "rows 1|old;2|old;3|old;4|new");
}

test "DELETE and UPDATE change rows in a file of v1.0.x, which has no transaction ID in it" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var setup: Script = .{};
    defer setup.deinit();
    try setup.add("CREATE TABLE a (id INTEGER)", .{});
    try setup.add("CREATE TABLE b (id INTEGER)", .{});
    try setup.add("INSERT INTO a VALUES (1)", .{});
    try setup.addForEach("INSERT INTO b VALUES ({d})", 1, 100);
    try setup.add("SELECT count(*) FROM b", .{});
    try fixture.sessionLast(&.{}, setup.text.items, "rows 100");

    // v1.0.x writes zeros to this part of the header.
    {
        const file = try fixture.tmp.dir.openFile(io, "test.db", .{ .mode = .read_write });
        defer file.close(io);
        try file.writePositionalAll(io, &.{ 0, 0, 0, 0 }, 56);
    }
    try fixture.session(&.{},
        \\DELETE FROM b WHERE id > 2
        \\UPDATE a SET id = 7
        \\SELECT id FROM b
    ,
        \\ok 98
        \\ok 1
        \\rows 1;2
    );
    try fixture.session(&.{},
        \\DELETE FROM b
        \\SELECT id FROM a
    ,
        \\ok 2
        \\rows 7
    );
}

test "transaction IDs go on after a process that was killed" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    try fixture.session(&.{"kill"},
        \\CREATE TABLE t (id INTEGER)
        \\INSERT INTO t VALUES (1), (2), (3)
    ,
        \\ok 0
        \\ok 3
    );
    for (0..3) |_| {
        try fixture.session(&.{"kill"},
            \\UPDATE t SET id = id + 1
            \\DELETE FROM t WHERE id = 100
        ,
            \\ok 3
            \\ok 0
        );
    }
    try fixture.session(&.{}, "SELECT id FROM t", "rows 4;5;6");
}

// ── Pages ───────────────────────────────────────

test "rows stay when the pages of deleted rows are used again" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var first: Script = .{};
    defer first.deinit();
    try first.add("CREATE TABLE t (id INTEGER, v TEXT)", .{});
    try first.addForEach("INSERT INTO t VALUES ({d}, 'some text to fill the pages')", 1, 2000);
    try first.add("DELETE FROM t WHERE id <= 1900", .{});
    try first.add("SELECT count(*), min(id), max(id) FROM t", .{});
    try fixture.sessionLast(&.{}, first.text.items, "rows 100|1901|2000");

    var second: Script = .{};
    defer second.deinit();
    try second.addForEach("INSERT INTO t VALUES ({d}, 'some text to fill the pages')", 2001, 2600);
    try second.add("SELECT count(*), min(id), max(id) FROM t", .{});
    try fixture.sessionLast(&.{}, second.text.items, "rows 700|1901|2600");
    try fixture.session(
        &.{},
        "SELECT count(*), min(id), max(id) FROM t",
        "rows 700|1901|2600",
    );
}

test "rows go to the right place after the ROLLBACK of a large INSERT" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var script: Script = .{};
    defer script.deinit();
    try script.add("CREATE TABLE t (id INTEGER, v TEXT)", .{});
    try script.addInsert(1, 20);
    try script.add("BEGIN", .{});
    try script.addInsert(1001, 1100);
    try script.add("ROLLBACK", .{});
    try script.addInsert(21, 100);
    const check = "SELECT count(*), count(DISTINCT id), sum(id) FROM t";
    try script.add("{s}", .{check});
    try fixture.sessionLast(&.{}, script.text.items, "rows 100|100|5050");
    try fixture.session(&.{}, check, "rows 100|100|5050");
}

test "all tables of a schema with many tables are there" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var create: Script = .{};
    defer create.deinit();
    try create.addForEach("CREATE TABLE table{d} (id INTEGER PRIMARY KEY, v TEXT)", 1, 150);
    try create.addForEach("INSERT INTO table{0d} VALUES ({0d}, 'row')", 1, 150);
    try create.add("SELECT id FROM table150", .{});
    try fixture.sessionLast(&.{}, create.text.items, "rows 150");

    var read: Script = .{};
    defer read.deinit();
    try read.addForEach("SELECT id FROM table{d}", 1, 150);
    var expected: Script = .{};
    defer expected.deinit();
    try expected.addForEach("rows {d}", 1, 150);
    try fixture.session(
        &.{},
        read.text.items,
        std.mem.trimEnd(u8, expected.text.items, "\n"),
    );
}

test "a table that is larger than the page cache can be read and changed" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var fill: Script = .{};
    defer fill.deinit();
    const text: [900]u8 = @splat('x');
    try fill.add("CREATE TABLE t (id INTEGER, v TEXT)", .{});
    try fill.add("BEGIN", .{});
    for (1..1001) |i| try fill.add("INSERT INTO t VALUES ({d}, '{s}')", .{ i, &text });
    try fill.add("COMMIT", .{});
    try fill.add("SELECT count(*) FROM t", .{});
    try fixture.sessionLast(&.{"cache=50"}, fill.text.items, "rows 1000");

    try fixture.session(&.{"cache=50"},
        \\SELECT count(*), min(length(v)) FROM t
        \\UPDATE t SET id = id + 1000
        \\DELETE FROM t WHERE id > 1900
        \\SELECT count(*), min(id), max(id) FROM t
    ,
        \\rows 1000|900
        \\ok 1000
        \\ok 100
        \\rows 900|1001|1900
    );
}

test "hash and GIN indexes find the rows that another process has written" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    try fixture.session(&.{},
        \\CREATE TABLE t (id INTEGER, tags JSONB)
        \\CREATE INDEX by_id ON t (id) USING HASH
        \\CREATE INDEX by_tags ON t (tags) USING GIN
        \\INSERT INTO t VALUES (1, '{"color": "red"}')
        \\INSERT INTO t VALUES (2, '{"color": "blue"}')
    ,
        \\ok 0
        \\ok 0
        \\ok 0
        \\ok 1
        \\ok 1
    );
    try fixture.session(&.{},
        \\SELECT id FROM t WHERE id = 1
        \\SELECT id FROM t WHERE tags @> '{"color": "blue"}'
    ,
        \\rows 1
        \\rows 2
    );
}

// ── Transactions that did not succeed ───────────

test "ROLLBACK of changes to many rows brings back exactly the old rows" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var script: Script = .{};
    defer script.deinit();
    try script.add("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v TEXT)", .{});
    try script.add("CREATE INDEX by_k ON t (k)", .{});
    try script.addForEach("INSERT INTO t VALUES ({0d}, {0d}, 'some text to fill pages')", 1, 1000);
    try script.add("BEGIN", .{});
    try script.add("DELETE FROM t WHERE id <= 900", .{});
    try script.add("INSERT INTO t VALUES (5000, 5, 'new')", .{});
    try script.add("UPDATE t SET k = 0, id = id + 7000 WHERE id > 950", .{});
    try script.add("ROLLBACK", .{});

    const check =
        \\SELECT count(*), count(DISTINCT id), min(id), max(id), sum(k) FROM t
        \\SELECT id FROM t WHERE id = 5
        \\SELECT id FROM t WHERE k = 960
        \\SELECT id FROM t WHERE k = 0
    ;
    try script.add("{s}", .{check});
    try fixture.sessionLast(&.{}, script.text.items, "rows ");
    try fixture.session(&.{}, check,
        \\rows 1000|1000|1|1000|500500
        \\rows 5
        \\rows 960
        \\rows 
    );
}

test "a rejected INSERT leaves no row behind" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    try fixture.session(&.{},
        \\CREATE TABLE t (id INTEGER PRIMARY KEY, mail TEXT UNIQUE)
        \\INSERT INTO t VALUES (1, 'a')
        \\INSERT INTO t VALUES (1, 'b')
        \\INSERT INTO t VALUES (2, 'b'), (3, 'a')
        \\BEGIN
        \\INSERT INTO t VALUES (4, 'd')
        \\INSERT INTO t VALUES (5, 'e'), (6, 'a')
        \\COMMIT
        \\SELECT id, mail FROM t
    ,
        \\ok 0
        \\ok 1
        \\err UniqueConstraintViolation
        \\err UniqueConstraintViolation
        \\ok 0
        \\ok 1
        \\err UniqueConstraintViolation
        \\ok 0
        \\rows 1|a;4|d
    );
    // Neither the rows nor their index entries: the values are free.
    try fixture.session(&.{},
        \\SELECT id, mail FROM t
        \\INSERT INTO t VALUES (2, 'b'), (5, 'e')
    ,
        \\rows 1|a;4|d
        \\ok 2
    );
}

test "a transaction that is open when the database is closed is rolled back" {
    for ([_][]const []const u8{ &.{"nowal"}, &.{}, &.{"kill"} }) |options| {
        var fixture = try Fixture.init();
        defer fixture.deinit();

        try fixture.session(options,
            \\CREATE TABLE t (id INTEGER PRIMARY KEY)
            \\INSERT INTO t VALUES (1), (2)
            \\BEGIN
            \\INSERT INTO t VALUES (3)
            \\DELETE FROM t WHERE id = 1
            \\UPDATE t SET id = 9 WHERE id = 2
        ,
            \\ok 0
            \\ok 2
            \\ok 0
            \\ok 1
            \\ok 1
            \\ok 1
        );
        try fixture.session(options,
            \\SELECT id FROM t
            \\SELECT id FROM t WHERE id = 2
            \\SELECT id FROM t WHERE id = 9
        ,
            \\rows 1;2
            \\rows 2
            \\rows 
        );
    }
}

// ── Indexes ─────────────────────────────────────

test "UPDATE checks UNIQUE and PRIMARY KEY" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    try fixture.session(&.{},
        \\CREATE TABLE t (id INTEGER PRIMARY KEY, mail TEXT UNIQUE)
        \\INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')
        \\UPDATE t SET id = 1 WHERE id = 2
        \\UPDATE t SET mail = 'c' WHERE id < 3
        \\UPDATE t SET mail = 'b' WHERE id = 2
        \\UPDATE t SET id = id + 1
        \\UPDATE t SET mail = NULL WHERE id > 2
        \\SELECT id, mail FROM t
    ,
        \\ok 0
        \\ok 3
        \\err UniqueConstraintViolation
        \\err UniqueConstraintViolation
        \\ok 1
        \\ok 3
        \\ok 2
        \\rows 2|a;3|NULL;4|NULL
    );
    try fixture.session(&.{},
        \\SELECT id, mail FROM t WHERE id = 3
        \\SELECT id, mail FROM t WHERE mail = 'a'
        \\SELECT id, mail FROM t WHERE mail = 'b'
        \\INSERT INTO t VALUES (1, 'b')
        \\INSERT INTO t VALUES (4, 'd')
    ,
        \\rows 3|NULL
        \\rows 2|a
        \\rows 
        \\ok 1
        \\err UniqueConstraintViolation
    );
}

test "CREATE INDEX takes in the rows that the table has" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    try fixture.session(&.{},
        \\CREATE TABLE t (id INTEGER, k INTEGER)
        \\INSERT INTO t VALUES (1, 10), (2, 20), (3, 20)
    ,
        \\ok 0
        \\ok 3
    );
    try fixture.session(&.{},
        \\CREATE INDEX by_k ON t (k)
        \\SELECT id FROM t WHERE k = 20
        \\CREATE UNIQUE INDEX by_id ON t (id)
        \\INSERT INTO t VALUES (3, 30)
        \\SELECT id FROM t WHERE id = 3
    ,
        \\ok 0
        \\rows 2;3
        \\ok 0
        \\err UniqueConstraintViolation
        \\rows 3
    );
    // The rows break this one, so it is not created, and the table stays as it is.
    try fixture.session(&.{},
        \\DROP INDEX by_k
        \\CREATE UNIQUE INDEX by_k ON t (k)
        \\INSERT INTO t VALUES (4, 20)
        \\SELECT id FROM t WHERE k = 20
    ,
        \\ok 0
        \\err UniqueConstraintViolation
        \\ok 1
        \\rows 2;3;4
    );
}

test "a foreign key holds in another process" {
    var fixture: Fixture = try .init();
    defer fixture.deinit();
    try fixture.session(&.{},
        \\CREATE TABLE parent (id INTEGER PRIMARY KEY)
        \\CREATE TABLE child (id INTEGER, parent INTEGER REFERENCES parent ON DELETE CASCADE)
        \\INSERT INTO parent VALUES (1), (2)
        \\INSERT INTO child VALUES (10, 1), (20, 2)
    ,
        \\ok 0
        \\ok 0
        \\ok 2
        \\ok 2
    );
    try fixture.session(&.{},
        \\INSERT INTO child VALUES (30, 3)
        \\DELETE FROM parent WHERE id = 1
        \\DROP TABLE parent
        \\SELECT id, parent FROM child
    ,
        \\err ForeignKeyViolation
        \\ok 1
        \\err DependentObjects
        \\rows 20|2
    );
}
