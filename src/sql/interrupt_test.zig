//! Statements that have to stop. Each one here stops at many of the places where it can, one after
//! the other, and must leave nothing of what it has done.

const std = @import("std");
const testing = std.testing;
const Writer = std.Io.Writer;

const Dump = @import("dump.zig").Dump;
const EngineError = @import("engine.zig").EngineError;
const index_check = @import("index_check.zig");
const interrupt = @import("interrupt.zig");
const Session = @import("answer_test.zig").Session;

const schema = [_][]const u8{
    "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')",
    "CREATE TABLE parent (id INTEGER PRIMARY KEY, name TEXT UNIQUE)",
    "CREATE TABLE child (id SERIAL PRIMARY KEY, " ++
        "parent_id INTEGER REFERENCES parent ON DELETE CASCADE ON UPDATE CASCADE, " ++
        "n INTEGER CHECK (n < 1000), twice INTEGER GENERATED ALWAYS AS (n * 2) STORED, " ++
        "m mood DEFAULT 'ok', words TEXT)",
    "CREATE INDEX child_parent ON child (parent_id, n)",
    "CREATE INDEX child_words ON child USING gin (to_tsvector('simple', words))",
    "CREATE INDEX child_part ON child (lower(words)) WHERE n > 3",
    "CREATE TABLE log (id SERIAL, what TEXT)",
    "CREATE FUNCTION note() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN " ++
        "INSERT INTO log (what) VALUES (TG_OP || (SELECT count(*) FROM child)); " ++
        "RETURN coalesce(NEW, OLD); END $$",
    "CREATE TRIGGER noted AFTER INSERT OR UPDATE OR DELETE ON child " ++
        "FOR EACH ROW EXECUTE FUNCTION note()",
    "CREATE FUNCTION sums() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN " ++
        "INSERT INTO log (what) SELECT 'sum ' || sum(n) FROM changed; RETURN NULL; END $$",
    "CREATE TRIGGER summed AFTER UPDATE ON child REFERENCING NEW TABLE AS changed " ++
        "FOR EACH STATEMENT EXECUTE FUNCTION sums()",
    "CREATE FUNCTION look() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN " ++
        "PERFORM count(*) FROM log; RETURN NULL; END $$",
    "CREATE CONSTRAINT TRIGGER late AFTER INSERT ON log DEFERRABLE INITIALLY DEFERRED " ++
        "FOR EACH ROW EXECUTE FUNCTION look()",
    "CREATE VIEW kin AS SELECT c.id, p.name, c.n FROM child c JOIN parent p " ++
        "ON p.id = c.parent_id",
    "CREATE FUNCTION change_kin() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN " ++
        "IF TG_OP <> 'INSERT' THEN DELETE FROM child WHERE id = OLD.id; END IF; " ++
        "IF TG_OP <> 'DELETE' THEN INSERT INTO child (parent_id, n) " ++
        "SELECT id, NEW.n FROM parent WHERE name = NEW.name; END IF; " ++
        "RETURN coalesce(NEW, OLD); END $$",
    "CREATE TRIGGER changed INSTEAD OF INSERT OR UPDATE OR DELETE ON kin " ++
        "FOR EACH ROW EXECUTE FUNCTION change_kin()",
    "CREATE VIEW busy AS SELECT p.name, sum(c.n) AS n FROM parent p JOIN child c " ++
        "ON c.parent_id = p.id GROUP BY p.name",
    "INSERT INTO parent SELECT g, 'p' || g FROM generate_series(1, 4) g",
    "INSERT INTO child (parent_id, n, words) " ++
        "SELECT 1 + g % 4, g, 'word ' || g FROM generate_series(1, 9) g",
};

const changes = [_][]const u8{
    "INSERT INTO parent SELECT id + 10, name || 'x' FROM parent ORDER BY name DESC",
    "INSERT INTO child (parent_id, n) VALUES (1, 5), (2, 6), (3, 7) RETURNING id",
    "INSERT INTO parent VALUES (2, 'new'), (9, 'p9') ON CONFLICT (id) DO UPDATE " ++
        "SET name = excluded.name || parent.name",
    "UPDATE child SET n = n + 1, words = words || ' more' WHERE n > 2",
    "UPDATE child SET n = p.id FROM parent p WHERE p.id = child.parent_id",
    "UPDATE parent SET id = id + 100",
    "DELETE FROM child WHERE id IN (SELECT id FROM child WHERE n % 2 = 0)",
    "DELETE FROM parent WHERE id < 3",
    "MERGE INTO child USING parent p ON child.id = p.id WHEN MATCHED THEN UPDATE SET n = 0 " ++
        "WHEN NOT MATCHED THEN INSERT (parent_id, n) VALUES (p.id, 1)",
    "WITH gone AS (DELETE FROM child WHERE n < 4 RETURNING *) " ++
        "INSERT INTO log (what) SELECT words FROM gone",
    "INSERT INTO kin (name, n) SELECT name, 5 FROM parent RETURNING *",
    "UPDATE kin SET n = n + 1 WHERE name <> 'p2'",
    "DELETE FROM kin USING parent p WHERE p.name = kin.name AND kin.n > p.id",
    "CREATE TABLE copied AS SELECT * FROM child ORDER BY n",
    "CREATE UNIQUE INDEX ON child (words, id)",
    "CREATE INDEX ON child USING gin (to_tsvector('english', words))",
    "ALTER TABLE child ADD COLUMN more TEXT DEFAULT 'x'",
    "ALTER TABLE child ALTER COLUMN words TYPE VARCHAR(30)",
    "ALTER TABLE child ADD CONSTRAINT small CHECK (n < 100)",
    "ALTER TABLE child ADD CONSTRAINT other FOREIGN KEY (n) REFERENCES child (id)",
    "ALTER TABLE child DROP COLUMN words",
    "TRUNCATE parent CASCADE",
    "DROP TABLE parent CASCADE",
    "DO $$ DECLARE r RECORD; BEGIN FOR r IN SELECT * FROM child LOOP " ++
        "UPDATE child SET n = r.n + 1 WHERE id = r.id; END LOOP; END $$",
    // Such a block does not take the end of the statement for an error of its own.
    "DO $$ BEGIN FOR i IN 1..3 LOOP BEGIN DELETE FROM child WHERE n = i; " ++
        "EXCEPTION WHEN OTHERS THEN INSERT INTO log (what) VALUES ('others'); " ++
        "END; END LOOP; END $$",
};

const queries = [_][]const u8{
    "SELECT * FROM busy ORDER BY n",
    "SELECT count(*) FROM child a, child b WHERE a.n < b.n",
    "SELECT * FROM parent p LEFT JOIN child c ON c.parent_id = p.id AND c.n > p.id",
    "SELECT * FROM parent p FULL JOIN child c ON c.n = p.id",
    "SELECT p.name, x.* FROM parent p, LATERAL " ++
        "(SELECT n, words FROM child WHERE parent_id = p.id LIMIT 1) x",
    "SELECT name FROM parent UNION SELECT words FROM child EXCEPT SELECT 'word 1'",
    "SELECT words FROM child INTERSECT ALL SELECT words FROM child WHERE n > 2",
    "WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 9) " ++
        "SELECT sum(n) FROM r",
    "SELECT sum(n) OVER (ORDER BY id ROWS 2 PRECEDING), rank() OVER (ORDER BY m), " ++
        "nth_value(n, 2) OVER (PARTITION BY parent_id ORDER BY n) FROM child",
    "SELECT string_agg(words, ',' ORDER BY n DESC), array_agg(DISTINCT parent_id), " ++
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY n) FROM child",
    "SELECT DISTINCT ON (parent_id) * FROM child ORDER BY parent_id, n DESC",
    "SELECT unnest(ARRAY[1, 2, 3]), generate_series(1, 4), id FROM parent",
    "SELECT * FROM child WHERE to_tsvector('simple', words) @@ 'word & 3'",
    "SELECT * FROM child c WHERE EXISTS (SELECT 1 FROM parent WHERE id = c.n) " ++
        "OR n = (SELECT max(id) FROM parent) OR id = ANY (ARRAY(SELECT id FROM parent))",
    "SELECT parent_id, m, count(*) FROM child GROUP BY GROUPING SETS ((parent_id), (m), ())",
};

/// The statement has to stop when it says for the first time that it goes on, then at the second
/// time or a later one, and so on until it ends before. Returns how often it has stopped. `wanted`
/// is what the database must be after each time.
fn stopEverywhere(session: *Session, sql: []const u8, wanted: ?[]const u8) !u32 {
    var random_state: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = random_state.random();
    var count: u32 = 0;
    var stops: u32 = 0;
    while (true) : (stops += 1) {
        defer count += 1 + random.uintAtMost(u32, count / 8);
        interrupt.rows_until_stop = count;
        const outcome = session.linesOf(sql);
        const has_stopped = interrupt.rows_until_stop.? == 0;
        interrupt.rows_until_stop = null;
        if (outcome) |lines| {
            if (lines) |text| testing.allocator.free(text);
            return stops;
        } else |err| {
            testing.expect(err == error.Stopped and has_stopped) catch |failure| {
                std.debug.print("{t} after {d}: {s}\n", .{ err, count, sql });
                return failure;
            };
        }
        const why = session.db.detail.failure(error.Stopped);
        try testing.expectEqualStrings("57014", why.sqlstate);
        try testing.expectEqualStrings("canceling statement due to user request", why.message);
        if (wanted) |text| try expectSame(session, sql, text);
    }
}

fn expectSame(session: *Session, sql: []const u8, wanted: []const u8) !void {
    const found = try dumped(session);
    defer testing.allocator.free(found);
    testing.expectEqualStrings(wanted, found) catch |err| {
        std.debug.print("changed by {s}\n", .{sql});
        return err;
    };
    for ([_][]const u8{ "parent", "child" }) |table| {
        _ = try index_check.expectIndexesMatchTable(&session.db, table);
    }
}

/// All of the database, but for what the sequences give next: no statement takes that back.
fn dumped(session: *Session) ![]u8 {
    var all: Writer.Allocating = .init(testing.allocator);
    defer all.deinit();
    var dump: Dump = .init(&session.db, &all.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    var out: Writer.Allocating = .init(testing.allocator);
    errdefer out.deinit();
    var lines = std.mem.splitScalar(u8, all.written(), '\n');
    while (lines.next()) |line| {
        if (std.mem.find(u8, line, "RESTART WITH") == null) try out.writer.print("{s}\n", .{line});
    }
    return out.toOwnedSlice();
}

test "a statement that stops has changed nothing" {
    for (changes) |sql| {
        var session = try Session.init(&schema);
        defer session.deinit();
        const before = try dumped(&session);
        defer testing.allocator.free(before);
        _ = try stopEverywhere(&session, sql, before);
        const after = try dumped(&session);
        defer testing.allocator.free(after);
        try testing.expect(!std.mem.eql(u8, before, after));
    }
}

test "a statement that stops leaves the transaction as it was" {
    for (changes) |sql| {
        var session = try Session.init(&schema);
        defer session.deinit();
        const before = try dumped(&session);
        defer testing.allocator.free(before);
        try session.run("BEGIN");
        try session.run("INSERT INTO parent VALUES (50, 'p50')");
        const inside = try dumped(&session);
        defer testing.allocator.free(inside);
        _ = try stopEverywhere(&session, sql, inside);
        try session.run("ROLLBACK");
        try expectSame(&session, sql, before);
    }
}

test "a query can stop at each row" {
    var session = try Session.init(&schema);
    defer session.deinit();
    const before = try dumped(&session);
    defer testing.allocator.free(before);
    for (queries) |sql| try testing.expect(try stopEverywhere(&session, sql, null) > 0);
    try expectSame(&session, "a query", before);
}

test "a statement can stop while it writes its rows, and not only while it reads them" {
    var session = try Session.init(&.{
        "CREATE TABLE owner (id INTEGER PRIMARY KEY)",
        "CREATE TABLE thing (id INTEGER PRIMARY KEY, owner INTEGER REFERENCES owner)",
        "INSERT INTO owner VALUES (1)",
    });
    defer session.deinit();
    const Case = struct { sql: []const u8, looks: u32 };
    for ([_]Case{
        // Once for each of 100 rows when it is read, when it is written, and for the foreign key.
        .{ .sql = "INSERT INTO thing SELECT g, 1 FROM generate_series(1, 100) g", .looks = 300 },
        // An index gets its new entries when all rows are written.
        .{ .sql = "UPDATE thing SET id = id + 1000", .looks = 400 },
        .{ .sql = "DELETE FROM thing", .looks = 300 },
    }) |case| {
        interrupt.rows_until_stop = 10_000;
        defer interrupt.rows_until_stop = null;
        try session.run(case.sql);
        const looks = 10_000 - interrupt.rows_until_stop.?;
        try testing.expect(looks >= case.looks);
    }
}

test "a block that asks for query_canceled goes on" {
    var session = try Session.init(&schema);
    defer session.deinit();
    interrupt.rows_until_stop = 5;
    defer interrupt.rows_until_stop = null;
    try session.run("DO $$ BEGIN LOOP END LOOP; EXCEPTION WHEN query_canceled THEN " ++
        "INSERT INTO log (what) VALUES (SQLSTATE || ' ' || SQLERRM); END $$");
    try session.expect(
        "SELECT what FROM log ORDER BY id DESC LIMIT 1",
        "57014 canceling statement due to user request",
    );
}

test "statement_timeout" {
    var session = try Session.init(&schema);
    defer session.deinit();
    try session.run("SET statement_timeout = 20");
    const text = "canceling statement due to statement timeout";
    for ([_][]const u8{
        "SELECT count(*) FROM generate_series(1, 1000000000)",
        "SELECT pg_sleep(1000)",
        "INSERT INTO log SELECT g, '' FROM generate_series(1, 1000000000) g",
        "DO $$ BEGIN LOOP END LOOP; END $$",
        "DO $$ BEGIN LOOP BEGIN PERFORM pg_sleep(1); EXCEPTION WHEN OTHERS THEN END; " ++
            "END LOOP; END $$",
        "SELECT sum(a.n) FROM child a, child b, child c, child d, child e, child f, child g, " ++
            "child h, child i, child j",
    }) |sql| {
        try session.expectError(error.Stopped, sql);
        const why = session.db.detail.failure(error.Stopped);
        try testing.expectEqualStrings("57014", why.sqlstate);
        try testing.expectEqualStrings(text, why.message);
    }
    // Each statement has the time for itself.
    for (0..4) |_| try session.run("SELECT pg_sleep(0.01)");
    try session.expect("SELECT count(*) FROM log", "9");
}

test "transaction_timeout" {
    var session = try Session.init(&schema);
    defer session.deinit();
    try session.run("SET transaction_timeout = 20");
    try session.run("SET statement_timeout = '1h'");
    try session.expectError(error.Stopped, "SELECT pg_sleep(1000)");
    try testing.expect(interrupt.isTransactionOver(&session.db));
    try session.run("BEGIN");
    try session.expectError(error.Stopped, "DO $$ BEGIN LOOP BEGIN PERFORM pg_sleep(0.001); " ++
        "EXCEPTION WHEN OTHERS OR SQLSTATE '25P04' THEN END; END LOOP; END $$");
    try testing.expect(interrupt.isTransactionOver(&session.db));
    try session.run("ROLLBACK");
    // Outside of a transaction, each statement is one.
    for (0..4) |_| try session.run("SELECT pg_sleep(0.01)");
}

test "others can stop the statement of a session" {
    var session = try Session.init(&schema);
    defer session.deinit();
    const text = "canceling statement due to user request";
    try session.expectError(error.Stopped, "SELECT pg_cancel_backend(pg_backend_pid())");
    try testing.expectEqualStrings(text, session.db.detail.failure(error.Stopped).message);
    try session.expect("SELECT pg_cancel_backend(1000000)", "f");
    try testing.expectEqualStrings(
        "PID 1000000 is not a PostgreSQL backend process",
        session.db.notices.items.items[0].message,
    );
    try session.expect("SELECT pg_terminate_backend(NULL)", "NULL");
    try session.expect("SELECT 1", "1");
    // Nothing goes on in a session that has to end.
    try session.expectError(error.Stopped, "SELECT pg_terminate_backend(pg_backend_pid())");
    try session.expectError(error.Stopped, "SELECT 1");
    try testing.expectEqualStrings("57P01", session.db.detail.failure(error.Stopped).sqlstate);
}
