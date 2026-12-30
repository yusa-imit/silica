//! Names with and without quotes, and the schema before a name, checked against the answers of
//! PostgreSQL 16.

const std = @import("std");
const Dump = @import("dump.zig").Dump;
const Session = @import("answer_test.zig").Session;
const Storage = @import("../storage/storage.zig").Storage;
const info_page_id = @import("../storage/pages.zig").info_page_id;
const testing = std.testing;
const allocator = testing.allocator;

/// A database that Silica 2.0 has made. It kept names without quotes as they were written.
fn initOld(statements: []const []const u8) !Session {
    var session = try Session.init(&.{});
    errdefer session.deinit();
    const pages = session.db.pages;
    try pages.begin(.none);
    errdefer if (pages.is_writing) pages.rollback();
    {
        var info = try Storage.readFileInfo(pages);
        info.folds_names = false;
        const page = try pages.edit(info_page_id);
        defer pages.releaseEdit(page);
        info.write(page.data);
    }
    try pages.commit();
    for (statements) |sql| try session.run(sql);
    return session;
}

const old_statements = [_][]const u8{
    "CREATE TABLE \"Users\" (\"Id\" INTEGER PRIMARY KEY, \"Name\" TEXT)",
    "CREATE FUNCTION \"Twice\"(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT k * 2'",
    "CREATE TABLE \"Posts\" (Id INTEGER PRIMARY KEY, UserId INTEGER REFERENCES Users (Id), " ++
        "n INTEGER DEFAULT Twice(4), CHECK (Twice(n) < 100))",
    "INSERT INTO Users VALUES (1, 'a'), (2, 'b')",
    "CREATE VIEW \"Names\" AS SELECT Name AS N, Users.Id FROM Users WHERE Id > 0",
    "CREATE FUNCTION \"NameOf\"(k INTEGER) RETURNS TEXT LANGUAGE sql AS " ++
        "'SELECT Users.Name FROM Users WHERE Users.Id = k'",
    "CREATE TRIGGER \"Noted\" AFTER INSERT ON Posts FOR EACH ROW AS " ++
        "'UPDATE Users SET Name = Name || NEW.n WHERE Users.Id = NEW.UserId'",
    "CREATE POLICY \"Own\" ON Posts USING (UserId IN (SELECT Id FROM Users WHERE Name <> 'b'))",
    "ALTER TABLE Posts ENABLE ROW LEVEL SECURITY",
    "INSERT INTO Posts (Id, UserId) VALUES (10, 1)",
};

test "a database of Silica 2.0 keeps its names" {
    var session = try initOld(&old_statements);
    defer session.deinit();
    try session.expect("SELECT Id, Name FROM Users ORDER BY Users.Id", "1|a8;2|b");
    try session.expect("SELECT * FROM \"Users\" WHERE \"Users\".\"Id\" = 2", "2|b");
    try session.expect("SELECT N FROM Names ORDER BY Id", "a8;b");
    try session.expect("SELECT NameOf(2), Twice(3)", "b|6");
    try session.expect("SELECT u.Name, P.n FROM Users U JOIN Posts p ON p.UserId = u.Id", "a8|8");
    try session.expect("WITH Users AS (SELECT 5 AS Id) SELECT Users.Id FROM Users", "5");
    try session.expectError(error.AnalysisError, "INSERT INTO Users (Nam) VALUES ('c')");
    try session.expectError(error.CheckConstraintViolation, "INSERT INTO Posts VALUES (11, 1, 50)");
    // Never another table without a word.
    try session.expectError(error.TableNotFound, "DROP TABLE users");
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE Users (id INTEGER)");
    try session.run("CREATE TABLE IF NOT EXISTS Users (id INTEGER)");
    try session.run("CREATE TABLE users (id INTEGER)");
    try session.expect("SELECT count(*) FROM Users", "2");
    try session.expect("SELECT count(*) FROM users", "0");
    // What comes after it has names as in PostgreSQL.
    try session.run("CREATE TABLE Later (Id INTEGER)");
    try session.expect("SELECT id FROM later", "");

    var statement = try session.db.prepare(allocator, "UPDATE Users SET Name = 'z' WHERE Id = 1");
    defer statement.close();
    var result = try statement.execute();
    result.close(allocator);
    try session.expect("SELECT Name FROM Users WHERE Id = 1", "z");
}

test "the dump of a database of Silica 2.0 has quotes where PostgreSQL needs them" {
    var old = try initOld(&old_statements);
    defer old.deinit();
    var text: std.Io.Writer.Allocating = .init(allocator);
    defer text.deinit();
    var dump: Dump = .init(&old.db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();

    var session = try Session.init(&.{});
    defer session.deinit();
    var statements = std.mem.splitSequence(u8, text.written(), ";\n");
    while (statements.next()) |sql| {
        if (std.mem.trim(u8, sql, "\n").len > 0) try session.run(sql);
    }
    try session.expect("SELECT * FROM \"Users\" ORDER BY id", "1|a8;2|b");
    try session.expect("SELECT n FROM \"Names\" ORDER BY id", "a8;b");
    try session.expect("SELECT \"NameOf\"(2)", "b");
    try session.run("INSERT INTO \"Posts\" (id, userid) VALUES (11, 1)");
    try session.expect("SELECT name FROM \"Users\" WHERE id = 1", "a88");
}

test "the schema public is there from the start" {
    var session = try Session.init(&.{
        "CREATE SCHEMA IF NOT EXISTS public",
        "CREATE SCHEMA IF NOT EXISTS \"public\"",
        "SET search_path TO public",
    });
    defer session.deinit();
    try session.expectError(error.AnalysisError, "CREATE SCHEMA public");
    try session.expectError(error.ParseError, "CREATE TABLE other.t (id INTEGER)");
    try session.expectError(error.AnalysisError, "SELECT * FROM other.t");
    try session.run("CREATE TABLE public.t (id INTEGER)");
    try session.run("ALTER TABLE public.t ADD COLUMN n INTEGER");
    try session.run("UPDATE public.t SET n = 1 WHERE public.t.id = 1");
    try session.run("DELETE FROM public.t WHERE t.id = 1");
    try session.run("CREATE INDEX i ON public.t (n)");
    try session.run("ANALYZE public.t");
    try session.run("TRUNCATE public.t, t");
    try session.run("DROP INDEX public.i");
    try session.run("DROP TABLE public.t");
}

test "a name without quotes is one in small letters" {
    var session = try Session.init(&.{
        "CREATE TABLE Users (Id INTEGER PRIMARY KEY, \"Name\" TEXT, eMail TEXT)",
        "INSERT INTO USERS (ID, \"Name\", EMAIL) VALUES (1, 'a', 'x'), (2, 'b', 'y')",
        "CREATE VIEW Names AS SELECT \"Name\" AS N FROM Users",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM users ORDER BY ID", "1;2");
    try session.expect("SELECT ID, email FROM \"users\" WHERE Id = 1", "1|x");
    try session.expect("SELECT u.ID FROM Users U ORDER BY U.Id DESC", "2;1");
    try session.expect("SELECT Users.\"Name\" FROM USERS WHERE users.ID = 2", "b");
    try session.expect("SELECT n FROM NAMES ORDER BY N", "a;b");
    try session.expect("WITH W AS (SELECT 1 AS A) SELECT a, W.A FROM w", "1|1");
    try session.expect("SELECT Id AS Total FROM Users ORDER BY total", "1;2");
    try session.expect("SELECT Count(*), MAX(Id) FROM Users", "2|2");
    try session.expectError(error.AnalysisError, "SELECT * FROM \"Users\"");
    try session.expectError(error.AnalysisError, "SELECT * FROM \"Names\"");
    try session.expect("SELECT q.X FROM (SELECT 1 AS x) Q", "1");
    try session.expect("SELECT Q.a FROM (VALUES (1), (2)) AS q (A) ORDER BY 1", "1;2");
    try session.expect("SELECT rank() OVER w FROM Users WINDOW W AS (ORDER BY Id)", "1;2");
    try session.expect("SELECT 'Users', $$ID$$, \"email\" FROM users WHERE id = 1", "Users|ID|x");
}

test "names in quotes keep their letters" {
    var session = try Session.init(&.{
        "CREATE TABLE \"Box\" (id INTEGER, v TEXT)",
        "CREATE TABLE \"box\" (id INTEGER, v TEXT)",
        "INSERT INTO \"Box\" VALUES (1, 'big')",
        "INSERT INTO BOX VALUES (2, 'small')",
    });
    defer session.deinit();
    try session.expect("SELECT v FROM \"Box\"", "big");
    try session.expect("SELECT v FROM \"box\"", "small");
    try session.expect("SELECT \"Box\".id, \"box\".id FROM \"Box\", \"box\"", "1|2");
    try session.expect("SELECT \"Box\".*, \"box\".v FROM \"box\", \"Box\"", "1|big|small");
    try session.expect(
        "SELECT \"U\".id, u.id FROM \"Box\" \"U\" JOIN \"box\" U ON \"U\".id < U.id",
        "1|2",
    );
    try session.expect(
        "SELECT (SELECT v FROM \"box\" WHERE \"box\".id > \"Box\".id) FROM \"Box\"",
        "small",
    );
    try session.expect(
        "SELECT (SELECT \"Box\".v FROM \"box\" WHERE \"box\".id = 2) FROM \"Box\"",
        "big",
    );
    try session.expect(
        "SELECT id FROM \"Box\" WHERE EXISTS (SELECT 1 FROM \"box\" WHERE \"box\".id = " ++
            "\"Box\".id + 1)",
        "1",
    );
    try session.expect(
        "WITH \"W\" AS (SELECT 1 AS a), w AS (SELECT 2 AS a) SELECT \"W\".a, w.a FROM \"W\", w",
        "1|2",
    );
    try session.expectError(error.AnalysisError, "SELECT \"box\".id FROM \"Box\"");
    try session.expectError(error.AnalysisError, "SELECT \"BOX\".id FROM \"Box\"");
}

test "the schema public" {
    var session = try Session.init(&.{
        "CREATE TABLE public.users (id INTEGER PRIMARY KEY, name TEXT)",
        "CREATE TABLE \"public\".\"Post\" (id INTEGER PRIMARY KEY, user_id INTEGER " ++
            "REFERENCES public.users (id))",
        "CREATE INDEX post_user ON public.\"Post\" (user_id)",
        "INSERT INTO public.users VALUES (1, 'a'), (2, 'b')",
        "INSERT INTO \"public\".\"Post\" (\"id\", \"user_id\") VALUES (10, 1), (20, 2)",
        "CREATE VIEW public.pairs AS SELECT u.name, p.id FROM public.users u JOIN " ++
            "public.\"Post\" p ON p.user_id = u.id",
        "CREATE FUNCTION public.one_more(a INTEGER) RETURNS INTEGER LANGUAGE sql AS " ++
            "'SELECT a + 1'",
    });
    defer session.deinit();
    try session.expect("SELECT name FROM users ORDER BY id", "a;b");
    try session.expect(
        "SELECT public.users.name FROM public.users ORDER BY public.users.id DESC",
        "b;a",
    );
    try session.expect(
        "SELECT \"public\".\"users\".\"id\", \"public\".\"users\".\"name\" FROM " ++
            "\"public\".\"users\" WHERE (\"public\".\"users\".\"id\" = 1 AND 1=1) LIMIT 1 " ++
            "OFFSET 0",
        "1|a",
    );
    try session.expect("SELECT public.users.* FROM public.users ORDER BY id", "1|a;2|b");
    try session.expect(
        "SELECT users.id, \"Post\".id FROM public.users, public.\"Post\" WHERE " ++
            "\"Post\".user_id = users.id ORDER BY 1",
        "1|10;2|20",
    );
    try session.expect("SELECT * FROM public.pairs ORDER BY id", "a|10;b|20");
    try session.expect(
        "SELECT public.one_more(1), pg_catalog.upper('a'), pg_catalog.count(*) FROM public.users",
        "2|A|2",
    );
    try session.expect("SELECT '5'::pg_catalog.int4 + 1, CAST('x' AS pg_catalog.text)", "6|x");
    try session.expect("SELECT * FROM pg_catalog.generate_series(1, 3) g ORDER BY 1", "1;2;3");
    try session.expect(
        "WITH users AS (SELECT 9 AS id) SELECT users.id, q.id FROM users, (SELECT id " ++
            "FROM public.users) q ORDER BY 2",
        "9|1;9|2",
    );
    try session.expect(
        "WITH users AS (SELECT 9 AS id) SELECT id FROM public.users ORDER BY id",
        "1;2",
    );
    try session.expect(
        "WITH users AS (SELECT id + 10 AS id FROM public.users) SELECT id FROM users ORDER BY id",
        "11;12",
    );
    try session.expect("TABLE public.users", "1|a;2|b");
    try session.expectError(error.AnalysisError, "SELECT * FROM other.users");
    try session.expectError(error.ParseError, "SELECT * FROM pg_catalog.users");
    try session.expectError(error.AnalysisError, "SELECT other.f(1)");
    try session.expectError(error.AnalysisError, "SELECT public.users.id FROM public.users u");
    try session.expectError(error.AnalysisError, "SELECT u.nothing FROM public.users u");
}

test "a table with the name public" {
    var session = try Session.init(&.{
        "CREATE TABLE public (id INTEGER, public INTEGER)",
        "INSERT INTO public VALUES (1, 2)",
    });
    defer session.deinit();
    try session.expect("SELECT public.id, public.public, public FROM public", "1|2|2");
    try session.expect("SELECT public.public.public FROM public.public", "2");
}

test "a WITH query and a table with the same name" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, t_id INTEGER)",
        "CREATE INDEX t_v ON t (v)",
        "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
        "INSERT INTO u VALUES (1, 1), (2, 2), (9, 9)",
    });
    defer session.deinit();
    try session.expect("WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT * FROM t WHERE id = 1", "");
    try session.expect(
        "WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT * FROM t WHERE id = 9",
        "9|z",
    );
    try session.expect(
        "WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT * FROM t WHERE id = 9 OR id = 1",
        "9|z",
    );
    try session.expect("WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT * FROM t WHERE v = 'a'", "");
    try session.expect(
        "WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT u.id, t.v FROM u JOIN t ON t.id = u.t_id",
        "9|z",
    );
    try session.expect(
        "WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT u.id, t.v FROM u JOIN public.t ON " ++
            "t.id = u.t_id ORDER BY 1",
        "1|a;2|b",
    );
    try session.expect(
        "WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT v FROM public.t WHERE id = 1",
        "a",
    );
    try session.expect(
        "WITH t AS (SELECT 9 AS id, 'z' AS v) SELECT v FROM public.t WHERE id = 1 OR v = " ++
            "'c' ORDER BY 1",
        "a;c",
    );
    try session.expect(
        "WITH t AS (SELECT id + 5 AS id, v FROM t) SELECT * FROM t WHERE id = 6",
        "6|a",
    );
    try session.expect(
        "WITH t AS (SELECT id + 5 AS id, v FROM t) SELECT id FROM t UNION SELECT id FROM " ++
            "public.t ORDER BY 1",
        "1;2;3;6;7;8",
    );
    try session.expect(
        "WITH RECURSIVE t AS (SELECT 1 AS id UNION ALL SELECT t.id + 1 FROM t, public.t " ++
            "p WHERE p.id = t.id) SELECT id FROM t ORDER BY 1",
        "1;2;3;4",
    );
}

/// Runs the statement and compares the only notice that it gives, or none.
fn expectNotice(session: *Session, sql: []const u8, message: ?[]const u8) !void {
    session.db.notices.clear();
    try session.run(sql);
    const notices = session.db.notices.items.items;
    if (message) |wanted| {
        try testing.expectEqual(1, notices.len);
        try testing.expectEqualStrings(wanted, notices[0].message);
    } else try testing.expectEqual(0, notices.len);
}

test "a function with the name of a built-in one" {
    var session = try Session.init(&.{"CREATE SCHEMA app"});
    defer session.deinit();
    const body = " LANGUAGE sql AS 'SELECT 7'";
    const text = "a call of \"round\" means the function of every database that has the name";
    try expectNotice(
        &session,
        "CREATE FUNCTION round(a integer, b text) RETURNS integer" ++ body,
        text,
    );
    try expectNotice(
        &session,
        "CREATE FUNCTION app.round(a text) RETURNS integer" ++ body,
        text,
    );
    try session.expect("SELECT app.round('x')", "7");
    try expectNotice(&session, "CREATE FUNCTION sevens() RETURNS integer" ++ body, null);
    try expectNotice(
        &session,
        "ALTER FUNCTION sevens() RENAME TO lower",
        "a call of \"lower\" means the function of every database that has the name",
    );
    // CALL never means a built-in function.
    try expectNotice(
        &session,
        "CREATE PROCEDURE left(INOUT a integer) LANGUAGE plpgsql AS 'BEGIN a := a + 1; END'",
        null,
    );
    try session.expect("CALL left(4)", "5");
}
