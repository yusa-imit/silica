//! The views of earlier versions, which have their whole statement in the catalog, and views that
//! nobody can read. `testdata/view.sql` and the files beside it have the rest.

const std = @import("std");
const testing = std.testing;

const Dump = @import("dump.zig").Dump;
const ViewOptions = @import("ast.zig").ViewOptions;
const queryOf = @import("view_text.zig").queryOf;
const Session = @import("answer_test.zig").Session;

/// Stores a view as Silica 2.0 did it.
fn addOldView(session: *Session, name: []const u8, sql: []const u8, check_option: u8) !void {
    try session.db.beginWriting();
    const options = ViewOptions.ofByte(check_option).?;
    try session.db.catalog.createView(name, sql, false, false, &.{}, options);
    try session.db.commitTransaction();
}

fn expectQuery(session: *Session, name: []const u8, wanted: []const u8) !void {
    const view = try session.db.catalog.getView(name);
    defer view.deinit();
    try testing.expectEqualStrings(wanted, view.sql);
}

test queryOf {
    const cases = [_][3][]const u8{
        .{ "SELECT 1", "0", "SELECT 1" },
        .{ "CREATE VIEW v AS SELECT 1 AS a", "0", "SELECT 1 AS a" },
        .{ "CREATE OR REPLACE VIEW v (a, b) AS\n(SELECT 1, 2);", "0", "(SELECT 1, 2)" },
        .{ "create view v as select 1 -- one\n;", "0", "select 1" },
        .{ "CREATE VIEW v AS SELECT * FROM t WITH CHECK OPTION", "2", "SELECT * FROM t" },
        .{ "CREATE VIEW v AS SELECT * FROM t WITH LOCAL CHECK OPTION", "1", "SELECT * FROM t" },
        .{
            "CREATE VIEW v AS WITH w AS (SELECT 1) SELECT * FROM w WITH CASCADED CHECK OPTION",
            "2",
            "WITH w AS (SELECT 1) SELECT * FROM w",
        },
    };
    for (cases) |case| {
        const check_option = try std.fmt.parseInt(u8, case[1], 10);
        const options = ViewOptions.ofByte(check_option).?;
        try testing.expectEqualStrings(case[2], queryOf(case[0], options));
    }
}

test "a view of an earlier version keeps the columns that it shows" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER)",
        "INSERT INTO t VALUES (1, 10)",
    });
    defer session.deinit();
    const sql = "CREATE VIEW small AS SELECT * FROM t WHERE n < 50 WITH CHECK OPTION";
    try addOldView(&session, "small", sql, 2);
    try expectQuery(&session, "small", sql);
    try session.expect("SELECT * FROM small", "1|10");
    try session.expect(
        "SELECT definition FROM pg_views WHERE viewname = 'small'",
        " SELECT * FROM t WHERE n < 50;",
    );
    // What does not need another text leaves it alone.
    try session.run("ALTER TABLE t ALTER n SET DEFAULT 5");
    try expectQuery(&session, "small", sql);
    try session.run("ALTER TABLE t ADD COLUMN secret TEXT DEFAULT 'hidden'");
    try expectQuery(&session, "small", "SELECT id, n FROM t WHERE n < 50");
    try session.expect("SELECT * FROM small", "1|10");
    const failure = try session.failureOf("INSERT INTO small VALUES (2, 70)");
    try testing.expectEqualStrings("44000", failure.sqlstate);
    try session.run("ALTER TABLE t RENAME n TO amount");
    try expectQuery(&session, "small", "SELECT id, amount AS n FROM t WHERE amount < 50");
}

test "a dump has the views that nobody can read as comments" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER)",
        "CREATE VIEW v AS TABLE t",
    });
    defer session.deinit();
    try addOldView(&session, "broken", "CREATE VIEW broken AS SELECT *\nFROM gone", 0);
    try addOldView(&session, "above", "CREATE VIEW above AS SELECT * FROM broken", 0);
    try session.run("COMMENT ON VIEW broken IS 'It was good.'");
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var dump: Dump = .init(&session.db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    const wanted =
        \\-- Left out the view broken, which cannot be read any more:
        \\-- SELECT *
        \\-- FROM gone
        \\
        \\-- Left out the view above, which cannot be read any more:
        \\-- SELECT * FROM broken
        \\
        \\CREATE VIEW v AS SELECT id FROM t;
        \\
    ;
    try testing.expect(std.mem.find(u8, text.written(), wanted) != null);
    try testing.expect(std.mem.find(u8, text.written(), "COMMENT") == null);
}

test "a view cannot need the type of its own rows" {
    var session: Session = try .init(&.{
        "CREATE VIEW v AS SELECT 1 AS n",
        "CREATE FUNCTION twice(r v) RETURNS INTEGER LANGUAGE sql AS 'SELECT r.n * 2'",
    });
    defer session.deinit();
    const failure = try session.failureOf(
        "CREATE OR REPLACE VIEW v AS SELECT twice(NULL::v) AS n",
    );
    const wanted = "the query of view \"v\" needs the type of the view's own rows";
    try testing.expectEqualStrings(wanted, failure.message);
    try session.expect("SELECT twice(v), n FROM v", "2|1");
}
