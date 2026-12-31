//! What is guessed about the rows of a table, and the orders of joins that follow from it.

const std = @import("std");
const allocator = std.testing.allocator;

const Guesser = @import("row_guess.zig").Guesser;
const Session = @import("answer_test.zig").Session;

/// About how many rows a query of one table gives.
fn guessRows(session: *Session, sql: []const u8) !f64 {
    var statement = try session.db.prepare(allocator, sql);
    defer statement.close();
    var guesser: Guesser = .init(&session.db);
    defer guesser.deinit();
    const rows = try guesser.rowsOf(statement.shared.logical.root, &.{});
    return rows.?.count;
}

const Guess = struct {
    condition: []const u8,
    /// How many rows there are.
    row_count: f64,
    /// How far off the guess may be, beside the size of the table, which is a guess too.
    error_max: f64 = 1,
};

fn expectGuesses(session: *Session, guesses: []const Guess) !void {
    for (guesses) |*guess| {
        const parts = [_][]const u8{ "SELECT * FROM t WHERE ", guess.condition };
        const sql = try std.mem.concat(allocator, u8, &parts);
        defer allocator.free(sql);
        errdefer std.debug.print("{s}\n", .{sql});
        const found = try guessRows(session, sql);
        const error_max = guess.error_max + guess.row_count * 0.02;
        try std.testing.expectApproxEqAbs(guess.row_count, found, error_max);
    }
}

fn openTable() !Session {
    return .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, kind INTEGER, part TEXT, day DATE, " ++
            "is_new BOOLEAN, note TEXT, x INTEGER NOT NULL)",
        "INSERT INTO t SELECT g, CASE WHEN g % 10 < 7 THEN 1 ELSE g % 10 END, 'p' || g % 40, " ++
            "DATE '2026-01-01' + g / 10, g % 20 = 0, CASE WHEN g % 4 > 0 THEN 'n' || g END, g " ++
            "FROM generate_series(0, 1999) g",
    });
}

test "how many rows a condition leaves, after ANALYZE" {
    var session = try openTable();
    defer session.deinit();
    try session.run("ANALYZE");
    try expectGuesses(&session, &.{
        .{ .condition = "true", .row_count = 2000 },
        .{ .condition = "id = 5", .row_count = 1 },
        .{ .condition = "kind = 1", .row_count = 1400 },
        .{ .condition = "1 = kind", .row_count = 1400 },
        .{ .condition = "kind = 8", .row_count = 200 },
        .{ .condition = "kind <> 8", .row_count = 1800 },
        .{ .condition = "NOT kind = 8", .row_count = 1800 },
        .{ .condition = "kind IN (7, 8)", .row_count = 400 },
        .{ .condition = "kind = ANY (ARRAY[7, 8, 9])", .row_count = 600 },
        .{ .condition = "kind NOT IN (7, 8)", .row_count = 1600 },
        .{ .condition = "kind = 7 OR kind = 8", .row_count = 400, .error_max = 30 },
        .{ .condition = "part = 'p3'", .row_count = 50 },
        .{ .condition = "part = 'p3' AND kind = 8", .row_count = 5 },
        .{ .condition = "x < 500", .row_count = 500, .error_max = 25 },
        .{ .condition = "500 > x", .row_count = 500, .error_max = 25 },
        .{ .condition = "x >= 1500", .row_count = 500, .error_max = 25 },
        .{ .condition = "x > 400 AND x <= 600", .row_count = 200, .error_max = 25 },
        .{ .condition = "x BETWEEN 400 AND 600", .row_count = 200, .error_max = 25 },
        .{ .condition = "x > 5000", .row_count = 0 },
        .{
            .condition = "day >= DATE '2026-02-10' AND day < DATE '2026-02-20'",
            .row_count = 100,
            .error_max = 25,
        },
        .{ .condition = "is_new", .row_count = 100 },
        .{ .condition = "NOT is_new", .row_count = 1900 },
        .{ .condition = "note IS NULL", .row_count = 500 },
        .{ .condition = "note IS NOT NULL", .row_count = 1500 },
        .{ .condition = "x IS NULL", .row_count = 0 },
        .{ .condition = "part LIKE 'p1%'", .row_count = 550 },
        .{ .condition = "part NOT LIKE 'p1%'", .row_count = 1450 },
        .{ .condition = "false", .row_count = 0 },
    });
    try session.run("DELETE FROM t WHERE kind = 1");
    try session.run("ANALYZE t");
    try expectGuesses(&session, &.{
        .{ .condition = "kind = 1", .row_count = 0 },
        .{ .condition = "kind = 8", .row_count = 200, .error_max = 20 },
    });
}

test "how many rows a condition leaves, before ANALYZE" {
    var session = try openTable();
    defer session.deinit();
    try session.run("CREATE INDEX t_kind ON t (kind)");
    try expectGuesses(&session, &.{
        .{ .condition = "id = 5", .row_count = 1 },
        // An index knows by itself.
        .{ .condition = "id < 500", .row_count = 500, .error_max = 200 },
        .{ .condition = "kind = 8", .row_count = 200, .error_max = 150 },
        // One of 200 values.
        .{ .condition = "x = 5", .row_count = 10 },
        .{ .condition = "x > 5", .row_count = 667 },
        .{ .condition = "x > 5 AND x < 9", .row_count = 10 },
        .{ .condition = "is_new", .row_count = 1000 },
        .{ .condition = "note IS NULL", .row_count = 10 },
    });
}

test "a guess does not call functions of the user" {
    var session = try openTable();
    defer session.deinit();
    try session.run("ANALYZE");
    try session.run("CREATE SEQUENCE calls");
    try session.run("CREATE FUNCTION eight() RETURNS INTEGER LANGUAGE plpgsql STABLE AS " ++
        "$$ BEGIN PERFORM nextval('calls'); RETURN 8; END $$");
    try expectGuesses(&session, &.{.{ .condition = "kind = eight()", .row_count = 500 }});
    try session.expect("SELECT nextval('calls')", "1");
}

fn openShop() !Session {
    return .init(&.{
        "CREATE TABLE region (id INTEGER PRIMARY KEY, name TEXT)",
        "CREATE TABLE shop (id INTEGER PRIMARY KEY, region_id INTEGER REFERENCES region)",
        "CREATE TABLE sale (id INTEGER PRIMARY KEY, shop_id INTEGER REFERENCES shop, " ++
            "price INTEGER)",
        "INSERT INTO region SELECT g, 'r' || g FROM generate_series(1, 10) g",
        "INSERT INTO shop SELECT g, g % 10 + 1 FROM generate_series(1, 200) g",
        "INSERT INTO sale SELECT g, g % 200 + 1, g % 13 FROM generate_series(1, 5000) g",
        "CREATE INDEX sale_shop ON sale (shop_id)",
        "CREATE INDEX shop_region ON shop (region_id)",
    });
}

const from_largest = "sale s JOIN shop ON shop.id = s.shop_id " ++
    "JOIN region r ON r.id = shop.region_id";

fn expectPlan(session: *Session, sql: []const u8, plan: []const u8) !void {
    const explain = try std.mem.concat(allocator, u8, &.{ "EXPLAIN (COSTS off) ", sql });
    defer allocator.free(explain);
    const found = (try session.linesOf(explain)).?;
    defer allocator.free(found);
    try std.testing.expectEqualStrings(plan, found);
}

const plan_from_region =
    \\Nested Loop
    \\  ->  Nested Loop
    \\        ->  Seq Scan on region r
    \\              Filter: (name = 'r3')
    \\        ->  Index Scan using shop_region on shop
    \\              Index Cond: (region_id = r.id)
    \\  ->  Index Scan using sale_shop on sale s
    \\        Index Cond: (shop_id = shop.id)
;

test "a join starts where a condition leaves few rows" {
    var session = try openShop();
    defer session.deinit();
    const sql = "SELECT * FROM " ++ from_largest ++ " WHERE r.name = 'r3'";
    try expectPlan(&session, sql, plan_from_region);
    // The columns stay in the order of FROM.
    try session.expect(sql ++ " AND s.id < 50 ORDER BY s.id", "1|2|1|2|3|3|r3;" ++
        "11|12|11|12|3|3|r3;21|22|8|22|3|3|r3;31|32|5|32|3|3|r3;41|42|2|42|3|3|r3");
    try session.expect("SELECT count(*), sum(s.price) FROM " ++ from_largest ++
        " WHERE r.name = 'r3'", "500|3003");
    // Nothing says that `r.id = shop.id` but the two equalities together.
    try expectPlan(&session, "SELECT * FROM sale s JOIN shop ON shop.id = s.shop_id " ++
        "JOIN region r ON r.id = s.shop_id WHERE r.name = 'r3'",
        \\Nested Loop
        \\  ->  Nested Loop
        \\        ->  Seq Scan on region r
        \\              Filter: (name = 'r3')
        \\        ->  Index Scan using shop_pkey on shop
        \\              Index Cond: (id = r.id)
        \\  ->  Index Scan using sale_shop on sale s
        \\        Index Cond: (shop_id = shop.id)
    );
}

test "a join keeps the order of FROM" {
    var session = try openShop();
    defer session.deinit();
    const sql = "SELECT * FROM " ++ from_largest ++ " WHERE r.name = 'r3'";
    // The index has the first rows of the answer.
    try expectPlan(&session, sql ++ " ORDER BY s.id LIMIT 3",
        \\Limit
        \\  ->  Hash Join
        \\        Hash Cond: (r.id = shop.region_id)
        \\        ->  Nested Loop
        \\              ->  Index Scan using sale_pkey on sale s
        \\              ->  Index Scan using shop_pkey on shop
        \\                    Index Cond: (id = s.shop_id)
        \\        ->  Seq Scan on region r
        \\              Filter: (name = 'r3')
    );
    try session.expect("SELECT s.id FROM " ++ from_largest ++
        " WHERE r.name = 'r3' ORDER BY s.id LIMIT 3", "1;11;21");
    try session.expect("SELECT min(s.id), max(s.id) FROM " ++ from_largest ++
        " WHERE r.name = 'r3'", "1|4991");
    // All rows are needed to find the lowest prices.
    try expectPlan(&session, sql ++ " ORDER BY s.price LIMIT 3",
        \\Limit
        \\  ->  Sort
        \\        Sort Key: s.price
        \\        ->  Nested Loop
        \\              ->  Nested Loop
        \\                    ->  Seq Scan on region r
        \\                          Filter: (name = 'r3')
        \\                    ->  Index Scan using shop_region on shop
        \\                          Index Cond: (region_id = r.id)
        \\              ->  Index Scan using sale_shop on sale s
        \\                    Index Cond: (shop_id = shop.id)
    );
    try session.run("SET join_collapse_limit = 1");
    try expectPlan(&session, sql,
        \\Nested Loop
        \\  ->  Seq Scan on region r
        \\        Filter: (name = 'r3')
        \\  ->  Nested Loop
        \\        ->  Index Scan using shop_region on shop
        \\              Index Cond: (region_id = r.id)
        \\        ->  Index Scan using sale_shop on sale s
        \\              Index Cond: (shop_id = shop.id)
    );
}

test "a kept plan is made again when its tables have grown" {
    var session = try openShop();
    defer session.deinit();
    try session.run("DELETE FROM sale WHERE id > 100");
    const sql = "SELECT count(*) FROM " ++ from_largest ++ " WHERE r.name = $1";
    var statement = try session.db.prepare(allocator, sql);
    defer statement.close();
    try statement.bind(0, .{ .text = "r3" });
    var before = (try statement.executeIfCurrent()).?;
    before.close(allocator);
    try session.run("INSERT INTO sale SELECT g, g % 200 + 1, 1 FROM generate_series(101, 900) g");
    var still = (try statement.executeIfCurrent()).?;
    still.close(allocator);
    try session.run("INSERT INTO sale SELECT g, g % 200 + 1, 1 FROM generate_series(901, 9000) g");
    try std.testing.expect(try statement.executeIfCurrent() == null);
    var again = try statement.execute();
    again.close(allocator);
    var same = (try statement.executeIfCurrent()).?;
    same.close(allocator);
}
