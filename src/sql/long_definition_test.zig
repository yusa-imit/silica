//! What is too long for 16 bits: names and expressions for the catalog are errors, a GIN index has
//! a hash of the element, and ANALYZE cuts values. All of them ended the server.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;

/// One more than the 16 bits for a length in the catalog can say.
const length = 65_536;

test "names and expressions that are too long for the catalog" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER, b TEXT)",
        "INSERT INTO t VALUES (1, 'x')",
    });
    defer session.deinit();
    const name: []const u8 = &@as([length]u8, @splat('n'));
    const condition = comptime "a <> 1 OR " ++ repeated("a <> 2 AND ", length / 11) ++ "a > 0";
    for ([_][3][]const u8{
        .{ "CREATE TABLE u (a INTEGER CHECK (", condition, "))" },
        .{ "ALTER TABLE t ADD CHECK (", condition, ")" },
        .{ "CREATE TABLE u (", name, " INTEGER)" },
        .{ "CREATE TABLE u (a INTEGER CONSTRAINT ", name, " UNIQUE)" },
        .{ "ALTER TABLE t RENAME COLUMN a TO ", name, "" },
        .{ "ALTER TABLE t RENAME TO ", name, "" },
        .{ "CREATE TABLE ", name, " (a INTEGER)" },
        .{ "CREATE INDEX ", name, " ON t (a)" },
        .{ "CREATE INDEX i ON t (a) WHERE ", condition, "" },
        .{ "CREATE INDEX i ON t ((", condition, "))" },
        .{ "CREATE VIEW ", name, " AS SELECT a FROM t" },
        .{ "CREATE VIEW v (", name, ") AS SELECT a FROM t" },
        .{ "CREATE SEQUENCE ", name, "" },
        .{ "CREATE TYPE ", name, " AS ENUM ('a')" },
        .{ "CREATE DOMAIN ", name, " AS INTEGER" },
        .{ "CREATE FUNCTION ", name, "() RETURNS INTEGER LANGUAGE sql AS 'SELECT 1'" },
        .{ "CREATE POLICY ", name, " ON t USING (a > 0)" },
        .{ "CREATE ROLE ", name, "" },
    }) |parts| {
        errdefer std.log.err("{s}...", .{parts[0]});
        const sql = try std.mem.concat(allocator, u8, &parts);
        defer allocator.free(sql);
        try session.expectError(error.DefinitionTooLarge, sql);
        try session.expect("SELECT * FROM t", "1|x");
    }
}

fn repeated(comptime text: []const u8, comptime count: usize) []const u8 {
    const all: [count][text.len]u8 = @splat(text[0..text.len].*);
    return std.mem.asBytes(&all);
}

test "ANALYZE of texts that are longer than an article" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT, b BYTEA, c JSONB)",
        "INSERT INTO t SELECT i, repeat('x', 70000) || i, repeat('y', 70000)::bytea, " ++
            "to_jsonb(repeat('z', 70000)) FROM generate_series(1, 30) i",
        "ANALYZE t",
        "ANALYZE",
    });
    defer session.deinit();
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const stats = (try session.db.catalog.getColumnStats(arena.allocator(), "t", "a")).?;
    // Each row has another one, as far as anybody can say without a look at them.
    try std.testing.expectEqual(-1, stats.distinct);
    try std.testing.expectEqual(70_005, stats.width);
    try std.testing.expectEqual(0, stats.bounds.len);
}

test "elements of a GIN index that are longer than a page" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a TEXT[], j JSONB)",
        "CREATE INDEX by_a ON t USING gin (a)",
        "CREATE INDEX by_j ON t USING gin (j)",
        "INSERT INTO t VALUES (ARRAY['x'], '{\"x\": 1}')",
    });
    defer session.deinit();
    try session.run("INSERT INTO t SELECT ARRAY[repeat('x', 70000)]");
    try session.run("INSERT INTO t (j) SELECT to_jsonb(repeat('x', 70000))");
    try session.expect("SELECT count(*) FROM t WHERE a @> ARRAY[repeat('x', 70000)]", "1");
    try session.expect("SELECT count(*) FROM t WHERE a @> ARRAY[repeat('x', 69999)]", "0");
    try session.expect("SELECT count(*) FROM t WHERE j @> to_jsonb(repeat('x', 70000))", "1");
    try session.expect("SELECT * FROM t WHERE a @> ARRAY['x']", "{x}|{\"x\": 1}");
    try session.expect("SELECT a FROM t WHERE j @> '{\"x\": 1}'", "{x}");
}
