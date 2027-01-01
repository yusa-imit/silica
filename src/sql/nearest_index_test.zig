//! Tests of HNSW indexes, which find about the nearest vectors.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;
const index_check = @import("index_check.zig");

/// Writes statements about a table `t (id, kind, v)`.
const Statements = struct {
    random: std.Random,
    writer: std.Io.Writer.Allocating,
    session: *Session,
    row_count: usize = 0,

    fn run(self: *Statements, comptime text: []const u8, args: anytype) !void {
        self.writer.clearRetainingCapacity();
        try self.writer.writer.print(text, args);
        try self.session.run(self.writer.written());
    }

    fn numberOf(self: *Statements, comptime text: []const u8, args: anytype) !usize {
        self.writer.clearRetainingCapacity();
        try self.writer.writer.print(text, args);
        const answer = try self.session.answerOf(self.writer.written());
        defer allocator.free(answer);
        return std.fmt.parseInt(usize, answer, 10);
    }

    const Vector = struct {
        numbers: ?[4]u8,

        pub fn format(self: Vector, out: *std.Io.Writer) std.Io.Writer.Error!void {
            const numbers = self.numbers orelse return out.writeAll("NULL");
            try out.print("'[{d},{d},{d},{d}]'", .{
                numbers[0],
                numbers[1],
                numbers[2],
                numbers[3],
            });
        }
    };

    /// Near to one of a few places, as vectors of texts are.
    fn vector(self: *Statements) Vector {
        var numbers: [4]u8 = undefined; // SAFETY: the loop sets all.
        const place: [4]u8 = .{ 10, 200, 90, 50 };
        const turn = self.random.uintLessThan(usize, 4);
        for (&numbers, 0..) |*number, i| {
            number.* = place[(i + turn) % 4] + self.random.uintLessThan(u8, 40);
        }
        return .{ .numbers = numbers };
    }

    fn change(self: *Statements) !void {
        const id = self.random.uintLessThan(usize, self.row_count + 1);
        const kind = self.random.uintLessThan(u8, 10);
        switch (self.random.uintLessThan(u8, 10)) {
            0...3 => {
                const is_null = self.random.uintLessThan(u8, 20) == 0;
                const value: Vector = if (is_null) .{ .numbers = null } else self.vector();
                const args = .{ self.row_count, kind, value };
                try self.run("INSERT INTO t VALUES ({d}, {d}, {f})", args);
                self.row_count += 1;
            },
            4, 5 => try self.run("UPDATE t SET v = {f} WHERE id = {d}", .{ self.vector(), id }),
            6 => try self.run("UPDATE t SET kind = {d} WHERE id = {d}", .{ kind, id }),
            // Rows with the same vector.
            7 => try self.run(
                "UPDATE t SET v = (SELECT v FROM t WHERE id = {d}) WHERE id = {d}",
                .{ self.random.uintLessThan(usize, self.row_count + 1), id },
            ),
            else => try self.run("DELETE FROM t WHERE id = {d}", .{id}),
        }
    }
};

const Recall = struct {
    found: usize = 0,
    wanted: usize = 0,

    /// Asks for the rows near to a vector with the index, and with a call of the function, which
    /// reads the whole table.
    fn ask(self: *Recall, statements: *Statements, limit: usize, condition: []const u8) !void {
        const target = statements.vector();
        const exact = "SELECT l2_distance(v, {0f}) AS d FROM t{1s} " ++
            "ORDER BY l2_distance(v, {0f}) LIMIT {2d}";
        const args = .{ target, condition, limit };
        const with_index = "SELECT v <-> {0f} AS d FROM t{1s} ORDER BY v <-> {0f} LIMIT {2d}";
        const all = "SELECT count(*) FROM (";
        const wanted = try statements.numberOf(all ++ exact ++ ") x", args);
        const count = try statements.numberOf(all ++ with_index ++ ") x", args);
        try std.testing.expectEqual(wanted, count);
        self.wanted += wanted;
        const both = all ++ "(" ++ with_index ++ ") INTERSECT ALL (" ++ exact ++ ")) x";
        self.found += try statements.numberOf(both, args);
    }

    fn expectNearly(self: *const Recall) !void {
        errdefer std.debug.print("{d} of {d}\n", .{ self.found, self.wanted });
        try std.testing.expect(self.found * 100 >= self.wanted * 95);
    }
};

test "an index of vectors follows the changes of its table" {
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    for ([_][]const u8{
        "CREATE INDEX i ON t USING hnsw (v vector_l2_ops)",
        "CREATE INDEX i ON t USING hnsw (v vector_l2_ops) WITH (m = 4, ef_construction = 20)",
        "CREATE INDEX i ON t USING hnsw (v vector_l2_ops) WHERE kind < 9",
        "CREATE INDEX i ON t USING hnsw ((v::halfvec(4)) halfvec_l2_ops)",
    }) |definition| {
        var session: Session = try .init(&.{
            "CREATE EXTENSION vector",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, kind INTEGER, v VECTOR(4))",
            definition,
            "SET hnsw.ef_search = 10",
        });
        defer session.deinit();
        var statements: Statements = .{
            .random = random_state.random(),
            .writer = .init(allocator),
            .session = &session,
        };
        defer statements.writer.deinit();
        try statements.run("BEGIN", .{});
        for (0..300) |id| {
            try statements.run("INSERT INTO t VALUES ({d}, {d}, {f})", .{
                id,
                id % 10,
                statements.vector(),
            });
        }
        try statements.run("COMMIT", .{});
        statements.row_count = 300;
        _ = try index_check.expectIndexesMatchTable(&session.db, "t");
        for (0..60) |i| {
            const is_undone = i % 6 == 5;
            const row_count = statements.row_count;
            if (is_undone) try statements.run("BEGIN", .{});
            try statements.change();
            try statements.change();
            if (!is_undone) continue;
            try statements.run("ROLLBACK", .{});
            statements.row_count = row_count;
            _ = try index_check.expectIndexesMatchTable(&session.db, "t");
        }
    }
}

test "an index of vectors finds the nearest rows" {
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    var session: Session = try .init(&.{
        "CREATE EXTENSION vector",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, kind INTEGER, v VECTOR(4))",
    });
    defer session.deinit();
    var statements: Statements = .{
        .random = random_state.random(),
        .writer = .init(allocator),
        .session = &session,
    };
    defer statements.writer.deinit();
    try statements.run("BEGIN", .{});
    for (0..1500) |id| {
        const target = statements.vector();
        try statements.run("INSERT INTO t VALUES ({d}, {d}, {f})", .{ id, id % 10, target });
    }
    try statements.run("UPDATE t SET v = NULL WHERE id % 100 = 7", .{});
    try statements.run("CREATE INDEX i ON t USING hnsw (v vector_l2_ops)", .{});
    try statements.run("COMMIT", .{});
    try statements.run("ANALYZE t", .{});

    var recall: Recall = .{};
    for (0..15) |_| {
        try recall.ask(&statements, 10, "");
        try recall.ask(&statements, 10, " WHERE kind <> 3");
        // The guess about such a condition is far too high.
        try recall.ask(&statements, 10, " WHERE id % 50 = 3 AND id >= 0");
        try recall.ask(&statements, 10, " WHERE (id + kind) % 2 IN (5, 1) AND id % 50 <> 0");
    }
    try recall.expectNearly();
    try recall.ask(&statements, 1500, "");
    try recall.ask(&statements, 10, " WHERE v IS NULL");
    try recall.ask(&statements, 10, " WHERE id < 0");
}
