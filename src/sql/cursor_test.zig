//! Where a cursor goes, compared with a model, and what it keeps in memory.

const std = @import("std");
const testing = std.testing;

const answer_test = @import("answer_test.zig");
const cast = @import("cast.zig");
const Session = answer_test.Session;
const cursor = @import("cursor.zig");

/// A cursor over the numbers from 1 to `count`.
const Model = struct {
    count: i64,
    /// 0 before the first row, and `count + 1` behind the last one.
    place: i64 = 0,

    /// Goes there one row after another. Notes the rows if they are wanted, and says how many.
    fn goTo(self: *Model, place: i64, out: ?*std.Io.Writer) !u64 {
        const target = std.math.clamp(place, 0, self.count + 1);
        var given: u64 = 0;
        while (self.place != target) {
            self.place += if (target > self.place) 1 else -1;
            if (self.place == 0 or self.place > self.count) continue;
            given += 1;
            if (out) |writer| try writer.print("{d};", .{self.place});
        }
        return given;
    }

    fn row(self: *const Model, out: *std.Io.Writer) !u64 {
        if (self.place == 0 or self.place > self.count) return 0;
        try out.print("{d};", .{self.place});
        return 1;
    }
};

const Step = struct {
    text: []const u8,
    wants: enum { all, last },
    place: i64,

    fn random(source: std.Random, model: *const Model, buffer: []u8) !Step {
        const here = model.place;
        const end = model.count + 1;
        const n = source.intRangeAtMost(i64, -4, 5);
        const words = std.fmt.bufPrint;
        return switch (source.uintLessThan(u8, 12)) {
            0 => .{ .text = "NEXT", .wants = .all, .place = here + 1 },
            1 => .{ .text = "PRIOR", .wants = .all, .place = here - 1 },
            2 => .{ .text = "FIRST", .wants = .last, .place = 1 },
            3 => .{ .text = "LAST", .wants = .last, .place = if (end == 1) 0 else end - 1 },
            4 => .{ .text = "ALL", .wants = .all, .place = end },
            5 => .{ .text = "BACKWARD ALL", .wants = .all, .place = 0 },
            6 => .{
                .text = try words(buffer, "ABSOLUTE {d}", .{n}),
                .wants = .last,
                .place = if (n < 0) end + n else n,
            },
            7, 8 => .{
                .text = try words(buffer, "RELATIVE {d}", .{n}),
                .wants = .last,
                .place = here + n,
            },
            9 => .{
                .text = try words(buffer, "BACKWARD {d}", .{n}),
                .wants = .all,
                .place = here - n,
            },
            else => .{
                .text = try words(buffer, "{d}", .{n}),
                .wants = .all,
                .place = here + n,
            },
        };
    }

    fn run(self: *const Step, model: *Model, out: *std.Io.Writer) !u64 {
        const target = std.math.clamp(self.place, 0, model.count + 1);
        if (self.wants == .last or target == model.place) {
            _ = try model.goTo(target, null);
            return model.row(out);
        }
        return model.goTo(target, out);
    }
};

fn compare(session: *Session, source: std.Random, model: *Model, step_count: usize) !void {
    const gpa = testing.allocator;
    for (0..step_count) |_| {
        var buffer: [32]u8 = undefined;
        const step: Step = try .random(source, model, &buffer);
        var rows: std.Io.Writer.Allocating = .init(gpa);
        defer rows.deinit();
        const count = try step.run(model, &rows.writer);
        const is_move = source.uintLessThan(u8, 4) == 0;
        var text: [64]u8 = undefined;
        const word = if (is_move) "MOVE" else "FETCH";
        const sql = try std.fmt.bufPrint(&text, "{s} {s} FROM c", .{ word, step.text });
        errdefer std.debug.print("{s}\n", .{sql});
        if (is_move) {
            var result = try session.db.execSQL(sql);
            defer result.close(gpa);
            try testing.expect(result.rows == null);
            var message: [32]u8 = undefined;
            const wanted = try std.fmt.bufPrint(&message, "MOVE {d}", .{count});
            try testing.expectEqualStrings(wanted, result.message);
        } else {
            try session.expect(sql, std.mem.trimEnd(u8, rows.written(), ";"));
        }
    }
}

test "a cursor goes where a model of it goes" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    var random: std.Random.DefaultPrng = .init(7);
    const source = random.random();
    for (0..60) |round| {
        var model: Model = .{ .count = source.uintLessThan(u8, 9) };
        try session.run("BEGIN");
        var buffer: [128]u8 = undefined;
        const text = "DECLARE c {s} CURSOR FOR SELECT i FROM generate_series(1, {d}) AS q (i)";
        const scroll = if (round % 2 == 0) "SCROLL" else "";
        try session.run(try std.fmt.bufPrint(&buffer, text, .{ scroll, model.count }));
        try compare(&session, source, &model, 100);
        try session.run("COMMIT");
    }
}

test "a cursor does not keep all rows of a large result" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)",
        "INSERT INTO t SELECT i, repeat('x', 1000) FROM generate_series(1, 3000) i",
    });
    defer session.deinit();
    const statements = [_][]const u8{
        "BEGIN",
        "DECLARE few CURSOR FOR SELECT id, body FROM t ORDER BY id",
        "DECLARE all_of_them SCROLL CURSOR FOR SELECT id, body FROM t ORDER BY id",
        "DECLARE none NO SCROLL CURSOR FOR SELECT id, body FROM t ORDER BY id",
        "MOVE 700 FROM few",
        "MOVE 2900 FROM all_of_them",
        "MOVE 2 FROM none",
    };
    for (statements) |sql| try session.run(sql);
    const cursors = &session.db.cursors;
    try testing.expectEqual(700, cursors.find("few").?.seen.items.len);
    try testing.expectEqual(2900, cursors.find("all_of_them").?.seen.items.len);
    try testing.expectEqual(0, cursors.find("none").?.seen.items.len);
    try session.run("MOVE BACKWARD 1 FROM few");
    try session.run("MOVE 2000 FROM few");
    try testing.expectEqual(0, cursors.find("few").?.seen.items.len);
    const failure = try session.failureOf("MOVE BACKWARD 1 FROM few");
    try testing.expectEqualStrings("55000", failure.sqlstate);
    try session.run("DELETE FROM t WHERE CURRENT OF few");
    try session.expect("SELECT count(*), sum(id) FROM t", "2999|4498801");
    try session.run("DELETE FROM t WHERE CURRENT OF none");
    try session.expect("SELECT count(*), min(id) FILTER (WHERE id > 1) FROM t", "2998|3");
    try session.run("COMMIT");
    try testing.expectEqual(0, cursors.list.items.len);
}

test "a cursor has the rows of the commit that its transaction reads" {
    var first: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t SELECT i FROM generate_series(1, 5) i",
    });
    defer first.deinit();
    var second: Session = .{ .db = try first.db.openSession(testing.allocator, .{}) };
    defer second.db.close();

    try first.run("BEGIN");
    try first.run("DECLARE held CURSOR WITH HOLD FOR SELECT id FROM t ORDER BY id");
    try first.run("DECLARE own CURSOR FOR SELECT id FROM t ORDER BY id");
    try second.run("DELETE FROM t WHERE id > 1");
    try second.run("INSERT INTO t SELECT i FROM generate_series(10, 500) i");
    try first.expect("FETCH 2 FROM held", "1;2");
    try first.expect("FETCH 2 FROM own", "1;2");
    try first.run("COMMIT");
    try second.run("DROP TABLE t");
    try first.expect("FETCH ALL FROM held", "3;4;5");
    try first.expectError(error.AnalysisError, "FETCH ALL FROM own");
    try first.run("CLOSE held");
}

test "a statement that fails leaves no cursor behind" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1)",
    });
    defer session.deinit();
    const cursors = &session.db.cursors;
    try session.run("BEGIN");
    try session.expectError(error.AnalysisError, "DECLARE c CURSOR FOR SELECT nope FROM t");
    try session.expectError(error.ParseError, "DECLARE c CURSOR FOR SELECT FROM WHERE");
    try testing.expectEqual(0, cursors.list.items.len);
    // It ends with the call of the function that has declared it, which fails.
    const call =
        \\DO $$ BEGIN
        \\  EXECUTE 'DECLARE c CURSOR FOR SELECT id FROM t';
        \\  RAISE EXCEPTION 'no';
        \\END $$
    ;
    try testing.expect(std.meta.isError(session.db.execSQL(call)));
    try testing.expectEqual(0, cursors.list.items.len);
    try session.run("DO $$ BEGIN EXECUTE 'DECLARE c CURSOR FOR SELECT id FROM t'; END $$");
    try session.expect("FETCH c", "1");
    try session.run("ROLLBACK");
    try session.run("DO $$ BEGIN EXECUTE 'DECLARE c CURSOR FOR SELECT id FROM t'; END $$");
    try testing.expectEqual(0, cursors.list.items.len);
}

test "a cursor has the values of its parameters after the client has closed the statement" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    try session.run("BEGIN");
    {
        const sql = "DECLARE c CURSOR FOR " ++
            "SELECT i, $1::text, $2::int[] FROM generate_series(1, 2) i";
        const types = [_]cast.Target{
            .{ .column_type = .text },
            .{ .column_type = .array, .modifier = .{ .element = .integer } },
        };
        var statement = try session.db.prepareFor(testing.allocator, sql, &types);
        defer statement.close();
        try statement.bind(0, .{ .text = "a text that is long enough" });
        try statement.bind(1, .{ .array = &.{ .{ .integer = 7 }, .null_value } });
        var result = try statement.execute();
        result.close(testing.allocator);
    }
    try session.expect("FETCH c", "1|a text that is long enough|{7,NULL}");
    try session.expect("FETCH c", "2|a text that is long enough|{7,NULL}");
    try session.run("COMMIT");
}

comptime {
    std.debug.assert(cursor.kept_size_max == 1 << 20); // The tests count on it.
}
