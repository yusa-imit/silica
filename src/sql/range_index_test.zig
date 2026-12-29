//! Tests of GiST indexes over ranges.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;
const index_check = @import("index_check.zig");

/// Writes statements about a table of rooms and when they are taken.
const Statements = struct {
    random: std.Random,
    writer: std.Io.Writer.Allocating,

    fn writeRange(self: *Statements) !void {
        const out = &self.writer.writer;
        const from = self.random.uintLessThan(u8, 60);
        const length = self.random.uintLessThan(u8, 9);
        switch (self.random.uintLessThan(u8, 20)) {
            0 => try out.writeAll("'empty'"),
            1 => try out.print("'(,{d})'", .{from}),
            2 => try out.print("'[{d},)'", .{from}),
            3 => try out.writeAll("'(,)'"),
            4, 5 => try out.print("'[{d},{d})'", .{ from, @as(u32, from) + 10 * length }),
            else => try out.print("'[{d},{d})'", .{ from, @as(u32, from) + length }),
        }
        try out.writeAll("::int4range");
    }

    fn writeChange(self: *Statements, id: usize) !void {
        const out = &self.writer.writer;
        const room = self.random.uintLessThan(u8, 3);
        switch (self.random.uintLessThan(u8, 8)) {
            0, 1, 2, 3 => {
                try out.print("INSERT INTO t VALUES ({d}, {d}, ", .{ id, room });
                if (self.random.uintLessThan(u8, 20) == 0)
                    try out.writeAll("NULL")
                else
                    try self.writeRange();
                try out.writeAll(")");
            },
            4 => {
                try out.writeAll("UPDATE t SET r = ");
                try self.writeRange();
                try out.print(" WHERE id = {d}", .{self.random.uintLessThan(usize, id + 1)});
            },
            5 => try out.print("UPDATE t SET room = {d} WHERE r @> {d}", .{
                room,
                self.random.uintLessThan(u8, 60),
            }),
            6 => {
                try out.writeAll("UPDATE t SET r = r * int4range(3, 50) WHERE room = 1 AND r && ");
                try self.writeRange();
            },
            else => try out.print("DELETE FROM t WHERE id = {d}", .{
                self.random.uintLessThan(usize, id + 1),
            }),
        }
    }

    fn writeCondition(self: *Statements) !void {
        const out = &self.writer.writer;
        const signs = [_][]const u8{ "&&", "@>", "<@", "<<", ">>", "&<", "&>", "-|-", "=" };
        const sign = signs[self.random.uintLessThan(usize, signs.len)];
        switch (self.random.uintLessThan(u8, 6)) {
            0 => try out.print("r @> {d}", .{self.random.uintLessThan(u8, 60)}),
            1 => {
                try self.writeRange();
                try out.print(" {s} r", .{sign});
            },
            else => {
                try out.print("r {s} ", .{sign});
                try self.writeRange();
            },
        }
        const room = self.random.uintLessThan(u8, 3);
        switch (self.random.uintLessThan(u8, 3)) {
            0 => {},
            1 => try out.print(" AND room = {d}", .{room}),
            else => try out.print(" AND room IN ({d}, 1)", .{room}),
        }
    }
};

test "an index of ranges has the same rows as its table" {
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    var statements: Statements = .{
        .random = random_state.random(),
        .writer = .init(allocator),
    };
    defer statements.writer.deinit();
    for ([_][]const u8{
        "CREATE INDEX i ON t USING gist (r)",
        "CREATE INDEX i ON t USING gist (room, r)",
        "CREATE INDEX i ON t USING gist (r, room) WHERE room < 2",
    }) |definition| {
        var session: Session = try .init(&.{
            "CREATE TABLE t (id INTEGER PRIMARY KEY, room INTEGER, r INT4RANGE)",
            definition,
        });
        defer session.deinit();
        for (0..250) |id| {
            statements.writer.clearRetainingCapacity();
            try statements.writeChange(id);
            try session.run(statements.writer.written());
            _ = try index_check.expectIndexesMatchTable(&session.db, "t");

            // The brackets around the column keep the index from being used.
            statements.writer.clearRetainingCapacity();
            const out = &statements.writer.writer;
            try out.writeAll("SELECT string_agg(id::text, ' ' ORDER BY id) FROM t WHERE ");
            const start = statements.writer.written().len;
            try statements.writeCondition();
            const answer = try session.answerOf(statements.writer.written());
            defer allocator.free(answer);
            const condition = try allocator.dupe(u8, statements.writer.written()[start..]);
            defer allocator.free(condition);
            statements.writer.clearRetainingCapacity();
            try out.print(
                "SELECT string_agg(id::text, ' ' ORDER BY id) FROM t WHERE coalesce({s}, false)",
                .{condition},
            );
            try session.expect(statements.writer.written(), answer);
        }
    }
}

test "EXPLAIN shows what an index of ranges looks for" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, room INTEGER, r INT4RANGE, s INT4RANGE)",
        "INSERT INTO t SELECT n, n % 5, int4range(n, n + 5), int4range(n, n + 1) " ++
            "FROM generate_series(1, 1000) n",
        "CREATE INDEX by_range ON t USING gist (r)",
    });
    defer session.deinit();
    const Case = struct { []const u8, []const u8 };
    for ([_]Case{
        .{
            "r && '[5,7)' AND room = 2",
            \\Index Scan using by_range on t
            \\  Index Cond: (r && '[5,7)'::int4range)
            \\  Filter: (room = 2)
            ,
        },
        .{
            "7 <@ r AND r << int4range(40, 50) AND r && s",
            \\Index Scan using by_range on t
            \\  Index Cond: ((7 <@ r) AND (r << int4range(40, 50)))
            \\  Filter: (r && s)
            ,
        },
        .{
            "r = '[5,10)'",
            \\Index Scan using by_range on t
            \\  Index Cond: (r = '[5,10)'::int4range)
            ,
        },
        // Every range has the empty one in it.
        .{
            "r @> 'empty'",
            \\Seq Scan on t
            \\  Filter: (r @> 'empty'::int4range)
            ,
        },
        .{
            "r <> '[5,10)'",
            \\Seq Scan on t
            \\  Filter: (r <> '[5,10)'::int4range)
            ,
        },
    }) |case| {
        const parts = [_][]const u8{ "EXPLAIN (COSTS off) SELECT id FROM t WHERE ", case[0] };
        const sql = try std.mem.concat(allocator, u8, &parts);
        defer allocator.free(sql);
        errdefer std.debug.print("{s}\n", .{case[0]});
        const plan = (try session.linesOf(sql)).?;
        defer allocator.free(plan);
        try std.testing.expectEqualStrings(case[1], plan);
    }
}
