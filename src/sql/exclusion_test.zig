//! EXCLUDE constraints against a list of the rows that a table can have.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;
const index_check = @import("index_check.zig");

/// A row of the table `t`.
const Stay = struct {
    id: u16,
    room: ?u8,
    first: u8,
    behind: u8,
    counts: bool,

    fn random(source: std.Random, id: u16) Stay {
        const first = source.uintLessThan(u8, 40);
        return .{
            .id = id,
            .room = if (source.uintLessThan(u8, 12) == 0) null else source.uintLessThan(u8, 3),
            .first = first,
            .behind = first + source.uintLessThan(u8, 8), // It can be empty.
            .counts = source.uintLessThan(u8, 5) > 0,
        };
    }

    fn write(self: *const Stay, out: *std.Io.Writer) !void {
        if (self.room) |room| try out.print("{d}", .{room}) else try out.writeAll("NULL");
        try out.print(", int4range({d}, {d}), {}", .{ self.first, self.behind, self.counts });
    }
};

/// What a constraint says of two rows that count for it.
const Rule = struct {
    text: []const u8,
    excludes: *const fn (a: *const Stay, b: *const Stay) bool,

    const all = [_]Rule{
        .{
            .text = "EXCLUDE USING gist (room WITH =, during WITH &&) WHERE (counts)",
            .excludes = struct {
                fn sameRoom(a: *const Stay, b: *const Stay) bool {
                    return a.counts and b.counts and a.room.? == b.room.? and overlap(a, b);
                }
            }.sameRoom,
        },
        .{
            .text = "EXCLUDE USING gist (during WITH &&, room WITH <>)",
            .excludes = struct {
                fn otherRoom(a: *const Stay, b: *const Stay) bool {
                    return a.room.? != b.room.? and overlap(a, b);
                }
            }.otherRoom,
        },
        .{
            .text = "EXCLUDE USING gist (during WITH -|-, room WITH =)",
            .excludes = struct {
                fn besideEachOther(a: *const Stay, b: *const Stay) bool {
                    if (a.first == a.behind or b.first == b.behind) return false;
                    return a.room.? == b.room.? and (a.behind == b.first or b.behind == a.first);
                }
            }.besideEachOther,
        },
        .{
            .text = "EXCLUDE USING gist (lower(during) WITH =, room WITH <>)",
            .excludes = struct {
                fn sameStart(a: *const Stay, b: *const Stay) bool {
                    if (a.first == a.behind or b.first == b.behind) return false; // No lower end.
                    return a.first == b.first and a.room.? != b.room.?;
                }
            }.sameStart,
        },
    };

    fn overlap(a: *const Stay, b: *const Stay) bool {
        if (a.first == a.behind or b.first == b.behind) return false;
        return a.first < b.behind and b.first < a.behind;
    }

    fn takes(self: *const Rule, rows: []const Stay, new: *const Stay) bool {
        if (new.room == null) return true;
        return for (rows) |*row| {
            if (row.id == new.id or row.room == null) continue;
            if (self.excludes(row, new)) break false;
        } else true;
    }
};

test "a table with EXCLUDE has the rows that can be together" {
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = random_state.random();
    var text: std.Io.Writer.Allocating = .init(allocator);
    defer text.deinit();
    const out = &text.writer;
    for (&Rule.all) |*rule| {
        errdefer std.debug.print("{s}\n", .{rule.text});
        text.clearRetainingCapacity();
        try out.print("CREATE TABLE t (id INTEGER PRIMARY KEY, room INTEGER, during INT4RANGE, " ++
            "counts BOOLEAN, {s})", .{rule.text});
        var session: Session = try .init(&.{text.written()});
        defer session.deinit();
        var rows: std.ArrayList(Stay) = .empty;
        defer rows.deinit(allocator);
        for (0..200) |id| {
            text.clearRetainingCapacity();
            const is_change = rows.items.len > 0 and random.uintLessThan(u8, 4) == 0;
            const place = if (is_change) random.uintLessThan(usize, rows.items.len) else 0;
            const new: Stay =
                .random(random, if (is_change) rows.items[place].id else @intCast(id));
            if (is_change) {
                try out.writeAll("UPDATE t SET (room, during, counts) = (");
                try new.write(out);
                try out.print(") WHERE id = {d}", .{new.id});
            } else {
                try out.print("INSERT INTO t VALUES ({d}, ", .{new.id});
                try new.write(out);
                try out.writeAll(")");
            }
            errdefer std.debug.print("{s}\n", .{text.written()});
            if (rule.takes(rows.items, &new)) {
                try session.run(text.written());
                if (is_change) rows.items[place] = new else try rows.append(allocator, new);
            } else try session.expectError(error.UniqueConstraintViolation, text.written());
            _ = try index_check.expectIndexesMatchTable(&session.db, "t");
        }
    }
}
