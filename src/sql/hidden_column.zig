//! The columns that every table has beside its own: the table, the place of the row in it, and the
//! transaction that wrote the row. A statement gets them only by their names. `*` leaves them out.
//!
//! PostgreSQL gives a changed row another place. Here a row keeps its place until it is deleted,
//! and only `xmin` tells that it has changed.

const std = @import("std");
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const ObjectType = @import("catalog.zig").ObjectType;
const rewrite = @import("rewrite.zig");
const RowHeader = @import("stored_row.zig").RowHeader;
const system_tables = @import("system_tables.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const Value = @import("executor.zig").Value;

pub const Column = enum {
    tableoid,
    ctid,
    xmin,
    /// The transaction that deletes or locks the row. It is not 0 only for a row that ON CONFLICT
    /// has changed, which is how `RETURNING xmax = 0` tells the new rows.
    xmax,
    cmin,
    cmax,

    pub fn named(name: []const u8) ?Column {
        for (names, std.enums.values(Column)) |own, column| {
            if (std.ascii.eqlIgnoreCase(own, name)) return column;
        }
        return null;
    }

    pub fn target(self: Column) cast.Target {
        const object: ObjectType = switch (self) {
            .tableoid => .oid,
            .ctid => .tid,
            .xmin, .xmax => .xid,
            .cmin, .cmax => .cid,
        };
        return .{ .column_type = .integer, .modifier = .{ .precision = @backingInt(object) } };
    }
};

pub const count = std.enums.values(Column).len;

pub const names: [count][]const u8 = names: {
    var list: [count][]const u8 = undefined;
    for (&list, std.enums.values(Column)) |*name, column| name.* = @tagName(column);
    break :names list;
};

/// Whether a relation has them. A view has none.
pub fn areIn(relation: *const TableInfo) bool {
    const is_table = relation.data_root_page_id != 0 or relation.isPartitioned();
    return is_table or system_tables.find(relation.name) != null;
}

/// A row as it is in its table.
pub const Origin = struct {
    /// Its key in the table.
    key: []const u8,
    header: RowHeader,
    /// Whether ON CONFLICT has found the row and changed it.
    is_conflict: bool = false,

    /// What it has in the columns. `table` is the number of the table, see `system_catalog.zig`.
    pub fn values(self: *const Origin, table: u32) [count]Value {
        assert(self.key.len == 8);
        const transaction: u32 = @truncate(self.header.transaction);
        const key = std.mem.readInt(u64, self.key[0..8], .big);
        var result: [count]Value = undefined;
        for (&result, std.enums.values(Column)) |*value, column| value.* = .{
            .integer = switch (column) {
                .tableoid => table,
                .ctid => Place.ofKey(key).number(),
                .xmin => transaction,
                .xmax => if (self.is_conflict) transaction else 0,
                // The first statement of a transaction has the number 1 here.
                .cmin, .cmax => self.header.command -| 1,
            },
        };
        return result;
    }
};

/// Whether a statement names one of the columns. It can also mean a column of a table that has
/// the same name.
pub fn isIn(comptime T: type, value: T) bool {
    return rewrite.any(Finder{}, T, value);
}

const Finder = struct {
    pub const enters_queries = true;

    pub fn holds(_: Finder, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        return Column.named(expr.column_ref.name) != null;
    }
};

/// The value of a `tid`: `(block,offset)`, where the first row of a block has the offset 1.
pub const Place = struct {
    block: u32,
    offset: u16,

    const rows_per_block = std.math.maxInt(u16);

    fn ofKey(row: u64) Place {
        const block = @min(row / rows_per_block, std.math.maxInt(u32));
        return .{ .block = @intCast(block), .offset = @intCast(row % rows_per_block + 1) };
    }

    /// The key of the row, or null if no row can be there.
    pub fn key(self: Place) ?u64 {
        if (self.offset == 0) return null;
        return @as(u64, self.block) * rows_per_block + self.offset - 1;
    }

    /// It has the order of the places.
    pub fn number(self: Place) i64 {
        return @as(i64, self.block) << 16 | self.offset;
    }

    /// Null for a number that is no place.
    pub fn ofNumber(place: i64) ?Place {
        const block = std.math.cast(u32, place >> 16) orelse return null;
        return .{ .block = block, .offset = @truncate(@as(u64, @bitCast(place))) };
    }

    /// As PostgreSQL reads it, spaces can only stand before the numbers.
    pub fn parse(text: []const u8) ?Place {
        const opened = std.mem.cutPrefix(u8, text, "(") orelse return null;
        const first, const rest = std.mem.cutScalar(u8, opened, ',') orelse return null;
        const second, _ = std.mem.cutScalar(u8, rest, ')') orelse return null;
        const block = parseNumber(first) orelse return null;
        // -1 is the last block, which is never there.
        const whole: u32 = if (block < 0)
            @bitCast(std.math.cast(i32, block) orelse return null)
        else
            std.math.cast(u32, block) orelse return null;
        const offset = parseNumber(second) orelse return null;
        return .{ .block = whole, .offset = std.math.cast(u16, offset) orelse return null };
    }

    fn parseNumber(text: []const u8) ?i64 {
        const digits = std.mem.trimStart(u8, text, " ");
        if (std.mem.findScalar(u8, digits, '_') != null) return null;
        return std.fmt.parseInt(i64, digits, 10) catch null;
    }

    pub fn format(self: Place, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("({d},{d})", .{ self.block, self.offset });
    }
};

/// The text of a `tid`, or an array of the texts of several. Other values stay as they are. A
/// statement gets the value of a parameter without its type, so a number would not say what it is.
pub fn placesAsTexts(
    arena: std.mem.Allocator,
    value: Value,
    target: cast.Target,
) std.mem.Allocator.Error!Value {
    if (target.objectType() != .tid) return value;
    switch (value) {
        .integer => |number| {
            const place = Place.ofNumber(number) orelse return value;
            return .{ .text = try std.fmt.allocPrint(arena, "{f}", .{place}) };
        },
        .array => |elements| {
            const texts = try arena.alloc(Value, elements.len);
            for (texts, elements) |*text, element| {
                text.* = try placesAsTexts(arena, element, target);
            }
            return .{ .array = texts };
        },
        else => return value,
    }
}

// ── Tests ────────────────────────────

const testing = std.testing;
const interrupt = @import("interrupt.zig");
const Session = @import("answer_test.zig").Session;

test "the place of a row has the order of its key" {
    var last: i64 = -1;
    for ([_]u64{ 0, 1, 65_533, 65_534, 65_535, 65_536, 1 << 40 }) |key| {
        const place: Place = .ofKey(key);
        try testing.expectEqual(key, place.key().?);
        try testing.expect(place.number() > last);
        last = place.number();
        try testing.expectEqual(place, Place.ofNumber(last).?);
        var buffer: [32]u8 = undefined;
        const text = try std.fmt.bufPrint(&buffer, "{f}", .{place});
        try testing.expectEqual(place, Place.parse(text).?);
    }
    try testing.expectEqual(null, (Place{ .block = 0, .offset = 0 }).key());
}

test "the text of a place" {
    try testing.expectEqual(Place{ .block = 3, .offset = 7 }, Place.parse("( 3, 7)").?);
    try testing.expectEqual(std.math.maxInt(u32), Place.parse("(-1,0)").?.block);
    for ([_][]const u8{
        "", "3,7", "(3)", "(3,7", "(3,65536)", "(3,-1)", "(4294967296,1)", "(a,1)", "(1_0,1)",
    }) |wrong| try testing.expectEqual(null, Place.parse(wrong));
}

test "a statement that names places reads only the rows there" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER)",
        "INSERT INTO t SELECT g, 0 FROM generate_series(1, 2000) g",
    });
    defer session.deinit();
    const first = "SELECT ctid FROM t WHERE n = 0 LIMIT 5";
    for ([_]struct { []const u8, []const u8 }{
        .{ "SELECT id FROM t WHERE ctid = '(0,1500)'", "1500" },
        .{ "SELECT id FROM t WHERE ctid = '(7,9)'", "" },
        .{ "SELECT id FROM t WHERE '(0,1500)' = ctid AND n = 0", "1500" },
        .{ "SELECT id FROM t WHERE ctid IN ('(0,8)', '(0,3)', '(9,9)', '(0,3)')", "3;8" },
        .{ "SELECT id FROM t WHERE ctid = ANY ('{\"(0,8)\",\"(0,3)\"}'::tid[])", "3;8" },
        .{ "SELECT count(*) FROM t WHERE ctid IN (" ++ first ++ ")", "5" },
        .{ "SELECT count(*) FROM t WHERE ctid = ANY (ARRAY(" ++ first ++ "))", "5" },
        .{ "UPDATE t SET n = 1 WHERE ctid = '(0,2)' RETURNING id", "2" },
        .{ "UPDATE t SET n = 1 WHERE ctid IN (" ++ first ++ ") RETURNING id", "1;3;4;5;6" },
        .{ "DELETE FROM t WHERE ctid IN (" ++ first ++ ") RETURNING id", "7;8;9;10;11" },
        .{ "DELETE FROM t WHERE ctid = ANY (ARRAY(" ++ first ++ ")) RETURNING n", "0;0;0;0;0" },
    }) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        interrupt.rows_until_stop = 100;
        defer interrupt.rows_until_stop = null;
        try session.expect(case[0], case[1]);
    }
}
