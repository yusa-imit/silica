//! Decides a condition for many rows of one operator.
//!
//! `executor.evalCondition` reads the expression anew for each row: it looks for the place of each
//! column, and computes and copies each constant. Most conditions compare columns with constants or
//! with each other. Here both is done once. Whatever is not that simple, and every pair of values
//! that needs more than a look, still goes to `evalCondition`, so that the answers are the same.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Catalog = @import("catalog.zig").Catalog;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Row = executor.Row;
const Truth = executor.Truth;
const Value = executor.Value;
const interrupt = @import("interrupt.zig");
const push_down = @import("push_down.zig");
const rewrite = @import("rewrite.zig");
const RowNames = @import("row_names.zig").RowNames;

pub const QuickCondition = struct {
    arena: std.heap.ArenaAllocator,
    /// Those of the rows that the places are for.
    names: *RowNames,
    whole: Part,

    /// Null if there is nothing in the condition that would be faster. `row` is one of the rows.
    pub fn of(context: Context, condition: *const Expr, row: *const Row) ?QuickCondition {
        const names = row.names orelse return null;
        var arena: std.heap.ArenaAllocator = .init(context.gpa);
        const reader: Reader = .{ .context = context, .arena = arena.allocator(), .row = row };
        const whole = reader.partOf(condition) catch {
            arena.deinit(); // Without memory for it, the slow way needs none.
            return null;
        };
        if (whole == .other) {
            arena.deinit();
            return null;
        }
        return .{ .arena = arena, .names = names.hold(), .whole = whole };
    }

    pub fn deinit(self: *QuickCondition) void {
        self.names.release();
        self.arena.deinit();
    }

    /// Whether the columns of the row are where they were for `of`.
    pub fn isFor(self: *const QuickCondition, row: *const Row) bool {
        // Somebody wants to know whether a name is of this row, see `Row.is_read`.
        return row.names == self.names and row.is_read == null;
    }

    pub fn decide(self: *const QuickCondition, context: Context, row: *const Row) EvalError!Truth {
        return truthOf(context, &self.whole, row);
    }
};

/// What an expression needs beside the row.
pub const Context = struct {
    io: Io,
    gpa: Allocator,
    catalog: ?*Catalog,
};

const Part = union(enum) {
    all: []const Part,
    any: []const Part,
    not: *const Part,
    compare: Compare,
    is_null: struct { place: usize, is_negated: bool, expr: *const Expr },
    listed: Listed,
    other: *const Expr,
};

const Compare = struct {
    left: Side,
    op: ast.BinaryOp,
    right: Side,
    /// The same as an expression.
    expr: *const Expr,
};

const Side = union(enum) {
    /// The place in the row.
    column: usize,
    constant: Value,

    fn in(self: *const Side, row: *const Row) *const Value {
        return switch (self.*) {
            // A row from before ALTER TABLE ADD COLUMN is shorter.
            .column => |place| if (place < row.values.len) &row.values[place] else &none,
            .constant => |*value| value,
        };
    }
};

/// `column IN (...)` and `column = ANY (...)`
const Listed = struct {
    place: usize,
    values: []const Value,
    /// The values in order, if all of them are integers or NULL and there are many.
    numbers: ?[]const i64,
    has_null: bool,
    expr: *const Expr,
};

const none: Value = .null_value;

// ── Rows ──────────────────────────

fn truthOf(context: Context, part: *const Part, row: *const Row) EvalError!Truth {
    switch (part.*) {
        .all => |parts| {
            var truth: Truth = true;
            for (parts) |*own| {
                const one = try truthOf(context, own, row);
                if (one == false) return false;
                truth = executor.truthAnd(truth, one);
            }
            return truth;
        },
        .any => |parts| {
            var truth: Truth = false;
            for (parts) |*own| {
                const one = try truthOf(context, own, row);
                if (one == true) return true;
                truth = executor.truthOr(truth, one);
            }
            return truth;
        },
        .not => |inner| return if (try truthOf(context, inner, row)) |truth| !truth else null,
        .compare => |*own| {
            const left, const right = .{ own.left.in(row), own.right.in(row) };
            switch (compare(left, right)) {
                .order => |order| return executor.holds(own.op, order),
                .unknown => return null,
                .not_simple => return slowTruthOf(context, own.expr, row),
            }
        },
        .is_null => |own| {
            const side: Side = .{ .column = own.place };
            const value = side.in(row);
            if (value.* == .record) return slowTruthOf(context, own.expr, row);
            return (value.* == .null_value) != own.is_negated;
        },
        .listed => |*own| return isListed(context, own, row),
        .other => |expr| return slowTruthOf(context, expr, row),
    }
}

fn slowTruthOf(context: Context, expr: *const Expr, row: *const Row) EvalError!Truth {
    return executor.evalCondition(context.io, context.gpa, expr, row, context.catalog);
}

fn isListed(context: Context, listed: *const Listed, row: *const Row) EvalError!Truth {
    const side: Side = .{ .column = listed.place };
    const value = side.in(row);
    if (listed.values.len == 0) return false;
    if (listed.numbers) |numbers| if (value.* == .integer) {
        const found = std.sort.binarySearch(i64, numbers, value.integer, orderOfNumbers);
        return if (found != null) true else if (listed.has_null) null else false;
    };
    var truth: Truth = false;
    for (listed.values) |*own| switch (compare(value, own)) {
        .order => |order| if (order == .eq) return true,
        .unknown => truth = null,
        .not_simple => return slowTruthOf(context, listed.expr, row),
    };
    return truth;
}

fn orderOfNumbers(wanted: i64, number: i64) std.math.Order {
    return std.math.order(wanted, number);
}

const Comparison = union(enum) {
    order: std.math.Order,
    /// One of them is NULL.
    unknown,
    /// Only `compareOperands` knows it, or whether it is an error.
    not_simple,
};

fn compare(left: *const Value, right: *const Value) Comparison {
    if (left.* == .integer and right.* == .integer) {
        return .{ .order = std.math.order(left.integer, right.integer) };
    }
    const kind = Kind.of(left.*);
    const other = Kind.of(right.*);
    if (kind == .other or other == .other) return .not_simple;
    if (kind == .nothing or other == .nothing) return .unknown;
    return if (kind == other) .{ .order = left.compare(right.*) } else .not_simple;
}

/// Values of one kind have an order without any conversion.
const Kind = enum {
    nothing,
    number,
    text,
    boolean,
    date,
    time,
    timestamp,
    timestamptz,
    uuid,
    other,

    fn of(value: Value) Kind {
        return switch (value) {
            .null_value => .nothing,
            .integer, .real, .numeric => .number,
            .text => .text,
            .boolean => .boolean,
            .date => .date,
            .time => .time,
            .timestamp => .timestamp,
            .timestamptz => .timestamptz,
            .uuid => .uuid,
            else => .other,
        };
    }
};

// ── Expressions ──────────────────────

/// So many numbers are found faster in order.
const numbers_min = 8;

const Reader = struct {
    context: Context,
    arena: Allocator,
    row: *const Row,

    fn partOf(self: *const Reader, condition: *const Expr) Allocator.Error!Part {
        const expr = rewrite.bare(condition);
        return switch (expr.*) {
            .binary_op => |*binary| switch (binary.op) {
                .@"and", .@"or" => self.chainOf(expr, binary.op),
                .equal,
                .not_equal,
                .less_than,
                .greater_than,
                .less_than_or_equal,
                .greater_than_or_equal,
                => self.compareOf(binary.left, binary.op, binary.right, expr),
                else => .{ .other = expr },
            },
            .unary_op => |unary| if (unary.op == .not)
                self.not(try self.partOf(unary.operand), expr)
            else
                .{ .other = expr },
            .between => |between| self.betweenOf(&between, expr),
            .is_null => |is| if (self.placeOf(is.expr)) |place|
                .{ .is_null = .{ .place = place, .is_negated = is.negated, .expr = expr } }
            else
                .{ .other = expr },
            .in_list => |in| self.listOf(&in, expr),
            .any => |any| self.anyOf(any.expr, any.op, any.array, expr),
            else => .{ .other = expr },
        };
    }

    fn not(self: *const Reader, inner: Part, expr: *const Expr) Allocator.Error!Part {
        if (inner == .other) return .{ .other = expr };
        const own = try self.arena.create(Part);
        own.* = inner;
        return .{ .not = own };
    }

    fn chainOf(self: *const Reader, chain: *const Expr, op: ast.BinaryOp) Allocator.Error!Part {
        // A list of thousands of parts is a tree that is as deep on its left side.
        var parts: std.ArrayList(Part) = .empty;
        var is_simple = false;
        var next = chain;
        while (next.* == .binary_op and next.binary_op.op == op) {
            try parts.append(self.arena, try self.partOf(next.binary_op.right));
            next = rewrite.bare(next.binary_op.left);
        }
        try parts.append(self.arena, try self.partOf(next));
        std.mem.reverse(Part, parts.items);
        for (parts.items) |own| if (own != .other) {
            is_simple = true;
        };
        if (!is_simple) return .{ .other = chain };
        return if (op == .@"and") .{ .all = parts.items } else .{ .any = parts.items };
    }

    fn compareOf(
        self: *const Reader,
        left: *const Expr,
        op: ast.BinaryOp,
        right: *const Expr,
        whole: *const Expr,
    ) Allocator.Error!Part {
        const first = try self.sideOf(left) orelse return .{ .other = whole };
        const second = try self.sideOf(right) orelse return .{ .other = whole };
        if (first == .constant and second == .constant) return .{ .other = whole };
        return .{ .compare = .{ .left = first, .op = op, .right = second, .expr = whole } };
    }

    fn betweenOf(
        self: *const Reader,
        between: *const @FieldType(Expr, "between"),
        whole: *const Expr,
    ) Allocator.Error!Part {
        const parts = try self.arena.alloc(Part, 2);
        const ops = [_]ast.BinaryOp{ .greater_than_or_equal, .less_than_or_equal };
        for (parts, ops, [_]*const Expr{ between.low, between.high }) |*part, op, end| {
            const half = try self.arena.create(Expr);
            half.* = .{ .binary_op = .{ .left = between.expr, .op = op, .right = end } };
            part.* = try self.compareOf(between.expr, op, end, half);
            if (part.* == .other) return .{ .other = whole };
        }
        const both: Part = .{ .all = parts };
        return if (between.negated) self.not(both, whole) else both;
    }

    fn listOf(
        self: *const Reader,
        in: *const @FieldType(Expr, "in_list"),
        whole: *const Expr,
    ) Allocator.Error!Part {
        const other: Part = .{ .other = whole };
        const place = self.placeOf(in.expr) orelse return other;
        const values = try self.arena.alloc(Value, in.list.len);
        for (values, in.list) |*value, item| value.* = self.valueOf(item) orelse return other;
        if (!in.negated) return self.listed(place, values, whole);
        // A row that needs the slow way asks for what `not` turns around then.
        const plain = try self.arena.create(Expr);
        plain.* = .{ .in_list = .{ .expr = in.expr, .list = in.list } };
        return self.not(try self.listed(place, values, plain), whole);
    }

    fn anyOf(
        self: *const Reader,
        expr: *const Expr,
        op: ast.BinaryOp,
        array: *const Expr,
        whole: *const Expr,
    ) Allocator.Error!Part {
        const other: Part = .{ .other = whole };
        if (op != .equal) return other;
        const place = self.placeOf(expr) orelse return other;
        const value = self.valueOf(array) orelse return other;
        if (value != .array) return other;
        return self.listed(place, value.array, whole);
    }

    fn listed(
        self: *const Reader,
        place: usize,
        values: []const Value,
        whole: *const Expr,
    ) Allocator.Error!Part {
        var result: Listed = .{
            .place = place,
            .values = values,
            .numbers = null,
            .has_null = false,
            .expr = whole,
        };
        if (values.len < numbers_min) return .{ .listed = result };
        const numbers = try self.arena.alloc(i64, values.len);
        var count: usize = 0;
        for (values) |value| switch (value) {
            .integer => |number| {
                numbers[count] = number;
                count += 1;
            },
            .null_value => result.has_null = true,
            else => return .{ .listed = result },
        };
        std.mem.sortUnstable(i64, numbers[0..count], {}, std.sort.asc(i64));
        result.numbers = numbers[0..count];
        return .{ .listed = result };
    }

    fn sideOf(self: *const Reader, expr: *const Expr) Allocator.Error!?Side {
        if (self.placeOf(expr)) |place| return .{ .column = place };
        return .{ .constant = self.valueOf(expr) orelse return null };
    }

    fn placeOf(self: *const Reader, expr: *const Expr) ?usize {
        return executor.columnPlace(self.row, expr);
    }

    /// The value of a constant. Null for all else, and if it has none: such an error belongs to the
    /// rows that need the value, and there may be none.
    fn valueOf(self: *const Reader, expr: *const Expr) ?Value {
        if (!isConstant(expr)) return null;
        const db = interrupt.current();
        const detail = if (db) |session| session.detail else null;
        const context = self.context;
        return executor.evalExpr(context.io, self.arena, expr, self.row, context.catalog) catch {
            if (db) |session| session.detail = detail.?;
            return null;
        };
    }
};

fn isConstant(expr: *const Expr) bool {
    const bare = rewrite.bare(expr);
    if (bare.* != .array_constructor) return push_down.isConstant(bare);
    return for (bare.array_constructor) |item| {
        if (!push_down.isConstant(item)) break false;
    } else true;
}

// ── Tests ────────────────────────────

const testing = std.testing;
const AstArena = ast.AstArena;
const Parser = @import("parser.zig").Parser;

/// Writes a condition of columns, constants and what is between them.
const Writer = struct {
    random: std.Random,
    out: *std.Io.Writer,

    const Error = std.Io.Writer.Error;

    fn condition(self: Writer, depth: u8) Error!void {
        const out = self.out;
        if (depth > 0) switch (self.random.uintLessThan(u8, 6)) {
            0, 1 => {
                const op = if (self.random.boolean()) " AND " else " OR ";
                try out.writeAll("(");
                for (0..self.random.intRangeAtMost(u8, 2, 4)) |i| {
                    if (i > 0) try out.writeAll(op);
                    try self.condition(depth - 1);
                }
                return out.writeAll(")");
            },
            2 => {
                try out.writeAll("NOT (");
                try self.condition(depth - 1);
                return out.writeAll(")");
            },
            else => {},
        };
        const negation = if (self.random.boolean()) "NOT " else "";
        switch (self.random.uintLessThan(u8, 8)) {
            0 => {
                try self.side();
                try out.print(" {s}BETWEEN ", .{negation});
                try self.side();
                try out.writeAll(" AND ");
                try self.side();
            },
            1 => {
                try self.side();
                try out.print(" IS {s}NULL", .{negation});
            },
            2 => {
                try self.side();
                try out.print(" {s}IN (", .{negation});
                for (0..self.random.intRangeAtMost(u8, 1, 12)) |i| {
                    if (i > 0) try out.writeAll(", ");
                    if (self.random.boolean()) try self.number() else try self.side();
                }
                try out.writeAll(")");
            },
            3 => {
                try self.side();
                try out.writeAll(" = ANY (ARRAY[");
                for (0..self.random.intRangeAtMost(u8, 1, 12)) |i| {
                    if (i > 0) try out.writeAll(", ");
                    try self.number();
                }
                try out.writeAll("])");
            },
            4 => try out.writeAll("flag"),
            else => {
                try self.side();
                try out.writeAll(self.oneOf(&.{ " = ", " <> ", " < ", " > ", " <= ", " >= " }));
                try self.side();
            },
        }
    }

    fn side(self: Writer) Error!void {
        const columns = [_][]const u8{ "a", "b", "x", "name", "day", "at", "flag" };
        const others = [_][]const u8{
            "'b'",
            "'3'",
            "DATE '2024-02-03'",
            "NULL",
            "x + a",
            "lower('B')",
            "1 / 0",
            "1e0",
            "(2.50)",
            "a / 0",
            "TIMESTAMP '2024-02-03'",
            "true",
            "ROW(1, 2)",
            "'3'::integer",
            "-1",
            "(DATE '2024-02-03' + 1)",
            "CAST('z' AS INTEGER)",
        };
        if (self.random.uintLessThan(u8, 3) > 0) return self.out.writeAll(self.oneOf(&columns));
        if (self.random.boolean()) return self.number();
        try self.out.writeAll(self.oneOf(&others));
    }

    fn number(self: Writer) Error!void {
        if (self.random.uintLessThan(u8, 12) == 0) return self.out.writeAll("NULL");
        try self.out.print("{d}", .{self.random.uintLessThan(u8, 5)});
    }

    fn oneOf(self: Writer, texts: []const []const u8) []const u8 {
        return texts[self.random.uintLessThan(usize, texts.len)];
    }
};

test "IN and NOT IN with values that need more than a look" {
    const Session = @import("answer_test.zig").Session;
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, span INTERVAL)",
        "INSERT INTO t SELECT i, i % 4 * INTERVAL '1 day' FROM generate_series(1, 400) i",
        "INSERT INTO t VALUES (401, NULL)",
    });
    defer session.deinit();
    try session.expect("SELECT count(*) FROM t WHERE span IN ('24 hours', '9 days')", "100");
    try session.expect("SELECT count(*) FROM t WHERE span NOT IN ('24 hours', '9 days')", "300");
}

test "the quick way gives the same answers" {
    const gpa = testing.allocator;
    const context: Context = .{ .io = testing.io, .gpa = gpa, .catalog = null };
    var list = [_][]const u8{ "t.a", "t.b", "t.x", "t.name", "t.day", "t.at", "t.flag" };
    const names = try RowNames.create(gpa, try gpa.dupe([]const u8, &list));
    defer names.release();
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    var quick_count: usize = 0;
    for (0..6000) |turn| {
        var arena: AstArena = .init(gpa);
        defer arena.deinit();
        var text: std.Io.Writer.Allocating = .init(arena.allocator());
        try text.writer.writeAll("SELECT 1 FROM t WHERE ");
        // Few parts, so that one that is wrong decides, and many, for how they go together.
        const depth: u8 = @intCast(1 + turn % 3);
        try (Writer{ .random = random, .out = &text.writer }).condition(depth);
        var parser = try Parser.init(gpa, text.written(), &arena);
        defer parser.deinit();
        const stmt = (try parser.parseStatement()).?;
        const condition = stmt.select.where.?;
        var quick: ?QuickCondition = null;
        defer if (quick) |*own| own.deinit();
        for (0..12) |round| {
            var values = [_]Value{
                .{ .integer = random.uintLessThan(u8, 5) },
                .{ .numeric = .of(random.uintLessThan(u8, 5) * 5, 1) },
                .{ .real = @floatFromInt(random.uintLessThan(u8, 5)) },
                .{ .text = if (random.boolean()) "b" else "3" },
                .{ .date = 19_756 + @as(i32, random.uintLessThan(u8, 3)) },
                .{ .timestamp = 19_756 * std.time.us_per_day },
                .{ .boolean = random.boolean() },
            };
            for (&values) |*value| if (random.uintLessThan(u8, 8) == 0) {
                value.* = if (random.boolean()) .null_value else .{ .text = "b" };
            };
            const row: Row = .{
                .columns = names.list,
                .names = names,
                // A row of before ALTER TABLE has fewer columns.
                .values = values[0 .. values.len - @as(usize, @intFromBool(round == 5))],
                .allocator = gpa,
                .is_lent = true,
            };
            if (round == 0) quick = .of(context, condition, &row);
            const own = &(quick orelse break);
            quick_count += 1;
            const slow = slowTruthOf(context, condition, &row);
            const fast = own.decide(context, &row);
            errdefer std.debug.print("{s}\n", .{text.written()});
            try testing.expectEqual(slow, fast);
        }
    }
    try testing.expect(quick_count > 10_000);
}
