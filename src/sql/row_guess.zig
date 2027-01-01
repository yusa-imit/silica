//! Guesses how many rows the parts of a plan give, for those who choose between plans.
//!
//! The size of a table, and of a part of an index, is known from a few of its pages. How common a
//! value is, ANALYZE has found out. Without that, a condition has the share that PostgreSQL gives
//! it then.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Value = @import("executor.zig").Value;
const HeldTable = @import("table_cache.zig").HeldTable;
const index_lookup = @import("index_lookup.zig");
const Condition = index_lookup.Condition;
const index_search = @import("index_search.zig");
const pattern = @import("pattern.zig");
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const push_down = @import("push_down.zig");
const rewrite = @import("rewrite.zig");
const stability = @import("stability.zig");
const ColumnStats = @import("stats.zig").ColumnStats;

/// The shares of conditions about which nothing is known.
const usual = struct {
    const equal = 0.005;
    const range = 1.0 / 3.0;
    /// Between two values.
    const ranges = 0.005;
    const is_null = 0.005;
    const other = 0.5;
    /// How many different values a column has.
    const distinct = 200;
    /// How many values are in an array that a statement gets.
    const array_length = 10;
    const function_rows = 1000;
};
/// No condition is so rare that nothing is left of a large table.
const share_min = 1e-7;

/// How many rows something gives.
pub const Rows = struct {
    count: f64,
    /// How many have to be read for them. A row that an index finds counts as several.
    read_count: f64,
    /// Where they are from, if it is one table.
    table: ?*Table = null,
};

pub const Table = struct {
    held: *HeldTable,
    info: *const TableInfo,
    /// What the statement calls it.
    name: []const u8,
    /// Without any condition.
    row_count: f64,
};

/// About how many rows of the table of a condition have the same values for the items.
pub fn rowsPerKey(condition: *const Condition, items: []const ast.OrderByItem) EngineError!f64 {
    var guesser: Guesser = .init(condition.db);
    defer guesser.deinit();
    const table = try guesser.openTable(condition.table.name, condition.name) orelse return 1;
    return guesser.rowsPerKeyOf(table, items);
}

pub const Guesser = struct {
    db: *Database,
    /// For what is only needed to guess.
    arena: ast.AstArena,
    held: std.ArrayList(*HeldTable) = .empty,
    /// The tables whose sizes the guesses rest on, for `LogicalPlan.sizes`.
    sizes: std.ArrayList(planner.TableSize) = .empty,

    pub fn init(db: *Database) Guesser {
        return .{ .db = db, .arena = .init(db.allocator) };
    }

    pub fn deinit(self: *Guesser) void {
        for (self.held.items) |held| held.release();
        self.arena.deinit();
    }

    // ── Rows ──

    /// The rows of `node` for which all of `parts` are true. Null if nobody can tell.
    pub fn rowsOf(
        self: *Guesser,
        node: *const PlanNode,
        parts: []const *const Expr,
    ) EngineError!?Rows {
        if (Database.joinableScan(node)) |scan| return self.rowsOfScan(scan, parts);
        if (node.* == .filter) {
            var all: push_down.Parts = .empty;
            const gpa = self.arena.allocator();
            try push_down.splitParts(gpa, node.filter.predicate, &all);
            try all.appendSlice(gpa, parts);
            return self.rowsOf(node.filter.input, all.items);
        }
        var rows = try self.rowsOfNode(node) orelse return null;
        rows.count *= try self.shareOfAll(null, parts);
        return rows;
    }

    fn rowsOfNode(self: *Guesser, node: *const PlanNode) EngineError!?Rows {
        switch (node.*) {
            .scan => return null, // `joinableScan` has taken the others.
            .filter => return self.rowsOf(node, &.{}),
            inline .project, .sort, .arrange, .shared_columns, .window => |own| {
                return self.withoutTable(own.input);
            },
            .subquery_scan => |query| return self.withoutTable(query.input),
            .unfold => |unfold| {
                var rows = try self.withoutTable(unfold.input) orelse return null;
                rows.count *= usual.array_length;
                return rows;
            },
            .distinct => |distinct| {
                var rows = try self.withoutTable(distinct.input) orelse return null;
                rows.count = @min(rows.count, usual.distinct);
                return rows;
            },
            .aggregate => |aggregate| {
                var rows = try self.withoutTable(aggregate.input) orelse return null;
                const groups = std.math.pow(f64, usual.distinct, @floatFromInt(@min(
                    aggregate.group_by.len,
                    8,
                )));
                rows.count = @min(rows.count, groups);
                return rows;
            },
            .limit => |limit| {
                var rows = try self.withoutTable(limit.input) orelse return null;
                const expr = rewrite.bare(limit.limit_expr orelse return rows);
                const count: f64 = if (expr.* == .integer_literal)
                    @floatFromInt(@max(0, expr.integer_literal))
                else
                    rows.count / 10;
                rows.count = @min(rows.count, count);
                return rows;
            },
            .set_op => |set| {
                const left = try self.withoutTable(set.left) orelse return null;
                const right = try self.withoutTable(set.right) orelse return null;
                return .{
                    .count = left.count + right.count,
                    .read_count = left.read_count + right.read_count,
                };
            },
            .join => |join| return self.rowsOfJoin(&join),
            .values_table_scan => |values| return ofCount(@floatFromInt(values.rows.len)),
            .table_function_scan => |function| return ofCount(
                if (std.ascii.eqlIgnoreCase(function.function_name, "unnest"))
                    usual.array_length
                else
                    usual.function_rows,
            ),
            .values, .empty => return ofCount(1),
        }
    }

    fn ofCount(count: f64) Rows {
        return .{ .count = count, .read_count = count };
    }

    fn withoutTable(self: *Guesser, node: *const PlanNode) EngineError!?Rows {
        var rows = try self.rowsOf(node, &.{}) orelse return null;
        rows.table = null;
        return rows;
    }

    /// Most joins lead from a key to the rows that name it.
    fn rowsOfJoin(self: *Guesser, join: *const PlanNode.Join) EngineError!?Rows {
        const left = try self.withoutTable(join.left) orelse return null;
        const right = try self.withoutTable(join.right) orelse return null;
        const is_product = join.on_condition == null;
        return .{
            .count = if (is_product) left.count * right.count else @max(left.count, right.count),
            .read_count = left.read_count + right.read_count,
        };
    }

    fn rowsOfScan(
        self: *Guesser,
        scan: PlanNode.Scan,
        parts: []const *const Expr,
    ) EngineError!?Rows {
        const table = try self.openTable(scan.table, scan.name()) orelse return null;
        const row_count = table.row_count;
        if (parts.len == 0) {
            return .{ .count = row_count, .read_count = row_count, .table = table };
        }
        var whole = parts[0];
        for (parts[1..]) |part| whole = try self.arena.create(Expr, .{ .binary_op = .{
            .left = whole,
            .op = .@"and",
            .right = part,
        } });
        const condition = try self.arena.allocator().create(Condition);
        const db = self.db;
        condition.* =
            try .readFor(db, &self.arena, table.info, table.name, whole, null, .certain);
        const of: Of = .{ .table = table, .condition = condition };
        var rows: Rows = .{ .count = row_count, .read_count = row_count, .table = table };
        var rest = condition.parts;
        const search = if (table.info.isPartitioned()) null else try index_search.find(condition);
        if (search) |*found| {
            const count = if (found.finds_one) 1 else @min(row_count, found.row_count);
            rows.count = count;
            rows.read_count = @min(row_count, count * Database.index_cost);
            rest = try self.partsBeside(condition, found);
        }
        rows.count *= try self.shareOfAll(of, rest);
        // The values of others come when the statement runs.
        for (rest) |part| {
            const expr = rewrite.bare(part);
            if (expr.* != .binary_op or expr.binary_op.op != .equal) continue;
            const place, _ = of.sidesOf(expr.binary_op.left, expr.binary_op.right) orelse continue;
            const found = try self.countFound(table, place) orelse continue;
            rows.read_count = @min(rows.read_count, found * Database.index_cost);
        }
        return rows;
    }

    /// The parts of the condition that the search does not look for.
    fn partsBeside(
        self: *Guesser,
        condition: *const Condition,
        search: *const index_search.Search,
    ) EngineError![]const *const Expr {
        const uses = try index_search.usesOf(condition, search);
        var rest: std.ArrayList(*const Expr) = .empty;
        for (condition.parts, uses.parts) |part, column| {
            if (column == null) try rest.append(self.arena.allocator(), part);
        }
        return rest.items;
    }

    /// `name` is what the statement calls it.
    fn openTable(self: *Guesser, table_name: []const u8, name: []const u8) EngineError!?*Table {
        const gpa = self.arena.allocator();
        const held = self.db.holdTable(table_name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        self.held.append(gpa, held) catch |err| {
            held.release();
            return err;
        };
        const info = &held.table;
        const table = try gpa.create(Table);
        table.* = .{
            .held = held,
            .info = info,
            .name = name,
            .row_count = @max(1, try self.sizeOf(info)),
        };
        return table;
    }

    fn sizeOf(self: *Guesser, info: *const TableInfo) EngineError!f64 {
        const row_count = try self.db.guessRowCount(info);
        const root = info.data_root_page_id;
        const is_known = for (self.sizes.items) |*size| {
            if (size.root_page_id == root) break true;
        } else root == 0; // The rows of a partitioned table are in others.
        if (!is_known) try self.sizes.append(self.arena.allocator(), .{
            .root_page_id = root,
            .row_count = row_count,
        });
        return row_count;
    }

    // ── Columns ──

    /// About how many different values a column of the rows has.
    pub fn distinctOf(self: *Guesser, rows: *const Rows, column: []const u8) EngineError!f64 {
        const table = rows.table orelse return std.math.clamp(rows.count, 1, usual.distinct);
        // Each row has a `ctid` of its own.
        const place = table.info.columnIndex(column) orelse return table.row_count;
        return self.countDistinct(table, place);
    }

    fn countDistinct(self: *Guesser, table: *Table, place: u16) EngineError!f64 {
        const row_count = table.row_count;
        for (table.info.indexes) |*index| {
            if (index.hasColumns(&.{place}) and index.allowsOne()) return row_count;
        }
        if (try self.statsOf(table, place)) |stats| if (stats.distinct != 0) {
            return std.math.clamp(stats.distinctIn(row_count), 1, row_count);
        };
        if (table.info.columns[place].column_type == .boolean) return @min(2, row_count);
        const parent = parentOf(table.info, place) orelse return @min(usual.distinct, row_count);
        const held = self.db.holdTable(parent) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else row_count;
        defer held.release();
        return std.math.clamp(try self.sizeOf(&held.table), 1, row_count);
    }

    /// The table that has a row for each value of the column.
    fn parentOf(info: *const TableInfo, place: u16) ?[]const u8 {
        for (info.constraints) |*constraint| {
            if (constraint.rule != .foreign_key) continue;
            const key = &constraint.rule.foreign_key;
            if (key.columns.len > 1) continue;
            if (std.mem.eql(u8, key.columns[0], info.columns[place].name)) return key.parent;
        }
        return null;
    }

    /// About how many rows of the table an index finds for one value of a column. Null if there is
    /// no such index.
    pub fn foundOf(self: *Guesser, rows: *const Rows, column: []const u8) EngineError!?f64 {
        const table = rows.table orelse return null;
        return self.countFound(table, table.info.columnIndex(column) orelse return null);
    }

    fn countFound(self: *Guesser, table: *Table, place: u16) EngineError!?f64 {
        for (table.info.indexes) |*index| {
            if (index.state != .valid or !index.hasRowEntries() or !index.isPlain()) continue;
            if (index.placeAt(0) != place) continue;
            return table.row_count / try self.countDistinct(table, place);
        }
        return null;
    }

    /// Of all combinations of values of the columns of a unique index, the share that is there.
    pub fn shareOfKey(
        self: *Guesser,
        rows: *const Rows,
        index: *const catalog.IndexInfo,
    ) EngineError!f64 {
        const table = rows.table.?;
        var combinations: f64 = 1;
        for (0..index.columnCount()) |i| {
            combinations *= try self.countDistinct(table, index.columnAt(i));
        }
        return @min(1, table.row_count / combinations);
    }

    /// About how many rows of a table have the same values for the items of an ORDER BY.
    pub fn rowsPerKey(
        self: *Guesser,
        scan: PlanNode.Scan,
        items: []const ast.OrderByItem,
    ) EngineError!f64 {
        const table = try self.openTable(scan.table, scan.name()) orelse return 1;
        return self.rowsPerKeyOf(table, items);
    }

    fn rowsPerKeyOf(
        self: *Guesser,
        table: *Table,
        items: []const ast.OrderByItem,
    ) EngineError!f64 {
        var combinations: f64 = 1;
        for (items) |*item| {
            var buffer: [4]u16 = @splat(0);
            var places: std.ArrayList(u16) = .initBuffer(&buffer);
            const reads: ReadsColumns = .{ .table = table.info, .places = &places };
            _ = rewrite.any(reads, *const Expr, item.expr);
            // Most values that are computed are different for different values of their columns.
            for (places.items) |place| combinations *= try self.countDistinct(table, place);
        }
        return @max(1, table.row_count / combinations);
    }

    fn statsOf(self: *Guesser, table: *Table, place: u16) EngineError!?*const ColumnStats {
        return table.held.statsOf(&self.db.catalog, place) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
    }

    // ── Conditions ──

    /// What the condition is about, if that is one table.
    const Of = struct {
        table: *Table,
        condition: *const Condition,

        /// The column that is compared, and with what: something that is the same for all rows.
        fn sidesOf(
            self: Of,
            left: *const Expr,
            right: *const Expr,
        ) ?struct { u16, *const Expr } {
            const place, const other = if (self.condition.placeOf(left)) |place|
                .{ place, right }
            else
                .{ self.condition.placeOf(right) orelse return null, left };
            const reads = ReadsTable{ .condition = self.condition };
            return if (rewrite.any(reads, *const Expr, other)) null else .{ place, other };
        }
    };

    /// The share of the rows for which a condition between several tables is true.
    pub fn shareOfPart(self: *Guesser, part: *const Expr) EngineError!f64 {
        return self.shareOf(null, part);
    }

    fn shareOfAll(self: *Guesser, of: ?Of, parts: []const *const Expr) EngineError!f64 {
        var share: f64 = 1;
        var ranges: std.ArrayList(Range) = .empty;
        for (parts) |part| {
            const range = try self.rangeOf(of, part) orelse {
                share *= try self.shareOf(of, part);
                continue;
            };
            for (ranges.items) |*other| {
                if (other.place != range.place) continue;
                other.meet(&range);
                break;
            } else try ranges.append(self.arena.allocator(), range);
        }
        for (ranges.items) |*range| share *= range.share();
        return std.math.clamp(share, share_min, 1);
    }

    fn shareOf(self: *Guesser, of: ?Of, part: *const Expr) EngineError!f64 {
        const share: f64 = switch (rewrite.bare(part).*) {
            .binary_op => |binary| switch (binary.op) {
                .@"and" => try self.shareOf(of, binary.left) * try self.shareOf(of, binary.right),
                .@"or" => either: {
                    const left = try self.shareOf(of, binary.left);
                    const right = try self.shareOf(of, binary.right);
                    break :either left + right - left * right;
                },
                .equal => try self.shareOfEqual(of, binary.left, binary.right),
                .not_equal => 1 - try self.shareOfEqual(of, binary.left, binary.right),
                .less_than, .greater_than, .less_than_or_equal, .greater_than_or_equal => range: {
                    const range = try self.rangeOf(of, part) orelse break :range usual.range;
                    break :range range.share();
                },
                else => usual.equal,
            },
            .unary_op => |unary| if (unary.op == .not)
                1 - try self.shareOf(of, unary.operand)
            else
                usual.other,
            .is_null => |is| turned(try self.shareOfNull(of, is.expr), is.negated),
            .in_list => |in| turned(try self.shareOfList(of, in.expr, in.list), in.negated),
            .between => |between| between: {
                const range = try self.rangeOf(of, part);
                break :between if (range) |*own| own.share() else turned(
                    usual.ranges,
                    between.negated,
                );
            },
            .like => |like| turned(try self.shareOfLike(of, part), like.negated),
            .any => |any| if (any.op != .equal)
                usual.other
            else if (any.array.* == .array_constructor)
                try self.shareOfList(of, any.expr, any.array.array_constructor)
            else
                usual.array_length * try self.shareOfList(of, any.expr, &.{any.array}),
            .column_ref => try self.shareOfTrue(of, part),
            .boolean_literal => |is_true| if (is_true) 1 else 0,
            .null_literal => 0,
            else => usual.other,
        };
        return std.math.clamp(share, share_min, 1);
    }

    fn turned(share: f64, is_negated: bool) f64 {
        return if (is_negated) 1 - share else share;
    }

    fn shareOfEqual(
        self: *Guesser,
        of: ?Of,
        left: *const Expr,
        right: *const Expr,
    ) EngineError!f64 {
        const own = of orelse return usual.equal;
        const place, const other = own.sidesOf(left, right) orelse return usual.equal;
        return self.shareOfValue(own, place, try self.constantOf(own, place, other));
    }

    /// The share of the rows with a value in a column. Null stands for one that nobody knows yet.
    fn shareOfValue(self: *Guesser, of: Of, place: u16, value: ?Value) EngineError!f64 {
        const distinct = try self.countDistinct(of.table, place);
        const stats = try self.statsOf(of.table, place) orelse return 1 / distinct;
        var rest = 1 - stats.null_fraction;
        const wanted = value orelse return rest / distinct;
        for (stats.common_values, stats.common_fractions) |common, fraction| {
            if (wanted.eql(common)) return fraction;
            rest -= fraction;
        }
        const rest_distinct = distinct - @as(f64, @floatFromInt(stats.common_values.len));
        const share = @max(0, rest) / @max(1, rest_distinct);
        const least = stats.common_fractions;
        return if (least.len > 0) @min(share, least[least.len - 1]) else share;
    }

    fn shareOfList(
        self: *Guesser,
        of: ?Of,
        expr: *const Expr,
        list: []const *const Expr,
    ) EngineError!f64 {
        if (list.len == 1 and list[0].* == .subquery) return usual.other;
        const length: f64 = @floatFromInt(list.len);
        const own = of orelse return @min(1, usual.equal * length);
        const place = own.condition.placeOf(expr) orelse return @min(1, usual.equal * length);
        var share: f64 = 0;
        for (list) |item| {
            share += try self.shareOfValue(own, place, try self.constantOf(own, place, item));
        }
        return @min(1, share);
    }

    fn shareOfNull(self: *Guesser, of: ?Of, expr: *const Expr) EngineError!f64 {
        const own = of orelse return usual.is_null;
        const place = own.condition.placeOf(expr) orelse return usual.is_null;
        if (own.table.info.columns[place].flags.not_null) return 0;
        const stats = try self.statsOf(own.table, place) orelse return usual.is_null;
        return stats.null_fraction;
    }

    fn shareOfTrue(self: *Guesser, of: ?Of, column: *const Expr) EngineError!f64 {
        const own = of orelse return usual.other;
        const place = own.condition.placeOf(column) orelse return usual.other;
        if (try self.statsOf(own.table, place) == null) return usual.other;
        return self.shareOfValue(own, place, .{ .boolean = true });
    }

    /// As PostgreSQL does it without statistics, each letter leaves a fifth of the texts. With
    /// them, the texts that ANALYZE has kept stand for all.
    fn shareOfLike(self: *Guesser, of: ?Of, part: *const Expr) EngineError!f64 {
        const like = &rewrite.bare(part).like;
        const wanted = rewrite.bare(like.pattern);
        if (like.similar or wanted.* != .string_literal) return usual.equal;
        const text = wanted.string_literal;
        var share: f64 = 1;
        for (text) |letter| share *= switch (letter) {
            '%' => 5,
            '_' => 0.9,
            else => 0.2,
        };
        share = std.math.clamp(share, 1e-4, 1);
        const own = of orelse return share;
        const place = own.condition.placeOf(like.expr) orelse return share;
        const stats = try self.statsOf(own.table, place) orelse return share;
        var rest = 1 - stats.null_fraction;
        var common: f64 = 0;
        const options: pattern.LikeOptions = .{ .ignore_case = like.ilike };
        for (stats.common_values, stats.common_fractions) |value, fraction| {
            rest -= fraction;
            if (isLike(value, text, options)) common += fraction;
        }
        if (stats.bounds.len > 0) {
            var count: f64 = 0;
            for (stats.bounds) |value| {
                if (isLike(value, text, options)) count += 1;
            }
            const length: f64 = @floatFromInt(stats.bounds.len);
            share = if (count == 0) @min(share, 1 / length) else count / length;
        }
        return common + @max(0, rest) * share;
    }

    fn isLike(value: Value, text: []const u8, options: pattern.LikeOptions) bool {
        const own = value.plain();
        return own == .text and (pattern.isLike(own.text, text, options) catch false);
    }

    /// The value of an expression as one of a column, if it is known before the statement runs.
    fn constantOf(self: *Guesser, of: Of, place: u16, expr: *const Expr) EngineError!?Value {
        _ = self;
        // What a function of the user does may take long, or be seen.
        if (rewrite.any(CallsOwn{}, *const Expr, expr)) return null;
        const target: cast.Target = .ofColumn(&of.table.info.columns[place]);
        const value = try of.condition.valueFor(target, expr) orelse return null;
        return if (value == .null_value) null else index_lookup.valueToFind(target, value);
    }

    // ── Ranges ──

    /// The values of a column between two others.
    const Range = struct {
        place: u16,
        /// The share of the rows with a value.
        whole: f64,
        /// The shares of the rows with values below the start and below the end.
        start: Bound = .none,
        end: Bound = .none,

        const Bound = union(enum) { none, unknown, share: f64 };

        /// Leaves the values that are in the other range too.
        fn meet(self: *Range, other: *const Range) void {
            if (other.start == .share and self.start == .share) {
                self.start = .{ .share = @max(self.start.share, other.start.share) };
            } else if (other.start != .none and self.start != .share) self.start = other.start;
            if (other.end == .share and self.end == .share) {
                self.end = .{ .share = @min(self.end.share, other.end.share) };
            } else if (other.end != .none and self.end != .share) self.end = other.end;
        }

        fn share(self: *const Range) f64 {
            if (self.start == .unknown and self.end == .unknown) return usual.ranges;
            const start = if (self.start == .share) self.start.share else 0;
            const end = if (self.end == .share) self.end.share else self.whole;
            const known = std.math.clamp(end - start, share_min, 1);
            const is_open = self.start == .unknown or self.end == .unknown;
            return if (is_open) known * usual.range else known;
        }
    };

    /// Null if the condition is not about the values of one column in a range.
    fn rangeOf(self: *Guesser, of: ?Of, part: *const Expr) EngineError!?Range {
        const own = of orelse return null;
        const expr = rewrite.bare(part);
        if (expr.* == .between and !expr.between.negated) {
            const between = &expr.between;
            const place, _ = own.sidesOf(between.expr, between.low) orelse return null;
            const reads = ReadsTable{ .condition = own.condition };
            if (rewrite.any(reads, *const Expr, between.high)) return null;
            if (own.condition.placeOf(between.expr) == null) return null;
            var range = try self.wholeOf(own, place);
            range.start = try self.boundOf(own, place, between.low, .before);
            range.end = try self.boundOf(own, place, between.high, .behind);
            return range;
        }
        if (expr.* != .binary_op) return null;
        const binary = &expr.binary_op;
        const is_less = switch (binary.op) {
            .less_than, .less_than_or_equal => true,
            .greater_than, .greater_than_or_equal => false,
            else => return null,
        };
        const place, const other = own.sidesOf(binary.left, binary.right) orelse return null;
        const has_equal = binary.op == .less_than_or_equal or binary.op == .greater_than_or_equal;
        const is_end = is_less == (other == binary.right);
        var range = try self.wholeOf(own, place);
        const side: Side = if (is_end == has_equal) .behind else .before;
        const bound = if (is_end) &range.end else &range.start;
        bound.* = try self.boundOf(own, place, other, side);
        return range;
    }

    fn wholeOf(self: *Guesser, of: Of, place: u16) EngineError!Range {
        const stats = try self.statsOf(of.table, place);
        return .{ .place = place, .whole = if (stats) |own| 1 - own.null_fraction else 1 };
    }

    /// Whether the rows with the value itself come before the bound.
    const Side = enum { before, behind };

    fn boundOf(
        self: *Guesser,
        of: Of,
        place: u16,
        expr: *const Expr,
        side: Side,
    ) EngineError!Range.Bound {
        const stats = try self.statsOf(of.table, place) orelse return .unknown;
        if (stats.common_values.len == 0 and stats.bounds.len < 2) return .unknown;
        const value = try self.constantOf(of, place, expr) orelse return .unknown;
        var share: f64 = 0;
        var rest = 1 - stats.null_fraction;
        for (stats.common_values, stats.common_fractions) |common, fraction| {
            rest -= fraction;
            switch (Value.compare(common, value)) {
                .lt => share += fraction,
                .eq => if (side == .behind) {
                    share += fraction;
                },
                .gt => {},
            }
        }
        return .{ .share = share + @max(0, rest) * shareBelow(stats.bounds, value) };
    }

    /// The share of the values below one. `bounds` divide them into parts of the same size.
    fn shareBelow(bounds: []const Value, value: Value) f64 {
        if (bounds.len < 2) return usual.other;
        const behind = for (bounds, 0..) |bound, i| {
            if (Value.compare(bound, value) == .gt) break i;
        } else return 1;
        if (behind == 0) return 0;
        const part = shareBetween(bounds[behind - 1], bounds[behind], value);
        const count: f64 = @floatFromInt(bounds.len - 1);
        return (@as(f64, @floatFromInt(behind - 1)) + part) / count;
    }

    fn shareBetween(low: Value, high: Value, value: Value) f64 {
        const start = numberOf(low) orelse return usual.other;
        const end = numberOf(high) orelse return usual.other;
        const own = numberOf(value) orelse return usual.other;
        return if (end > start) std.math.clamp((own - start) / (end - start), 0, 1) else 0;
    }

    fn numberOf(value: Value) ?f64 {
        return switch (value) {
            .integer => |number| @floatFromInt(number),
            .real => |number| if (std.math.isFinite(number)) number else null,
            .date => |days| @floatFromInt(days),
            .time, .timestamp, .timestamptz => |micros| @floatFromInt(micros),
            else => null,
        };
    }
};

/// Finds a column of the table.
const ReadsTable = struct {
    condition: *const Condition,

    pub const enters_queries = true;

    pub fn holds(self: ReadsTable, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        return if (self.condition.placeOf(expr) != null) true else null;
    }
};

/// Notes which columns of a table an expression reads, the first ones if there are many.
const ReadsColumns = struct {
    table: *const TableInfo,
    places: *std.ArrayList(u16),

    pub const enters_queries = false;

    pub fn holds(self: ReadsColumns, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const place = self.table.columnIndex(expr.column_ref.name) orelse return false;
        if (std.mem.findScalar(u16, self.places.items, place) != null) return false;
        self.places.appendBounded(place) catch return true;
        return false;
    }
};

/// Finds a call of a function that a user has made.
const CallsOwn = struct {
    pub const enters_queries = true;

    pub fn holds(_: CallsOwn, expr: *const Expr) ?bool {
        if (expr.* != .function_call) return null;
        const call = &expr.function_call;
        const is_ours = stability.isBuiltinChanging(call.name, call.args.len, .in_statement);
        return if (is_ours == null) true else null;
    }
};
