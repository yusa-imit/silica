//! Which entries of an index have the rows that a condition wants. `a = 1 AND b > 5` are neighbors
//! in an index of `(a, b)`, and `a IN (1, 7)` are two groups of them. The condition has to be asked
//! again of each row, because there can be more.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const deferrable_key = @import("deferrable_key.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const cursor = @import("cursor.zig");
const hidden_column = @import("hidden_column.zig");
const Condition = @import("index_lookup.zig").Condition;
const valueToFind = @import("index_lookup.zig").valueToFind;
const Rule = @import("index_rule.zig").Rule;
const partition = @import("partition.zig");
const range_entries = @import("range_entries.zig");
const range_search = @import("range_search.zig");
const rewrite = @import("rewrite.zig");
const row_guess = @import("row_guess.zig");
const table_index = @import("table_index.zig");
const RowKey = table_index.RowKey;
const Bound = table_index.Bound;
const Span = table_index.Span;
const ListedColumn = @import("executor.zig").ListedColumn;
const Value = @import("executor.zig").Value;

/// How many groups of entries the lists of several columns can make together.
const group_count_max = 1000;

pub const Search = struct {
    index: *const IndexInfo,
    /// In the order of their keys, with nothing in common.
    spans: []const Span,
    /// The first columns of the index that have to have one value, or one of a list.
    listed_count: usize,
    /// Whether no more than one row can have the values.
    finds_one: bool,
    /// Whether the condition is true for all rows that it finds.
    is_exact: bool = false,
    /// A guess.
    row_count: f64 = 0,
};

/// The search that finds the fewest rows, or null if no index can find them. The arena of the
/// condition owns it.
pub fn find(condition: *const Condition) EngineError!?Search {
    var best: ?Search = null;
    for (condition.table.indexes) |*index| {
        if (index.state != .valid) continue;
        var search = switch (index.entries()) {
            .rows => try searchIn(condition, index),
            .ranges => try searchRanges(condition, index),
            .lists, .graph => null,
        } orelse continue;
        if (search.finds_one) return search;
        const pages = condition.db.pages;
        search.row_count = table_index.guessCount(pages, index.root_page_id, search.spans) catch
            return EngineError.StorageError;
        const other = best orelse {
            best = search;
            continue;
        };
        if (search.row_count < other.row_count) best = search;
    }
    return best;
}

/// The spans of the keys that a condition wants of the partitions of its table, as `Search.spans`.
/// Null if it wants them all.
pub fn spansOfKey(
    condition: *const Condition,
    partitioning: *const partition.Partitioning,
) EngineError!?[]const Span {
    const search = try searchIn(condition, &partitioning.key) orelse return null;
    return search.spans;
}

/// The values that a condition wants in one of the columns that a table is divided by, or null if
/// it does not name them.
pub fn valuesOfKey(
    condition: *const Condition,
    partitioning: *const partition.Partitioning,
    place: usize,
) EngineError!?[]const Value {
    const rule = try ruleOf(condition, &partitioning.key);
    defer if (rule) |opened| opened.release();
    const limits = try Indexed.of(condition, &partitioning.key, rule, place).limits(condition);
    return limits.values;
}

/// How many bytes of a value the keys of an index have. Those that divide a table have all of them.
fn wholeMaxOf(condition: *const Condition, index: *const IndexInfo) usize {
    if (index.root_page_id == 0) return std.math.maxInt(usize);
    return table_index.wholeMax(condition.db.pages, index.columnCount());
}

fn searchIn(condition: *const Condition, index: *const IndexInfo) EngineError!?Search {
    const rule = try ruleOf(condition, index);
    defer if (rule) |opened| opened.release();
    if (rule) |opened| if (!try condition.impliesAll(opened.condition)) return null;

    const arena = condition.arena.allocator();
    const whole_max = wholeMaxOf(condition, index);
    const column_count = index.columnCount();
    var groups: []const []const u8 = &.{""};
    var spans: std.ArrayList(Span) = .empty;
    var listed_count: usize = 0;
    var is_one = true;
    for (0..column_count) |i| {
        const indexed: Indexed = .of(condition, index, rule, i);
        const limits = try indexed.limits(condition);
        const values = limits.values orelse {
            if (limits.isNone()) break;
            for (groups) |group| {
                try spans.append(arena, try limits.span(arena, whole_max, group));
            }
            break;
        };
        if (i > 0 and groups.len * values.len > group_count_max) break;
        is_one = is_one and values.len == 1 and values[0] != .null_value;
        groups = try longerGroups(arena, whole_max, groups, values);
        listed_count += 1;
    }
    if (spans.items.len == 0) {
        if (listed_count == 0) return null;
        for (groups) |group| try spans.append(arena, try .ofPrefix(arena, group));
    }
    return .{
        .index = index,
        .spans = table_index.joinSpans(spans.items),
        .listed_count = listed_count,
        .finds_one = is_one and listed_count == column_count and index.allowsOne() and
            !deferrable_key.isIndex(condition.table, index),
        .is_exact = isExact(condition, index),
    };
}

/// The rows whose ranges have to do with another one, in an index of `range_entries.zig`.
fn searchRanges(condition: *const Condition, index: *const IndexInfo) EngineError!?Search {
    const rule = try ruleOf(condition, index);
    defer if (rule) |opened| opened.release();
    if (rule) |opened| if (!try condition.impliesAll(opened.condition)) return null;

    const arena = condition.arena.allocator();
    const pages = condition.db.pages;
    const column_count = index.columnCount();
    const whole_max = wholeMaxOf(condition, index);
    const layout: range_entries.Layout = try .of(condition.db, condition.table, index);
    var groups: []const []const u8 = &.{""};
    for (0..column_count) |i| if (layout.isInGroup(i)) {
        const limits = try Indexed.of(condition, index, rule, i).limits(condition);
        const values = limits.values orelse return null;
        if (groups.len * values.len > group_count_max) return null;
        groups = try longerGroups(arena, whole_max, groups, values);
    };
    var best: ?Search = null;
    const indexed: Indexed = .of(condition, index, rule, layout.place);
    for (condition.parts) |part| {
        const found = try findRange(condition, &indexed, part) orelse continue;
        const all = try range_search.spansOf(arena, groups, found) orelse continue;
        // Most of them are for ranges that are longer or shorter than those of the table.
        const spans = table_index.withEntries(arena, pages, index.root_page_id, all) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        const search: Search = .{
            .index = index,
            .spans = spans,
            .listed_count = 0,
            .finds_one = false,
            .row_count = table_index.guessCount(pages, index.root_page_id, spans) catch
                return EngineError.StorageError,
        };
        if (best) |other| if (other.row_count <= search.row_count) continue;
        best = search;
    }
    return best;
}

/// Tells `range_search.zig` which side of an operator is the column.
const Side = struct {
    indexed: *const Indexed,
    condition: *const Condition,

    pub fn is(self: Side, expr: *const Expr) bool {
        return self.indexed.is(self.condition, expr);
    }
};

/// What a part of a condition says about a column with ranges, if that is known.
fn findRange(
    condition: *const Condition,
    indexed: *const Indexed,
    part: *const Expr,
) EngineError!?range_search.Found {
    const side: Side = .{ .indexed = indexed, .condition = condition };
    const wanted, const other = range_search.read(part, side) orelse return null;
    const given = try condition.valueOfConstant(other) orelse return null;
    return .{ .wanted = wanted, .given = given };
}

/// Each group with each of the values behind it.
fn longerGroups(
    arena: Allocator,
    whole_max: usize,
    groups: []const []const u8,
    values: []const Value,
) EngineError![]const []const u8 {
    const longer = try arena.alloc([]const u8, groups.len * values.len);
    for (values, 0..) |value, value_index| {
        const key = table_index.keyWithin(arena, whole_max, &.{value}) catch
            return EngineError.OutOfMemory;
        for (groups, longer[value_index * groups.len ..][0..groups.len]) |group, *result| {
            result.* = try std.mem.concat(arena, u8, &.{ group, key });
        }
    }
    return longer;
}

/// What a search takes from a condition.
pub const Uses = struct {
    /// The first column of the index that needs each of `Condition.parts`, or null.
    parts: []const ?usize,
    listed: []const Listed,

    /// A column that has to have what the other side of a join has.
    pub const Listed = struct { name: []const u8, other: ListedColumn.Other };
};

pub fn usesOf(condition: *const Condition, search: *const Search) EngineError!Uses {
    const arena = condition.arena.allocator();
    const used = try arena.alloc(?usize, condition.parts.len);
    @memset(used, null);
    var listed: std.ArrayList(Uses.Listed) = .empty;
    const rule = try ruleOf(condition, search.index);
    defer if (rule) |opened| opened.release();
    const is_of_ranges = search.index.entries() == .ranges;
    // The column behind those with one value can have a range of them.
    const count = if (is_of_ranges)
        search.index.columnCount()
    else
        @min(search.listed_count + 1, search.index.columnCount());
    for (0..count) |i| {
        const indexed: Indexed = .of(condition, search.index, rule, i);
        for (condition.parts, used) |part, *column| {
            if (column.* != null) continue;
            var limits: Limits = .{};
            try indexed.addLimits(condition, part, &limits);
            const is_given = if (indexed.place) |place| try condition.gives(part, place) else false;
            const has_range = is_of_ranges and try findRange(condition, &indexed, part) != null;
            if (!limits.isNone() or is_given or has_range) column.* = i;
        }
        for (condition.listed) |*own| if (own.place == indexed.place) try listed.append(arena, .{
            .name = condition.table.columns[own.place].name,
            .other = own.other,
        });
    }
    return .{ .parts = used, .listed = listed.items };
}

/// Whether a part of a condition names the places of its rows, for `findPlaces`.
pub fn namesPlaces(condition: *const Condition, part: *const Expr) EngineError!bool {
    var own = condition.*;
    own.parts = &.{part};
    const keys = try findPlaces(own.arena.allocator(), &own);
    return keys != null;
}

/// The keys of the rows whose places a condition names, as in `ctid = '(0,1)'` and
/// `ctid IN (SELECT ...)`. Null if it names none. The caller owns the result.
pub fn findPlaces(gpa: Allocator, condition: *Condition) EngineError!?[]const RowKey {
    const name = @tagName(hidden_column.Column.ctid);
    if (condition.table.columnIndex(name) != null) return null;
    for (condition.parts) |part| {
        // A wrong name is an error also if the table has no rows.
        const place = try cursor.placeIn(condition.db, part, condition.table.name) orelse continue;
        const key = if (hidden_column.Place.ofNumber(place)) |own| own.key() else null;
        const keys = try gpa.alloc(RowKey, @intFromBool(key != null));
        for (keys) |*to| std.mem.writeInt(u64, to, key.?, .big);
        return keys;
    }
    const runs_lists = condition.runs_lists;
    condition.runs_lists = true; // Nothing can be faster than the places.
    defer condition.runs_lists = runs_lists;
    const column: Expr = .{ .column_ref = .{ .name = name } };
    const own: Indexed =
        .{ .place = null, .expr = &column, .type = hidden_column.Column.ctid.target() };
    const limits = try own.limits(condition);
    const values = limits.values orelse return null;

    var keys: std.ArrayList(u64) = .empty;
    const arena = condition.arena.allocator();
    for (values) |value| {
        if (value == .null_value) continue; // Each row has a place.
        const place = hidden_column.Place.ofNumber(value.integer) orelse continue;
        try keys.append(arena, place.key() orelse continue);
    }
    std.mem.sort(u64, keys.items, {}, std.sort.asc(u64));
    var found: std.ArrayList(RowKey) = .empty;
    errdefer found.deinit(gpa);
    for (keys.items, 0..) |key, i| {
        if (i > 0 and key == keys.items[i - 1]) continue;
        std.mem.writeInt(u64, try found.addOne(gpa), key, .big);
    }
    return try found.toOwnedSlice(gpa);
}

/// The caller has to release it. Null if the index has all rows and columns alone.
fn ruleOf(condition: *const Condition, index: *const IndexInfo) EngineError!?*Rule {
    if (index.isPlain()) return null;
    return try condition.db.index_rules.of(condition.db, condition.table, index);
}

/// Rows in the order that ORDER BY asks for.
pub const Ordered = struct {
    search: Search,
    direction: table_index.Direction,
    /// The rows have the order of so many of the first items. Rows that are equal in them come one
    /// after another, and have no order.
    item_count: usize,
    /// The bytes of a value that the index has the order of. See `table_index.keyOf`.
    whole_max: usize,
    /// About how many rows of the search have to be read for one that the condition is true for.
    read_count: f64,
};

/// Whether the rows with a NULL in the first item of ORDER BY are wanted too. With `nearest`, they
/// are, and a row can come a bit too late: whoever asks sorts the first ones himself.
pub const Wanted = enum { all, values, nearest };

/// How much of a table a condition leaves out. Nobody knows it for one that has no index.
pub const share_unknown = 0.1;

/// The search that has to read the fewest rows to find `row_goal` of them in the order of `items`,
/// or null if no index has the order. `best` is what `find` gives, and the table has about
/// `table_count` rows.
pub fn findOrdered(
    condition: *const Condition,
    items: []const ast.OrderByItem,
    row_goal: u64,
    wanted: Wanted,
    best: ?*const Search,
    table_count: f64,
) EngineError!?Ordered {
    const share = if (best) |search| search.row_count / @max(table_count, 1) else share_unknown;
    var result: ?Ordered = null;
    var result_count: f64 = std.math.inf(f64);
    for (condition.table.indexes) |*index| {
        if (index.state != .valid or !index.hasRowEntries()) continue;
        var ordered = try orderedIn(condition, items, wanted, index) orelse continue;
        const pages = condition.db.pages;
        const spans = ordered.search.spans;
        const count_in_index = table_index.guessCount(pages, index.root_page_id, spans) catch
            return EngineError.StorageError;
        ordered.search.row_count = @min(count_in_index, table_count); // Both are guesses.
        // The spans of the index leave out some of the rows already.
        const own_share = ordered.search.row_count / @max(table_count, 1);
        const rest = if (ordered.search.is_exact) 1 else @min(1, share / @max(own_share, 1e-9));
        ordered.read_count = 1 / @max(rest, 1e-9);
        // Rows that are equal for the items that the index knows have to be sorted by the others,
        // so that all of them are needed.
        const batch = if (ordered.item_count == items.len) 0 else share *
            try row_guess.rowsPerKey(condition, items[0..ordered.item_count]);
        const goal = @max(@as(f64, @floatFromInt(row_goal)), batch);
        const count = @min(ordered.search.row_count, goal * ordered.read_count);
        if (count >= result_count) continue;
        result = ordered;
        result_count = count;
    }
    if (result) |*ordered| ordered.search.row_count = result_count;
    return result;
}

/// Whether an index of the table could have the order of `items`.
pub fn hasOrder(
    condition: *const Condition,
    items: []const ast.OrderByItem,
    wanted: Wanted,
) EngineError!bool {
    for (condition.table.indexes) |*index| {
        if (index.state != .valid or !index.hasRowEntries()) continue;
        if (try orderedIn(condition, items, wanted, index) != null) return true;
    }
    return false;
}

fn orderedIn(
    condition: *const Condition,
    items: []const ast.OrderByItem,
    wanted: Wanted,
    index: *const IndexInfo,
) EngineError!?Ordered {
    const rule = try ruleOf(condition, index);
    defer if (rule) |opened| opened.release();
    if (rule) |opened| if (!try condition.impliesAll(opened.condition)) return null;

    const arena = condition.arena.allocator();
    const whole_max = wholeMaxOf(condition, index);
    const column_count = index.columnCount();
    // The entries that are equal to one value in each of the first columns have the order of the
    // column behind them.
    var group: []const u8 = "";
    var place: usize = 0;
    var limits: Limits = .{};
    while (place < column_count) : (place += 1) {
        limits = try Indexed.of(condition, index, rule, place).limits(condition);
        const values = limits.values orelse break;
        if (values.len != 1) break;
        const key = table_index.keyWithin(arena, whole_max, values) catch
            return EngineError.OutOfMemory;
        group = try std.mem.concat(arena, u8, &.{ group, key });
        limits = .{};
    }
    const fixed_count = place;
    var direction: ?table_index.Direction = null;
    var item_count: usize = 0;
    for (items) |*item| {
        if (try isFixed(condition, item.expr, index, rule, fixed_count)) {
            item_count += 1;
            continue;
        }
        if (place == column_count) break;
        const indexed: Indexed = .of(condition, index, rule, place);
        if (!indexed.is(condition, item.expr)) break;
        const own: table_index.Direction = if (item.direction == .asc) .forward else .backward;
        if (direction) |other| if (other != own) break;
        // NULLs come last in the index.
        const nulls: ast.NullsOrder = if (own == .forward) .last else .first;
        const has_nulls = !indexed.isNotNull(condition) and
            !(place == fixed_count and limits.hasNoNull());
        if (has_nulls and (item.nulls orelse nulls) != nulls) break;
        direction = own;
        item_count += 1;
        place += 1;
    }
    if (item_count == 0) return null;
    if (wanted == .values and place > fixed_count) limits.is_not_null = true;

    return .{
        .search = .{
            .index = index,
            .spans = try limits.allSpans(arena, whole_max, group),
            .listed_count = fixed_count,
            .finds_one = false,
            .is_exact = isExact(condition, index),
        },
        .direction = direction orelse .forward,
        .item_count = item_count,
        .whole_max = whole_max,
        .read_count = 1,
    };
}

/// Whether an expression is one of the first columns of an index, which have one value each.
fn isFixed(
    condition: *const Condition,
    expr: *const Expr,
    index: *const IndexInfo,
    rule: ?*Rule,
    fixed_count: usize,
) EngineError!bool {
    if (condition.placeOf(expr)) |place| if (condition.known[place] != null) return true;
    for (0..fixed_count) |i| {
        if (Indexed.of(condition, index, rule, i).is(condition, expr)) return true;
    }
    return false;
}

/// Whether the condition is one `column = value` and the index has the column first, or there is
/// none.
fn isExact(condition: *const Condition, index: *const IndexInfo) bool {
    if (condition.parts.len == 0) return true;
    if (!index.isPlain() or condition.parts.len != 1) return false;
    const part = condition.parts[0];
    return part.* == .binary_op and part.binary_op.op == .equal and
        condition.known[index.columnAt(0)] != null;
}

/// The values that column `i` of the index can have if `part` is true, without NULL, and their
/// type. Null if there can be others.
pub fn valuesFor(
    condition: *const Condition,
    index: *const IndexInfo,
    i: usize,
    part: *const Expr,
) EngineError!?struct { list: []const Value, type: cast.Target } {
    const rule = try ruleOf(condition, index);
    defer if (rule) |opened| opened.release();
    if (rule) |opened| if (!try condition.impliesAll(opened.condition)) return null;
    const indexed: Indexed = .of(condition, index, rule, i);
    var values: std.ArrayList(Value) = .empty;
    if (!try indexed.addValues(condition, part, &values)) return null;
    return .{ .list = values.items, .type = indexed.type };
}

/// Whether all values that the condition leaves a column are among those that `wanted` allows,
/// which compares it with constants: `price > 100` leaves none that `price > 0` does not allow.
pub fn isWithin(condition: *const Condition, wanted: *const Expr) EngineError!bool {
    const left, const right = switch (wanted.*) {
        .binary_op => |operation| .{ operation.left, operation.right },
        .between => |range| .{ range.expr, null },
        .in_list => |list| .{ list.expr, null },
        else => return false,
    };
    const place = condition.placeOf(left) orelse
        condition.placeOf(right orelse return false) orelse return false;
    const column: Indexed = .{
        .place = place,
        .expr = null,
        .type = .ofColumn(&condition.table.columns[place]),
    };
    const given = try column.limits(condition);
    if (given.isNone()) return false;
    if (wanted.* == .binary_op and wanted.binary_op.op == .not_equal) {
        const constant = if (condition.placeOf(left) != null) right.? else left;
        return given.leavesOut(try column.valueOf(condition, constant) orelse return false);
    }
    var allowed: Limits = .{};
    try column.addLimits(condition, wanted, &allowed);
    // An end that the type of the column does not have is missing there.
    if (wanted.* == .between and (allowed.low == null or allowed.high == null)) return false;
    return given.areWithin(&allowed);
}

/// A column of the table or an expression that an index has the values of.
const Indexed = struct {
    place: ?u16,
    expr: ?*const Expr,
    type: cast.Target,

    fn of(condition: *const Condition, index: *const IndexInfo, rule: ?*Rule, i: usize) Indexed {
        if (rule) |opened| if (opened.expressions[i]) |typed| {
            return .{ .place = null, .expr = typed.expr, .type = typed.type };
        };
        const place = index.columnAt(i);
        const column = &condition.table.columns[place];
        return .{ .place = place, .expr = null, .type = .ofColumn(column) };
    }

    fn is(self: *const Indexed, condition: *const Condition, expr: *const Expr) bool {
        if (self.expr) |own| return condition.same(own, expr);
        return condition.placeOf(expr) == self.place.?;
    }

    fn isNotNull(self: *const Indexed, condition: *const Condition) bool {
        const place = self.place orelse return false;
        return condition.table.columns[place].flags.not_null;
    }

    /// What the condition says about its values.
    fn limits(self: *const Indexed, condition: *const Condition) EngineError!Limits {
        var result: Limits = .{};
        const arena = condition.arena.allocator();
        if (self.place) |place| if (condition.known[place]) |known| {
            result.values = try arena.dupe(Value, &.{known});
            return result;
        };
        for (condition.parts) |part| try self.addLimits(condition, part, &result);
        for (condition.listed) |*listed| if (listed.place == self.place) {
            if (try self.valuesOf(arena, listed.values)) |values| result.keepValues(values);
        };
        return result;
    }

    /// The values without the NULLs, which are equal to nothing. Null if the index cannot tell.
    fn valuesOf(self: *const Indexed, arena: Allocator, listed: []const Value) !?[]const Value {
        const values = try arena.alloc(Value, listed.len);
        var count: usize = 0;
        for (listed) |value| {
            if (value == .null_value) continue;
            values[count] = valueToFind(self.type, value) orelse return null;
            count += 1;
        }
        return values[0..count];
    }

    fn addLimits(
        self: *const Indexed,
        condition: *const Condition,
        part: *const Expr,
        result: *Limits,
    ) EngineError!void {
        const arena = condition.arena.allocator();
        var values: std.ArrayList(Value) = .empty;
        if (try self.addValues(condition, part, &values)) return result.keepValues(values.items);
        switch (part.*) {
            .binary_op => |operation| {
                const op = rangeOperator(operation.op) orelse return;
                const left = first(operation.left);
                const right = first(operation.right);
                // `(a, b) > (1, 2)` says of `a` only that it is not less than 1.
                const is_row = left != rewrite.bare(operation.left);
                if (self.is(condition, left)) {
                    const value = try self.valueOf(condition, right) orelse return;
                    result.keepBound(op.withEnd(is_row), value);
                } else if (self.is(condition, right)) {
                    const value = try self.valueOf(condition, left) orelse return;
                    result.keepBound(op.mirrored().withEnd(is_row), value);
                }
            },
            .is_null => |test_of| {
                if (test_of.negated and self.is(condition, test_of.expr)) result.is_not_null = true;
            },
            .between => |range| {
                if (range.negated or !self.is(condition, range.expr)) return;
                if (try self.valueOf(condition, range.low)) |value| {
                    result.keepBound(.{ .is_low = true, .is_included = true }, value);
                }
                if (try self.valueOf(condition, range.high)) |value| {
                    result.keepBound(.{ .is_low = false, .is_included = true }, value);
                }
            },
            .like => |like| {
                if (like.negated or like.ilike or like.similar) return;
                // The spaces at the end of a CHAR are not in the index.
                const is_padded = self.type.modifier.precision == catalog.TypeModifier.character;
                if (self.type.column_type != .text or is_padded) return;
                if (!self.is(condition, like.expr)) return;
                const pattern = try condition.valueOfConstant(like.pattern) orelse return;
                if (pattern != .text) return;
                const beginning = try beginningOf(arena, pattern.text);
                if (beginning.len > 0) result.beginning = beginning;
            },
            else => {},
        }
    }

    /// Adds the values that the expression can have if `part` is true. False if there are others.
    fn addValues(
        self: *const Indexed,
        condition: *const Condition,
        part: *const Expr,
        values: *std.ArrayList(Value),
    ) EngineError!bool {
        const arena = condition.arena.allocator();
        const expr = rewrite.bare(part);
        switch (expr.*) {
            .binary_op => |operation| switch (operation.op) {
                .@"or" => {
                    if (!try self.addValues(condition, operation.left, values)) return false;
                    return self.addValues(condition, operation.right, values);
                },
                .equal => {
                    const other = if (self.is(condition, operation.left))
                        operation.right
                    else if (self.is(condition, operation.right))
                        operation.left
                    else
                        return false;
                    return self.addValue(condition, other, values);
                },
                else => return false,
            },
            .in_list => |list| {
                if (list.negated or !self.is(condition, list.expr)) return false;
                if (list.list.len == 1 and list.list[0].* == .subquery) {
                    const query = list.list[0].subquery;
                    const found = try condition.listOf(self.type, query) orelse return false;
                    return self.addAll(condition, found, values);
                }
                for (list.list) |item| {
                    if (!try self.addValue(condition, item, values)) return false;
                }
                return true;
            },
            .exists => |exists| {
                if (exists.negated) return false;
                const side: Side = .{ .indexed = self, .condition = condition };
                const found = try condition.listOfExists(self.type, exists.subquery, side) orelse
                    return false;
                return self.addAll(condition, found, values);
            },
            .any => |any| {
                if (any.op != .equal or !self.is(condition, any.expr)) return false;
                if (any.array.* == .array_subquery) {
                    const query = any.array.array_subquery;
                    const found = try condition.listOf(self.type, query) orelse return false;
                    return self.addAll(condition, found, values);
                }
                const array = try condition.valueOfConstant(any.array) orelse return false;
                const elements = switch (array) {
                    .null_value => return true,
                    .array => |elements| elements,
                    // `'{1,2}'` is an array of the type of the column.
                    .text => |text| cast.parseArray(arena, text, self.type) catch return false,
                    else => return false,
                };
                return self.addAll(condition, elements, values);
            },
            .is_null => |test_of| {
                if (test_of.negated or !self.is(condition, test_of.expr)) return false;
                try values.append(arena, .null_value);
                return true;
            },
            else => return false,
        }
    }

    fn addAll(
        self: *const Indexed,
        condition: *const Condition,
        listed: []const Value,
        values: *std.ArrayList(Value),
    ) EngineError!bool {
        const found = try self.valuesOf(condition.arena.allocator(), listed) orelse return false;
        try values.appendSlice(condition.arena.allocator(), found);
        return true;
    }

    /// Nothing is equal to NULL.
    fn addValue(
        self: *const Indexed,
        condition: *const Condition,
        expr: *const Expr,
        values: *std.ArrayList(Value),
    ) EngineError!bool {
        const constant = try condition.valueFor(self.type, expr) orelse return false;
        if (constant == .null_value) return true;
        const value = valueToFind(self.type, constant) orelse return false;
        try values.append(condition.arena.allocator(), value);
        return true;
    }

    /// The value of the other side of a comparison, or null if the index cannot tell.
    fn valueOf(self: *const Indexed, condition: *const Condition, expr: *const Expr) !?Value {
        const constant = try condition.valueFor(self.type, expr) orelse return null;
        return if (constant == .null_value) null else valueToFind(self.type, constant);
    }
};

/// The expression itself, or the first one of a row of them.
fn first(expr: *const Expr) *const Expr {
    const inner = rewrite.bare(expr);
    if (inner.* != .row_constructor or inner.row_constructor.len == 0) return inner;
    return rewrite.bare(inner.row_constructor[0]);
}

const Range = struct {
    is_low: bool,
    is_included: bool,

    fn mirrored(self: Range) Range {
        return .{ .is_low = !self.is_low, .is_included = self.is_included };
    }

    fn withEnd(self: Range, has_end: bool) Range {
        return .{ .is_low = self.is_low, .is_included = self.is_included or has_end };
    }
};

/// Which side of the right value the left one is on.
fn rangeOperator(op: ast.BinaryOp) ?Range {
    return switch (op) {
        .less_than => .{ .is_low = false, .is_included = false },
        .less_than_or_equal => .{ .is_low = false, .is_included = true },
        .greater_than => .{ .is_low = true, .is_included = false },
        .greater_than_or_equal => .{ .is_low = true, .is_included = true },
        else => null,
    };
}

/// What the values of a column have to be for the condition to be true.
const Limits = struct {
    /// One of these.
    values: ?[]const Value = null,
    low: ?Bound = null,
    high: ?Bound = null,
    /// What a text begins with.
    beginning: ?[]const u8 = null,
    is_not_null: bool = false,

    fn isNone(self: *const Limits) bool {
        return self.values == null and !self.hasNoNull();
    }

    fn hasNoNull(self: *const Limits) bool {
        return self.low != null or self.high != null or self.beginning != null or self.is_not_null;
    }

    fn keepValues(self: *Limits, values: []const Value) void {
        if (self.values) |others| if (others.len <= values.len) return;
        self.values = values;
    }

    fn keepBound(self: *Limits, range: Range, value: Value) void {
        const bound: Bound = .{ .value = value, .is_included = range.is_included };
        const place = if (range.is_low) &self.low else &self.high;
        if (place.*) |other| {
            const order = value.compare(other.value);
            const is_wider = if (range.is_low) order == .lt else order == .gt;
            if (is_wider or (order == .eq and range.is_included)) return;
        }
        place.* = bound;
    }

    /// Whether no value within these limits is outside of the others.
    fn areWithin(self: *const Limits, others: *const Limits) bool {
        if (self.values) |values| {
            return for (values) |value| {
                if (!others.allow(value)) break false;
            } else true;
        }
        if (others.values != null or (others.low == null and others.high == null)) return false;
        if (others.low) |outer| {
            const own = self.low orelse return false;
            const order = own.value.compare(outer.value);
            const is_in = outer.is_included or !own.is_included;
            if (order == .lt or (order == .eq and !is_in)) return false;
        }
        if (others.high) |outer| {
            const own = self.high orelse return false;
            const order = own.value.compare(outer.value);
            const is_in = outer.is_included or !own.is_included;
            if (order == .gt or (order == .eq and !is_in)) return false;
        }
        return true;
    }

    /// Whether no row within these limits has this value or NULL.
    fn leavesOut(self: *const Limits, value: Value) bool {
        if (self.values) |values| {
            return for (values) |own| {
                if (own == .null_value or own.compare(value) == .eq) break false;
            } else true;
        }
        return self.hasNoNull() and !self.allow(value);
    }

    /// Whether a value is within the limits that a comparison has set.
    fn allow(self: *const Limits, value: Value) bool {
        if (value == .null_value or self.isNone()) return false;
        if (self.values) |values| return for (values) |own| {
            if (own != .null_value and own.compare(value) == .eq) break true;
        } else false;
        if (self.low) |low| {
            const order = value.compare(low.value);
            if (order == .lt or (order == .eq and !low.is_included)) return false;
        }
        if (self.high) |high| {
            const order = value.compare(high.value);
            if (order == .gt or (order == .eq and !high.is_included)) return false;
        }
        return true;
    }

    /// All entries behind `group` that have such a value next.
    fn allSpans(
        self: *const Limits,
        arena: Allocator,
        whole_max: usize,
        group: []const u8,
    ) EngineError![]const Span {
        const values = self.values orelse {
            const own: Span = if (self.isNone())
                try .ofPrefix(arena, group)
            else
                try self.span(arena, whole_max, group);
            return arena.dupe(Span, &.{own});
        };
        const spans = try arena.alloc(Span, values.len);
        for (spans, values) |*own, value| {
            const key = table_index.keyWithin(arena, whole_max, &.{value}) catch
                return EngineError.OutOfMemory;
            own.* = try .ofPrefix(arena, try std.mem.concat(arena, u8, &.{ group, key }));
        }
        return table_index.joinSpans(spans);
    }

    fn span(
        self: *const Limits,
        arena: Allocator,
        whole_max: usize,
        group: []const u8,
    ) Allocator.Error!Span {
        assert(self.values == null);
        if (self.low == null and self.high == null) if (self.beginning) |beginning| {
            return table_index.spanOfBeginning(arena, whole_max, group, beginning);
        };
        return table_index.spanBetween(arena, whole_max, group, self.low, self.high);
    }
};

/// What all texts begin with that match a pattern of LIKE.
fn beginningOf(arena: Allocator, pattern: []const u8) Allocator.Error![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < pattern.len) : (i += 1) {
        if (pattern[i] == '%' or pattern[i] == '_') break;
        if (pattern[i] == '\\') i += 1;
        if (i < pattern.len) try text.append(arena, pattern[i]);
    }
    return text.items;
}

test "what a pattern of LIKE begins with" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "abc%", "abc" }, .{ "a_c", "a" },      .{ "%a", "" },   .{ "", "" },
        .{ "abc", "abc" },  .{ "a\\%b%", "a%b" }, .{ "a\\", "a" },
    }) |case| {
        const pattern, const beginning = case;
        try std.testing.expectEqualStrings(beginning, try beginningOf(arena.allocator(), pattern));
    }
}
