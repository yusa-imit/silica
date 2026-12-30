//! Window functions, with the rules of PostgreSQL.

const std = @import("std");
const assert = std.debug.assert;
const Io = std.Io;
const Allocator = std.mem.Allocator;
const aggregate = @import("aggregate.zig");
const arithmetic = @import("arithmetic.zig");
const Accumulator = aggregate.Accumulator;
const OwnAggregate = @import("aggregate_step.zig").OwnAggregate;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const interrupt = @import("interrupt.zig");
const planner = @import("planner.zig");
const reason = @import("reason.zig");
const rewrite = @import("rewrite.zig");
const RowNames = @import("row_names.zig").RowNames;
const row_store = @import("row_store.zig");
const KeptRow = row_store.KeptRow;
const RowStore = row_store.RowStore;
const WindowFunc = planner.WindowFunc;
const sort_key = @import("sort_key.zig");
const stable_sort = @import("stable_sort.zig");
const Evaluator = sort_key.Evaluator;

const Error = executor.EvalError;

/// Reads all rows, and adds a column to them for each function.
pub const WindowOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    /// `window_function` expressions.
    funcs: []const *const ast.Expr,
    /// The names of their columns.
    names: []const []const u8,
    catalog: ?*Catalog = null,
    /// The rows of the input.
    rows: std.ArrayList(KeptRow) = .empty,
    /// Has the rows, and the values of the functions.
    store: RowStore,
    /// For each function, its values for the rows.
    results: []const []const Value = &.{},
    /// The places of the rows in the order in which they come, that of the last function.
    order: []const usize = &.{},
    index: usize = 0,
    is_materialized: bool = false,
    /// What `lend` gives, once there is a row: the values of the input, and those of the functions.
    result: ?Row = null,

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        funcs: []const *const ast.Expr,
        names: []const []const u8,
    ) WindowOp {
        assert(funcs.len == names.len);
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .funcs = funcs,
            .names = names,
            .store = .init(allocator),
        };
    }

    fn materialize(self: *WindowOp) ExecError!void {
        const gpa = self.allocator;
        for (self.funcs) |func| {
            const call = &func.window_function;
            if (!call.is_own_aggregate) continue;
            try OwnAggregate.checkWindow(self.catalog, call.overload.nameFor(call.name));
        }
        const arena = self.store.arena.allocator();
        // All functions read the rows as they come in, without the results of the others.
        var input: ?Row = null;
        defer if (input) |*row| closeRow(gpa, row);
        while (try self.input.lend()) |next_row| {
            var row = next_row;
            defer row.deinit();
            if (input == null) {
                input = try openRow(gpa, &row, &.{});
                if (self.result == null) self.result = try openRow(gpa, &row, self.names);
            }
            try self.rows.append(gpa, try self.store.add(row.values));
        }
        if (input == null) {
            self.is_materialized = true;
            return;
        }

        var temporary: std.heap.ArenaAllocator = .init(gpa);
        defer temporary.deinit();
        var sorted: std.heap.ArenaAllocator = .init(gpa);
        defer sorted.deinit();
        const rows: Rows = .{ .kept = self.rows.items, .row = &input.? };
        const results = try arena.alloc([]const Value, self.funcs.len);
        var members: []const Member = &.{};
        for (results, self.funcs, 0..) |*to, func, i| {
            const call = &func.window_function;
            var evaluator: Evaluator = .{ .io = self.io, .gpa = gpa, .catalog = self.catalog };
            if (i == 0 or !hasSameOrder(&self.funcs[i - 1].window_function, call)) {
                _ = sorted.reset(.retain_capacity);
                evaluator.gpa = sorted.allocator();
                members = try sortMembers(evaluator, call, rows);
            }
            _ = temporary.reset(.retain_capacity);
            evaluator.gpa = temporary.allocator();
            const values = try evaluator.gpa.alloc(Value, members.len);
            try computeFunction(evaluator, call, rows, members, values);
            const own = try arena.alloc(Value, values.len);
            for (own, values) |*value, result| value.* = try result.dupe(arena);
            to.* = own;
        }
        // Many expect the rows in this order, though nothing promises it.
        const order = try arena.alloc(usize, members.len);
        for (order, members) |*place, member| place.* = member.place;
        self.order = order;
        self.results = results;
        self.is_materialized = true;
    }

    /// A row like this one, with more columns behind it. Its values are not there yet.
    fn openRow(gpa: Allocator, row: *const Row, more: []const []const u8) Allocator.Error!Row {
        const list = try std.mem.concat(gpa, []const u8, &.{ row.columns, more });
        errdefer gpa.free(list);
        const values = try gpa.alloc(Value, list.len);
        errdefer gpa.free(values);
        @memset(values, .null_value);
        var result = row.*;
        result.names = try RowNames.create(gpa, list);
        result.columns = list;
        result.values = values;
        result.allocator = gpa;
        result.is_lent = true;
        return result;
    }

    fn closeRow(gpa: Allocator, row: *const Row) void {
        row.names.?.release();
        gpa.free(row.values);
    }

    pub fn next(self: *WindowOp) ExecError!?Row {
        const row = try self.lend() orelse return null;
        return try row.clone(self.allocator);
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *WindowOp) ExecError!?Row {
        if (!self.is_materialized) try self.materialize();
        if (self.index == self.order.len) return null;
        const place = self.order[self.index];
        self.index += 1;
        const values = self.result.?.values;
        const own_len = values.len - self.funcs.len;
        self.rows.items[place].load(values[0..own_len]);
        for (values[own_len..], self.results) |*value, of_function| value.* = of_function[place];
        return self.result;
    }

    pub fn close(self: *WindowOp) void {
        if (self.result) |*row| closeRow(self.allocator, row);
        self.rows.deinit(self.allocator);
        self.store.deinit();
        self.input.close();
    }

    pub fn columns(self: *WindowOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const input = try self.input.columns(gpa);
        defer gpa.free(input);
        return std.mem.concat(gpa, []const u8, &.{ input, self.names });
    }

    pub fn iterator(self: *WindowOp) RowIterator {
        return RowIterator.from(self);
    }
};

/// The rows of the input, one of which is whole.
const Rows = struct {
    kept: []const KeptRow,
    row: *Row,

    fn at(self: Rows, place: usize) *const Row {
        self.kept[place].load(self.row.values);
        return self.row;
    }
};

/// A row in the order of a window.
const Member = struct {
    /// Its place in the input.
    place: usize,
    partition: []const Value,
    keys: []const Value,

    fn lessThan(items: []const ast.OrderByItem, a: Member, b: Member) bool {
        for (a.partition, b.partition) |x, y| switch (x.compare(y)) {
            .lt => return true,
            .gt => return false,
            .eq => {},
        };
        return sort_key.compareAll(items, a.keys, b.keys) == .lt;
    }
};

/// Whether two functions read the rows in the same partitions and the same order.
fn hasSameOrder(a: *const ast.WindowFunctionExpr, b: *const ast.WindowFunctionExpr) bool {
    const as_written: rewrite.AsWritten = .{};
    return rewrite.equal(as_written, @TypeOf(a.partition_by), a.partition_by, b.partition_by) and
        rewrite.equal(as_written, @TypeOf(a.order_by), a.order_by, b.order_by);
}

/// The rows in the order in which a function reads them. They are in the arena that `evaluator`
/// uses.
fn sortMembers(
    evaluator: Evaluator,
    call: *const ast.WindowFunctionExpr,
    rows: Rows,
) Error![]const Member {
    assert(call.window_name == null); // The planner has put in what the name stands for.
    const members = try evaluator.gpa.alloc(Member, rows.kept.len);
    const width = call.partition_by.len + call.order_by.len;
    const all_keys = try evaluator.gpa.alloc(Value, members.len * width);
    for (members, 0..) |*member, place| {
        const partition = all_keys[place * width ..][0..call.partition_by.len];
        const keys = all_keys[place * width ..][call.partition_by.len..width];
        const row = rows.at(place);
        // The rows are kept as long as these.
        for (partition, call.partition_by) |*value, expr| {
            value.* = executor.lentValue(row, expr) orelse try evaluator.eval(expr, row);
        }
        for (keys, call.order_by) |*value, item| {
            value.* = executor.lentValue(row, item.expr) orelse try evaluator.eval(item.expr, row);
        }
        member.* = .{ .place = place, .partition = partition, .keys = keys };
    }
    try stable_sort.sort(Member, evaluator.gpa, members, call.order_by, Member.lessThan);
    return members;
}

/// Fill `results` with the values of a function for all rows. They are in the arena that
/// `evaluator` uses.
fn computeFunction(
    evaluator: Evaluator,
    call: *const ast.WindowFunctionExpr,
    rows: Rows,
    members: []const Member,
    results: []Value,
) Error!void {
    assert(members.len == results.len);
    const own = if (call.is_own_aggregate)
        try OwnAggregate.open(evaluator.gpa, evaluator, call.overload.nameFor(call.name))
    else
        null;
    var start: usize = 0;
    for (members, 0..) |member, i| {
        if (sort_key.equalAll(members[start].partition, member.partition)) continue;
        try computePartition(evaluator, call, own, rows, members[start..i], results);
        start = i;
    }
    if (start == members.len) return;
    try computePartition(evaluator, call, own, rows, members[start..], results);
}

fn computePartition(
    evaluator: Evaluator,
    call: *const ast.WindowFunctionExpr,
    own: ?*const OwnAggregate,
    rows: Rows,
    members: []const Member,
    results: []Value,
) Error!void {
    const function = if (own == null) WindowFunc.fromName(call.name) else null;
    if (function == .row_number) {
        for (members, 1..) |member, number| {
            results[member.place] = .{ .integer = @intCast(number) };
        }
        return;
    }
    var partition: Partition = .{
        .evaluator = evaluator,
        .call = call,
        .own = own,
        .rows = rows,
        .members = members,
        .peers = try evaluator.gpa.alloc(Range, members.len),
    };
    try partition.findPeers();
    if (function) |func| {
        for (members, 0..) |member, i| {
            try interrupt.goOn();
            results[member.place] = try partition.valueOf(func, i);
        }
    } else {
        try partition.aggregates(results);
    }
}

/// Rows from `start` to before `end`.
const Range = struct {
    start: usize,
    end: usize,
};

const Partition = struct {
    evaluator: Evaluator,
    call: *const ast.WindowFunctionExpr,
    own: ?*const OwnAggregate,
    rows: Rows,
    members: []const Member,
    /// For each row the rows with the same key of ORDER BY.
    peers: []Range,
    /// The different ranges in `peers`.
    groups: std.ArrayList(Range) = .empty,

    fn findPeers(self: *Partition) Error!void {
        var start: usize = 0;
        for (self.members, 0..) |member, i| {
            const next = i + 1;
            if (next < self.members.len) {
                if (sort_key.equalAll(member.keys, self.members[next].keys)) continue;
            }
            const range: Range = .{ .start = start, .end = next };
            @memset(self.peers[start..next], range);
            try self.groups.append(self.evaluator.gpa, range);
            start = next;
        }
        assert(start == self.members.len);
    }

    /// Valid up to the next call.
    fn rowAt(self: *const Partition, i: usize) *const Row {
        return self.rows.at(self.members[i].place);
    }

    /// The place of the group of peers that a row belongs to.
    fn groupOf(self: *const Partition, i: usize) usize {
        var low: usize = 0;
        var high = self.groups.items.len;
        while (low + 1 < high) {
            const middle = low + (high - low) / 2;
            if (self.groups.items[middle].start <= i) low = middle else high = middle;
        }
        return low;
    }

    fn valueOf(self: *Partition, func: WindowFunc, i: usize) Error!Value {
        const len = self.members.len;
        const peers = self.peers[i];
        return switch (func) {
            .row_number => unreachable, // SAFETY: `computePartition` has these.
            .rank => .{ .integer = @intCast(peers.start + 1) },
            .dense_rank => .{ .integer = @intCast(self.groupOf(i) + 1) },
            .percent_rank => .{ .real = if (len == 1) 0 else quotient(peers.start, len - 1) },
            .cume_dist => .{ .real = quotient(peers.end, len) },
            .ntile => self.ntile(i),
            .lag => self.neighbor(i, -1),
            .lead => self.neighbor(i, 1),
            .first_value => self.nthValue(i, .first),
            .last_value => self.nthValue(i, .last),
            .nth_value => self.nthValue(i, .nth),
        };
    }

    fn quotient(a: usize, b: usize) f64 {
        return @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
    }

    /// The first buckets are one larger if the rows do not go into them evenly.
    fn ntile(self: *Partition, i: usize) Error!Value {
        const argument = try self.evaluator.eval(self.call.args[0], self.rowAt(0));
        if (argument == .null_value) return .null_value;
        if (argument != .integer) return error.TypeError;
        if (argument.integer <= 0) return error.ValueOutOfRange;
        const buckets: usize = @intCast(argument.integer);
        const size = self.members.len / buckets;
        const larger = self.members.len % buckets;
        const in_larger = larger * (size + 1);
        const bucket = if (i < in_larger)
            i / (size + 1)
        else
            larger + (i - in_larger) / size;
        return .{ .integer = @intCast(bucket + 1) };
    }

    /// lag and lead.
    fn neighbor(self: *Partition, i: usize, direction: i64) Error!Value {
        const args = self.call.args;
        const row = self.rowAt(i);
        const offset: Value = if (args.len > 1)
            try self.evaluator.eval(args[1], row)
        else
            .{ .integer = 1 };
        if (offset == .null_value) return .null_value;
        if (offset != .integer) return error.TypeError;
        const place = @as(i128, i) + @as(i128, offset.integer) * direction;
        if (place >= 0 and place < self.members.len) {
            return self.evaluator.eval(args[0], self.rowAt(@intCast(place)));
        }
        return if (args.len > 2) self.evaluator.eval(args[2], row) else .null_value;
    }

    fn nthValue(self: *Partition, i: usize, which: enum { first, last, nth }) Error!Value {
        const args = self.call.args;
        const place = switch (which) {
            .first, .last => 1,
            .nth => place: {
                const argument = try self.evaluator.eval(args[1], self.rowAt(i));
                if (argument == .null_value) return .null_value;
                if (argument != .integer) return error.TypeError;
                if (argument.integer <= 0) return error.ValueOutOfRange;
                break :place argument.integer;
            },
        };
        const frame = try self.frameOf(i);
        var count: i64 = 0;
        for (frame.start..frame.end) |offset| {
            try interrupt.goOn();
            const k = if (which == .last) frame.end - 1 - (offset - frame.start) else offset;
            if (self.isExcluded(i, k)) continue;
            count += 1;
            if (count == place) return self.evaluator.eval(args[0], self.rowAt(k));
        }
        return .null_value;
    }

    // ── Aggregates ─────────────────────

    fn aggregates(self: *Partition, results: []Value) Error!void {
        const call = self.call;
        const is_count_star = call.args.len == 1 and call.args[0].* == .column_ref and
            std.mem.eql(u8, call.args[0].column_ref.name, "*");
        const func: planner.AggFunc = if (is_count_star)
            .count_star
        else if (call.is_own_aggregate)
            .own
        else
            planner.aggFuncFromName(call.name).?;
        const args = if (is_count_star) &.{} else call.args;
        const has_exclusion = if (call.frame) |frame| frame.exclusion != .no_others else false;

        const gpa = self.evaluator.gpa;
        const own = self.own;
        var accumulator: Accumulator = .{ .gpa = gpa, .func = func, .own = own };
        var taken: Range = .{ .start = 0, .end = 0 };
        for (self.members, 0..) |member, i| {
            try interrupt.goOn();
            const frame = try self.frameOf(i);
            // A frame that only grows at its end keeps what the function has taken.
            if (has_exclusion or frame.start != taken.start or frame.end < taken.end) {
                accumulator = .{ .gpa = gpa, .func = func, .own = own };
                taken = .{ .start = frame.start, .end = frame.start };
            }
            for (taken.end..frame.end) |k| {
                try interrupt.goOn();
                if (self.isExcluded(i, k)) continue;
                const row = self.rowAt(k);
                try aggregate.addRow(&accumulator, self.evaluator, call.filter_clause, args, row);
            }
            taken.end = frame.end;
            results[member.place] = try accumulator.result();
        }
    }

    // ── Frames ───────────────────────

    fn isExcluded(self: *const Partition, i: usize, k: usize) bool {
        const frame = self.call.frame orelse return false;
        const peers = self.peers[i];
        const is_peer = k >= peers.start and k < peers.end;
        return switch (frame.exclusion) {
            .no_others => false,
            .current_row => k == i,
            .group => is_peer,
            .ties => is_peer and k != i,
        };
    }

    /// The rows that a function reads for a row, before EXCLUDE.
    fn frameOf(self: *Partition, i: usize) Error!Range {
        const frame = self.call.frame orelse return .{ .start = 0, .end = self.peers[i].end };
        const start = try self.frameEdge(frame.mode, frame.start, i, .start);
        const end = try self.frameEdge(frame.mode, frame.end, i, .end);
        return .{ .start = start, .end = @max(start, end) };
    }

    const Edge = enum { start, end };

    fn frameEdge(
        self: *Partition,
        mode: ast.WindowFrameMode,
        bound: ast.WindowFrameBound,
        i: usize,
        edge: Edge,
    ) Error!usize {
        switch (bound) {
            .unbounded_preceding => return 0,
            .unbounded_following => return self.members.len,
            .current_row => {
                const own: Range = if (mode == .rows)
                    .{ .start = i, .end = i + 1 }
                else
                    self.peers[i];
                return if (edge == .start) own.start else own.end;
            },
            .expr_preceding => |expr| return self.offsetEdge(mode, expr, true, i, edge),
            .expr_following => |expr| return self.offsetEdge(mode, expr, false, i, edge),
        }
    }

    fn offsetEdge(
        self: *Partition,
        mode: ast.WindowFrameMode,
        expr: *const ast.Expr,
        is_preceding: bool,
        i: usize,
        edge: Edge,
    ) Error!usize {
        const offset = try self.evaluator.eval(expr, self.rowAt(i));
        if (offset == .null_value) return refuse("22004", edge, "null");
        if (mode == .range) return self.rangeEdge(offset, is_preceding, i, edge);
        const bigint: cast.Target = .{ .column_type = .integer };
        const count = try cast.cast(self.evaluator.gpa, offset, bigint, .assignment);
        if (count.integer < 0) return refuse("22013", edge, "negative");

        const distance: i128 = if (is_preceding) -@as(i128, count.integer) else count.integer;
        const own = if (mode == .rows) i else self.groupOf(i);
        const len = if (mode == .rows) self.members.len else self.groups.items.len;
        const place = @as(i128, own) + distance;
        if (place < 0) return 0;
        if (place >= len) return self.members.len;
        const range: Range = if (mode == .rows)
            .{ .start = @intCast(place), .end = @intCast(place + 1) }
        else
            self.groups.items[@intCast(place)];
        return if (edge == .start) range.start else range.end;
    }

    fn refuse(sqlstate: *const [5:0]u8, edge: Edge, fault: []const u8) Error {
        const name = switch (edge) {
            .start => "starting",
            .end => "ending",
        };
        const format = "frame {s} offset must not be {s}";
        return reason.give(error.ValueOutOfRange, sqlstate, format, .{ name, fault });
    }

    /// The edge of a frame that takes the rows with keys near that of row `i`.
    fn rangeEdge(
        self: *Partition,
        offset: Value,
        is_preceding: bool,
        i: usize,
        edge: Edge,
    ) Error!usize {
        const items = self.call.order_by;
        if (items.len != 1) return error.TypeError;
        const key = self.members[i].keys[0];
        if (isNegative(offset, key)) {
            const text = "invalid preceding or following size in window function";
            return reason.give(error.ValueOutOfRange, "22013", text, .{});
        }
        // The rows with NULL are near each other, and near no other row.
        if (key == .null_value) {
            return if (edge == .start) self.peers[i].start else self.peers[i].end;
        }
        const is_down = is_preceding == (items[0].direction == .asc);
        const limit = try movedKey(self.evaluator.gpa, key, offset, is_down);
        defer limit.free(self.evaluator.gpa);

        var low: usize = 0;
        var high = self.members.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            const order = sort_key.compare(items[0], self.members[middle].keys[0], limit);
            const is_before = order == .lt or (edge == .end and order == .eq);
            if (is_before) low = middle + 1 else high = middle;
        }
        return low;
    }

    fn isNegative(offset: Value, key: Value) bool {
        // A TIME has no days, so those of the distance do not count.
        if (key == .time and offset == .interval) return offset.interval.micros < 0;
        return switch (offset) {
            .integer => |integer| integer < 0,
            .real => |real| real < 0 or std.math.isNan(real),
            .numeric => |number| number.kind == .nan or number.isNegative(),
            .interval => |interval| executor.intervalMicros(interval) < 0,
            else => false,
        };
    }

    /// The caller owns it.
    fn movedKey(gpa: Allocator, key: Value, offset: Value, is_down: bool) Error!Value {
        if (key == .integer and offset == .integer) {
            // Beyond the ends of the type there is no row.
            const a = key.integer;
            const b = offset.integer;
            return .{ .integer = if (is_down) a -| b else a +| b };
        }
        if (key == .time) {
            // Behind midnight there is no row either, and not one of the morning.
            const micros = switch (offset) {
                .interval => |interval| interval.micros,
                .time => |micros| micros,
                else => return error.TypeError,
            };
            return .{ .time = if (is_down) key.time -| micros else key.time +| micros };
        }
        switch (key) {
            .integer, .real, .numeric => {},
            .date, .timestamp, .timestamptz, .interval => {},
            else => return error.TypeError,
        }
        return arithmetic.apply(gpa, if (is_down) .subtract else .add, key, offset);
    }
};
