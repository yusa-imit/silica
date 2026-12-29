//! Window functions, with the rules of PostgreSQL.

const std = @import("std");
const assert = std.debug.assert;
const Io = std.Io;
const Allocator = std.mem.Allocator;
const aggregate = @import("aggregate.zig");
const arithmetic = @import("arithmetic.zig");
const Accumulator = aggregate.Accumulator;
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
const SharedNames = @import("row_names.zig").SharedNames;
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
    rows: std.ArrayList(Row) = .empty,
    index: usize = 0,
    is_materialized: bool = false,
    /// The names of the input, and those above.
    shared_names: SharedNames = .{},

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
        };
    }

    fn materialize(self: *WindowOp) ExecError!void {
        const gpa = self.allocator;
        while (try self.input.next()) |next_row| {
            var row = next_row;
            errdefer row.deinit();
            try self.rows.append(gpa, row);
        }

        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const evaluator: Evaluator = .{ .io = self.io, .gpa = arena, .catalog = self.catalog };
        // All functions read the rows as they come in, so no row gets a result before the end.
        const results = try arena.alloc([]Value, self.funcs.len);
        for (results, self.funcs) |*values, func| {
            values.* = try arena.alloc(Value, self.rows.items.len);
            try computeFunction(evaluator, &func.window_function, self.rows.items, values.*);
        }
        for (self.rows.items, 0..) |*row, i| try self.extend(row, results, i);
        self.is_materialized = true;
    }

    /// Add the results for a row to it.
    fn extend(self: *WindowOp, row: *Row, results: []const []const Value, i: usize) !void {
        const own_len = row.columns.len;
        assert(row.values.len <= own_len);
        const names = self.shared_names.next() orelse try self.shared_names.start(
            self.allocator,
            try std.mem.concat(self.allocator, []const u8, &.{ row.columns, self.names }),
        );
        errdefer names.release();
        const values = try self.allocator.alloc(Value, own_len + results.len);
        @memcpy(values[0..row.values.len], row.values);
        // A row from before ALTER TABLE ADD COLUMN is shorter.
        @memset(values[row.values.len..own_len], .null_value);
        var count = own_len;
        errdefer {
            for (values[own_len..count]) |value| value.free(self.allocator);
            self.allocator.free(values);
        }
        for (results) |of_function| {
            values[count] = try of_function[i].dupe(self.allocator);
            count += 1;
        }
        row.rename(names);
        row.allocator.free(row.values);
        row.values = values;
        row.allocator = self.allocator;
    }

    pub fn next(self: *WindowOp) ExecError!?Row {
        if (!self.is_materialized) try self.materialize();
        if (self.index >= self.rows.items.len) return null;
        defer self.index += 1;
        return self.rows.items[self.index];
    }

    pub fn close(self: *WindowOp) void {
        self.shared_names.close();
        for (self.rows.items[self.index..]) |*row| row.deinit();
        self.rows.deinit(self.allocator);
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

/// A row in the order of a window.
const Member = struct {
    row: *const Row,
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

/// Fill `results` with the values of a function for all rows. They are in the arena that
/// `evaluator` uses.
fn computeFunction(
    evaluator: Evaluator,
    call: *const ast.WindowFunctionExpr,
    rows: []const Row,
    results: []Value,
) Error!void {
    assert(rows.len == results.len);
    assert(call.window_name == null); // The planner has put in what the name stands for.
    const members = try evaluator.gpa.alloc(Member, rows.len);
    for (members, rows, 0..) |*member, *row, place| member.* = .{
        .row = row,
        .place = place,
        .partition = try evaluator.evalAll(call.partition_by, row),
        .keys = try evaluator.evalKeys(call.order_by, row),
    };
    try stable_sort.sort(Member, evaluator.gpa, members, call.order_by, Member.lessThan);

    var start: usize = 0;
    for (members, 0..) |member, i| {
        if (sort_key.equalAll(members[start].partition, member.partition)) continue;
        try computePartition(evaluator, call, members[start..i], results);
        start = i;
    }
    if (start < members.len) try computePartition(evaluator, call, members[start..], results);
}

fn computePartition(
    evaluator: Evaluator,
    call: *const ast.WindowFunctionExpr,
    members: []const Member,
    results: []Value,
) Error!void {
    var partition: Partition = .{
        .evaluator = evaluator,
        .call = call,
        .members = members,
        .peers = try evaluator.gpa.alloc(Range, members.len),
    };
    try partition.findPeers();
    if (WindowFunc.fromName(call.name)) |func| {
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
            .row_number => .{ .integer = @intCast(i + 1) },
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
        const argument = try self.evaluator.eval(self.call.args[0], self.members[0].row);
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
        const row = self.members[i].row;
        const offset: Value = if (args.len > 1)
            try self.evaluator.eval(args[1], row)
        else
            .{ .integer = 1 };
        if (offset == .null_value) return .null_value;
        if (offset != .integer) return error.TypeError;
        const place = @as(i128, i) + @as(i128, offset.integer) * direction;
        if (place >= 0 and place < self.members.len) {
            return self.evaluator.eval(args[0], self.members[@intCast(place)].row);
        }
        return if (args.len > 2) self.evaluator.eval(args[2], row) else .null_value;
    }

    fn nthValue(self: *Partition, i: usize, which: enum { first, last, nth }) Error!Value {
        const args = self.call.args;
        const place = switch (which) {
            .first, .last => 1,
            .nth => place: {
                const argument = try self.evaluator.eval(args[1], self.members[i].row);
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
            if (count == place) return self.evaluator.eval(args[0], self.members[k].row);
        }
        return .null_value;
    }

    // ── Aggregates ─────────────────────

    fn aggregates(self: *Partition, results: []Value) Error!void {
        const call = self.call;
        const is_count_star = call.args.len == 1 and call.args[0].* == .column_ref and
            std.mem.eql(u8, call.args[0].column_ref.name, "*");
        const func = if (is_count_star) .count_star else planner.aggFuncFromName(call.name).?;
        const args = if (is_count_star) &.{} else call.args;
        const has_exclusion = if (call.frame) |frame| frame.exclusion != .no_others else false;

        var accumulator: Accumulator = .{ .gpa = self.evaluator.gpa, .func = func };
        var taken: Range = .{ .start = 0, .end = 0 };
        for (self.members, 0..) |member, i| {
            try interrupt.goOn();
            const frame = try self.frameOf(i);
            // A frame that only grows at its end keeps what the function has taken.
            if (has_exclusion or frame.start != taken.start or frame.end < taken.end) {
                accumulator = .{ .gpa = self.evaluator.gpa, .func = func };
                taken = .{ .start = frame.start, .end = frame.start };
            }
            for (taken.end..frame.end) |k| {
                try interrupt.goOn();
                if (self.isExcluded(i, k)) continue;
                const row = self.members[k].row;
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
        const offset = try self.evaluator.eval(expr, self.members[i].row);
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
        const limit = try movedKey(key, offset, is_down);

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
            .numeric => |numeric| numeric.value < 0,
            .interval => |interval| executor.intervalMicros(interval) < 0,
            else => false,
        };
    }

    fn movedKey(key: Value, offset: Value, is_down: bool) Error!Value {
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
        return arithmetic.apply(if (is_down) .subtract else .add, key, offset);
    }
};
