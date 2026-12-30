//! Gives the rows of joined tables their columns in the order of FROM.
//!
//! `push_down.zig` joins tables in another order if that is faster. A row then has the columns in
//! the order of the joins, but `SELECT *` gives them in the order in which the tables are written.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const planner = @import("planner.zig");
const SharedNames = @import("row_names.zig").SharedNames;
const Arrange = planner.PlanNode.Arrange;
const ColumnRef = planner.ColumnRef;
const PlanNode = planner.PlanNode;

/// The columns of the rows, in the order of FROM.
pub fn columnsOf(arena: Allocator, arrange: Arrange) Allocator.Error![]const ColumnRef {
    const places = try placesOf(arena, arena, arrange);
    const input = try planner.planColumns(arena, arrange.input);
    const columns = try arena.alloc(ColumnRef, places.len);
    for (columns, places) |*column, place| column.* = input[place];
    return columns;
}

/// Where the row of the joins has each column of the result. `gpa` owns it.
pub fn placesOf(gpa: Allocator, arena: Allocator, arrange: Arrange) Allocator.Error![]const usize {
    const inputs_len = arrange.order.len;
    // The table at each place of FROM.
    const inputs = try arena.alloc(struct { start: usize, len: usize }, inputs_len);
    var end = (try planner.planColumns(arena, arrange.input)).len;
    const places = try gpa.alloc(usize, end);
    errdefer gpa.free(places);
    var node: *const PlanNode = arrange.input;
    var i = inputs_len;
    while (i > 0) {
        i -= 1;
        const input = if (i == 0) node else node.join.right;
        const len = (try planner.planColumns(arena, input)).len;
        end -= len;
        inputs[arrange.order[i]] = .{ .start = end, .len = len };
        if (i > 0) node = node.join.left;
    }
    assert(end == 0);
    for (inputs) |input| {
        for (places[end..][0..input.len], input.start..) |*place, from| place.* = from;
        end += input.len;
    }
    assert(end == places.len);
    return places;
}

pub const ArrangeOp = struct {
    gpa: Allocator,
    input: RowIterator,
    /// Belongs to this.
    places: []const usize,
    shared_names: SharedNames = .{},
    /// The last row of the input, and its values in the new order.
    input_row: ?Row = null,
    lent: []Value = &.{},

    pub fn next(self: *ArrangeOp) ExecError!?Row {
        const row = try self.lend() orelse return null;
        return try row.clone(self.gpa);
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *ArrangeOp) ExecError!?Row {
        self.forgetInput();
        self.input_row = try self.input.lend() orelse return null;
        var row = self.input_row.?;
        assert(row.values.len == self.places.len and row.columns.len == self.places.len);
        const names = self.shared_names.next() orelse
            try self.shared_names.start(self.gpa, try self.arranged(self.gpa, row.columns));
        defer names.release(); // `shared_names` keeps them.
        if (self.lent.len == 0) self.lent = try self.gpa.alloc(Value, self.places.len);
        for (self.lent, self.places) |*value, place| value.* = row.values[place];
        row.columns = names.list;
        row.names = names;
        row.values = self.lent;
        row.is_lent = true;
        return row;
    }

    fn forgetInput(self: *ArrangeOp) void {
        if (self.input_row) |*row| row.deinit();
        self.input_row = null;
    }

    pub fn close(self: *ArrangeOp) void {
        self.forgetInput();
        self.gpa.free(self.lent);
        self.lent = &.{};
        self.shared_names.close();
        self.input.close();
    }

    pub fn columns(self: *ArrangeOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const names = try self.input.columns(gpa);
        defer gpa.free(names);
        return self.arranged(gpa, names);
    }

    fn arranged(
        self: *const ArrangeOp,
        gpa: Allocator,
        names: []const []const u8,
    ) Allocator.Error![]const []const u8 {
        const result = try gpa.alloc([]const u8, self.places.len);
        for (result, self.places) |*name, place| name.* = names[place];
        return result;
    }

    pub fn iterator(self: *ArrangeOp) RowIterator {
        return RowIterator.from(self);
    }

    pub fn destroy(self: *ArrangeOp) void {
        self.gpa.free(self.places);
        self.gpa.destroy(self);
    }
};
