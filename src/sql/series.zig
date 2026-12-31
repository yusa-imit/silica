//! generate_series(): the values from a start to a stop, by a step. The rows are made one by one,
//! so that a long series takes no memory.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const cast = @import("cast.zig");
const executor = @import("executor.zig");
const reason = @import("reason.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const time_function = @import("time_function.zig");
const Value = executor.Value;
const Zone = @import("time_zone.zig").Zone;

pub const Error = @import("function.zig").Error;

pub const Series = struct {
    gpa: Allocator,
    stop: Value,
    step: Value,
    is_down: bool,
    /// The value that comes next, if it is not beyond the stop.
    value: ?Value,
    /// Where the days of the step are days. Null for the time zone of the session.
    zone: ?Zone = null,

    /// Numbers have the step 1 if none is given. Dates are the start of a day and take intervals. A
    /// NULL makes an empty series.
    pub fn init(
        gpa: Allocator,
        start: Value,
        stop: Value,
        step: ?Value,
        zone_name: ?Value,
    ) Error!Series {
        const by = step orelse Value{ .integer = 1 };
        const has_null = start == .null_value or stop == .null_value or by == .null_value;
        if (has_null or (zone_name != null and zone_name.? == .null_value)) {
            return .{
                .gpa = gpa,
                .stop = .null_value,
                .step = .null_value,
                .is_down = false,
                .value = null,
            };
        }
        const is_time = isMoment(start) or isMoment(stop);
        if (zone_name) |name| if (!is_time or name != .text) return error.TypeError;
        const type_of_values = if (zone_name != null)
            .timestamptz
        else if (is_time)
            momentType(start, stop)
        else
            try numberType(&.{ start, stop, by });
        const values: cast.Target = .{ .column_type = type_of_values };
        const steps: cast.Target = if (is_time) .{ .column_type = .interval } else values;
        const zero: Value = if (is_time) .{ .text = "0 days" } else .{ .integer = 0 };
        const first = try cast.cast(gpa, start, values, .assignment);
        errdefer first.free(gpa);
        const last = try cast.cast(gpa, stop, values, .assignment);
        errdefer last.free(gpa);
        const distance = try cast.cast(gpa, by, steps, .assignment);
        errdefer distance.free(gpa);
        const order = distance.compare(try cast.cast(gpa, zero, steps, .assignment));
        if (order == .eq) {
            return reason.give(error.InvalidArgument, "22023", "step size cannot equal zero", .{});
        }
        const names = [_][]const u8{ "start value", "stop value", "step size" };
        for ([_]Value{ first, last, distance }, names) |value, name| {
            if (value == .real and !std.math.isFinite(value.real)) return error.InvalidArgument;
            if (value != .numeric or value.numeric.isFinite()) continue;
            const own = if (value.numeric.kind == .nan) "NaN" else "infinity";
            return reason.give(error.InvalidArgument, "22023", "{s} cannot be {s}", .{ name, own });
        }
        return .{
            .gpa = gpa,
            .value = first,
            .stop = last,
            .step = distance,
            .is_down = order == .lt,
            .zone = if (zone_name) |name| try time_function.zoneOf(name, 0, .local) else null,
        };
    }

    pub fn deinit(self: *Series) void {
        if (self.value) |value| value.free(self.gpa);
        self.stop.free(self.gpa);
        self.step.free(self.gpa);
    }

    /// The caller owns the value.
    pub fn next(self: *Series) Error!?Value {
        const value = self.value orelse return null;
        self.value = null;
        errdefer value.free(self.gpa);
        const beyond: std.math.Order = if (self.is_down) .lt else .gt;
        if (value.compare(self.stop) == beyond) {
            value.free(self.gpa);
            return null;
        }
        // The series ends where the type does.
        self.value = self.valueAfter(value) catch |err| switch (err) {
            error.ValueOutOfRange => null,
            else => return err,
        };
        const has_moved = self.value == null or self.value.?.compare(value) != .eq;
        if (!has_moved) return error.InvalidArgument; // The step is too small for the digits.
        return value;
    }

    fn valueAfter(self: *const Series, value: Value) Error!Value {
        if (self.zone) |*zone| {
            const moved = try arithmetic.movedIn(zone, value.timestamptz, self.step.interval);
            return .{ .timestamptz = moved };
        }
        return arithmetic.apply(self.gpa, .add, value, self.step);
    }
};

fn isMoment(value: Value) bool {
    return value == .date or value == .timestamp or value == .timestamptz;
}

/// Dates make a series of TIMESTAMPTZ, as in PostgreSQL.
fn momentType(start: Value, stop: Value) cast.ColumnType {
    const has_zone = start == .timestamptz or stop == .timestamptz;
    const has_none = start == .timestamp or stop == .timestamp;
    return if (has_none and !has_zone) .timestamp else .timestamptz;
}

/// The widest type of the numbers.
fn numberType(values: []const Value) Error!cast.ColumnType {
    assert(values.len > 0);
    var has_numeric = false;
    var has_real = false;
    for (values) |value| switch (value) {
        .integer => {},
        .numeric => has_numeric = true,
        .real => has_real = true,
        else => return error.TypeError,
    };
    if (has_real) return .real;
    return if (has_numeric) .numeric else .integer;
}

pub const SeriesOp = struct {
    gpa: Allocator,
    series: Series,
    /// One name, or two WITH ORDINALITY. The operator owns them.
    names: []const []const u8,
    count: i64 = 0,

    pub fn next(self: *SeriesOp) ExecError!?Row {
        const value = try self.series.next() orelse return null;
        self.count += 1;
        errdefer value.free(self.gpa);
        const names = try self.gpa.dupe([]const u8, self.names);
        errdefer self.gpa.free(names);
        const values = try self.gpa.alloc(Value, names.len);
        values[0] = value;
        if (values.len > 1) values[1] = .{ .integer = self.count };
        return .{ .columns = names, .values = values, .allocator = self.gpa };
    }

    pub fn close(self: *SeriesOp) void {
        self.series.deinit();
        for (self.names) |name| self.gpa.free(name);
        self.gpa.free(self.names);
    }

    pub fn columns(self: *SeriesOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }

    pub fn iterator(self: *SeriesOp) RowIterator {
        return RowIterator.from(self);
    }
};
