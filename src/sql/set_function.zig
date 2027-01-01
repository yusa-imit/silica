//! Functions that give a set of rows and not one value, like `unnest` and `generate_series`.
//!
//! In FROM such a function is a table. In a SELECT list it makes several rows of one:
//! `SELECT id, unnest(tags) FROM posts` gives a row for each tag, and none for a post without tags.
//! All such functions of a list go through their sets side by side. A set that ends before another
//! one goes on with NULLs.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const call_failure = @import("call_failure.zig");
const channel = @import("channel.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const OperatorChain = engine.OperatorChain;
const executor = @import("executor.zig");
const hstore_function = @import("hstore_function.zig");
const input_check = @import("input_check.zig");
const EvalError = executor.EvalError;
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const PlanNode = @import("planner.zig").PlanNode;
const partition_system = @import("partition_system.zig");
const privilege_function = @import("privilege_function.zig");
const json_path_function = @import("json_path_function.zig");
const json_record = @import("json_record.zig");
const record_mod = @import("record.zig");
const regexp_function = @import("regexp_function.zig");
const statistics_function = @import("statistics_function.zig");
const cast = @import("cast.zig");
const Argument = @import("function.zig").Argument;
const Target = cast.Target;
const reason = @import("reason.zig");
const typing = @import("typing.zig");
const TableFunction = @import("json_function.zig").TableFunction;

pub const Function = struct {
    args_min: usize = 1,
    args_max: usize = 1,
    /// The names of its columns if they do not depend on the statement.
    columns: []const []const u8 = &.{},
    /// The types of these columns, if `rows` gives the rows.
    types: []const Target = &.{},
    rows: ?Rows = null,
    /// What `rows` takes, if it does not look itself.
    arguments: []const Argument = &.{},
    /// The type of the only argument, if that is one of an extension.
    takes_type: ?Target = null,
    /// Whether the statement says which columns it has: `AS t (id INTEGER, name TEXT)`.
    needs_columns: bool = false,
    stands_for: StandsFor = .itself,

    /// Gets the arguments, and an arena for the values.
    pub const Rows =
        *const fn (*Database, Allocator, []const Value) EvalError![]const []const Value;

    const pairs: Function = .{ .columns = &.{ "key", "value" } };
    const elements: Function = .{ .columns = &.{"value"} };
    const record: Function = .{ .needs_columns = true };

    const StandsFor = union(enum) {
        itself,
        /// The elements of the array that a function with this name gives.
        elements_of: []const u8,
        /// The places in a dimension of an array.
        subscripts,
        /// No rows.
        nothing,
    };

    pub fn takes(self: Function, args_count: usize) bool {
        return args_count >= self.args_min and args_count <= self.args_max;
    }
};

const functions = std.StaticStringMapWithEql(Function, std.ascii.eqlIgnoreCase).initComptime(.{
    .{ "aclexplode", privilege_function.explode },
    .{ "each of hstore", hstore_function.each_function },
    .{ "generate_series", Function{ .args_min = 2, .args_max = 4 } },
    .{ "generate_subscripts", Function{
        .args_min = 2,
        .args_max = 3,
        .stands_for = .subscripts,
    } },
    .{ "json_array_elements", Function.elements },
    .{ "json_array_elements_text", Function.elements },
    .{ "json_each", Function.pairs },
    .{ "json_each_text", Function.pairs },
    .{ "json_object_keys", Function{} },
    .{ "json_populate_recordset", rowsOfType("json_populate_recordset of") },
    .{ "json_to_record", Function.record },
    .{ "json_to_recordset", Function.record },
    .{ "jsonb_array_elements", Function.elements },
    .{ "jsonb_array_elements_text", Function.elements },
    .{ "jsonb_each", Function.pairs },
    .{ "jsonb_each_text", Function.pairs },
    .{ "jsonb_object_keys", Function{} },
    .{ "jsonb_populate_recordset", rowsOfType("jsonb_populate_recordset of") },
    .{ "jsonb_path_query", json_path_function.query_function },
    .{ "jsonb_path_query_tz", json_path_function.query_function_tz },
    .{ "jsonb_to_record", Function.record },
    .{ "jsonb_to_recordset", Function.record },
    .{ "pg_get_sequence_data", @import("sequence_view.zig").data_function },
    .{ "pg_input_error_info", Function{
        .args_min = 2,
        .args_max = 2,
        .columns = &.{ "message", "detail", "hint", "sql_error_code" },
        .types = &@as([4]cast.Target, @splat(.{ .column_type = .text })),
        .rows = input_check.errorRows,
    } },
    .{ "pg_listening_channels", channel.listening_function },
    .{ "pg_ls_waldir", @import("replication_rows.zig").files_function },
    .{ "pg_options_to_table", Function{
        .columns = &.{ "option_name", "option_value" },
        .types = &.{ .{ .column_type = .text }, .{ .column_type = .text } },
        .rows = splitOptions,
    } },
    .{ "pg_partition_ancestors", partition_system.ancestors_function },
    .{ "pg_partition_tree", partition_system.tree_function },
    .{ statistics_function.name, statistics_function.rows_function },
    .{ statistics_function.name ++ "_info", statistics_function.info_function },
    .{ "regexp_matches", regexp_function.matches_function },
    .{ "regexp_split_to_table", Function{
        .args_min = 2,
        .args_max = 3,
        .stands_for = .{ .elements_of = "regexp_split_to_array" },
    } },
    .{ "skeys of hstore", hstore_function.keys_function },
    .{ "string_to_table", Function{
        .args_min = 2,
        .args_max = 3,
        .stands_for = .{ .elements_of = "string_to_array" },
    } },
    .{ "svals of hstore", hstore_function.values_function },
    .{ "unnest", Function{} },
});

/// The parts of `{"fillfactor=70","fastupdate"}`, as the options of a table are written.
fn splitOptions(
    db: *Database,
    arena: Allocator,
    arguments: []const Value,
) EvalError![]const []const Value {
    _ = db;
    const options = switch (arguments[0]) {
        .null_value => return &.{},
        .array => |options| options,
        else => return error.TypeError,
    };
    var rows: std.ArrayList([]const Value) = .empty;
    for (options) |option| {
        if (option != .text) return error.TypeError;
        const name, const value = std.mem.cutScalar(u8, option.text, '=') orelse
            .{ option.text, null };
        try rows.append(arena, try arena.dupe(Value, &.{
            .{ .text = name },
            if (value) |text| .{ .text = text } else .null_value,
        }));
    }
    return rows.items;
}

/// `array_name` is a function of `json_fields.zig`.
fn rowsOfType(array_name: []const u8) Function {
    return .{ .args_min = 2, .args_max = 2, .stands_for = .{ .elements_of = array_name } };
}

pub fn find(name: []const u8) ?Function {
    return functions.get(name);
}

/// The type of the argument of a function that reads a JSON document.
pub fn documentType(name: []const u8) ?Target {
    const is_jsonb = if (json_record.Function.find(name)) |function|
        function.is_jsonb
    else if (TableFunction.find(name)) |function|
        function.is_jsonb
    else
        return null;
    return .{ .column_type = if (is_jsonb) .jsonb else .json };
}

/// The type of a column if it does not depend on the arguments.
pub fn columnType(name: []const u8, column: usize) ?Target {
    const function = find(name) orelse return null;
    if (function.types.len > 0) return function.types[column];
    const of_json = TableFunction.find(name) orelse return null;
    return .{ .column_type = of_json.columnType(column) };
}

/// The fields of the rows of a function with several columns. In a SELECT list, such a row is one
/// value.
pub fn fieldsOf(arena: Allocator, name: []const u8) Allocator.Error!?[]const typing.Column {
    const function = find(name) orelse return null;
    if (function.columns.len < 2) return null;
    const fields = try arena.alloc(typing.Column, function.columns.len);
    for (fields, function.columns, 0..) |*field, column, i| {
        field.* = .{ .name = column, .type = columnType(name, i).? };
    }
    return fields;
}

/// Whether a call gives a set of rows.
pub fn isSet(call: *const @FieldType(Expr, "function_call")) bool {
    return call.is_set or find(call.name) != null;
}

pub const Call = struct { name: []const u8, args: []const *const Expr };

/// The same call for a function that is another way to write `unnest` or `generate_series`.
pub fn standardCall(arena: Allocator, call: Call) Allocator.Error!Call {
    const function = find(call.name) orelse return call;
    if (!function.takes(call.args.len)) return call; // The analyzer refuses it.
    switch (function.stands_for) {
        .itself => return call,
        .elements_of => |name| {
            const args = try arena.alloc(*const Expr, 1);
            const list = try arena.create(Expr);
            list.* = .{ .function_call = .{
                .name = name,
                .args = call.args,
                .written = call.name,
            } };
            args[0] = list;
            return .{ .name = "unnest", .args = args };
        },
        .nothing => {
            const range = try arena.dupe(Expr, &.{
                .{ .integer_literal = 1 },
                .{ .integer_literal = 0 },
            });
            const args = try arena.dupe(*const Expr, &.{ &range[0], &range[1] });
            return .{ .name = "generate_series", .args = args };
        },
        .subscripts => {
            const args = try arena.alloc(*const Expr, call.args.len);
            args[0] = try exprOf(arena, .{ .name = "array_lower", .args = call.args[0..2] });
            args[1] = try exprOf(arena, .{ .name = "array_upper", .args = call.args[0..2] });
            if (args.len == 3) {
                const is_reverse = call.args[2];
                const ends = [_]*const Expr{ args[0], args[1] };
                args[0] = try choice(arena, is_reverse, ends[1], ends[0]);
                args[1] = try choice(arena, is_reverse, ends[0], ends[1]);
                const steps = try arena.dupe(Expr, &.{
                    .{ .integer_literal = 1 },
                    .{ .integer_literal = -1 },
                });
                args[2] = try choice(arena, is_reverse, &steps[1], &steps[0]);
            }
            return .{ .name = "generate_series", .args = args };
        },
    }
}

/// `a` if the condition is true and `b` if it is false. NULL if nobody knows.
fn choice(
    arena: Allocator,
    condition: *const Expr,
    a: *const Expr,
    b: *const Expr,
) Allocator.Error!*const Expr {
    const not = try arena.create(Expr);
    not.* = .{ .unary_op = .{ .op = .not, .operand = condition } };
    const branches = try arena.dupe(ast.WhenClause, &.{
        .{ .condition = condition, .result = a },
        .{ .condition = not, .result = b },
    });
    const expr = try arena.create(Expr);
    expr.* = .{ .case_expr = .{ .operand = null, .when_clauses = branches, .else_expr = null } };
    return expr;
}

fn exprOf(arena: Allocator, call: Call) Allocator.Error!*const Expr {
    const expr = try arena.create(Expr);
    expr.* = .{ .function_call = .{ .name = call.name, .args = call.args } };
    return expr;
}

/// The rows of a call of a function that has `rows`. `gpa` owns them. The arguments can read `row`.
pub fn rowsOf(
    db: *Database,
    gpa: Allocator,
    function: *const Function,
    scan: *const PlanNode.TableFunctionScan,
    row: *const Row,
) engine.EngineError![][]Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const arguments = try arena.alloc(Value, scan.args.len);
    for (arguments, scan.args) |*argument, expr| {
        const value = executor.evalExpr(db.io, arena, expr, row, &db.catalog) catch |err|
            return engine.evalError(err);
        argument.* = value.plain();
    }
    if (function.takes_type) |target| {
        if (arguments[0] == .null_value) return &.{};
        arguments[0] = cast.cast(arena, arguments[0], target, .assignment) catch |err|
            return engine.evalError(err);
    }
    for (function.arguments[0..@min(arguments.len, function.arguments.len)], 0..) |wanted, i| {
        const own = arguments[i];
        if (own == .null_value) return &.{};
        const target = wanted.typeOfValue(cast.typeOf(own)) orelse
            if (own == .text) wanted.typeOfText(.untyped) else null;
        if (target) |to| {
            arguments[i] = cast.cast(arena, own, to, .assignment) catch |err|
                return engine.evalError(err);
        }
        if (!wanted.takes(cast.typeOf(arguments[i]))) {
            const err: executor.EvalError = error.TypeError;
            const name = scan.function_name;
            return engine.evalError(call_failure.tellOf(err, arena, name, scan.args, arguments));
        }
    }
    const reasons = reason.total();
    const given = function.rows.?(db, arena, arguments) catch |err| {
        if (err != error.TypeError or reason.total() != reasons) return engine.evalError(err);
        const name = scan.function_name;
        return engine.evalError(call_failure.tellOf(err, arena, name, scan.args, arguments));
    };
    const rows = try gpa.alloc([]Value, given.len);
    var count: usize = 0;
    errdefer {
        for (rows[0..count]) |values| engine.freeValues(gpa, values);
        gpa.free(rows);
    }
    for (rows, given, 1..) |*to, values, number| {
        const copy = try gpa.alloc(Value, values.len + @intFromBool(scan.with_ordinality));
        @memset(copy, .null_value);
        errdefer engine.freeValues(gpa, copy);
        for (copy[0..values.len], values) |*value, from| value.* = try from.dupe(gpa);
        if (scan.with_ordinality) copy[values.len] = .{ .integer = @intCast(number) };
        to.* = copy;
        count += 1;
    }
    return rows;
}

/// Gives the rows of its input once for each row of the sets that belong to them.
pub const UnfoldOp = struct {
    db: *Database,
    unfold: PlanNode.Unfold,
    input: RowIterator,
    /// The chain that this is in.
    chain: *const OperatorChain,
    row: ?Row = null,
    /// The names of `row` and of the sets.
    names: []const []const u8 = &.{},
    /// The values of `row`, which owns them, and those of the sets.
    values: []Value = &.{},
    sets: []Set,
    /// How many of `sets` are open.
    open_count: usize = 0,

    const Set = struct { rows: RowIterator, chain: *OperatorChain, has_ended: bool = false };

    pub fn create(
        db: *Database,
        unfold: PlanNode.Unfold,
        input: RowIterator,
        chain: *const OperatorChain,
    ) Allocator.Error!*UnfoldOp {
        assert(unfold.calls.len > 0 and unfold.calls.len == unfold.names.len);
        const gpa = db.allocator;
        const sets = try gpa.alloc(Set, unfold.calls.len);
        errdefer gpa.free(sets);
        const op = try gpa.create(UnfoldOp);
        op.* = .{ .db = db, .unfold = unfold, .input = input, .chain = chain, .sets = sets };
        return op;
    }

    pub fn destroy(self: *UnfoldOp) void {
        const gpa = self.db.allocator;
        gpa.free(self.sets);
        gpa.destroy(self);
    }

    pub fn next(self: *UnfoldOp) ExecError!?Row {
        while (self.row != null or try self.open()) {
            if (try self.step()) return try self.combined();
            self.end();
        }
        return null;
    }

    /// Reads the next row of the input. False if there is none.
    fn open(self: *UnfoldOp) ExecError!bool {
        assert(self.row == null and self.open_count == 0);
        self.row = try self.input.next() orelse return false;
        errdefer self.end();
        const gpa = self.db.allocator;
        const row = &self.row.?;
        self.names = try std.mem.concat(gpa, []const u8, &.{ row.columns, self.unfold.names });
        self.values = try gpa.alloc(Value, self.names.len);
        @memset(self.values, .null_value);
        const own_count = @min(row.values.len, row.columns.len);
        @memcpy(self.values[0..own_count], row.values[0..own_count]);
        for (self.unfold.calls) |call| try self.openSet(call);
        return true;
    }

    fn openSet(self: *UnfoldOp, call: PlanNode.TableFunctionScan) ExecError!void {
        const gpa = self.db.allocator;
        const chain = try gpa.create(OperatorChain);
        chain.* = self.chain.below();
        chain.outer_row = &self.row.?;
        errdefer chain.deinit(gpa); // Destroys itself too.
        const rows = self.db.buildTableFunctionScan(call, chain) catch |err|
            return Database.subqueryError(err);
        self.sets[self.open_count] = .{ .rows = rows, .chain = chain };
        self.open_count += 1;
    }

    fn setValues(self: *UnfoldOp) []Value {
        return self.values[self.values.len - self.sets.len ..];
    }

    /// Goes to the next row of the sets. False if all of them have ended.
    fn step(self: *UnfoldOp) ExecError!bool {
        self.freeSetValues();
        var has_row = false;
        for (self.sets, self.setValues(), self.unfold.calls) |*set, *value, *call| {
            if (set.has_ended) continue;
            const row = try set.rows.next() orelse {
                set.has_ended = true;
                continue;
            };
            defer row.freeNames();
            has_row = true;
            if (row.values.len == 1) {
                value.* = row.values[0];
                row.allocator.free(row.values);
                continue;
            }
            errdefer engine.freeValues(self.db.allocator, row.values);
            const names = find(call.function_name).?.columns;
            assert(row.values.len == names.len);
            const joined = try record_mod.joinNames(self.db.allocator, names);
            value.* = .{ .record = .{ .names = joined, .values = row.values } };
        }
        return has_row;
    }

    fn freeSetValues(self: *UnfoldOp) void {
        for (self.setValues()) |*value| {
            value.free(self.db.allocator);
            value.* = .null_value;
        }
    }

    fn combined(self: *UnfoldOp) ExecError!Row {
        const row: Row = .{
            .columns = self.names,
            .values = self.values,
            .allocator = self.db.allocator,
            .is_lent = true,
        };
        return if (self.unfold.lends_rows) row else try row.clone(self.db.allocator);
    }

    /// Closes the row of the input and its sets.
    fn end(self: *UnfoldOp) void {
        const gpa = self.db.allocator;
        if (self.values.len > 0) self.freeSetValues();
        gpa.free(self.values);
        self.values = &.{};
        gpa.free(self.names);
        self.names = &.{};
        for (self.sets[0..self.open_count]) |set| {
            set.rows.close();
            set.chain.deinit(gpa);
        }
        self.open_count = 0;
        if (self.row) |*row| row.deinit();
        self.row = null;
    }

    pub fn close(self: *UnfoldOp) void {
        self.end();
        self.input.close();
    }

    pub fn columns(self: *UnfoldOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const names = try self.input.columns(gpa);
        defer gpa.free(names);
        return std.mem.concat(gpa, []const u8, &.{ names, self.unfold.names });
    }

    pub fn iterator(self: *UnfoldOp) RowIterator {
        return RowIterator.from(self);
    }
};
