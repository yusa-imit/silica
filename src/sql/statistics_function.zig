//! The functions of the extension `pg_stat_statements`. Its views read two of them, as in
//! PostgreSQL. `src/tx/statement_statistics.zig` has the numbers.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const catalog_mod = @import("catalog.zig");
const ObjectType = catalog_mod.ObjectType;
const Target = @import("cast.zig").Target;
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const extension = @import("extension.zig");
const numeric = @import("numeric.zig");
const predefined_role = @import("predefined_role.zig");
const SetFunction = @import("set_function.zig").Function;
const statistics = @import("../tx/statement_statistics.zig");
const system_catalog = @import("system_catalog.zig");
const system_function = @import("system_function.zig");
const refuse = system_function.refuse;
const system_text = @import("system_text.zig");
const Value = executor.Value;

/// The name of the extension, of its first view and of the function of that one.
pub const name = "pg_stat_statements";

const boolean: Target = .{ .column_type = .boolean };
const integer: Target = .{ .column_type = .integer };
const number: Target = .{ .column_type = .numeric };
const oid: Target = .{
    .column_type = .integer,
    .modifier = .{ .precision = @backingInt(ObjectType.oid) },
};
const real: Target = .{ .column_type = .real };
const text: Target = .{ .column_type = .text };

pub const reset_arguments = [_]Target{ oid, oid, integer };

const Column = struct { []const u8, Target };

/// Silica does not count what stays 0: how long the plan took, pages, the log, and the compiler.
const columns = [_]Column{
    .{ "userid", oid },
    .{ "dbid", oid },
    .{ "toplevel", boolean },
    .{ "queryid", integer },
    .{ "query", text },
    .{ "plans", integer },
    .{ "total_plan_time", real },
    .{ "min_plan_time", real },
    .{ "max_plan_time", real },
    .{ "mean_plan_time", real },
    .{ "stddev_plan_time", real },
    .{ "calls", integer },
    .{ "total_exec_time", real },
    .{ "min_exec_time", real },
    .{ "max_exec_time", real },
    .{ "mean_exec_time", real },
    .{ "stddev_exec_time", real },
    .{ "rows", integer },
    .{ "shared_blks_hit", integer },
    .{ "shared_blks_read", integer },
    .{ "shared_blks_dirtied", integer },
    .{ "shared_blks_written", integer },
    .{ "local_blks_hit", integer },
    .{ "local_blks_read", integer },
    .{ "local_blks_dirtied", integer },
    .{ "local_blks_written", integer },
    .{ "temp_blks_read", integer },
    .{ "temp_blks_written", integer },
    .{ "blk_read_time", real },
    .{ "blk_write_time", real },
    .{ "temp_blk_read_time", real },
    .{ "temp_blk_write_time", real },
    .{ "wal_records", integer },
    .{ "wal_fpi", integer },
    .{ "wal_bytes", number },
    .{ "jit_functions", integer },
    .{ "jit_generation_time", real },
    .{ "jit_inlining_count", integer },
    .{ "jit_inlining_time", real },
    .{ "jit_optimization_count", integer },
    .{ "jit_optimization_time", real },
    .{ "jit_emission_count", integer },
    .{ "jit_emission_time", real },
};

const info_columns = [_]Column{
    .{ "dealloc", integer },
    .{ "stats_reset", .{ .column_type = .timestamptz } },
};

pub const rows_function: SetFunction = .{
    .columns = namesOf(&columns),
    .types = typesOf(&columns),
    .arguments = &.{.boolean},
    .rows = readRows,
};

pub const info_function: SetFunction = .{
    .args_min = 0,
    .args_max = 0,
    .columns = namesOf(&info_columns),
    .types = typesOf(&info_columns),
    .rows = readInfo,
};

fn namesOf(comptime list: []const Column) []const []const u8 {
    comptime {
        var names: [list.len][]const u8 = undefined;
        for (&names, list) |*to, column| to.* = column[0];
        const final = names;
        return &final;
    }
}

fn typesOf(comptime list: []const Column) []const Target {
    comptime {
        var types: [list.len]Target = undefined;
        for (&types, list) |*to, column| to.* = column[1];
        const final = types;
        return &final;
    }
}

/// The function is a part of the program, but nobody should see it without the extension.
fn checkThere(db: *Database, comptime sign: []const u8) EvalError!void {
    const own = extension.find(name).?;
    const is_there = extension.isThere(&db.catalog, own) catch |err|
        return system_function.evalError(db, Database.catalogError(err));
    if (!is_there) return refuse(db, "42883", "function " ++ sign ++ " does not exist", .{});
}

fn isSuperuser(db: *Database) EvalError!bool {
    const asker = access.Asker.ofRole(db, db.chosen_user) catch |err|
        return system_function.evalError(db, err);
    return asker == null;
}

fn readRows(
    db: *Database,
    arena: Allocator,
    arguments: []const Value,
) EvalError![]const []const Value {
    try checkThere(db, name ++ "(boolean)");
    const snapshot = system_catalog.Snapshot.open(db) catch |err|
        return system_function.evalError(db, err);
    defer snapshot.release();
    const sees_all = access.isRole(db, predefined_role.read_all_stats) catch |err|
        return system_function.evalError(db, err);
    const own_role = statistics.Key.of(db.chosen_user, 0).role;
    const shown = try db.storage.statistics.read(db.io, arena);
    const rows = try arena.alloc([]const Value, shown.len);
    for (rows, shown) |*row, *one| {
        const role = system_text.roleNamed(snapshot, one.entry.role) orelse 0;
        const values = try arena.create([columns.len]Value);
        fill(values, one, role);
        if (!sees_all and one.key.role != own_role) {
            set(values, "queryid", .null_value);
            set(values, "query", .{ .text = "<insufficient privilege>" });
        }
        if (!arguments[0].boolean) set(values, "query", .null_value);
        row.* = values;
    }
    return rows;
}

fn fill(values: *[columns.len]Value, shown: *const statistics.Shown, role: u32) void {
    for (values, columns) |*value, column| value.* = switch (column[1].column_type) {
        .integer => .{ .integer = 0 },
        .real => .{ .real = 0 },
        .numeric => .{ .numeric = .of(0, 0) },
        else => .null_value,
    };
    const counts = &shown.entry.counts;
    set(values, "userid", .{ .integer = role });
    set(values, "dbid", .{ .integer = system_catalog.database_number });
    set(values, "toplevel", .{ .boolean = true });
    set(values, "queryid", .{ .integer = shown.key.statement });
    set(values, "query", .{ .text = shown.entry.text });
    set(values, "calls", .{ .integer = std.math.lossyCast(i64, counts.calls) });
    set(values, "total_exec_time", .{ .real = counts.total });
    set(values, "min_exec_time", .{ .real = counts.shortest });
    set(values, "max_exec_time", .{ .real = counts.longest });
    set(values, "mean_exec_time", .{ .real = counts.mean });
    set(values, "stddev_exec_time", .{ .real = counts.deviation() });
    set(values, "rows", .{ .integer = std.math.lossyCast(i64, counts.rows) });
}

fn set(values: *[columns.len]Value, comptime column: []const u8, value: Value) void {
    const place = comptime for (columns, 0..) |own, i| {
        if (std.mem.eql(u8, own[0], column)) break i;
    } else @compileError("there is no column " ++ column);
    values[place] = value;
}

fn readInfo(db: *Database, arena: Allocator, _: []const Value) EvalError![]const []const Value {
    try checkThere(db, name ++ "_info()");
    const facts = db.storage.statistics.facts(db.io);
    const row = try arena.dupe(Value, &.{
        .{ .integer = std.math.lossyCast(i64, facts.forgotten_count) },
        .{ .timestamptz = facts.began_at },
    });
    return try arena.dupe([]const Value, &.{row});
}

/// `pg_stat_statements_reset(userid, dbid, queryid)`, where 0 stands for all.
pub fn reset(db: *Database, _: Allocator, arguments: []const Value) EvalError!Value {
    if (!try isSuperuser(db)) {
        return refuse(db, "42501", "permission denied for function " ++ name ++ "_reset", .{});
    }
    const wanted = numbersOf(arguments);
    const is_other_database = wanted[1] != 0 and wanted[1] != system_catalog.database_number;
    if (is_other_database) return .{ .text = "" };
    var role: ?u64 = null;
    if (wanted[0] != 0) {
        const snapshot = system_catalog.Snapshot.open(db) catch |err|
            return system_function.evalError(db, err);
        defer snapshot.release();
        const number_of_role = std.math.cast(u32, wanted[0]) orelse return .{ .text = "" };
        const role_name = system_text.roleName(snapshot, number_of_role) orelse
            return .{ .text = "" };
        role = statistics.Key.of(role_name, 0).role;
    }
    const statement: ?i64 = if (wanted[2] != 0) wanted[2] else null;
    db.storage.statistics.reset(db.io, db.storage.gpa, role, statement);
    return .{ .text = "" };
}

fn numbersOf(arguments: []const Value) [reset_arguments.len]i64 {
    var numbers: [reset_arguments.len]i64 = @splat(0);
    for (arguments, 0..) |argument, i| numbers[i] = argument.integer;
    return numbers;
}
