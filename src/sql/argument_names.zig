//! The arguments of the built-in functions that a call can name: `make_interval(days => 3)`.

const std = @import("std");

const Expr = @import("ast.zig").Expr;

pub const Parameter = struct {
    name: []const u8,
    /// The value for a call that leaves it out and has a later one. Null if there has to be one.
    default: ?*const Expr = null,
};

pub fn find(function: []const u8) ?[]const Parameter {
    // That of an extension can be in any schema.
    const own = if (std.mem.cutScalarLast(u8, function, '.')) |parts| parts[1] else function;
    if (std.ascii.eqlIgnoreCase(own, "pg_stat_statements_reset")) return &reset;
    return functions.get(function);
}

const zero: Expr = .{ .integer_literal = 0 };
const one: Expr = .{ .integer_literal = 1 };
const yes: Expr = .{ .boolean_literal = true };
const no: Expr = .{ .boolean_literal = false };
const empty_object: Expr = .{ .string_literal = "{}" };
const use_json_null: Expr = .{ .string_literal = "use_json_null" };

const interval = [_]Parameter{
    .{ .name = "years", .default = &zero },
    .{ .name = "months", .default = &zero },
    .{ .name = "weeks", .default = &zero },
    .{ .name = "days", .default = &zero },
    .{ .name = "hours", .default = &zero },
    .{ .name = "mins", .default = &zero },
    .{ .name = "secs", .default = &zero },
};
const date = [_]Parameter{ .{ .name = "year" }, .{ .name = "month" }, .{ .name = "day" } };
const time = [_]Parameter{ .{ .name = "hour" }, .{ .name = "min" }, .{ .name = "sec" } };
const timestamp = [_]Parameter{
    .{ .name = "year" }, .{ .name = "month" }, .{ .name = "mday" },
} ++ time;
const normal = [_]Parameter{
    .{ .name = "mean", .default = &zero },
    .{ .name = "stddev", .default = &one },
};
const change = [_]Parameter{
    .{ .name = "jsonb_in" },
    .{ .name = "path" },
    .{ .name = "replacement" },
};
const path = [_]Parameter{
    .{ .name = "target" },
    .{ .name = "path" },
    .{ .name = "vars", .default = &empty_object },
    .{ .name = "silent", .default = &no },
};

const reset = [_]Parameter{
    .{ .name = "userid", .default = &zero },
    .{ .name = "dbid", .default = &zero },
    .{ .name = "queryid", .default = &zero },
};

const functions = std.StaticStringMapWithEql(
    []const Parameter,
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "jsonb_insert", &change ++ .{Parameter{ .name = "insert_after", .default = &no }} },
    .{ "jsonb_path_exists", &path },
    .{ "jsonb_path_exists_tz", &path },
    .{ "jsonb_path_match", &path },
    .{ "jsonb_path_match_tz", &path },
    .{ "jsonb_path_query", &path },
    .{ "jsonb_path_query_array", &path },
    .{ "jsonb_path_query_array_tz", &path },
    .{ "jsonb_path_query_first", &path },
    .{ "jsonb_path_query_first_tz", &path },
    .{ "jsonb_path_query_tz", &path },
    .{ "jsonb_set", &change ++ .{Parameter{ .name = "create_if_missing", .default = &yes }} },
    .{ "jsonb_set_lax", &change ++ .{
        Parameter{ .name = "create_if_missing", .default = &yes },
        Parameter{ .name = "null_value_treatment", .default = &use_json_null },
    } },
    .{ "make_date", &date },
    .{ "make_interval", &interval },
    .{ "make_time", &time },
    .{ "make_timestamp", &timestamp },
    .{ "random_normal", &normal },
    .{ "make_timestamptz", &timestamp ++ .{Parameter{ .name = "timezone" }} },
});
