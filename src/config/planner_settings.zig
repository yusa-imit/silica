//! The settings of PostgreSQL for its planner and for what a statement may use.
//!
//! Silica finds its plans without them, but for `join_collapse_limit`. Programs and tools set them
//! for one statement or for a role, and schemas come with them, so they are kept and shown. EXPLAIN
//! says what a plan is.

const std = @import("std");
const Definition = @import("manager.zig").Definition;
const Kind = @import("manager.zig").Kind;

const no_effect = "No effect: Silica finds its plans without it";
const cost: Kind = .{ .real = .{ .min = 0, .max = std.math.floatMax(f64) } };
const jit_cost: Kind = .{ .real = .{ .min = -1, .max = std.math.floatMax(f64) } };
const count: Kind = .{ .integer = .{ .min = 0, .max = 1024 } };
const table_count: Kind = .{ .integer = .{ .min = 1, .max = std.math.maxInt(i32) } };
const generation_count: Kind = .{ .integer = .{ .min = 0, .max = std.math.maxInt(i32) } };
const part: Kind = .{ .real = .{ .min = 0, .max = 1 } };

pub const all = switches ++ rest;

const switches = blk: {
    const names = [_][]const u8{
        "async_append",       "bitmapscan",          "gathermerge",       "hashagg",
        "hashjoin",           "incremental_sort",    "indexonlyscan",     "indexscan",
        "material",           "memoize",             "mergejoin",         "nestloop",
        "parallel_append",    "parallel_hash",       "partition_pruning", "partitionwise_aggregate",
        "partitionwise_join", "presorted_aggregate", "seqscan",           "sort",
        "tidscan",
    };
    var list: [names.len]Definition = undefined; // SAFETY: the loop sets each one.
    for (&list, names) |*definition, name| {
        const is_on = !std.mem.startsWith(u8, name, "partitionwise");
        definition.* = of("enable_" ++ name, .boolean, if (is_on) "on" else "off");
    }
    break :blk list;
};

const rest = [_]Definition{
    of("constraint_exclusion", .{ .choice = &.{
        &.{"partition"},
        &.{ "on", "true", "yes", "1" },
        &.{ "off", "false", "no", "0" },
    } }, "partition"),
    of("cpu_index_tuple_cost", cost, "0.005"),
    of("cpu_operator_cost", cost, "0.0025"),
    of("cpu_tuple_cost", cost, "0.01"),
    of("cursor_tuple_fraction", part, "0.1"),
    of("default_statistics_target", .{ .integer = .{ .min = 1, .max = 10_000 } }, "100"),
    inBlocks("effective_cache_size", 1, std.math.maxInt(i32), "4GB"),
    of("effective_io_concurrency", count, "1"),
    of("from_collapse_limit", table_count, "8"),
    of("geqo", .boolean, "on"),
    of("geqo_effort", .{ .integer = .{ .min = 1, .max = 10 } }, "5"),
    of("geqo_generations", generation_count, "0"),
    of("geqo_pool_size", generation_count, "0"),
    of("geqo_seed", part, "0"),
    of("geqo_selection_bias", .{ .real = .{ .min = 1.5, .max = 2 } }, "2"),
    of("geqo_threshold", .{ .integer = .{ .min = 2, .max = std.math.maxInt(i32) } }, "12"),
    of("hash_mem_multiplier", .{ .real = .{ .min = 1, .max = 1000 } }, "2"),
    of("jit_above_cost", jit_cost, "100000"),
    of("jit_inline_above_cost", jit_cost, "500000"),
    of("jit_optimize_above_cost", jit_cost, "500000"),
    .{
        .name = "join_collapse_limit",
        .kind = table_count,
        .default = "8",
        .description = "With 1, the tables of FROM are joined in their order",
    },
    of("maintenance_io_concurrency", count, "10"),
    of("max_parallel_maintenance_workers", count, "2"),
    of("max_parallel_workers", count, "8"),
    of("max_parallel_workers_per_gather", count, "2"),
    inBlocks("min_parallel_index_scan_size", 0, 715_827_882, "512kB"),
    inBlocks("min_parallel_table_scan_size", 0, 715_827_882, "8MB"),
    of("parallel_leader_participation", .boolean, "on"),
    of("parallel_setup_cost", cost, "1000"),
    of("parallel_tuple_cost", cost, "0.1"),
    of("plan_cache_mode", .{ .choice = &.{
        &.{"auto"},
        &.{"force_generic_plan"},
        &.{"force_custom_plan"},
    } }, "auto"),
    of("random_page_cost", cost, "4"),
    of("recursive_worktable_factor", .{ .real = .{ .min = 0.001, .max = 1_000_000 } }, "10"),
    of("seq_page_cost", cost, "1"),
    inBlocks("temp_buffers", 100, 1_073_741_823, "8MB"),
};

fn of(name: []const u8, kind: Kind, default: []const u8) Definition {
    return .{ .name = name, .kind = kind, .default = default, .description = no_effect };
}

/// `min` and `max` are numbers of blocks.
fn inBlocks(name: []const u8, min: i64, max: i64, default: []const u8) Definition {
    var definition = of(name, .{ .kilobytes = .{ .min = 8 * min, .max = 8 * max } }, default);
    definition.is_in_blocks = true;
    return definition;
}
