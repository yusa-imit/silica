//! Which keywords can be names, as `pg_get_keywords()` of PostgreSQL has them. Most can be a name
//! everywhere. These here are about the places where a name can come, or something else.

const std = @import("std");

const TokenType = @import("tokenizer.zig").TokenType;

/// Behind a value in the list of SELECT, these need AS to be the name of the column.
pub const needs_as: std.EnumSet(TokenType) = .initMany(&.{
    // zig fmt: off
    .kw_array, .kw_as, .kw_create, .kw_except, .kw_filter, .kw_for, .kw_from, .kw_grant,
    .kw_group, .kw_having, .kw_intersect, .kw_into, .kw_limit, .kw_offset, .kw_on, .kw_order,
    .kw_over, .kw_returning, .kw_to, .kw_union, .kw_where, .kw_window, .kw_with, .kw_within,
    .kw_without,
    // zig fmt: on
});

/// Behind a table, these are not its name in the query. The last one is of Silica alone.
pub const goes_on: std.EnumSet(TokenType) = .initMany(&.{
    // zig fmt: off
    .kw_all, .kw_analyze, .kw_and, .kw_any, .kw_array, .kw_as, .kw_asc, .kw_case, .kw_cast,
    .kw_check, .kw_column, .kw_constraint, .kw_create, .kw_cross, .kw_default, .kw_desc,
    .kw_distinct, .kw_do, .kw_else, .kw_end, .kw_except, .kw_false, .kw_for, .kw_foreign,
    .kw_from, .kw_full, .kw_grant, .kw_group, .kw_having, .kw_ilike, .kw_in, .kw_inner,
    .kw_intersect, .kw_into, .kw_is, .kw_join, .kw_lateral, .kw_left, .kw_like, .kw_limit,
    .kw_natural, .kw_not, .kw_null, .kw_offset, .kw_on, .kw_or, .kw_order,
    .kw_outer, .kw_primary, .kw_references, .kw_returning, .kw_right, .kw_select, .kw_similar,
    .kw_table, .kw_tablesample, .kw_then, .kw_to, .kw_true, .kw_union, .kw_unique, .kw_using,
    .kw_when, .kw_where, .kw_window, .kw_with, .kw_match_recognize,
    // zig fmt: on
});
