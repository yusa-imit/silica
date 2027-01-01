//! Runs files of statements that have the answers of PostgreSQL behind each of them.
//! `tests/postgres/answers.py` writes the answers.

const std = @import("std");
const allocator = std.testing.allocator;

const ast = @import("ast.zig");
const Session = @import("answer_test.zig").Session;
const StatementIterator = @import("tokenizer.zig").StatementIterator;

const mark = "-->";

fn expectAnswers(comptime name: []const u8) !void {
    const text = @embedFile("testdata/" ++ name ++ ".sql");
    var session: Session = try .init(&.{});
    defer session.deinit();
    var output: std.Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    var wrong_count: usize = 0;
    var start: usize = 0;
    while (endOf(text[start..])) |length| {
        const statement = text[start..][0..length];
        const answers_start = start + length + 1;
        start = answers_start;
        while (std.mem.startsWith(u8, text[start..], mark)) {
            start = 1 + std.mem.findScalarPos(u8, text, start, '\n').?;
        }
        const wanted = text[answers_start..start];
        output.clearRetainingCapacity();
        try writeAnswer(&session, statement, &output.writer);
        if (std.mem.eql(u8, wanted, output.written())) continue;
        wrong_count += 1;
        const sql = std.mem.trimStart(u8, statement, "\n");
        std.debug.print("{s}\n{s}instead of\n{s}\n", .{ sql, output.written(), wanted });
    }
    try std.testing.expectEqual(0, wrong_count);
}

/// The length of the first statement with its semicolon, or null if there is none.
fn endOf(text: []const u8) ?usize {
    var statements: StatementIterator = .init(text);
    _ = statements.next() orelse return null;
    return statements.start;
}

fn writeAnswer(session: *Session, sql: []const u8, output: *std.Io.Writer) !void {
    const db = &session.db;
    const rows = session.linesOf(sql);
    for (db.notices.items.items) |*notice| {
        const parts = [_][]const u8{ notice.level.name(), ": ", notice.message };
        const text = try std.mem.concat(allocator, u8, &parts);
        defer allocator.free(text);
        try writeLines(text, output);
    }
    db.notices.clear();
    if (rows) |found| if (found) |text| {
        defer allocator.free(text);
        try writeLines(text, output);
    } else {} else |err| {
        const failure = db.failure(err);
        // Silica also says what it has expected there.
        const is_syntax = std.mem.startsWith(u8, failure.message, "syntax error at ");
        const end = if (is_syntax) std.mem.findLast(u8, failure.message, ": expected ") else null;
        const message = failure.message[0 .. end orelse failure.message.len];
        const text =
            try std.fmt.allocPrint(allocator, "ERROR {s}: {s}", .{ failure.sqlstate, message });
        defer allocator.free(text);
        try writeLines(text, output);
    }
}

fn writeLines(text: []const u8, output: *std.Io.Writer) !void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const blank = if (line.len > 0) " " else "";
        try output.print(mark ++ "{s}{s}\n", .{ blank, line });
    }
}

test "functions in PL/pgSQL" {
    try expectAnswers("plpgsql_function");
}

test "the statements of PL/pgSQL" {
    try expectAnswers("plpgsql_statement");
}

test "errors in PL/pgSQL" {
    try expectAnswers("plpgsql_error");
}

test "rows as values in PL/pgSQL" {
    try expectAnswers("plpgsql_record");
}

test "functions that triggers call" {
    try expectAnswers("trigger_function");
}

test "triggers that keep whole rows" {
    try expectAnswers("trigger_record");
}

test "conditions of triggers" {
    try expectAnswers("trigger_condition");
}

test "conditions of triggers read columns of all types" {
    try expectAnswers("trigger_condition_type");
}

test "functions and triggers that call themselves" {
    try expectAnswers("plpgsql_depth");
}

test "functions in SQL that change rows" {
    try expectAnswers("sql_function");
}

test "rows as values" {
    try expectAnswers("record");
}

test "the context of an error has the place in each function" {
    try expectAnswers("plpgsql_context");
}

test "functions and triggers of the reference" {
    try expectAnswers("routine");
}

test "the name of a table is a row of it" {
    try expectAnswers("whole_row");
}

test "rows of tables in all places" {
    try expectAnswers("whole_row_places");
}

test "whole rows with a name for two columns" {
    try expectAnswers("whole_row_twice");
}

test "functions in SQL that give rows" {
    try expectAnswers("set_function");
}

test "functions in PL/pgSQL that give rows" {
    try expectAnswers("plpgsql_set");
}

test "functions that give rows in all places" {
    try expectAnswers("set_function_places");
}

test "procedures" {
    try expectAnswers("procedure");
}

test "procedures that end the transaction" {
    try expectAnswers("procedure_commit");
}

test "comments on what is no relation" {
    try expectAnswers("comment");
}

test "sessions in other time zones than UTC" {
    try expectAnswers("time_zone");
}

test "the texts of the catalog and the time zone of a session" {
    try expectAnswers("time_zone_stored");
}

test "times without a zone beside those with one" {
    try expectAnswers("time_zone_compare");
}

test "settings in functions" {
    try expectAnswers("plpgsql_setting");
}

test "things in schemas" {
    try expectAnswers("schema_object");
}

test "the search path" {
    try expectAnswers("schema_path");
}

test "definitions that were made with another search path" {
    try expectAnswers("schema_body");
}

test "things that move into another schema" {
    try expectAnswers("schema_move");
}

test "functions and the search path" {
    try expectAnswers("schema_function");
}

test "functions in a DEFAULT" {
    try expectAnswers("default_function");
}

test "temporary tables" {
    try expectAnswers("temporary");
}

test "tables with the rows of a query" {
    try expectAnswers("table_as");
}

test "materialized views" {
    try expectAnswers("materialized_view");
}

test "what a view keeps" {
    try expectAnswers("view");
}

test "views follow new names" {
    try expectAnswers("view_rename");
}

test "the columns of views" {
    try expectAnswers("view_columns");
}

test "views follow new names in expressions" {
    try expectAnswers("view_expression");
}

test "views follow new names that clash" {
    try expectAnswers("view_clash");
}

test "changes through a view on a view" {
    try expectAnswers("view_on_view");
}

test "changes through a view with other tables beside it" {
    try expectAnswers("view_beside");
}

test "the columns and the rows of a view that a statement can change" {
    try expectAnswers("view_write");
}

test "defaults of the columns of a view" {
    try expectAnswers("view_default");
}

test "how something is stored" {
    try expectAnswers("storage_option");
}

test "constraints that take an index" {
    try expectAnswers("key_of_index");
}

test "keywords as names" {
    try expectAnswers("keyword_name");
}

test "queries without columns" {
    try expectAnswers("no_columns");
}

test "the statements that maintain tables" {
    try expectAnswers("maintenance");
}

test "the name of an enum or a domain is a cast where no function has it" {
    try expectAnswers("type_call");
}

test "what GRANT gives and REVOKE takes" {
    try expectAnswers("grant");
}

test "the privileges of new objects" {
    try expectAnswers("default_privilege");
}

test "the functions that tell about privileges" {
    try expectAnswers("privilege_function");
}

test "the views that tell about privileges" {
    try expectAnswers("grant_view");
}

test "how similar texts are, and indexes of trigrams" {
    try expectAnswers("trigram");
}

// These answers are from silica itself, because PostgreSQL comes without pgvector. They have been
// compared with those that the tests of pgvector 0.8.1 expect.
test "vectors" {
    try expectAnswers("vector");
}

test "indexes of vectors" {
    try expectAnswers("vector_index");
}

test "the operators and functions of hstore" {
    try expectAnswers("hstore");
}

test "tables, indexes, triggers and functions with hstore" {
    try expectAnswers("hstore_use");
}

test "aggregates that a user makes" {
    try expectAnswers("own_aggregate");
    try expectAnswers("own_aggregate_use");
}

test "functions with the names that MATCH_RECOGNIZE took for itself" {
    try expectAnswers("names_of_patterns");
}

test "the functions behind the operators" {
    try expectAnswers("operator_function");
}

test "the place of a row that is not there" {
    try expectAnswers("hypothetical_set");
}

test "functions for other arguments than the usual ones" {
    try expectAnswers("function_form");
}

test "the list of the built-in functions" {
    try expectAnswers("function_list");
}

test "the rows of a view as a type" {
    try expectAnswers("view_rows");
}

test "values that do not fit, and what the errors say" {
    try expectAnswers("values_that_do_not_fit");
}

test "addresses and networks" {
    try expectAnswers("network");
}

test "rows from JSON, and rows of functions in a SELECT list" {
    try expectAnswers("json_record");
}

test "OVERLAPS, lists of percentiles, and other functions" {
    try expectAnswers("more_functions");
}

test "roles" {
    try expectAnswers("role");
}

test "ALTER ROLE ... SET" {
    try expectAnswers("stored_setting");
}

test "CREATE FUNCTION ... SET" {
    try expectAnswers("function_setting");
}

test "the cases of letters beyond ASCII" {
    try expectAnswers("letters");
}

test "texts without case" {
    try expectAnswers("citext");
}

test "columns, domains and functions with texts without case" {
    try expectAnswers("citext_use");
}

test "the functions of texts without case" {
    try expectAnswers("citext_function");
}

test "texts without case in another schema" {
    try expectAnswers("citext_schema");
}

test "texts without their accents" {
    try expectAnswers("unaccent");
}

test "a column that others need" {
    try expectAnswers("drop_column");
}

test "a generated column that becomes a usual one" {
    try expectAnswers("drop_expression");
}

test "what IF EXISTS leaves out" {
    try expectAnswers("if_exists");
}

test "joins on values that are computed" {
    try expectAnswers("join_computed");
}

test "JSONPATH: its text, and mistakes in it" {
    try expectAnswers("json_path");
}

test "JSONPATH: what a path leads to" {
    try expectAnswers("json_path_query");
}

test "JSONPATH: columns, conditions, views and functions" {
    try expectAnswers("json_path_table");
}

test "deferrable keys" {
    try expectAnswers("deferrable_key");
}

test "statements that have a name" {
    try expectAnswers("named_statement");
}

test "statements that have a name: the types of their parameters" {
    try expectAnswers("named_statement_types");
}

test "times without an end" {
    try expectAnswers("infinity");
}

test "times without an end, in tables and views" {
    try expectAnswers("infinity_stored");
}

test "the units of extract, date_part and date_trunc" {
    try expectAnswers("time_unit");
}

test "the edges of a window and the windows that begin with another one" {
    try expectAnswers("window_frame");
}

test "columns with the names of objects" {
    try expectAnswers("object_column");
}

test "the hidden columns of a table" {
    try expectAnswers("hidden_column");
}

test "MERGE" {
    try expectAnswers("merge");
}

test "RETURNING of a MERGE" {
    try expectAnswers("merge_returning");
}

test "EXPLAIN of plans that are those of PostgreSQL" {
    try expectAnswers("explain");
}

test "parts of arrays, and arrays with more than one dimension" {
    try expectAnswers("array_part");
}

test "parts of a JSONB" {
    try expectAnswers("json_part");
}

test "the values of variables in PL/pgSQL" {
    try expectAnswers("plpgsql_value");
}

test "why a JSON function fails" {
    try expectAnswers("json_failure");
}

test "calls that no function takes" {
    try expectAnswers("call_failure");
}

test "functions in places where they cannot be" {
    try expectAnswers("call_place");
}

test "composite types" {
    try expectAnswers("composite");
}

test "changes of composite types" {
    try expectAnswers("composite_type");
}

test "composite types in the system catalogs" {
    try expectAnswers("composite_catalog");
}

test "composite types where a table is meant" {
    try expectAnswers("composite_relation");
}

test "rows of a composite type in queries" {
    try expectAnswers("composite_query");
}

test "unnest of rows with a composite type" {
    try expectAnswers("composite_unnest");
}

test "changes in a part of a value" {
    try expectAnswers("composite_part");
}

test "composite types in functions" {
    try expectAnswers("composite_function");
}

test "places for rows of a composite type" {
    try expectAnswers("composite_place");
}

test "columns of a composite type" {
    try expectAnswers("composite_column");
}

test "rows from the objects of a JSON" {
    try expectAnswers("json_populate");
}

test "the rows of a table as a type" {
    try expectAnswers("row_type");
}

test "whole rows in queries and functions" {
    try expectAnswers("row_type_use");
}

test "parameters that are a row of any type" {
    try expectAnswers("record_parameter");
}

test "calls with rows of a table" {
    try expectAnswers("row_type_call");
}

test "another name for a type and for what uses it" {
    try expectAnswers("row_type_change");
}

test "ALTER FUNCTION and ALTER PROCEDURE" {
    try expectAnswers("alter_function");
}

test "a join in parentheses with a name" {
    try expectAnswers("join_alias");
}

test "functions of a row in the way of a column" {
    try expectAnswers("row_call");
}

test "texts, ends and constructors of ranges" {
    try expectAnswers("range_value");
}

test "operators of ranges" {
    try expectAnswers("range_operator");
}

test "multiranges and the aggregates of ranges" {
    try expectAnswers("multirange");
}

test "columns, domains and functions with ranges" {
    try expectAnswers("range_column");
}

test "queries over ranges" {
    try expectAnswers("range_query");
}

test "arrays of ranges" {
    try expectAnswers("range_array");
}

test "ranges beside values of other types" {
    try expectAnswers("range_mismatch");
}

test "enums beside values of other types" {
    try expectAnswers("enum_mismatch");
}

test "ranges without an end, in other forms and in order" {
    try expectAnswers("range_text");
}

test "indexes over ranges" {
    try expectAnswers("range_index");
}

test "rows that exclude each other" {
    try expectAnswers("exclusion");
}

test "GIN indexes of several columns" {
    try expectAnswers("gin_columns");
}

test "window functions give the rows in their order" {
    try expectAnswers("window_order");
}

test "queries that are answered for many rows at once" {
    try expectAnswers("grouped_queries");
}

test "EXISTS with conditions on both rows" {
    try expectAnswers("exists_queries");
}

test "channels that a session listens to" {
    try expectAnswers("channel");
}

test "cursors, and changes of the row that one is on" {
    try expectAnswers("cursor");
}

test "cursors of functions" {
    try expectAnswers("plpgsql_cursor");
}

test "owners" {
    try expectAnswers("owner");
}

test "what a role without privileges is refused, and what privileges for columns allow" {
    try expectAnswers("access");
}

test "whose objects a role can change, and where it can make some" {
    try expectAnswers("access_object");
}

test "which roles a role can make, change, drop and hand on" {
    try expectAnswers("access_role");
}

test "a view, a function and a trigger, and whose privileges count in them" {
    try expectAnswers("access_view");
}

test "privileges of the owners of views on views" {
    try expectAnswers("access_nested_view");
}

test "privileges for the tables of a policy, of subqueries and of other statements" {
    try expectAnswers("access_query");
}

test "what a function gives has the type that a condition or an operator needs" {
    try expectAnswers("needed_types");
}

test "policies for some roles, ALTER POLICY and row_security" {
    try expectAnswers("policy_role");
}

test "policies and triggers follow a table and a column to another name" {
    try expectAnswers("rule_rename");
}

test "a policy has found the tables and functions in it" {
    try expectAnswers("policy_schema");
}

test "a table and a column that a policy or a trigger needs" {
    try expectAnswers("policy_need");
}

test "the roles that every database has" {
    try expectAnswers("predefined_role");
}

test "SECURITY DEFINER, and whose privileges the functions of a view and of an index have" {
    try expectAnswers("definer");
}

test "DEFAULT for a generated column, and values that it does not take" {
    try expectAnswers("generated_value");
}

test "a sequence read like a table, and what then needs it" {
    try expectAnswers("sequence_table");
}

test "the texts of definitions, when the path finds nothing" {
    try expectAnswers("empty_path");
}

test "what pg_depend and pg_rewrite say about what needs what" {
    try expectAnswers("dependency");
}

test "what ANALYZE finds out, in pg_stats and the views beside it" {
    try expectAnswers("statistics");
}

test "joins of sides with many and few rows" {
    try expectAnswers("join_side");
}

test "DISTINCT in the call of an aggregate" {
    try expectAnswers("aggregate_distinct");
}

test "INSERT writes the rows of a query in batches" {
    try expectAnswers("insert_batch");
}

test "conditions go into views, queries in FROM and WITH" {
    try expectAnswers("inner_query");
}

test "rows go to the partitions of RANGE, LIST and HASH" {
    try expectAnswers("partition");
}

test "queries of a table with partitions" {
    try expectAnswers("partition_read");
}

test "UPDATE, DELETE and MERGE of a table with partitions" {
    try expectAnswers("partition_change");
}

test "keys, checks, foreign keys and triggers of partitions" {
    try expectAnswers("partition_rule");
}

test "ONLY, cursors and views of a table with partitions" {
    try expectAnswers("partition_only");
}

test "ALTER TABLE of a table with partitions, and of one of them" {
    try expectAnswers("partition_alter");
}

test "ATTACH and DETACH PARTITION" {
    try expectAnswers("partition_attach");
}

test "statements for a table with all its partitions" {
    try expectAnswers("partition_drop");
}

test "what the system tables say about partitions" {
    try expectAnswers("partition_catalog");
}

test "the condition that the rows of a partition meet" {
    try expectAnswers("partition_condition");
}

test "partitions by the values of a function and of an enum" {
    try expectAnswers("partition_type");
}

test "partitions have the row triggers of their parents" {
    try expectAnswers("partition_trigger");
}

test "privileges and policies of partitions" {
    try expectAnswers("partition_access");
}

test "which one of several functions with a name a call means" {
    try expectAnswers("overload");
}

test "the types that choose one of several functions" {
    try expectAnswers("overload_type");
}

test "functions with the same name in FROM and in other functions" {
    try expectAnswers("overload_place");
}

test "functions with the same name in what belongs to a table" {
    try expectAnswers("overload_table");
}

test "CREATE, ALTER and DROP for one of several functions" {
    try expectAnswers("overload_change");
}

test "several functions with a name in statements and in PL/pgSQL" {
    try expectAnswers("overload_statement");
}

test "ALTER FUNCTION for one of several functions" {
    try expectAnswers("overload_alter");
}

test "what depends on one of several functions" {
    try expectAnswers("overload_catalog");
}

test "privileges and owners of functions with the same name" {
    try expectAnswers("overload_access");
}

test "NULLS NOT DISTINCT, and INCLUDE behind a key" {
    try expectAnswers("key_indexes");
}

test "foreign keys that cannot be" {
    try expectAnswers("foreign_key_error");
}

test "a view that reads its tables for whoever reads the view" {
    try expectAnswers("view_invoker");
}

test "documents from the parts of a JSON" {
    try expectAnswers("json_document");
}

test "JSON_OBJECT, JSON_ARRAY and their aggregates" {
    try expectAnswers("json_constructor");
}

test "numbers of other bases, with _ between digits, and NUMERIC with any scale" {
    try expectAnswers("number_literal");
}

test "functions that PostgreSQL has since version 15 or 16" {
    try expectAnswers("later_function");
}

test "ON DELETE SET NULL and SET DEFAULT for a part of the key" {
    try expectAnswers("foreign_key_clear");
}

test "numbers with more than 38 digits, NaN and infinity" {
    try expectAnswers("numeric_length");
}

test "tables with the rows that a statement has changed, for triggers" {
    try expectAnswers("transition");
    try expectAnswers("transition_change");
    try expectAnswers("transition_partition");
}

test "triggers that cannot have such tables" {
    try expectAnswers("transition_rule");
}

test "constraint triggers" {
    try expectAnswers("constraint_trigger");
    try expectAnswers("constraint_trigger_partition");
}

test "constraint triggers that wait for the end of the transaction" {
    try expectAnswers("constraint_trigger_wait");
}

test "triggers that do the work of a statement on a view" {
    try expectAnswers("instead_of");
    try expectAnswers("instead_of_query");
}

test "what INSTEAD OF triggers can be, and what the catalog has of them" {
    try expectAnswers("instead_of_rule");
}

test "a text and the patterns of a list" {
    try expectAnswers("pattern_list");
    try expectAnswers("pattern_index");
}

test "what is wrong with a pattern" {
    try expectAnswers("pattern_error");
}

test "the regular expression of a pattern of SIMILAR TO" {
    try expectAnswers("similar_escape");
}

test "the names of objects for a parameter, a variable and a trigger" {
    try expectAnswers("object_name_call");
}

test "the names of objects in RETURNING, in rows and in what WITH changes" {
    try expectAnswers("object_name_row");
}

test "the names of objects in the results of functions" {
    try expectAnswers("object_name_result");
}

test "the names of objects in PL/pgSQL and in cursors" {
    try expectAnswers("object_name_body");
}

test "the names of objects in JSON, texts, arrays and window functions" {
    try expectAnswers("object_name_place");
}

test "the names of objects in columns with a DEFAULT, a CHECK or another type" {
    try expectAnswers("object_name_column");
}

test "dates, times and intervals in all the ways to write them" {
    try expectAnswers("time_text");
}

test "DateStyle, IntervalStyle and bytea_output" {
    try expectAnswers("date_style");
}

test "intervals of a range of units" {
    try expectAnswers("interval_range");
}

test "functions and procedures with one output of a composite type" {
    try expectAnswers("composite_output");
}

test "templates of to_date, to_timestamp and to_char" {
    try expectAnswers("time_template");
}

test "foreign keys with MATCH FULL" {
    try expectAnswers("match_full");
}

test "the variance of numbers without an end" {
    try expectAnswers("variance_infinite");
}

test "variables of PL/pgSQL with the name of an outer one" {
    try expectAnswers("plpgsql_declare");
}

test "the modes of a transaction, and AND CHAIN" {
    try expectAnswers("transaction");
}

test "rows that go to another partition change once, and stay below the table of the statement" {
    try expectAnswers("partition_move");
}

test "HAVING and arrays with composite types and NULL, and rounding far from the point" {
    try expectAnswers("unusual_values");
}

test "whole numbers without room in their type" {
    try expectAnswers("integer_size");
}

test "functions that read the answer of EXPLAIN and SHOW, and EXPLAIN of functions" {
    try expectAnswers("plpgsql_explain");
}

test "the settings of the planner" {
    try expectAnswers("planner_setting");
}

test "GROUP BY with several lists of sets, joins with all ON behind them, and texts in lines" {
    try expectAnswers("query_syntax");
}

test "VARIADIC for a function of silica, format, and string_agg of a BYTEA" {
    try expectAnswers("spread_function");
}

test "FOREACH over rows with several variables, and REINDEX SCHEMA" {
    try expectAnswers("foreach");
}

test "statements that ended the process or kept memory" {
    try expectAnswers("wrong_statement");
}

test "statements that are no SQL" {
    try expectAnswers("syntax_error");
}

test "names of objects and rows inside of arrays" {
    try expectAnswers("names_inside");
}

test "values without a type in common" {
    try expectAnswers("type_mix");
}

test "a type of a single byte beside texts" {
    try expectAnswers("single_byte");
}

test "trigger functions that nobody has to write" {
    try expectAnswers("ready_trigger");
}

test "conditions with something in common on all sides of an OR" {
    try expectAnswers("or_common");
}

test "strings of bits" {
    try expectAnswers("bits");
}

test "the sum of a NUMERIC has room for more digits than the column" {
    try expectAnswers("numeric_sum");
}

test "a value beside ANY or ALL is compared with each row of a query as a whole" {
    try expectAnswers("quantified_arrays");
}

test "a new table from a query whose WITH changes tables" {
    try expectAnswers("with_change");
}

test "IN for a few rows, and the values that EXISTS wants" {
    try expectAnswers("probed_query");
}

test "a cast of a user changes values as in PostgreSQL" {
    try expectAnswers("own_cast");
}

test "a cast of a user with a function works wherever a value gets its type" {
    try expectAnswers("own_cast_use");
}

test "the query of an INSERT knows nothing of the cast of a user behind it" {
    try expectAnswers("own_cast_insert");
}

test "the addresses of network cards have the answers of PostgreSQL" {
    try expectAnswers("mac_address");
}

test "amounts of money have the answers of PostgreSQL" {
    try expectAnswers("money");
}

test "places in the log have the answers of PostgreSQL" {
    try expectAnswers("log_place");
}

test "points have the answers of PostgreSQL" {
    try expectAnswers("point");
}

test "SEARCH and CYCLE show the way to a row" {
    try expectAnswers("recursion_trail");
}
