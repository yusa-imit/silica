//! The functions and comparisons of arrays, checked against the answers of PostgreSQL 16.

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const expectCases = answer_test.expectCases;

test "rows are found by an array of another length and by one with NULL" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, tags TEXT[])",
        "INSERT INTO t VALUES (1, ARRAY['a','b']), (2, ARRAY['a']), (3, ARRAY['a',NULL]), " ++
            "(4, NULL), (5, '{}'), (6, ARRAY['a','b']), (7, ARRAY['a',NULL])",
    });
    defer session.deinit();

    const cases = [_]struct { []const u8, []const u8 }{
        .{ "tags = ARRAY['a','b']", "1;6" },
        .{ "tags <> ARRAY['a','b']", "2;3;5;7" },
        .{ "tags = '{a,NULL}'", "3;7" },
        .{ "tags < ARRAY['a','b']", "2;5" },
        .{ "tags IN (ARRAY['a'], ARRAY['a',NULL])", "2;3;7" },
        .{ "tags NOT IN (ARRAY['a'], ARRAY['a',NULL])", "1;5;6" },
        .{ "tags = (SELECT o.tags FROM t o WHERE o.id = 3)", "3;7" },
        .{ "EXISTS (SELECT 1 FROM t o WHERE o.tags = t.tags AND o.id < t.id)", "6;7" },
        .{ "tags @> ARRAY['a',NULL]", "" },
        .{ "tags @> '{b}'", "1;6" },
    };
    inline for (cases) |case| {
        try session.expect("SELECT id FROM t WHERE " ++ case[0] ++ " ORDER BY id", case[1]);
    }
    try session.expect("SELECT count(DISTINCT tags) FROM t", "4");
    try session.run("UPDATE t SET tags = array_append(tags, 'x') WHERE id IN (4, 5)");
    try session.expect("SELECT tags FROM t WHERE id IN (4, 5)", "{x};{x}");
    try session.expectError(error.AnalysisError, "UPDATE t SET tags = 5");
}

test "an array has one dimension, or none if it is empty" {
    try expectCases(&.{
        .{ "cardinality(ARRAY[1,2,3])", "3" },
        .{ "cardinality(CAST('{}' AS INTEGER[]))", "0" },
        .{ "cardinality(NULL)", "NULL" },
        .{ "array_length(ARRAY[1,2,3], 1)", "3" },
        .{ "array_length(ARRAY[1,2,3], 2)", "NULL" },
        .{ "array_length(ARRAY[1,2,3], 0)", "NULL" },
        .{ "array_length(ARRAY[1,2,3], NULL)", "NULL" },
        .{ "array_length(CAST('{}' AS INTEGER[]), 1)", "NULL" },
        .{ "array_upper(ARRAY[1,2,3], 1)", "3" },
        .{ "array_upper(ARRAY[1,2,3], 2)", "NULL" },
        .{ "array_lower(ARRAY[1,2,3], 1)", "1" },
        .{ "array_lower(CAST('{}' AS INTEGER[]), 1)", "NULL" },
        .{ "array_ndims(ARRAY[1,2,3])", "1" },
        .{ "array_ndims(CAST('{}' AS INTEGER[]))", "NULL" },
        .{ "array_dims(ARRAY[1,2,3])", "[1:3]" },
        .{ "array_dims(CAST('{}' AS INTEGER[]))", "NULL" },
        .{ "array_length(5, 1)", error.TypeError },
    });
}

test "new arrays have elements of one type" {
    try expectCases(&.{
        .{ "array_append(ARRAY[1,2], 3)", "{1,2,3}" },
        .{ "array_append(ARRAY[1,2], '3')", "{1,2,3}" },
        .{ "array_append(ARRAY[1,2], 'a')", error.InvalidValue },
        .{ "array_append(ARRAY[1,2], true)", error.TypeError },
        .{ "array_append(ARRAY[1,2], 1.5)", "{1,2,1.5}" },
        .{ "array_append(ARRAY[1,2], NULL)", "{1,2,NULL}" },
        .{ "array_append(ARRAY['a'], 'b')", "{a,b}" },
        .{ "array_append(ARRAY['a'], 5)", error.TypeError },
        .{ "array_append(CAST(NULL AS INTEGER[]), 1)", "{1}" },
        .{ "array_append(CAST('{}' AS INTEGER[]), 1)", "{1}" },
        .{ "array_append(ARRAY[1,2], ARRAY[3])", error.InvalidValue },
        .{ "array_prepend(0, ARRAY[1,2])", "{0,1,2}" },
        .{ "array_prepend('0', ARRAY[1,2])", "{0,1,2}" },
        .{ "array_prepend('a', ARRAY[1,2])", error.InvalidValue },
        .{ "array_prepend(NULL, ARRAY[1,2])", "{NULL,1,2}" },
        .{ "array_prepend(1, CAST(NULL AS INTEGER[]))", "{1}" },
        .{ "array_cat(ARRAY[1,2], ARRAY[3,NULL])", "{1,2,3,NULL}" },
        .{ "array_cat(ARRAY[1,2], '{3,4}')", "{1,2,3,4}" },
        .{ "array_cat('{a,b}', ARRAY['1'])", "{a,b,1}" },
        .{ "array_cat(ARRAY[1,2], ARRAY['a'])", error.TypeError },
        .{ "array_cat(ARRAY[1,2], CAST(NULL AS INTEGER[]))", "{1,2}" },
        .{ "array_cat(CAST(NULL AS INTEGER[]), ARRAY[1,2])", "{1,2}" },
        .{ "array_cat(CAST(NULL AS INTEGER[]), CAST(NULL AS INTEGER[]))", "NULL" },
        .{ "array_fill(1, ARRAY[3])", "{1,1,1}" },
        .{ "array_fill(1, ARRAY[0])", "{}" },
        .{ "array_fill(1, ARRAY[-1])", error.ValueOutOfRange },
        .{ "array_fill(1, NULL)", error.InvalidArgument },
        .{ "array_fill(1, 3)", error.TypeError },
    });
}

test "elements are found, removed and replaced" {
    try expectCases(&.{
        .{ "array_position(ARRAY[3,1,NULL,1], 1)", "2" },
        .{ "array_position(ARRAY[3,1,NULL,1], '1')", "2" },
        .{ "array_position(ARRAY[3,1,NULL,1], 1, 3)", "4" },
        .{ "array_position(ARRAY[3,1,NULL,1], 1, 9)", "NULL" },
        .{ "array_position(ARRAY[3,1,NULL,1], 3, -5)", "1" },
        .{ "array_position(ARRAY[3,1,NULL,1], 1, NULL)", error.InvalidArgument },
        .{ "array_position(ARRAY[3,1,NULL,1], NULL)", "3" },
        .{ "array_position(ARRAY[3,1,NULL,1], 2)", "NULL" },
        .{ "array_position(ARRAY[3,1,NULL,1], 'a')", error.InvalidValue },
        .{ "array_position(ARRAY[3,1,NULL,1], true)", error.TypeError },
        .{ "array_position(CAST('{}' AS INTEGER[]), 1, 2)", "NULL" },
        .{ "array_position(CAST(NULL AS INTEGER[]), 1)", "NULL" },
        .{ "array_positions(ARRAY[3,1,NULL,1], 1)", "{2,4}" },
        .{ "array_positions(ARRAY[3,1,NULL,1], 2)", "{}" },
        .{ "array_positions(ARRAY['a','b'], 'b')", "{2}" },
        .{ "array_remove(ARRAY[3,1,NULL,1], 1)", "{3,NULL}" },
        .{ "array_remove(ARRAY[3,1,NULL,1], '1')", "{3,NULL}" },
        .{ "array_remove(ARRAY[3,1,NULL,1], NULL)", "{3,1,1}" },
        .{ "array_remove(ARRAY[3,1,NULL,1], 2.5)", "{3,1,NULL,1}" },
        .{ "array_remove(ARRAY[3,1,NULL,1], 'a')", error.InvalidValue },
        .{ "array_replace(ARRAY[3,1,NULL,1], 1, 9)", "{3,9,NULL,9}" },
        .{ "array_replace(ARRAY[3,1,NULL,1], NULL, '0')", "{3,1,0,1}" },
        .{ "array_replace(ARRAY[3,1,NULL,1], 1, NULL)", "{3,NULL,NULL,NULL}" },
        .{ "array_replace(ARRAY[3,1,NULL,1], 1, 1.5)", "{3,1.5,NULL,1.5}" },
        .{ "array_replace(CAST(NULL AS INTEGER[]), 1, 2)", "NULL" },
    });
}

test "arrays are compared element by element" {
    try expectCases(&.{
        .{ "ARRAY[1,2] = ARRAY[1,2]", "t" },
        .{ "ARRAY[1,2] = ARRAY[1,2,3]", "f" },
        .{ "ARRAY[1,2] <> ARRAY[1,2,3]", "t" },
        .{ "ARRAY[1,2] < ARRAY[1,2,3]", "t" },
        .{ "ARRAY[1,3] < ARRAY[1,2,3]", "f" },
        .{ "ARRAY[1,2] >= ARRAY[1,2]", "t" },
        .{ "ARRAY[1,NULL] = ARRAY[1,NULL]", "t" },
        .{ "ARRAY[1,NULL] > ARRAY[1,2]", "t" },
        .{ "ARRAY[1,NULL] <> ARRAY[2,NULL]", "t" },
        .{ "ARRAY[1,2] = CAST(NULL AS INTEGER[])", "NULL" },
        .{ "ARRAY[1,2] = '{1,2}'", "t" },
        .{ "ARRAY[1,2] = ARRAY['a','b']", error.TypeError },
        .{ "(1, NULL) = (1, NULL)", "NULL" },
        .{ "ARRAY[1,2,NULL] @> ARRAY[2]", "t" },
        .{ "ARRAY[1,2,NULL] @> ARRAY[2,NULL]", "f" },
        .{ "ARRAY[1,2,NULL] @> '{1,2}'", "t" },
        .{ "ARRAY[1,2] @> CAST('{}' AS INTEGER[])", "t" },
        .{ "ARRAY[2] <@ ARRAY[1,2,NULL]", "t" },
        .{ "ARRAY[1,2] @> ARRAY['a']", error.TypeError },
    });
}

test "a subscript is a number, and only an array has one" {
    try expectCases(&.{
        .{ "(ARRAY[10,20,30])[2]", "20" },
        .{ "(ARRAY[10,20,30])['2']", "20" },
        .{ "(ARRAY[10,20,30])[1.5]", "20" },
        .{ "(ARRAY[10,20,30])[0]", "NULL" },
        .{ "(ARRAY[10,20,30])[4]", "NULL" },
        .{ "(ARRAY[10,20,30])[NULL]", "NULL" },
        .{ "(CAST(NULL AS INTEGER[]))[1]", "NULL" },
        .{ "(ARRAY[10,20,30])[1e300]", error.ValueOutOfRange },
        .{ "(ARRAY[10,20,30])[CAST('nan' AS REAL)]", error.ValueOutOfRange },
        .{ "(ARRAY[10,20,30])['a']", error.InvalidValue },
        .{ "(5)[1]", error.TypeError },
        .{ "('abc')[1]", error.TypeError },
    });
}

test "rows of different lengths are no rows to compare" {
    try expectCases(&.{
        .{ "(1, 2) = (1, 2, 3)", error.TypeError },
        .{ "(1, 2) < (1, 2, 3)", error.TypeError },
        .{ "(1, 2) IN ((1, 2, 3))", error.TypeError },
        .{ "(1, 2) = (1, 2)", "t" },
        .{ "(1, 2) < (1, 3)", "t" },
        .{ "(1, NULL) = (2, 3)", "f" },
        .{ "(NULL, 1) <> (2, 3)", "t" },
        .{ "(1, NULL) <> (1, 3)", "NULL" },
        .{ "(NULL, 1) < (2, 3)", "NULL" },
        .{ "(1, 1) = (1, CAST('a' AS TEXT))", error.AnalysisError },
    });
}

test "|| takes a NULL for an element or for an array, by its type" {
    try expectCases(&.{
        .{ "ARRAY[1,2] || CAST(NULL AS INTEGER)", "{1,2,NULL}" },
        .{ "CAST(NULL AS INTEGER) || ARRAY[1,2]", "{NULL,1,2}" },
        .{ "ARRAY[1,2] || CAST(NULL AS INTEGER[])", "{1,2}" },
        .{ "CAST(NULL AS INTEGER[]) || ARRAY[1,2]", "{1,2}" },
        .{ "CAST(NULL AS INTEGER[]) || 3", "{3}" },
        .{ "3 || CAST(NULL AS INTEGER[])", "{3}" },
        .{ "CAST(NULL AS INTEGER[]) || CAST(NULL AS INTEGER)", "{NULL}" },
        .{ "CAST(NULL AS INTEGER[]) || CAST(NULL AS INTEGER[])", "NULL" },
        .{ "ARRAY[1,2] || NULL", "{1,2}" },
        .{ "NULL || ARRAY[1,2]", "{1,2}" },
        .{ "ARRAY['a'] || CAST(NULL AS TEXT)", "{a,NULL}" },
        .{ "CAST('b' AS TEXT) || ARRAY['a']", "{b,a}" },
        .{ "CAST(NULL AS TEXT[]) || CAST('x' AS TEXT)", "{x}" },
        .{ "ARRAY[1,2] || 2.5", "{1,2,2.5}" },
        .{ "ARRAY[1,2] || '{3,4}'", "{1,2,3,4}" },
        .{ "ARRAY[1,2] || CAST('a' AS TEXT)", error.AnalysisError },
        .{ "ARRAY[1,2] || CAST(NULL AS TEXT)", error.AnalysisError },
        .{ "ARRAY[1] || CAST(NULL AS INTEGER) || 2", "{1,NULL,2}" },
    });

    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a INTEGER[], n INTEGER, b INTEGER[])",
        "INSERT INTO t VALUES (1, ARRAY[1], 2, ARRAY[3]), (2, ARRAY[1], NULL, NULL)",
        "INSERT INTO t VALUES (3, NULL, 2, ARRAY[3]), (4, NULL, NULL, NULL)",
        "CREATE VIEW v AS SELECT id, a || n AS c FROM t",
    });
    defer session.deinit();
    try session.expect(
        "SELECT a || n, n || a, a || b FROM t ORDER BY id",
        "{1,2}|{2,1}|{1,3};{1,NULL}|{NULL,1}|{1};{2}|{2}|{3};{NULL}|{NULL}|NULL",
    );
    try session.expect("SELECT c FROM v ORDER BY id", "{1,2};{1,NULL};{2};{NULL}");
    try session.expect("SELECT id FROM t WHERE a || n = ARRAY[1, NULL]", "2");
    try session.run("UPDATE t SET a = a || n");
    try session.expect("SELECT a FROM t ORDER BY id", "{1,2};{1,NULL};{2};{NULL}");
}

test "trim_array drops the end" {
    try expectCases(&.{
        .{ "trim_array(ARRAY[1, 2, 3], 1)", "{1,2}" },
        .{ "trim_array(ARRAY[1, 2, 3], 3)", "{}" },
        .{ "trim_array(ARRAY[1, NULL], 0)", "{1,NULL}" },
        .{ "trim_array(NULL::INTEGER[], 1)", "NULL" },
    });
}
