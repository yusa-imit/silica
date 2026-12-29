//! JSON and JSONB, checked against the answers of PostgreSQL 16.

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const expectCases = answer_test.expectCases;

test "a value that is no JSON is refused" {
    try expectCases(&.{
        .{ "CAST('\"\\ud83d\"' AS JSONB)", error.InvalidValue },
        .{ "CAST('\"\\u0000\"' AS JSONB)", error.InvalidValue },
        .{ "CAST('' AS JSONB)", error.InvalidValue },
        .{ "CAST('abc' AS JSONB)", error.InvalidValue },
        .{ "CAST('{a:1}' AS JSONB)", error.InvalidValue },
        .{ "CAST('[1,]' AS JSONB)", error.InvalidValue },
        .{ "CAST('[1 2]' AS JSONB)", error.InvalidValue },
        .{ "CAST('{\"a\":1,}' AS JSONB)", error.InvalidValue },
        .{ "CAST('{\"a\"}' AS JSONB)", error.InvalidValue },
        .{ "CAST('01' AS JSONB)", error.InvalidValue },
        .{ "CAST('+1' AS JSONB)", error.InvalidValue },
        .{ "CAST('.5' AS JSONB)", error.InvalidValue },
        .{ "CAST('1.' AS JSONB)", error.InvalidValue },
        .{ "CAST('NaN' AS JSONB)", error.InvalidValue },
        .{ "CAST('\"\\x\"' AS JSONB)", error.InvalidValue },
        .{ "CAST('\"a' AS JSONB)", error.InvalidValue },
        .{ "CAST('1 2' AS JSONB)", error.InvalidValue },
        .{ "CAST('nul' AS JSONB)", error.InvalidValue },
        .{ "CAST('True' AS JSONB)", error.InvalidValue },
        .{ "CAST('[1]]' AS JSON)", error.InvalidValue },
        .{ "CAST(CAST('\"1\"' AS JSONB) AS INTEGER)", error.InvalidValue },
        .{ "CAST(CAST('null' AS JSONB) AS INTEGER)", error.InvalidValue },
        .{ "CAST(CAST('[1]' AS JSONB) AS INTEGER)", error.InvalidValue },
        .{ "CAST(CAST('1' AS JSON) AS INTEGER)", error.TypeError },
        .{ "CAST('1e131072' AS JSONB)", error.ValueOutOfRange },
        .{ "CAST('1e-16384' AS JSONB)", error.ValueOutOfRange },
        .{ "CAST('1e' AS JSONB)", error.InvalidValue },
        .{ "CAST('-' AS JSONB)", error.InvalidValue },
        .{ "CAST(CAST('12345678901234567890' AS JSONB) AS INTEGER)", error.ValueOutOfRange },
        .{ "CAST(CAST('1.5' AS JSONB) AS BOOLEAN)", error.InvalidValue },
        .{ "CAST(CAST('true' AS JSONB) AS INTEGER)", error.InvalidValue },
        .{ "CAST(CAST('1e400' AS JSONB) AS REAL)", error.ValueOutOfRange },
        .{ "CAST(CAST('{\"a\":1}' AS JSONB) AS INTEGER)", error.InvalidValue },
        .{ "length(CAST('{\"a\":1}' AS JSONB))", error.TypeError },
        .{ "upper(CAST('{\"a\":1}' AS JSONB))", error.TypeError },
        .{ "CAST('{\"a\":1}' AS JSONB) LIKE '%a%'", error.AnalysisError },
        .{ "CAST('5' AS JSONB) + 1", error.TypeError },
    });
}

test "a JSON keeps its text and a JSONB its value" {
    try expectCases(&.{
        .{ "CAST('{\"a\": 1}' AS JSONB)", "{\"a\": 1}" },
        .{ "CAST(' { \"b\" : 1 , \"a\" : [ 1 , 2 ] } ' AS JSONB)", "{\"a\": [1, 2], \"b\": 1}" },
        .{ "CAST('{\"b\":1,\"a\":2,\"b\":3}' AS JSONB)", "{\"a\": 2, \"b\": 3}" },
        .{ "CAST('{\"b\":1,\"a\":2,\"b\":3}' AS JSON)", "{\"b\":1,\"a\":2,\"b\":3}" },
        .{
            "CAST(' { \"b\" : 1 , \"a\" : [ 1 , 2 ] } ' AS JSON)",
            " { \"b\" : 1 , \"a\" : [ 1 , 2 ] } ",
        },
        .{ "CAST('{\"aa\":1,\"b\":2,\"c\":3}' AS JSONB)", "{\"b\": 2, \"c\": 3, \"aa\": 1}" },
        .{
            "CAST('{\"가\":1,\"b\":2,\"나다\":3}' AS JSONB)",
            "{\"b\": 2, \"가\": 1, \"나다\": 3}",
        },
        .{ "CAST('1.0' AS JSONB)", "1.0" },
        .{ "CAST('1.50' AS JSONB)", "1.50" },
        .{ "CAST('1e3' AS JSONB)", "1000" },
        .{ "CAST('1.5e-3' AS JSONB)", "0.0015" },
        .{
            "CAST('1E400' AS JSONB)",
            "10000000000000000000000000000000000000000000000000000000000000000000000" ++
                "00000000000000000000000000000000000000000000000000000000000000000000000" ++
                "00000000000000000000000000000000000000000000000000000000000000000000000" ++
                "00000000000000000000000000000000000000000000000000000000000000000000000" ++
                "00000000000000000000000000000000000000000000000000000000000000000000000" ++
                "0000000000000000000000000000000000000000000000",
        },
        .{ "CAST('-0' AS JSONB)", "0" },
        .{ "CAST('-0.0' AS JSONB)", "0.0" },
        .{ "CAST('12345678901234567890' AS JSONB)", "12345678901234567890" },
        .{
            "CAST('123456789012345678901234567890.123' AS JSONB)",
            "123456789012345678901234567890.123",
        },
        .{ "CAST('\"a\\u0041\\n\\t\\\"\\\\\\/\"' AS JSONB)", "\"aA\\n\\t\\\"\\\\/\"" },
        .{ "CAST('\"a\\u0041\\n\\t\\\"\\\\\\/\"' AS JSON)", "\"a\\u0041\\n\\t\\\"\\\\\\/\"" },
        .{ "CAST('\"\\u0001\\u001f\\u007f\"' AS JSONB)", "\"\\u0001\\u001f\x7f\"" },
        .{ "CAST('\"\\ud83d\\ude00\"' AS JSONB)", "\"😀\"" },
        .{ "CAST('\"\\u0000\"' AS JSON)", "\"\\u0000\"" },
        .{ "CAST('\"😀한글\"' AS JSONB)", "\"😀한글\"" },
        .{ "CAST('null' AS JSONB)", "null" },
        .{ "CAST('true' AS JSONB)", "true" },
        .{ "CAST('false' AS JSONB)", "false" },
        .{ "CAST('[]' AS JSONB)", "[]" },
        .{ "CAST('{}' AS JSONB)", "{}" },
        .{
            "CAST('[1,\"a\",null,true,{\"x\":[]}]' AS JSONB)",
            "[1, \"a\", null, true, {\"x\": []}]",
        },
        .{ "CAST('{\"a\":{\"b\":{\"c\":1}}}' AS JSONB)", "{\"a\": {\"b\": {\"c\": 1}}}" },
        .{ "CAST(CAST('{\"a\":  1}' AS JSON) AS JSONB)", "{\"a\": 1}" },
        .{ "CAST(CAST('{\"a\":  1}' AS JSONB) AS JSON)", "{\"a\": 1}" },
        .{ "CAST(CAST('{\"a\":  1}' AS JSONB) AS TEXT)", "{\"a\": 1}" },
        .{ "CAST(CAST('{\"a\":  1}' AS JSON) AS TEXT)", "{\"a\":  1}" },
        .{ "CAST(CAST('1' AS JSONB) AS INTEGER)", "1" },
        .{ "CAST(CAST('1.6' AS JSONB) AS INTEGER)", "2" },
        .{ "CAST(CAST('1.6' AS JSONB) AS NUMERIC)", "1.6" },
        .{ "CAST(CAST('1.6' AS JSONB) AS REAL)", "1.6" },
        .{ "CAST(CAST('true' AS JSONB) AS BOOLEAN)", "t" },
        .{ "CAST('{\"a\":\"\\u00e9\\u4e2d\"}' AS JSONB)", "{\"a\": \"é中\"}" },
        .{ "CAST('{\"\\u0061\":1,\"a\":2}' AS JSONB)", "{\"a\": 2}" },
        .{ "CAST('0e999999' AS JSONB)", "0" },
        .{ "CAST('0.00e1' AS JSONB)", "0.0" },
        .{ "CAST('0.001e5' AS JSONB)", "100" },
        .{ "CAST('12.5e1' AS JSONB)", "125" },
        .{ "CAST('12.5e-2' AS JSONB)", "0.125" },
        .{ "CAST('-12.5e-3' AS JSONB)", "-0.0125" },
        .{ "CAST('1.50e1' AS JSONB)", "15.0" },
        .{ "CAST('1E+2' AS JSONB)", "100" },
        .{ "CAST(CAST('\"5\"' AS JSONB) AS TEXT)", "\"5\"" },
        .{ "CAST('{\"a\":  1}' AS jsonb)", "{\"a\": 1}" },
        .{ "CAST('{\"a\":  1}' AS json)", "{\"a\":  1}" },
        .{ "length(CAST(CAST('{\"a\":  1}' AS JSONB) AS TEXT))", "8" },
        .{ "CAST(CAST('{\"a\":1}' AS JSONB) AS TEXT) LIKE '%a%'", "t" },
        .{ "upper(CAST(CAST('{\"a\":1}' AS JSONB) AS TEXT))", "{\"A\": 1}" },
        .{
            "ARRAY[CAST('{\"b\":1,\"a\":2}' AS JSONB), '1']",
            "{\"{\\\"a\\\": 2, \\\"b\\\": 1}\",1}",
        },
        .{ "CAST((CAST('5' AS JSONB)) AS INTEGER) + 1", "6" },
    });
}

test "two JSONB are equal if their values are" {
    try expectCases(&.{
        .{ "CAST('{\"a\": 1}' AS JSONB) = CAST('{\"a\":1}' AS JSONB)", "t" },
        .{ "CAST('{\"a\": 1, \"b\": 2}' AS JSONB) = CAST('{\"b\":2,\"a\":1}' AS JSONB)", "t" },
        .{ "CAST('{\"a\": 1}' AS JSONB) = CAST('{\"a\":1.0}' AS JSONB)", "t" },
        .{ "CAST('{\"a\": 1}' AS JSONB) = '{\"a\":2}'", "f" },
        .{ "CAST('1.0' AS JSONB) = CAST('1' AS JSONB)", "t" },
        .{ "CAST('[1,2]' AS JSONB) = CAST('[1, 2]' AS JSONB)", "t" },
        .{ "CAST('[1,2]' AS JSONB) = CAST('[2,1]' AS JSONB)", "f" },
        .{ "CAST('{\"a\": 1}' AS JSONB) <> CAST('{\"a\":1}' AS JSONB)", "f" },
        .{ "CAST('{\"a\": 1}' AS JSON) = CAST('{\"a\": 1}' AS JSON)", error.AnalysisError },
        .{ "CAST('null' AS JSONB) < CAST('\"a\"' AS JSONB)", "t" },
        .{ "CAST('\"a\"' AS JSONB) < CAST('1' AS JSONB)", "t" },
        .{ "CAST('\"z\"' AS JSONB) < CAST('1' AS JSONB)", "t" },
        .{ "CAST('1' AS JSONB) < CAST('false' AS JSONB)", "t" },
        .{ "CAST('false' AS JSONB) < CAST('true' AS JSONB)", "t" },
        .{ "CAST('true' AS JSONB) < CAST('[]' AS JSONB)", "f" },
        .{ "CAST('[]' AS JSONB) < CAST('null' AS JSONB)", "t" },
        .{ "CAST('[]' AS JSONB) < CAST('1' AS JSONB)", "t" },
        .{ "CAST('[1]' AS JSONB) < CAST('{}' AS JSONB)", "t" },
        .{ "CAST('[1]' AS JSONB) > CAST('1' AS JSONB)", "t" },
        .{ "CAST('[1]' AS JSONB) = CAST('1' AS JSONB)", "f" },
        .{ "CAST('[1,2]' AS JSONB) < CAST('[3]' AS JSONB)", "f" },
        .{ "CAST('[1,2]' AS JSONB) < CAST('[1,3]' AS JSONB)", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) < CAST('{\"b\":0}' AS JSONB)", "t" },
        .{ "CAST('{\"a\":2}' AS JSONB) < CAST('{\"a\":10}' AS JSONB)", "t" },
        .{ "CAST('{\"a\":1,\"b\":1}' AS JSONB) > CAST('{\"z\":1}' AS JSONB)", "t" },
        .{ "CAST('{\"b\":1}' AS JSONB) < CAST('{\"aa\":1}' AS JSONB)", "f" },
        .{ "CAST('2' AS JSONB) < CAST('10' AS JSONB)", "t" },
        .{ "CAST('\"a\"' AS JSONB) < CAST('\"B\"' AS JSONB)", "f" },
        .{ "CAST('\"a\"' AS JSONB) < CAST('\"ab\"' AS JSONB)", "t" },
        .{ "CAST('[[]]' AS JSONB) > CAST('[1]' AS JSONB)", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) IN ('{\"a\": 1}', '2')", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) BETWEEN '{}' AND '{\"b\":2}'", "t" },
        .{ "coalesce(CAST('{\"b\":1,\"a\":2}' AS JSONB), '1')", "{\"a\": 2, \"b\": 1}" },
        .{ "greatest(CAST('1' AS JSONB), CAST('2' AS JSONB))", "2" },
        .{ "least(CAST('[1]' AS JSONB), CAST('{}' AS JSONB))", "[1]" },
        .{ "CAST(CAST('1e131071' AS JSONB) AS TEXT) = 'x'", "f" },
        .{ "CAST(CAST('1e-16383' AS JSONB) AS TEXT) = 'x'", "f" },
        .{ "CAST('-1' AS JSONB) < CAST('-2' AS JSONB)", "f" },
        .{ "CAST('-1.5' AS JSONB) < CAST('-1.25' AS JSONB)", "t" },
        .{ "CAST('0.1' AS JSONB) < CAST('0.09' AS JSONB)", "f" },
        .{ "CAST('100' AS JSONB) > CAST('99.9' AS JSONB)", "t" },
        .{ "CAST('[1,2.50]' AS JSONB) = CAST('[1.0,2.5]' AS JSONB)", "t" },
        .{
            "CASE WHEN true THEN CAST('{\"b\":1,\"a\":2}' AS JSONB) ELSE '{}' END",
            "{\"a\": 2, \"b\": 1}",
        },
        .{ "CASE CAST('{\"a\":1}' AS JSONB) WHEN '{\"a\": 1.0}' THEN 'y' ELSE 'n' END", "y" },
        .{ "greatest(CAST('1' AS JSONB), '10', '9')", "10" },
        .{ "ARRAY[CAST('{\"a\":1}' AS JSONB)] = ARRAY[CAST('{\"a\": 1.0}' AS JSONB)]", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) = ANY(ARRAY[CAST('{\"a\": 1.0}' AS JSONB)])", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) IS DISTINCT FROM '{\"a\": 1.0}'", "f" },
        .{ "CAST('{\"a\":1}' AS JSONB) IS NOT DISTINCT FROM CAST('{\"a\": 1.0}' AS JSONB)", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) NOT IN ('{\"a\": 2}', '3')", "t" },
        .{ "(CAST('1' AS JSONB), 2) = (CAST('1.0' AS JSONB), 2)", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) IS NULL", "f" },
        .{ "nullif(CAST('{\"a\":1}' AS JSONB), CAST('{\"a\": 1.0}' AS JSONB))", "NULL" },
        .{ "nullif(CAST('{\"a\":1}' AS JSONB), '{\"a\": 1.0}')", "NULL" },
    });
}

test "the parts of a document" {
    try expectCases(&.{
        .{ "CAST('{\"a\":{\"b\":2}}' AS JSONB) -> 'a'", "{\"b\": 2}" },
        .{ "CAST('{\"a\":{\"b\":2}}' AS JSON) -> 'a'", "{\"b\":2}" },
        .{ "CAST('{\"a\":{\"b\":  2}}' AS JSON) -> 'a'", "{\"b\":  2}" },
        .{ "CAST('{\"a\":{\"b\":2}}' AS JSONB) -> 'x'", "NULL" },
        .{ "CAST('{\"a\":\"x\"}' AS JSONB) -> 'a'", "\"x\"" },
        .{ "CAST('{\"a\":\"x\"}' AS JSONB) ->> 'a'", "x" },
        .{ "CAST('{\"a\":null}' AS JSONB) -> 'a'", "null" },
        .{ "CAST('{\"a\":null}' AS JSONB) ->> 'a'", "NULL" },
        .{ "CAST('{\"a\":1.50}' AS JSONB) ->> 'a'", "1.50" },
        .{ "CAST('{\"a\":1e2}' AS JSON) ->> 'a'", "1e2" },
        .{ "CAST('{\"a\":[1, 2]}' AS JSONB) ->> 'a'", "[1, 2]" },
        .{ "CAST('{\"a\":[1, 2]}' AS JSON) ->> 'a'", "[1, 2]" },
        .{ "CAST('{\"a\":1,\"a\":2}' AS JSON) -> 'a'", "2" },
        .{ "CAST('[1,2,3]' AS JSONB) -> 0", "1" },
        .{ "CAST('[1,2,3]' AS JSONB) -> 2", "3" },
        .{ "CAST('[1,2,3]' AS JSONB) -> 3", "NULL" },
        .{ "CAST('[1,2,3]' AS JSONB) -> -1", "3" },
        .{ "CAST('[1,2,3]' AS JSONB) -> -3", "1" },
        .{ "CAST('[1,2,3]' AS JSONB) -> -4", "NULL" },
        .{ "CAST('[1,2,3]' AS JSON) -> -1", "3" },
        .{ "CAST('[1,2,3]' AS JSONB) -> '0'", "NULL" },
        .{ "CAST('[1,2,3]' AS JSONB) ->> 1", "2" },
        .{ "CAST('{\"0\":1}' AS JSONB) -> 0", "NULL" },
        .{ "CAST('{\"0\":1}' AS JSONB) -> '0'", "1" },
        .{ "CAST('5' AS JSONB) -> 'a'", "NULL" },
        .{ "CAST('5' AS JSONB) -> 0", "5" },
        .{ "CAST('\"abc\"' AS JSONB) -> 0", "\"abc\"" },
        .{ "CAST('{\"a\":1}' AS JSONB) -> NULL", "NULL" },
        .{ "CAST('{\"a\":{\"b\":{\"c\":3}}}' AS JSONB) -> 'a' -> 'b' ->> 'c'", "3" },
        .{ "CAST('{\"a\":{\"b\":[7,8]}}' AS JSONB) #> '{a,b,1}'", "8" },
        .{ "CAST('{\"a\":{\"b\":[7,8]}}' AS JSONB) #> '{a,b,-1}'", "8" },
        .{ "CAST('{\"a\":{\"b\":[7,8]}}' AS JSONB) #> '{a,b,x}'", "NULL" },
        .{ "CAST('{\"a\":{\"b\":[7,8]}}' AS JSONB) #> '{}'", "{\"a\": {\"b\": [7, 8]}}" },
        .{ "CAST('{\"a\":{\"b\":[7,8]}}' AS JSONB) #>> '{}'", "{\"a\": {\"b\": [7, 8]}}" },
        .{ "CAST('{\"a\":{\"b\":[\"x\",null]}}' AS JSONB) #>> '{a,b,0}'", "x" },
        .{ "CAST('{\"a\":{\"b\":[\"x\",null]}}' AS JSONB) #>> '{a,b,1}'", "NULL" },
        .{ "CAST('{\"a\":{\"b\":[\"x\",null]}}' AS JSONB) #> '{a,b,1}'", "null" },
        .{ "CAST('{\"a\":{\"b\":[\"x\",null]}}' AS JSON) #> '{a,b}'", "[\"x\",null]" },
        .{ "CAST('{\"a\":{\"b\":[\"x\",null]}}' AS JSONB) #> ARRAY['a','b']", "[\"x\", null]" },
        .{ "CAST('{\"a b\":{\"c,d\":1}}' AS JSONB) #> '{a b,\"c,d\"}'", "1" },
        .{ "CAST('{\"a\":1}' AS JSONB) #> '{a,b}'", "NULL" },
        .{ "CAST((CAST('{\"a\":2}' AS JSONB) ->> 'a') AS INTEGER) + 1", "3" },
        .{ "CAST('{\"a\":2}' AS JSONB) -> 'a' = '2'", "t" },
        .{ "CAST('{\"a\":2}' AS JSONB) -> 'a' = CAST('2' AS JSONB)", "t" },
        .{ "CAST('{\"a\":2}' AS JSONB) ->> 'a' = '2'", "t" },
        .{ "replace(CAST('{\"a\":\"x\\ny\\t\"}' AS JSON) ->> 'a', chr(10), '/')", "x/y\t" },
        .{ "CAST('{\"a\":\"\\u00e9\\u4e2d\"}' AS JSON) ->> 'a'", "é中" },
        .{ "CAST('\"\\u0000\"' AS JSON) #>> '{}'", error.InvalidValue },
        .{ "CAST('{\"\\u0061\":1}' AS JSON) -> 'a'", "1" },
        .{ "CAST('{\"a\":\"\"}' AS JSONB) ->> 'a'", "" },
        .{ "CAST('{\"\":1}' AS JSONB) -> ''", "1" },
    });
}

test "containment and keys" {
    try expectCases(&.{
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) @> '{\"a\":1}'", "t" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) @> '{\"a\":1.0}'", "t" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) @> '{\"a\":2}'", "f" },
        .{ "CAST('{\"a\":1}' AS JSONB) <@ CAST('{\"a\":1,\"b\":2}' AS JSONB)", "t" },
        .{ "CAST('[1,2,3]' AS JSONB) @> '[3,1]'", "t" },
        .{ "CAST('[1,2,3]' AS JSONB) @> '[1,1,1]'", "t" },
        .{ "CAST('[1,2,3]' AS JSONB) @> '1'", "t" },
        .{ "CAST('[1,2,3]' AS JSONB) @> '4'", "f" },
        .{ "CAST('[\"a\",\"b\"]' AS JSONB) @> '\"a\"'", "t" },
        .{ "CAST('\"a\"' AS JSONB) @> '[\"a\"]'", "f" },
        .{ "CAST('\"a\"' AS JSONB) @> '\"a\"'", "t" },
        .{ "CAST('{\"a\":[1,2]}' AS JSONB) @> '{\"a\":[2]}'", "t" },
        .{ "CAST('{\"a\":[1,2]}' AS JSONB) @> '{\"a\":2}'", "f" },
        .{ "CAST('{\"a\":{\"b\":1,\"c\":2}}' AS JSONB) @> '{\"a\":{\"c\":2}}'", "t" },
        .{ "CAST('[[1,2],3]' AS JSONB) @> '[[1]]'", "t" },
        .{ "CAST('[[1,2],3]' AS JSONB) @> '[1]'", "f" },
        .{ "CAST('[{\"a\":1,\"b\":2}]' AS JSONB) @> '[{\"a\":1}]'", "t" },
        .{ "CAST('{}' AS JSONB) @> '{}'", "t" },
        .{ "CAST('[]' AS JSONB) @> '{}'", "f" },
        .{ "CAST('{\"a\":1}' AS JSONB) @> '{}'", "t" },
        .{ "CAST('[1]' AS JSONB) @> '[]'", "t" },
        .{ "CAST('{\"a\":null}' AS JSONB) @> '{\"a\":null}'", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) @> NULL", "NULL" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) ? 'a'", "t" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) ? 'z'", "f" },
        .{ "CAST('[\"a\",\"b\"]' AS JSONB) ? 'b'", "t" },
        .{ "CAST('[1,2]' AS JSONB) ? '1'", "f" },
        .{ "CAST('\"a\"' AS JSONB) ? 'a'", "t" },
        .{ "CAST('1' AS JSONB) ? '1'", "f" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) ?| ARRAY['z','b']", "t" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) ?| ARRAY['z']", "f" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) ?& ARRAY['a','b']", "t" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) ?& ARRAY['a','z']", "f" },
        .{ "CAST('{\"a\":1}' AS JSONB) ?& '{}'", "t" },
        .{ "CAST('{\"a\":1}' AS JSONB) ?| '{}'", "f" },
        .{ "CAST('[1,2,3]' AS JSONB) @> '[1.0]'", "t" },
        .{ "CAST('{\"b\":1,\"a\":{\"d\":1,\"c\":2}}' AS JSONB) @> '{\"a\":{\"c\":2.0}}'", "t" },
        .{ "CAST('[[1,[2]],3]' AS JSONB) @> '[[[2]]]'", "t" },
        .{ "CAST('[]' AS JSONB) @> '1'", "f" },
        .{ "CAST('{\"a\":1}' AS JSONB) @> '1'", "f" },
        .{ "CAST('{\"a\":[]}' AS JSONB) @> '{\"a\":{}}'", "f" },
    });
}

test "JSONB with parts more or less" {
    try expectCases(&.{
        .{ "CAST('{\"a\":1}' AS JSONB) || '{\"b\":2}'", "{\"a\": 1, \"b\": 2}" },
        .{ "CAST('{\"a\":1}' AS JSONB) || CAST('{\"a\":2}' AS JSONB)", "{\"a\": 2}" },
        .{
            "CAST('{\"a\":{\"x\":1}}' AS JSONB) || CAST('{\"a\":{\"y\":2}}' AS JSONB)",
            "{\"a\": {\"y\": 2}}",
        },
        .{ "CAST('[1,2]' AS JSONB) || CAST('[3]' AS JSONB)", "[1, 2, 3]" },
        .{ "CAST('[1,2]' AS JSONB) || CAST('3' AS JSONB)", "[1, 2, 3]" },
        .{ "CAST('1' AS JSONB) || CAST('[2]' AS JSONB)", "[1, 2]" },
        .{ "CAST('1' AS JSONB) || CAST('2' AS JSONB)", "[1, 2]" },
        .{ "CAST('\"a\"' AS JSONB) || CAST('\"b\"' AS JSONB)", "[\"a\", \"b\"]" },
        .{ "CAST('{\"a\":1}' AS JSONB) || CAST('[2]' AS JSONB)", "[{\"a\": 1}, 2]" },
        .{ "CAST('[2]' AS JSONB) || CAST('{\"a\":1}' AS JSONB)", "[2, {\"a\": 1}]" },
        .{ "CAST('{\"a\":1}' AS JSONB) || CAST('3' AS JSONB)", "[{\"a\": 1}, 3]" },
        .{ "CAST('{\"a\":1}' AS JSONB) || NULL", "NULL" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) - 'a'", "{\"b\": 2}" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) - 'z'", "{\"a\": 1, \"b\": 2}" },
        .{ "CAST('[\"a\",\"b\",\"a\"]' AS JSONB) - 'a'", "[\"b\"]" },
        .{ "CAST('[1,2,3]' AS JSONB) - 0", "[2, 3]" },
        .{ "CAST('[1,2,3]' AS JSONB) - -1", "[1, 2]" },
        .{ "CAST('[1,2,3]' AS JSONB) - 5", "[1, 2, 3]" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) - 1", error.InvalidArgument },
        .{ "CAST('{\"a\":1,\"b\":2,\"c\":3}' AS JSONB) - ARRAY['a','c']", "{\"b\": 2}" },
        .{ "CAST('5' AS JSONB) - 'a'", error.InvalidArgument },
        .{ "CAST('{\"a\":{\"b\":1,\"c\":2}}' AS JSONB) #- '{a,b}'", "{\"a\": {\"c\": 2}}" },
        .{ "CAST('{\"a\":[1,2,3]}' AS JSONB) #- '{a,1}'", "{\"a\": [1, 3]}" },
        .{ "CAST('{\"a\":[1,2,3]}' AS JSONB) #- '{a,-1}'", "{\"a\": [1, 2]}" },
        .{ "CAST('{\"a\":[1,2,3]}' AS JSONB) #- '{a,9}'", "{\"a\": [1, 2, 3]}" },
        .{ "CAST('{\"a\":[1,2,3]}' AS JSONB) #- '{a,x}'", error.InvalidValue },
        .{ "CAST('{\"a\":1}' AS JSONB) #- '{a}'", "{}" },
        .{ "CAST('{\"a\":1}' AS JSONB) #- '{}'", "{\"a\": 1}" },
        .{ "CAST('{\"a\":1}' AS JSONB) #- '{z,y}'", "{\"a\": 1}" },
        .{ "CAST('5' AS JSONB) #- '{a}'", error.InvalidArgument },
        .{ "'x' || CAST(CAST('{\"a\":  1}' AS JSONB) AS TEXT)", "x{\"a\": 1}" },
        .{ "'x' || CAST('{\"a\":  1}' AS JSON)", "x{\"a\":  1}" },
        .{ "CAST('{\"a\":{\"b\":1}}' AS JSONB) - 'b'", "{\"a\": {\"b\": 1}}" },
        .{ "CAST('{\"a\":1}' AS JSONB) - CAST(NULL AS TEXT)", "NULL" },
        .{ "CAST('{\"a\":1,\"b\":2}' AS JSONB) - ARRAY['a',NULL]", "{\"b\": 2}" },
        .{ "CAST('[1,\"a\",[\"a\"]]' AS JSONB) - 'a'", "[1, [\"a\"]]" },
        .{ "CAST('{}' AS JSONB) || CAST('[]' AS JSONB)", "[{}]" },
        .{ "CAST('{}' AS JSONB) || CAST('{}' AS JSONB)", "{}" },
        .{ "CAST('[]' AS JSONB) || CAST('{}' AS JSONB)", "[{}]" },
        .{ "CAST('[]' AS JSONB) || CAST('1' AS JSONB)", "[1]" },
        .{ "CAST('1' AS JSONB) || CAST('{}' AS JSONB)", "[1, {}]" },
        .{ "CAST('null' AS JSONB) || CAST('null' AS JSONB)", "[null, null]" },
        .{ "CAST('{\"a\":1}' AS JSONB) || 'x'", error.InvalidValue },
        .{ "'x' || CAST('{\"a\":1}' AS JSONB)", error.InvalidValue },
        .{ "CAST('x' AS TEXT) || CAST('{\"a\":1}' AS JSONB)", "x{\"a\": 1}" },
        .{ "CAST('{\"a\":1}' AS JSON) || CAST('{\"a\":1}' AS JSON)", error.TypeError },
        .{ "CAST('{\"a\":1}' AS JSONB) || CAST('{\"a\":1}' AS JSON)", error.TypeError },
        .{ "CAST('{\"a\":1}' AS JSONB) || 1", error.TypeError },
        .{ "CAST('[1,[2,3],4]' AS JSONB) #- '{1,0}'", "[1, [3], 4]" },
        .{ "CAST('[1,[2,3],4]' AS JSONB) #- '{-1}'", "[1, [2, 3]]" },
        .{ "CAST('[1,[2,3],4]' AS JSONB) #- '{-9}'", "[1, [2, 3], 4]" },
        .{ "CAST('{\"a\":{}}' AS JSONB) #- '{a,b}'", "{\"a\": {}}" },
    });
}

test "jsonb_set and jsonb_insert" {
    try expectCases(&.{
        .{ "jsonb_set('{\"a\":1}', '{a}', '2')", "{\"a\": 2}" },
        .{ "jsonb_set('{\"a\":1}', '{b}', '2')", "{\"a\": 1, \"b\": 2}" },
        .{ "jsonb_set('{\"a\":1}', '{b}', '2', false)", "{\"a\": 1}" },
        .{ "jsonb_set('{\"a\":{\"b\":1}}', '{a,b}', '[1,2]')", "{\"a\": {\"b\": [1, 2]}}" },
        .{ "jsonb_set('{\"a\":[1,2,3]}', '{a,1}', '\"x\"')", "{\"a\": [1, \"x\", 3]}" },
        .{ "jsonb_set('{\"a\":[1,2,3]}', '{a,-1}', '\"x\"')", "{\"a\": [1, 2, \"x\"]}" },
        .{ "jsonb_set('{\"a\":[1,2,3]}', '{a,9}', '\"x\"')", "{\"a\": [1, 2, 3, \"x\"]}" },
        .{ "jsonb_set('{\"a\":[1,2,3]}', '{a,-9}', '\"x\"')", "{\"a\": [\"x\", 1, 2, 3]}" },
        .{ "jsonb_set('{\"a\":[1,2,3]}', '{a,x}', '\"x\"')", error.InvalidValue },
        .{ "jsonb_set('{\"a\":1}', '{x,y}', '2')", "{\"a\": 1}" },
        .{ "jsonb_set('{\"a\":1}', '{a,y}', '2')", "{\"a\": 1}" },
        .{ "jsonb_set('{\"a\":1}', '{}', '2')", "{\"a\": 1}" },
        .{ "jsonb_set('[]', '{0}', '2')", "[2]" },
        .{ "jsonb_set('5', '{0}', '2')", error.InvalidArgument },
        .{ "jsonb_set('{\"a\":1}', '{a}', NULL)", "NULL" },
        .{ "jsonb_insert('{\"a\":[0,1,2]}', '{a,1}', '\"new\"')", "{\"a\": [0, \"new\", 1, 2]}" },
        .{
            "jsonb_insert('{\"a\":[0,1,2]}', '{a,1}', '\"new\"', true)",
            "{\"a\": [0, 1, \"new\", 2]}",
        },
        .{ "jsonb_insert('{\"a\":[0,1,2]}', '{a,-1}', '\"new\"')", "{\"a\": [0, 1, \"new\", 2]}" },
        .{ "jsonb_insert('{\"a\":[0,1,2]}', '{a,9}', '\"new\"')", "{\"a\": [0, 1, 2, \"new\"]}" },
        .{ "jsonb_insert('{\"a\":1}', '{b}', '\"new\"')", "{\"a\": 1, \"b\": \"new\"}" },
        .{ "jsonb_insert('{\"a\":1}', '{a}', '\"new\"')", error.InvalidArgument },
        .{ "jsonb_set('{\"a\":[]}', '{a,5}', '1')", "{\"a\": [1]}" },
        .{ "jsonb_set('{\"a\":[]}', '{a,-5}', '1')", "{\"a\": [1]}" },
        .{ "jsonb_set('{\"a\":[]}', '{a,5}', '1', false)", "{\"a\": []}" },
        .{ "jsonb_set('{\"a\":[[1]]}', '{a,0,0}', '{\"z\":1}')", "{\"a\": [[{\"z\": 1}]]}" },
        .{ "jsonb_set('{\"a\":[[1]]}', '{a,1,0}', '2')", "{\"a\": [[1]]}" },
        .{
            "jsonb_set('{\"b\":1}', '{a}', '{\"z\":1, \"y\":2}')",
            "{\"a\": {\"y\": 2, \"z\": 1}, \"b\": 1}",
        },
        .{
            "jsonb_set(CAST('{\"b\":1}' AS JSONB), ARRAY['b','c'], CAST('3' AS JSONB))",
            "{\"b\": 1}",
        },
        .{
            "jsonb_set(CAST('{\"b\":1}' AS JSONB), ARRAY['a',NULL], CAST('3' AS JSONB))",
            "{\"b\": 1}",
        },
        .{
            "jsonb_set(CAST('{\"b\":1}' AS JSONB), CAST(ARRAY[NULL] AS TEXT[]), CAST('3' " ++
                "AS JSONB))",
            error.InvalidArgument,
        },
        .{ "jsonb_set(CAST('{\"b\":1}' AS JSONB), '{b}', CAST('x' AS TEXT))", error.TypeError },
        .{ "jsonb_set(CAST('{\"b\":1}' AS JSONB), '{b}', 5)", error.TypeError },
        .{ "jsonb_set(CAST('{\"b\":1}' AS JSONB), '{b}', 'x')", error.InvalidValue },
        .{ "jsonb_insert('{\"a\":[1]}', '{a,-5}', '0')", "{\"a\": [0, 1]}" },
        .{ "jsonb_insert('{\"a\":[1]}', '{a,-1}', '0', true)", "{\"a\": [1, 0]}" },
        .{ "jsonb_insert('[]', '{0}', '0')", "[0]" },
        .{ "jsonb_insert('{\"a\":{\"b\":1}}', '{a,c}', '2')", "{\"a\": {\"b\": 1, \"c\": 2}}" },
        .{ "jsonb_insert('{\"a\":1}', '{b,c}', '2')", "{\"a\": 1}" },
    });
}

test "the kind and the size of a document" {
    try expectCases(&.{
        .{
            "jsonb_strip_nulls('{\"a\":null,\"b\":[null,{\"c\":null}],\"d\":{\"e\":null}}')",
            "{\"b\": [null, {}], \"d\": {}}",
        },
        .{
            "json_strip_nulls('{\"a\":null, \"b\":[null,{\"c\":null}],\"d\":{\"e\":null}}')",
            "{\"b\":[null,{}],\"d\":{}}",
        },
        .{ "jsonb_typeof('{}')", "object" },
        .{ "jsonb_typeof('[]')", "array" },
        .{ "jsonb_typeof('1')", "number" },
        .{ "jsonb_typeof('\"a\"')", "string" },
        .{ "jsonb_typeof('true')", "boolean" },
        .{ "jsonb_typeof('null')", "null" },
        .{ "jsonb_typeof(NULL)", "NULL" },
        .{ "json_typeof(' [1] ')", "array" },
        .{ "json_typeof('null')", "null" },
        .{ "jsonb_array_length('[1,2,3]')", "3" },
        .{ "jsonb_array_length('[]')", "0" },
        .{ "jsonb_array_length('{\"a\":1}')", error.InvalidArgument },
        .{ "jsonb_array_length('5')", error.InvalidArgument },
        .{ "json_array_length('[1,[2,3]]')", "2" },
        .{ "jsonb_extract_path('{\"a\":{\"b\":[1,2]}}', 'a', 'b', '1')", "2" },
        .{ "jsonb_extract_path('{\"a\":{\"b\":[1,2]}}', 'a')", "{\"b\": [1, 2]}" },
        .{ "jsonb_extract_path('{\"a\":{\"b\":[1,2]}}', 'z')", "NULL" },
        .{ "jsonb_extract_path_text('{\"a\":{\"b\":\"x\"}}', 'a', 'b')", "x" },
        .{ "json_extract_path('{\"a\":{\"b\":[1, 2]}}', 'a', 'b')", "[1, 2]" },
        .{ "json_extract_path_text('{\"a\":{\"b\":[1, 2]}}', 'a', 'b')", "[1, 2]" },
        .{ "'{\"a\":1}' IS JSON", "t" },
        .{ "'abc' IS JSON", "f" },
        .{ "'[1]' IS JSON ARRAY", "t" },
        .{ "'{}' IS JSON OBJECT", "t" },
        .{ "'1' IS JSON SCALAR", "t" },
        .{ "NULL IS JSON", "NULL" },
        .{
            "replace(jsonb_pretty('{\"a\":[1,2],\"b\":{},\"c\":[],\"d\":{\"e\":null}}'), " ++
                "chr(10), '/')",
            "{/    \"a\": [/        1,/        2/    ],/    \"b\": {/    },/    \"c\": " ++
                "[/    ],/    \"d\": {/        \"e\": null/    }/}",
        },
        .{
            "replace(jsonb_pretty('[1,\"x:y,z\",{\"a b\":[[]]}]'), chr(10), '/')",
            "[/    1,/    \"x:y,z\",/    {/        \"a b\": [/            [/            " ++
                "]/        ]/    }/]",
        },
        .{ "jsonb_pretty('5')", "5" },
        .{ "json_array_length('5')", error.InvalidArgument },
        .{ "json_array_length('{}')", error.InvalidArgument },
        .{ "jsonb_extract_path_text('{\"a\":null}', 'a')", "NULL" },
        .{ "jsonb_extract_path('{\"a\":1}', NULL)", "NULL" },
        .{ "json_extract_path('{\"a\": {\"b\" : 1}}', 'a')", "{\"b\" : 1}" },
        .{ "json_typeof('')", error.InvalidValue },
        .{ "json_typeof('x')", error.InvalidValue },
        .{ "'{}' IS NOT JSON SCALAR", "t" },
    });
}

test "JSON from other values" {
    try expectCases(&.{
        .{ "to_jsonb(1)", "1" },
        .{ "to_jsonb(1.50)", "1.50" },
        .{ "to_jsonb(CAST(1.5 AS REAL))", "1.5" },
        .{ "to_jsonb(CAST('NaN' AS REAL))", "\"NaN\"" },
        .{ "to_jsonb(CAST('123' AS TEXT))", "\"123\"" },
        .{ "to_jsonb(CAST('{\"a\":1}' AS TEXT))", "\"{\\\"a\\\":1}\"" },
        .{ "to_jsonb(CAST('a\"b' AS TEXT))", "\"a\\\"b\"" },
        .{ "to_jsonb(true)", "true" },
        .{ "to_jsonb(CAST(NULL AS INTEGER))", "NULL" },
        .{ "to_jsonb(ARRAY[1,2,NULL])", "[1, 2, null]" },
        .{ "to_jsonb(ARRAY['a','1'])", "[\"a\", \"1\"]" },
        .{ "to_jsonb(CAST('{\"b\": 1,\"a\":2}' AS JSON))", "{\"a\": 2, \"b\": 1}" },
        .{ "to_jsonb(CAST('{\"b\": 1,\"a\":2}' AS JSONB))", "{\"a\": 2, \"b\": 1}" },
        .{ "to_json(CAST('{\"b\": 1,\"a\":2}' AS JSON))", "{\"b\": 1,\"a\":2}" },
        .{ "to_json(CAST('123' AS TEXT))", "\"123\"" },
        .{ "to_json(ARRAY[1,2])", "[1,2]" },
        .{ "to_json(CAST('a/b' AS TEXT))", "\"a/b\"" },
        .{ "json_build_object('a', 1, 'b', 'x')", "{\"a\" : 1, \"b\" : \"x\"}" },
        .{ "json_build_object('a', CAST('1' AS TEXT))", "{\"a\" : \"1\"}" },
        .{ "jsonb_build_object('b', 1, 'a', 'x', 'b', 2)", "{\"a\": \"x\", \"b\": 2}" },
        .{
            "json_build_object('a', NULL, 'b', true, 'c', 1.50)",
            "{\"a\" : null, \"b\" : true, \"c\" : 1.50}",
        },
        .{
            "json_build_object('a', CAST('[1,2]' AS JSON), 'b', CAST('[1, 2]' AS JSONB))",
            "{\"a\" : [1,2], \"b\" : [1, 2]}",
        },
        .{ "json_build_object(1, 2)", "{\"1\" : 2}" },
        .{ "json_build_object('a')", error.InvalidArgument },
        .{ "json_build_object(NULL, 2)", error.InvalidArgument },
        .{ "json_build_object()", "{}" },
        .{ "jsonb_build_object()", "{}" },
        .{
            "json_build_array(1, 'a', NULL, true, CAST('[1]' AS JSON))",
            "[1, \"a\", null, true, [1]]",
        },
        .{
            "jsonb_build_array(1, '1', NULL, 2.50, CAST('[1]' AS JSONB))",
            "[1, \"1\", null, 2.50, [1]]",
        },
        .{ "json_build_array()", "[]" },
        .{ "json_object('{a,1,b,2}')", "{\"a\" : \"1\", \"b\" : \"2\"}" },
        .{ "json_object('{a,b}', '{1,2}')", "{\"a\" : \"1\", \"b\" : \"2\"}" },
        .{ "json_object('{a,b,c}')", error.InvalidArgument },
        .{ "jsonb_object('{b,1,a,2}')", "{\"a\": \"2\", \"b\": \"1\"}" },
        .{ "json_object(ARRAY['a','b'], ARRAY['1',NULL])", "{\"a\" : \"1\", \"b\" : null}" },
        .{ "json_object('{}')", "{}" },
        .{ "to_jsonb(CAST('2024-01-02' AS DATE))", "\"2024-01-02\"" },
        .{ "to_jsonb(CAST('2024-01-02 03:04:05' AS TIMESTAMP))", "\"2024-01-02T03:04:05\"" },
        .{ "jsonb_object_keys('[1]')", error.InvalidArgument },
        .{ "to_json(1.50)", "1.50" },
        .{ "to_json(CAST(NULL AS TEXT))", "NULL" },
        .{ "to_json(CAST('NaN' AS REAL))", "\"NaN\"" },
        .{ "to_json(CAST('Infinity' AS REAL))", "\"Infinity\"" },
        .{ "to_json(CAST(0.1 AS REAL))", "0.1" },
        .{ "to_json(chr(1) || chr(127) || chr(8) || chr(9))", "\"\\u0001\x7f\\b\\t\"" },
        .{ "to_jsonb(chr(1) || chr(127) || chr(8) || chr(9))", "\"\\u0001\x7f\\b\\t\"" },
        .{ "to_jsonb(CAST(ARRAY[] AS INTEGER[]))", "[]" },
        .{ "to_json(ARRAY[CAST('{\"a\":1}' AS JSONB)])", "[{\"a\": 1}]" },
        .{
            "json_build_object('a', CAST('{\"b\":  1}' AS JSON), 'c', NULL)",
            "{\"a\" : {\"b\":  1}, \"c\" : null}",
        },
        .{
            "jsonb_build_object('a', CAST('{\"b\":  1}' AS JSON), 'c', ARRAY['x','y'])",
            "{\"a\": {\"b\": 1}, \"c\": [\"x\", \"y\"]}",
        },
        .{ "jsonb_build_object(1, 2, true, 3, 1.5, 4)", "{\"1\": 2, \"1.5\": 4, \"true\": 3}" },
        .{ "json_build_object('a\"b', 'c\\d')", "{\"a\\\"b\" : \"c\\\\d\"}" },
        .{ "json_build_object(ARRAY[1], 2)", error.InvalidArgument },
        .{ "json_build_object(CAST('{}' AS JSON), 2)", error.InvalidArgument },
        .{
            "json_build_array(CAST('{\"b\":  1}' AS JSON), ARRAY[1,2], 1.50, CAST('x' AS TEXT))",
            "[{\"b\":  1}, [1,2], 1.50, \"x\"]",
        },
        .{ "json_build_array(NULL)", "[null]" },
        .{ "json_object('{a,1,b}')", error.InvalidArgument },
        .{ "json_object('{{a,1,2},{b,3,4}}')", error.InvalidArgument },
        .{ "json_object('{a,b}', '{1}')", error.InvalidArgument },
        .{ "json_object('{NULL,b}')", error.InvalidArgument },
        .{ "json_object('{a,NULL}')", "{\"a\" : null}" },
        .{ "json_object('{a,b,a,c}')", "{\"a\" : \"b\", \"a\" : \"c\"}" },
        .{ "jsonb_object('{a,b,a,c}')", "{\"a\": \"c\"}" },
        .{ "json_object('{}', '{}')", "{}" },
        .{ "json_object('{a,b}', NULL)", "NULL" },
        .{ "json_object('{\"a b\",\"c\\\"d\"}')", "{\"a b\" : \"c\\\"d\"}" },
    });
}

test "a table finds, sorts and groups JSONB by its value" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, b JSONB, j JSON)",
        \\INSERT INTO t VALUES
        \\ (1, '{"a":1,"b":2}', '{"a":1}'), (2, '{ "b" : 2.0, "a" : 1 }', '{"a": 1}'),
        \\ (3, '[1, 2]', '[1]'), (4, '10', '10'), (5, '9', '9'), (6, '9.00', '9'),
        \\ (7, 'null', 'null'), (8, NULL, NULL), (9, '"9"', '"9"')
        ,
    });
    defer session.deinit();

    const cases = [_]struct { []const u8, []const u8 }{
        .{ "SELECT id FROM t ORDER BY b, id", "7;9;5;6;4;3;1;2;8" },
        .{ "SELECT id FROM t WHERE b = '{\"b\":2,\"a\":1.0}' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE b IN ('9', '10.0') ORDER BY id", "4;5;6" },
        .{ "SELECT id FROM t WHERE b BETWEEN '1' AND '9' ORDER BY id", "5;6" },
        .{ "SELECT count(*) FROM (SELECT DISTINCT b FROM t) d", "7" },
        .{
            "SELECT count(*), min(id) FROM t GROUP BY b ORDER BY 2",
            "2|1;1|3;1|4;2|5;1|7;1|8;1|9",
        },
        .{
            "SELECT x.id, y.id FROM t x JOIN t y ON x.b = y.b AND x.id < y.id ORDER BY 1",
            "1|2;5|6",
        },
        .{ "SELECT id FROM t WHERE b = (SELECT b FROM t WHERE id = 6) ORDER BY id", "5;6" },
        .{ "SELECT id FROM t WHERE b IS NULL", "8" },
        .{ "SELECT b, j FROM t WHERE id = 2", "{\"a\": 1, \"b\": 2.0}|{\"a\": 1}" },
        .{
            "SELECT id, rank() OVER (ORDER BY b) FROM t WHERE id > 3 AND id < 7 ORDER BY id",
            "4|3;5|1;6|1",
        },
    };
    for (cases) |case| try session.expect(case[0], case[1]);
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE j = '10'");
}

test "UNIQUE and PRIMARY KEY know equal JSONB" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (b JSONB PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES ('{\"a\":1,\"b\":[1.0]}', 1), ('1', 2), ('\"1\"', 3)",
    });
    defer session.deinit();
    const taken = error.UniqueConstraintViolation;
    try session.expectError(taken, "INSERT INTO t VALUES ('{\"b\":[1],\"a\":1.0}', 4)");
    try session.expectError(taken, "INSERT INTO t VALUES ('1.00', 4)");
    try session.expectError(taken, "UPDATE t SET b = '1.0' WHERE n = 3");
    try session.run("INSERT INTO t VALUES ('1e0', 9) ON CONFLICT (b) DO UPDATE SET n = 20");
    try session.expect("SELECT n FROM t WHERE b = '1.0'", "20");
    try session.expect("SELECT count(*) FROM t", "3");
}

test "a GIN index finds the rows that a scan finds" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, b JSONB, tags TEXT[])",
        "CREATE INDEX t_b ON t USING GIN (b)",
        "CREATE INDEX t_tags ON t USING GIN (tags)",
        \\INSERT INTO t VALUES
        \\ (1, '{"a":1}', '{x,y}'), (2, '{"a":1.0,"c":{}}', '{x}'), (3, '[1,2]', '{}'),
        \\ (4, '{}', NULL), (5, '[]', '{y}'), (6, NULL, '{y,x}'), (7, '"a"', '{z}')
        ,
    });
    defer session.deinit();

    const cases = [_]struct { []const u8, []const u8 }{
        .{ "b @> '{\"a\":1}'", "1;2" },
        .{ "b @> '{\"a\":1.00}'", "1;2" },
        .{ "b @> '{}'", "1;2;4" },
        .{ "b @> '[]'", "3;5" },
        .{ "b @> '{\"c\":{}}'", "2" },
        .{ "b @> '[2]'", "3" },
        .{ "b @> '1'", "3" },
        .{ "b ? 'a'", "1;2;7" },
        .{ "tags @> '{}'", "1;2;3;5;6;7" },
        .{ "tags @> '{y}'", "1;5;6" },
        .{ "tags @> ARRAY['x','y']", "1;6" },
    };
    inline for (cases) |case| {
        try session.expect("SELECT id FROM t WHERE " ++ case[0] ++ " ORDER BY id", case[1]);
    }
}

test "the rows of a JSON document" {
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "SELECT * FROM json_each('{\"b\": 1.0, \"a\":[ 2 ]}')", "b|1.0;a|[ 2 ]" },
        .{ "SELECT * FROM jsonb_each('{\"b\": 1.0, \"a\":[ 2 ]}')", "a|[2];b|1.0" },
        .{ "SELECT * FROM jsonb_each_text('{\"b\": \"x\", \"a\": null}')", "a|NULL;b|x" },
        .{
            "SELECT * FROM jsonb_array_elements('[1, {\"b\":1,\"a\":2}]')",
            "1;{\"a\": 2, \"b\": 1}",
        },
        .{ "SELECT * FROM jsonb_array_elements_text('[\"a\", null, 3]')", "a;NULL;3" },
        .{ "SELECT value FROM jsonb_array_elements('[2, 10, 1]') ORDER BY value", "1;2;10" },
        .{ "SELECT count(*) FROM jsonb_array_elements('[1, 1.0]') WHERE value = '1'", "2" },
        .{ "SELECT * FROM jsonb_array_elements(NULL)", "" },
    };
    var session: Session = try .init(&.{});
    defer session.deinit();
    for (cases) |case| try session.expect(case[0], case[1]);
    try session.expectError(error.InvalidArgument, "SELECT * FROM jsonb_each('[1]')");
}
