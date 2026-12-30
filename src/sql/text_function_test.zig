//! The functions for texts, checked against the answers of PostgreSQL 16.

const expectCases = @import("answer_test.zig").expectCases;

test "a length counts characters, and only of a text or bytes" {
    try expectCases(&.{
        .{ "length('abc')", "3" },
        .{ "length('가나다')", "3" },
        .{ "length('')", "0" },
        .{ "length(x'e0a0')", "2" },
        .{ "char_length('a가b')", "3" },
        .{ "octet_length('가나다')", "9" },
        .{ "octet_length(x'0102')", "2" },
        .{ "length(repeat('가', 1000))", "1000" },
        .{ "length(5)", error.TypeError },
        .{ "length(CAST('2024-02-29' AS DATE))", error.TypeError },
        .{ "upper(5)", error.TypeError },
        .{ "length('a', 'b')", error.InvalidArgument }, // There is no encoding b.
        .{ "length('a', 'b', 'c')", error.AnalysisError },
        .{ "length()", error.AnalysisError },
        .{ "length(NULL)", "NULL" },
    });
}

test "parts of a text begin and end between characters" {
    try expectCases(&.{
        .{ "left('가나다', 2)", "가나" },
        .{ "left('abc', -1)", "ab" },
        .{ "left('abc', -9)", "" },
        .{ "left('abc', 9)", "abc" },
        .{ "left('abc', '2')", "ab" },
        .{ "left('abc', 1.5)", error.TypeError },
        .{ "right('가나다', 2)", "나다" },
        .{ "right('abc', -1)", "bc" },
        .{ "right('abc', -9)", "" },
        .{ "substr('가나다라', 2, 2)", "나다" },
        .{ "substr('가나다라', 3)", "다라" },
        .{ "substr('abcdef', 0, 3)", "ab" },
        .{ "substr('abcdef', -1, 4)", "ab" },
        .{ "substr('abcdef', -5, 2)", "" },
        .{ "substr('abcdef', 9)", "" },
        .{ "substr('abc', 2, -1)", error.InvalidArgument },
        .{ "substr('abc', 2, 99)", "bc" },
        .{ "substring('abcdef', 2, 3)", "bcd" },
        .{ "substr(x'010203', 2, 1)", "\\x02" },
        .{ "substring('abc', NULL)", "NULL" },
        .{ "overlay('Txxxxas', 'hom', 2, 4)", "Thomas" },
        .{ "overlay('가나다라', 'x', 2, 2)", "가x라" },
        .{ "overlay('abc', 'xyz', 2)", "axyz" },
        .{ "overlay('abc', 'x', 9)", "abcx" },
        .{ "overlay('abc', 'x', 2, 0)", "axbc" },
        .{ "overlay('abc', 'x', 2, -1)", "axabc" },
        .{ "overlay('abc', 'x', 0)", error.InvalidArgument },
        .{ "strpos('가나다', '다')", "3" },
        .{ "strpos('abc', '')", "1" },
        .{ "strpos('abc', 'x')", "0" },
        .{ "starts_with('abc', 'ab')", "t" },
        .{ "starts_with('abc', 'b')", "f" },
        .{ "split_part('a,b,c', ',', 2)", "b" },
        .{ "split_part('a,b,c', ',', -1)", "c" },
        .{ "split_part('a,b,c', ',', -3)", "a" },
        .{ "split_part('a,b,c', ',', 9)", "" },
        .{ "split_part('a,b,c', ',', -9)", "" },
        .{ "split_part('a,b,c', ',', 0)", error.InvalidArgument },
        .{ "split_part('abc', '', 1)", "abc" },
        .{ "split_part('abc', '', 2)", "" },
        .{ "split_part('가--나', '--', 2)", "나" },
    });
}

test "changed texts have whole characters" {
    try expectCases(&.{
        .{ "upper('a가b')", "A가B" },
        .{ "lower('ABC')", "abc" },
        .{ "initcap('hELLO wORLD-foo 2nd')", "Hello World-Foo 2nd" },
        .{ "reverse('a가나')", "나가a" },
        .{ "repeat('ab', 3)", "ababab" },
        .{ "repeat('ab', -1)", "" },
        .{ "repeat('abc', 1000000000000)", error.ValueOutOfRange },
        .{ "lpad('가', 3, '나')", "나나가" },
        .{ "lpad('abc', 2)", "ab" },
        .{ "lpad('abc', 8, 'xy')", "xyxyxabc" },
        .{ "lpad('abc', 8, '가나')", "가나가나가abc" },
        .{ "lpad('abc', 5)", "  abc" },
        .{ "lpad('abc', 5, '')", "abc" },
        .{ "lpad('abc', -1)", "" },
        .{ "lpad('abc', 1000000000000)", error.ValueOutOfRange },
        .{ "rpad('가', 3, '나')", "가나나" },
        .{ "rpad('abc', 8, 'xy')", "abcxyxyx" },
        .{ "rpad('가나다', 2)", "가나" },
        .{ "trim('  a b  ')", "a b" },
        .{ "trim('xyxabxyx', 'xy')", "ab" },
        .{ "btrim('가a가', '가')", "a" },
        .{ "ltrim('xyxabxyx', 'xy')", "abxyx" },
        .{ "ltrim('가a가', '가')", "a가" },
        .{ "rtrim('xyxabxyx', 'xy')", "xyxab" },
        .{ "rtrim('가a가', '가')", "가a" },
        .{ "rtrim('abc', '')", "abc" },
        .{ "ltrim('abc', NULL)", "NULL" },
        .{ "replace('가나가', '가', 'a')", "a나a" },
        .{ "replace('aaaa', 'aa', 'b')", "bb" },
        .{ "replace('abc', '', 'x')", "abc" },
        .{ "replace(5, 'a', 'b')", error.TypeError },
        .{ "translate('12345', '143', 'ax')", "a2x5" },
        .{ "translate('가나다', '나', 'b')", "가b다" },
        .{ "translate('abc', 'b', '나')", "a나c" },
        .{ "translate('abc', 'bb', 'xy')", "axc" },
    });
}

test "characters have codes, and bytes have texts" {
    try expectCases(&.{
        .{ "ascii('A')", "65" },
        .{ "ascii('가')", "44032" },
        .{ "ascii('😀')", "128512" },
        .{ "ascii('')", "0" },
        .{ "chr(65)", "A" },
        .{ "chr(44032)", "가" },
        .{ "chr(0)", error.InvalidArgument },
        .{ "chr(-1)", error.InvalidArgument },
        .{ "chr(55296)", error.InvalidArgument },
        .{ "chr(1114112)", error.InvalidArgument },
        .{ "to_hex(255)", "ff" },
        .{ "to_hex(1.5)", error.TypeError },
        .{ "md5('abc')", "900150983cd24fb0d6963f7d28e17f72" },
        .{ "md5(x'0102')", "0cb988d042a7f28dd5fe2b55b3f5ac7a" },
        .{ "encode(x'0102ff', 'hex')", "0102ff" },
        .{ "encode('abc', 'hex')", "616263" },
        .{ "encode(CAST('abc' AS TEXT), 'hex')", error.TypeError },
        .{ "encode(x'0102', 'base64')", "AQI=" },
        .{
            "replace(encode(CAST(repeat('0123456789', 6) AS BLOB), 'base64'), chr(10), '#')",
            "MDEyMzQ1Njc4OTAxMjM0NTY3ODkwMTIzNDU2Nzg5MDEyMzQ1Njc4OTAxMjM0NTY3ODkwMTIzNDU2#Nzg5",
        },
        .{ "encode(x'00415cff', 'escape')", "\\000A\\\\\\377" },
        .{ "encode(x'01', 'nope')", error.InvalidArgument },
        .{ "decode('01 02FF', 'hex')", "\\x0102ff" },
        .{ "decode('012', 'hex')", error.InvalidValue },
        .{ "decode('zz', 'hex')", error.InvalidValue },
        .{ "decode('AQ I=', 'base64')", "\\x0102" },
        .{ "decode('AQI', 'base64')", error.InvalidValue },
        .{ "decode('\\001a\\\\', 'escape')", "\\x01615c" },
        .{ "decode('a\\', 'escape')", error.InvalidValue },
        .{ "decode('01', 'nope')", error.InvalidArgument },
    });
}

test "values of all types are shown in a text" {
    try expectCases(&.{
        .{ "concat('a', NULL, 1, true)", "a1t" },
        .{ "concat(NULL)", "" },
        .{ "concat()", error.AnalysisError },
        .{ "concat_ws(',', 'a', NULL, 2)", "a,2" },
        .{ "concat_ws(NULL, 'a')", "NULL" },
        .{ "concat_ws(1, 'a', 'b')", error.TypeError },
        .{ "array_to_string(ARRAY['a', NULL, 'b'], ',')", "a,b" },
        .{ "array_to_string(ARRAY['a', NULL, 'b'], ',', '*')", "a,*,b" },
        .{ "array_to_string(ARRAY['a', NULL, 'b'], ',', NULL)", "a,b" },
        .{ "array_to_string(ARRAY['a', 'b'], NULL)", "NULL" },
        .{ "string_to_array('a,b,,c', ',')", "{a,b,\"\",c}" },
        .{ "string_to_array('a,b,,c', ',', '')", "{a,b,NULL,c}" },
        .{ "string_to_array('가나', '')", "{가나}" },
        .{ "string_to_array('가나', NULL)", "{가,나}" },
        .{ "string_to_array('', ',')", "{}" },
        .{ "string_to_array(NULL, ',')", "NULL" },
    });
}

test "names and literals get quotes" {
    try expectCases(&.{
        .{ "quote_ident('abc')", "abc" },
        .{ "quote_ident('Abc')", "\"Abc\"" },
        .{ "quote_ident('a b')", "\"a b\"" },
        .{ "quote_ident('select')", "\"select\"" },
        .{ "quote_ident('a\"b')", "\"a\"\"b\"" },
        .{ "quote_ident('1a')", "\"1a\"" },
        .{ "quote_ident('')", "\"\"" },
        .{ "quote_literal('a''b')", "'a''b'" },
        .{ "quote_literal(1.50)", "'1.50'" },
        .{ "quote_literal(NULL)", "NULL" },
        .{ "quote_nullable(NULL)", "NULL" },
    });
}

test "format puts values into a template" {
    try expectCases(&.{
        .{ "format('%s is %s', 'a', 1.50)", "a is 1.50" },
        .{ "format('%s', true)", "t" },
        .{ "format('%I = %L', 'a b', 'it''s')", "\"a b\" = 'it''s'" },
        .{ "format('%L %s', NULL, NULL)", "NULL " },
        .{ "format('%I', NULL)", error.InvalidArgument },
        .{ "format('100%%')", "100%" },
        .{ "format('%2$s %1$s %s', 'a', 'b')", "b a b" },
        .{ "format('%5s|%-5s|', '가', 'b')", "    가|b    |" },
        .{ "format('%*s|', -5, 'a')", "a    |" },
        .{ "format('%1$*2$s|', 'a', 4)", "   a|" },
        .{ "format('%s')", error.InvalidArgument },
        .{ "format('%')", error.InvalidArgument },
        .{ "format('%x', 1)", error.InvalidArgument },
        .{ "format('%0$s', 'a')", error.InvalidArgument },
        .{ "format(NULL)", "NULL" },
        .{ "format('abc', 'x')", "abc" },
    });
}

test "checksums of bytes" {
    try expectCases(&.{
        .{
            "encode(sha224('a'), 'hex')",
            "abd37534c7d9a2efb9465de931cd7055ffdb8879563ae98078d6d6d5",
        },
        .{ "sha256('abc')", "\\xba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
        .{
            "encode(sha384('abc'), 'base64')",
            "ywB1P0WjXou1oD1pmsZQBycsMqsO3tFjGotgWkP/W+2AhgcroefMI1i67KE0yCWn",
        },
        .{ "length(sha512(''))", "64" },
        .{ "sha256(NULL)", "NULL" },
    });
}

test "single bits and bytes" {
    try expectCases(&.{
        .{ "bit_count('\\x0fff'::BYTEA)", "12" },
        .{ "bit_length('가a')", "32" },
        .{ "bit_length('\\x0102'::BYTEA)", "16" },
        .{ "get_bit('\\x0f02'::BYTEA, 0)", "1" },
        .{ "get_bit('\\x0f02'::BYTEA, 9)", "1" },
        .{ "get_byte('\\x0f02'::BYTEA, 1)", "2" },
        .{ "set_bit('\\x0f02'::BYTEA, 0, 0)", "\\x0e02" },
        .{ "set_bit('\\x0f02'::BYTEA, 15, 1)", "\\x0f82" },
        .{ "set_byte('\\x0f02'::BYTEA, 1, 256)", "\\x0f00" },
        .{ "set_bit('\\x0f'::BYTEA, 1, 2)", error.InvalidArgument },
    });
}
