"""Random SQL in the dialect of Silica, and the same for PostgreSQL.

A statement is a tree of nodes. Each node has the text for both databases, because the names of some
types differ: a REAL of Silica is a DOUBLE PRECISION, a BLOB a BYTEA. The tree also lets `smaller`
find a short statement that still shows a difference.
"""

import random
import re

TYPES = {
    "integer": ("BIGINT", "BIGINT"),
    "real": ("REAL", "DOUBLE PRECISION"),
    "numeric": ("NUMERIC", "NUMERIC"),
    "text": ("TEXT", "TEXT"),
    "boolean": ("BOOLEAN", "BOOLEAN"),
    "date": ("DATE", "DATE"),
    "timestamp": ("TIMESTAMP", "TIMESTAMP"),
    "timestamptz": ("TIMESTAMPTZ", "TIMESTAMPTZ"),
    "time": ("TIME", "TIME"),
    "interval": ("INTERVAL", "INTERVAL"),
    "integer[]": ("BIGINT[]", "BIGINT[]"),
    "text[]": ("TEXT[]", "TEXT[]"),
    "jsonb": ("JSONB", "JSONB"),
    "mood": ("mood", "mood"),
    "mood[]": ("mood[]", "mood[]"),
    "code": ("CHAR(4)", "CHAR(4)"),
    "tsvector": ("TSVECTOR", "TSVECTOR"),
    "tsquery": ("TSQUERY", "TSQUERY"),
    "span": ("INT8RANGE", "INT8RANGE"),
    "spans": ("INT8MULTIRANGE", "INT8MULTIRANGE"),
    "amounts": ("NUMRANGE", "NUMRANGE"),
    "days": ("DATERANGE", "DATERANGE"),
    "bits": ("VARBIT", "VARBIT"),
    "uuid": ("UUID", "UUID"),
}
# An enum. Its values have another order than their texts.
MOODS = ["sad", "ok", "it''s", "B", "", "가나", "ab"]
# The type and the rest of each domain. Few values break a condition.
DOMAINS = {
    "whole": ("integer", "CHECK (VALUE <> 7)"),
    "word": ("text", "DEFAULT 'a' CHECK (VALUE <> 'null') CHECK (length(VALUE) < 30)"),
    "price": ("numeric", "CHECK (VALUE < 1000) DEFAULT 2.50"),
    "day": ("date", "CHECK (VALUE > '1600-01-01')"),
    "wholes": ("integer[]", "CHECK (cardinality(VALUE) < 5)"),
    "part": ("whole", "CONSTRAINT part CHECK (VALUE > -7) DEFAULT 1"),
}
COLUMN_TYPES = (
    ["integer"] * 4
    + ["text"] * 3
    + ["numeric", "real", "boolean", "date", "timestamp", "timestamptz"]
    + ["time", "interval", "integer[]", "text[]", "jsonb", "mood", "mood", "mood[]", "code"]
    + ["span", "spans", "amounts", "days", "bits", "uuid"]
)
# Types for full-text search. Their order in PostgreSQL says nothing, so nothing sorts by them.
SEARCHED = ("tsvector", "tsquery")

# Few values, so that rows have some in common. No newline, ';' or '|': the answers are split there.
VALUES = {
    "integer": ["0", "1", "2", "3", "5", "10", "-1", "-7", "100", "4611686018427387904"],
    "real": ["0", "1", "1.5", "-2.25", "0.1", "1e20", "1e-7", "3", "-1"],
    "numeric": [
        "0",
        "1",
        "1.0",
        "2.50",
        "-0.001",
        "10",
        "99999999999999999999.5",
        "0.1",
        "-3",
        "7",
    ],
    "text": [
        "",
        "a",
        "b",
        "ab",
        "B",
        "a b",
        "%",
        "a_c",
        "10",
        "9",
        "가나",
        "é",
        " x ",
        "abcabc",
        "null",
        "it''s",
    ],
    "boolean": ["true", "false"],
    "date": [
        "2024-02-29",
        "2023-12-31",
        "2024-01-01",
        "1969-07-20",
        "2000-01-01",
        "1582-10-15",
        "infinity",
        "-infinity",
    ],
    "timestamp": [
        "2024-02-29 23:59:59.5",
        "2024-01-01 00:00:00",
        "1969-07-20 20:17:40",
        "2023-12-31 12:30:00.123456",
        "2000-01-01 00:00:00",
        "infinity",
    ],
    "timestamptz": [
        "2024-02-29 23:59:59.5+00",
        "2024-01-01 09:00:00+09",
        "1969-07-20 20:17:40",
        "2023-12-31 07:00:00.123456-05:30",
        "2024-11-03 01:30:00-04",
        "2000-01-01 00:00:00Z",
        "infinity",
        "-infinity",
    ],
    "time": ["00:00:00", "12:30:00", "23:59:59.999999", "06:07:08.5"],
    "interval": [
        "1 day",
        "-1 day",
        "2 hours",
        "1 month",
        "1 year 2 months 3 days 04:05:06.7",
        "0 days",
        "90 minutes",
        "-00:00:01.5",
    ],
    "integer[]": ["{}", "{1}", "{1,2,3}", "{2,NULL,1}", "{3,3}", "{NULL}", "{10,-1}"],
    "text[]": ["{}", "{a}", "{a,b}", "{b,NULL}", '{"a b","",c}', "{NULL}", "{B,a}"],
    "jsonb": [
        "null",
        "true",
        "1",
        "1.50",
        '"a"',
        "[]",
        "{}",
        "[1, 2, 3]",
        '{"a": 1}',
        '{"a": {"b": [1, null]}, "c": "x"}',
        '["a", "b"]',
        '{"b": 2, "a": 1.0}',
        "-7",
    ],
    "code": ["ab", "ab ", "ab  ", "a", "", "  ", " a", "B", "가나", "abcd"],
    "mood": MOODS,
    "mood[]": ["{}", "{ok}", "{sad,ok}", "{B,NULL}", '{"",가나}', "{NULL}", "{ok,ok}"],
    "tsvector": [
        "",
        "a",
        "a:1 b:2",
        "b:3A",
        "ab:2 a:1A,5",
        "''a b'':2B c",
        "cat:1 dog:4,7C 가나:2",
        "a:1 b:2 ab:3 cat:4 dog:5",
    ],
    "tsquery": [
        "",
        "a",
        "a & b",
        "a | c",
        "!a",
        "a:*",
        "c:*A | 가:*",
        "a <-> b",
        "b:A",
        "!(a | b) & cat",
        "b <2> (cat | dog)",
        "!cat <-> dog",
        "''a b'' | dog",
    ],
    "span": ["empty", "[1,5)", "[1,5]", "(0,3)", "[3,)", "(,2]", "(,)", "[10,20)", "[-7,0]"],
    "spans": ["{}", "{[1,3)}", "{[1,3),[5,7)}", "{(,0),[2,)}", "{[1,2),[2,4)}", "{(,)}"],
    "amounts": ["empty", "[1.0,2.5)", "(0,1]", "[2.50,2.5]", "(,10)", "[3,)", "(1.5,1.5)"],
    "days": [
        "empty",
        "[2024-01-01,2024-02-29)",
        "[2023-12-31,2023-12-31]",
        "(,2000-01-01)",
        "[2024-01-01,infinity)",
        "[-infinity,2024-01-01]",
        "(1969-07-20,2024-01-02)",
    ],
    "bits": ["", "0", "1", "101", "1010", "00000000", "11111111", "1100101010101"],
    "uuid": [
        "00000000-0000-0000-0000-000000000000",
        "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A12",
        "f47ac10b58cc4372a5670e02b2c3d479",
    ],
}
# Texts for `to_tsquery` and the like, with words that have another stem.
QUERY_TEXTS = [
    "cats",
    "a & b",
    "cats | !dogs",
    "running <-> dog",
    "cat <-> the <-> dogs",
    "do:*",
    "the",
    "",
    "(ab | a) & 가나",
    "foo-bar",
]

# How far away the edges of a RANGE frame can be, by the type of the key.
DISTANCES = {
    "integer": ["1", "'2'", "0"],
    "numeric": ["0.5", "1", "'1.5'"],
    "real": ["1", "'0.5'"],
    "date": ["'1 day'", "INTERVAL '1 month'", "'12:00'"],
    "timestamp": ["'1 day'", "INTERVAL '1 year'", "'12:00'"],
    "timestamptz": ["'1 day'", "INTERVAL '1 year'", "'12:00'"],
    "time": ["'2 hours'", "INTERVAL '90 minutes'", "'1 day'"],
    "interval": ["'1 day'", "INTERVAL '1 month'"],
}

# PostgreSQL itself can miss rows with a TIMESTAMP that the clocks of a zone never show, so no value
# is one of those.
ZONES = [
    "UTC",
    "Asia/Seoul",
    "America/New_York",
    "Europe/London",
    "Asia/Kathmandu",
    "Pacific/Apia",
    "<-03:30>+03:30",
]

# The values of columns that say in which partition a row is, in their order.
PARTITIONED = {
    "integer": ["-7", "0", "1", "2", "3", "5", "10"],
    "text": ["", "9", "B", "a", "ab", "b"],
    "numeric": ["-3", "0", "1", "2.5", "7"],
    "date": ["1969-07-20", "2000-01-01", "2024-01-01", "2024-02-29"],
    "mood": ["ok", "B", "가나", "ab"],
}

# A role that every database has, for the policies.
READER = "pg_monitor"

ACTIONS = ["CASCADE", "RESTRICT", "SET NULL", "SET DEFAULT", "NO ACTION"]
COMPARISONS = ["=", "<>", "<", "<=", ">", ">="]

# What `Generator.literal` gives, and no name of a column.
LITERAL = re.compile(r"CAST\('|\('|'|\$\$|[A-Z0-9 ]+ '|\(?-?\d|true$|false$")


class Node:
    """`text` has {0}, {1}, ... for the children. `pg` is the text for PostgreSQL if it differs."""

    __slots__ = ("type", "text", "pg", "children", "is_value")

    def __init__(self, kind, text, children=(), pg=None, is_value=True):
        self.type = kind
        self.text = text
        self.pg = text if pg is None else pg
        self.children = list(children)
        self.is_value = is_value

    def sql(self, dialect):
        text = self.pg if dialect else self.text
        if not self.children:
            return text.replace("{{", "{").replace("}}", "}")
        return text.format(*(child.sql(dialect) for child in self.children))

    def with_child(self, index, child):
        children = list(self.children)
        children[index] = child
        return Node(self.type, self.text, children, self.pg, self.is_value)


def quoted(text):
    return text.replace("{", "{{").replace("}", "}}")


def typed(kind, fmt):
    """`fmt` with the name of the type in the place of TYPE."""
    return fmt.replace("TYPE", TYPES[kind][0]), fmt.replace("TYPE", TYPES[kind][1])


# What gives a value of a type: a text with places, and the types of the places. `int4` is a small
# INTEGER where PostgreSQL has no BIGINT, and `nonzero` a number that is not 0. A third part is the
# text for PostgreSQL.
RULES = {
    "integer": [
        ("CAST({0} AS whole)", ["integer"]),
        ("CAST({0} AS part)", ["integer"]),
        ("({0} + {1})", ["small", "small"]),
        ("({0} - {1})", ["small", "small"]),
        ("({0} * {1})", ["small", "small"]),
        ("({0} / {1})", ["integer", "nonzero"]),
        ("({0} % {1})", ["integer", "nonzero"]),
        ("(- {0})", ["integer"]),
        ("abs({0})", ["integer"]),
        ("({0} & {1})", ["integer", "integer"]),
        ("({0} | {1})", ["integer", "integer"]),
        ("({0} << {1})", ["small", "position"]),
        ("({0} >> {1})", ["integer", "position"]),
        ("length({0})", ["text"]),
        ("length({0})", ["code"]),
        ("octet_length({0})", ["text"]),
        ("ascii({0})", ["text"]),
        ("strpos({0}, {1})", ["text", "text"]),
        ("position({0} IN {1})", ["text", "text"]),
        ("cardinality({0})", ["integer[]"]),
        ("cardinality({0})", ["text[]"]),
        ("array_length({0}, 1)", ["text[]"]),
        ("array_position({0}, {1})", ["integer[]", "integer"]),
        ("array_position({0}, {1})", ["text[]", "text"]),
        ("array_position({0}, {1})", ["mood[]", "label"]),
        ("({0} - {1})", ["date", "date"]),
        ("CAST({0} AS BIGINT)", ["small_numeric"]),
        ("CAST({0} AS INTEGER)", ["boolean"]),
        ("CAST({0} AS BIGINT)", ["small_real"]),
        ("CAST({0} AS INTEGER)", ["small"]),
        ("CAST({0} AS SMALLINT)", ["small"]),
        ("regexp_count({0}, {1})", ["text", "pattern"]),
        ("mod({0}, {1})", ["integer", "nonzero"]),
        ("(({0})[{1}])", ["integer[]", "int4"]),
        ("lower({0})", ["span"]),
        ("upper({0})", ["span"]),
        ("upper({0})", ["spans"]),
        ("length({0})", ["bits"]),
        ("bit_count({0})", ["bits"]),
        ("get_bit({0}, 0)", ["bits"]),
        ("position({0} IN {1})", ["bits", "bits"]),
    ],
    "numeric": [
        ("CAST({0} AS price)", ["numeric"]),
        ("({0} + {1})", ["numeric", "numeric"]),
        ("({0} - {1})", ["numeric", "numeric"]),
        ("({0} * {1})", ["small_numeric", "small_numeric"]),
        ("({0} / {1})", ["numeric", "nonzero_numeric"]),
        ("({0} % {1})", ["numeric", "nonzero_numeric"]),
        ("(- {0})", ["numeric"]),
        ("abs({0})", ["numeric"]),
        ("({0} + {1})", ["integer", "numeric"]),
        ("({0} * {1})", ["small_numeric", "small"]),
        ("round({0}, {1})", ["numeric", "int4"]),
        ("trunc({0}, {1})", ["numeric", "int4"]),
        ("round({0})", ["numeric"]),
        ("ceil({0})", ["numeric"]),
        ("floor({0})", ["numeric"]),
        ("sign({0})", ["numeric"]),
        ("CAST({0} AS NUMERIC)", ["integer"]),
        ("CAST({0} AS NUMERIC(20, 2))", ["small_numeric"]),
        ("extract(year FROM {0})", ["timestamp"]),
        ("extract(day FROM {0})", ["date"]),
        ("extract(epoch FROM {0})", ["timestamp"]),
        ("extract(dow FROM {0})", ["timestamp"]),
        ("extract(epoch FROM {0})", ["timestamptz"]),
        ("extract(hour FROM {0})", ["timestamptz"]),
        ("extract(epoch FROM {0})", ["interval"]),
        ("extract(second FROM {0})", ["time"]),
        ("extract(week FROM {0})", ["date"]),
        ("extract(hour FROM {0})", ["interval"]),
        ("lower({0})", ["amounts"]),
        ("(upper({0}) - lower({0}))", ["amounts"]),
    ],
    "real": [
        ("({0} + {1})", ["real", "real"]),
        ("({0} - {1})", ["real", "real"]),
        ("({0} * {1})", ["real", "real"]),
        ("({0} / {1})", ["real", "nonzero_real"]),
        ("(- {0})", ["real"]),
        ("abs({0})", ["real"]),
        ("round({0})", ["real"]),
        ("trunc({0})", ["real"]),
        ("ceil({0})", ["real"]),
        ("floor({0})", ["real"]),
        ("sqrt(abs({0}))", ["real"]),
        ("sign({0})", ["real"]),
        ("CAST({0} AS REAL)", ["integer"], "CAST({0} AS DOUBLE PRECISION)"),
        ("CAST({0} AS REAL)", ["numeric"], "CAST({0} AS DOUBLE PRECISION)"),
        ("({0} + {1})", ["real", "integer"]),
        ("({0} * {1})", ["real", "numeric"]),
        ("ceil({0})", ["integer"]),
        ("round({0})", ["integer"]),
    ],
    "text": [
        ("CAST({0} AS word)", ["text"]),
        ("({0} || {1})", ["text", "text"]),
        ("({0} || {1})", ["text", "integer"]),
        ("({0} || {1})", ["date", "text"]),
        ("upper({0})", ["text"]),
        ("lower({0})", ["text"]),
        ("substr({0}, {1}, {2})", ["text", "int4", "count"]),
        ("substr({0}, {1})", ["text", "int4"]),
        ("left({0}, {1})", ["text", "int4"]),
        ("right({0}, {1})", ["text", "int4"]),
        ("repeat({0}, {1})", ["short", "count"]),
        ("replace({0}, {1}, {2})", ["text", "text", "short"]),
        ("trim({0})", ["text"]),
        ("trim(BOTH {1} FROM {0})", ["text", "text"]),
        ("trim(LEADING FROM {0})", ["text"]),
        ("substring({0} FROM {1} FOR {2})", ["text", "int4", "count"]),
        ("substring({0} FROM {1})", ["text", "pattern"]),
        ("overlay({0} PLACING {1} FROM {2} FOR {3})", ["text", "text", "position", "count"]),
        ("ltrim({0}, {1})", ["text", "text"]),
        ("rtrim({0}, {1})", ["text", "text"]),
        ("lpad({0}, {1}, {2})", ["text", "count", "text"]),
        ("rpad({0}, {1})", ["text", "count"]),
        ("reverse({0})", ["text"]),
        ("split_part({0}, {1}, {2})", ["text", "text", "position"]),
        ("concat({0}, {1}, {2})", ["text", "integer", "text"]),
        ("concat_ws({0}, {1}, {2})", ["text", "text", "text"]),
        ("initcap({0})", ["text"]),
        ("translate({0}, {1}, {2})", ["text", "text", "text"]),
        ("CAST({0} AS TEXT)", ["integer"]),
        ("{0}::TEXT", ["integer"]),
        ("CAST({0} AS TEXT)", ["numeric"]),
        ("CAST({0} AS TEXT)", ["boolean"]),
        ("CAST({0} AS TEXT)", ["timestamp"]),
        ("CAST({0} AS TEXT)", ["timestamptz"]),
        ("CAST({0} AS TEXT)", ["interval"]),
        ("CAST({0} AS TEXT)", ["jsonb"]),
        ("CAST({0} AS TEXT)", ["text[]"]),
        ("CAST({0} AS TEXT)", ["time"]),
        ("CAST({0} AS TEXT)", ["mood"]),
        ("CAST({0} AS TEXT)", ["code"]),
        ("({0} || {1})", ["code", "text"]),
        ("upper({0})", ["code"]),
        ("({0} || {1})", ["text", "mood"]),
        ("array_to_string({0}, {1})", ["mood[]", "short"]),
        ("array_to_string({0}, {1})", ["text[]", "short"]),
        ("array_to_string({0}, {1}, {2})", ["integer[]", "short", "short"]),
        ("({0} ->> {1})", ["jsonb", "key"]),
        ("({0} ->> {1})", ["jsonb", "int4"]),
        ("jsonb_typeof({0})", ["jsonb"]),
        ("regexp_replace({0}, {1}, {2}, 'g')", ["text", "pattern", "short"]),
        ("md5({0})", ["text"]),
        ("to_char({0}, 'YYYY-MM-DD HH24:MI:SS.US Dy Mon D')", ["timestamp"]),
        ("to_char({0}, 'DD Mon YY HH12:MI am TZ OF')", ["timestamptz"]),
        ("(({0})[{1}])", ["text[]", "int4"]),
        (
            "overlay({0}, {1}, {2})",
            ["text", "text", "position"],
            "overlay({0} PLACING {1} FROM {2})",
        ),
        ("quote_literal({0})", ["text"]),
        ("CAST({0} AS VARCHAR(3))", ["text"]),
        ("CAST({0} AS TEXT)", ["tsvector"]),
        ("CAST({0} AS TEXT)", ["tsquery"]),
        ("querytree({0})", ["tsquery"]),
        ("ts_headline('english', {0}, {1})", ["text", "tsquery"]),
        ("ts_headline({0}, {1}, 'MaxWords=3, MinWords=1')", ["typed_text", "tsquery"]),
        # A rank has 4 bytes in PostgreSQL.
        ("CAST(ts_rank({0}, {1}, {2}) AS TEXT)", ["tsvector", "tsquery", "count"]),
        ("CAST(ts_rank_cd({0}, {1}) AS TEXT)", ["tsvector", "tsquery"]),
    ],
    "boolean": [
        ("({0} BETWEEN SYMMETRIC {1} AND {2})", ["integer", "integer", "integer"]),
        ("({0} NOT BETWEEN SYMMETRIC {1} AND {2})", ["date", "date", "date"]),
        ("({0} LIKE {1} ESCAPE 'a')", ["text", "like"]),
        (
            "({0} && {1})",
            ["integer[]", "integer[]"],
            "(CAST({0} AS BIGINT[]) && CAST({1} AS BIGINT[]))",
        ),
        ("({0} && {1})", ["text[]", "text[]"]),
        ("({0} AND {1})", ["boolean", "boolean"]),
        ("({0} OR {1})", ["boolean", "boolean"]),
        ("(NOT {0})", ["boolean"]),
        ("({0} IS TRUE)", ["boolean"]),
        ("({0} IS NOT FALSE)", ["boolean"]),
        ("({0} IS UNKNOWN)", ["boolean"]),
        ("({0} IS NOT TRUE)", ["boolean"]),
        ("({0} IS FALSE)", ["boolean"]),
        ("({0} LIKE {1})", ["text", "like"]),
        ("({0} NOT LIKE {1})", ["text", "like"]),
        ("({0} ILIKE {1})", ["text", "like"]),
        ("({0} ~ {1})", ["text", "pattern"]),
        ("({0} !~* {1})", ["text", "pattern"]),
        ("({0} = ANY({1}))", ["integer", "integer[]"]),
        ("({0} <> ALL({1}))", ["text", "text[]"]),
        ("({0} > ANY({1}))", ["integer", "integer[]"]),
        ("({0} @> {1})", ["integer[]", "integer[]"]),
        ("({0} @> {1})", ["jsonb", "jsonb"]),
        ("({0} <@ {1})", ["text[]", "text[]"]),
        ("({0} ? {1})", ["jsonb", "key"]),
        ("({0} @@ {1})", ["tsvector", "tsquery"]),
        ("({0} @@ {1})", ["tsvector", "tsquery"]),
        ("({0} @@ {1})", ["tsquery", "tsvector"]),
        ("({0} @@ {1})", ["typed_text", "tsquery"]),
        ("({0} @@ {1})", ["typed_text", "query_text"]),
        ("({0} @@ {1})", ["tsvector", "query_literal"]),
        ("starts_with({0}, {1})", ["text", "text"]),
        ("({0} = {1})", ["integer", "numeric"]),
        ("({0} < {1})", ["numeric", "real"]),
        ("({0} >= {1})", ["date", "timestamp"]),
        ("({0} = {1})", ["timestamp", "timestamptz"]),
        ("({0} > {1})", ["timestamptz", "date"]),
        ("(({0}, {1}) = ({2}, {3}))", ["integer", "text", "integer", "text"]),
        ("(({0}, {1}) < ({2}, {3}))", ["integer", "text", "integer", "text"]),
        ("({0} = {1})", ["code", "typed_text"]),
        ("({0} < {1})", ["code", "code"]),
        ("({0} = ANY (ARRAY[{1}, {2}]))", ["code", "code", "code"]),
        ("({0} >= {1})", ["mood", "label"]),
        ("(({0}, {1}) = ({2}, {3}))", ["mood", "integer", "label", "integer"]),
        ("({0} IN ({1}, {2}))", ["mood", "label", "label"]),
        ("({0} = ANY ({1}))", ["label", "mood[]"]),
        ("({0} <> ALL ({1}))", ["mood", "labels"]),
        ("({0} > {1})", ["mood[]", "labels"]),
        ("isempty({0})", ["span"]),
        ("lower_inc({0})", ["amounts"]),
        ("upper_inc({0})", ["amounts"]),
        ("lower_inf({0})", ["days"]),
        ("upper_inf({0})", ["spans"]),
        ("({0} @> {1})", ["span", "integer"]),
        ("({0} <@ {1})", ["integer", "spans"]),
        ("({0} @> {1})", ["days", "date"]),
        ("({0} <@ {1})", ["numeric", "amounts"]),
        ("({0} @> {1})", ["span", "span"]),
        ("({0} @> {1})", ["spans", "span"]),
        ("({0} <@ {1})", ["span", "spans"]),
        ("({0} && {1})", ["span", "span"]),
        ("({0} && {1})", ["spans", "span"]),
        ("({0} && {1})", ["amounts", "amounts"]),
        ("({0} << {1})", ["span", "span"]),
        ("({0} >> {1})", ["amounts", "amounts"]),
        ("({0} &< {1})", ["span", "spans"]),
        ("({0} &> {1})", ["days", "days"]),
        ("({0} -|- {1})", ["span", "span"]),
        ("({0} -|- {1})", ["spans", "spans"]),
        ("({0} = {1})", ["uuid", "uuid"]),
    ],
    "date": [
        ("CAST({0} AS day)", ["date"]),
        ("({0} + {1})", ["date", "int4"]),
        ("({0} - {1})", ["date", "int4"]),
        ("CAST({0} AS DATE)", ["timestamp"]),
        ("date({0})", ["timestamp"]),
        ("CAST({0} AS DATE)", ["timestamptz"]),
        ("make_date({0}, {1}, {2})", ["position", "position", "position"]),
        ("make_date({0}, {1}, {2})", ["int4", "position", "position"]),
    ],
    "timestamp": [
        ("({0} + {1})", ["timestamp", "interval"]),
        ("({0} - {1})", ["timestamp", "interval"]),
        ("{0}::TIMESTAMP", ["date"]),
        ("({0} + {1})", ["date", "interval"]),
        ("({0} + {1})", ["date", "time"]),
        ("date_trunc('month', {0})", ["timestamp"]),
        ("date_trunc('week', {0})", ["timestamp"]),
        ("date_trunc('hour', {0})", ["timestamp"]),
        ("CAST({0} AS TIMESTAMP)", ["timestamptz"]),
        ("CAST({0} AS TIMESTAMP(2))", ["timestamp"]),
        ("({0} AT TIME ZONE 'America/New_York')", ["timestamptz"]),
    ],
    "timestamptz": [
        ("({0} + {1})", ["timestamptz", "interval"]),
        ("({0} - {1})", ["timestamptz", "interval"]),
        ("({0} - {1})", ["timestamptz", "time"]),
        ("CAST({0} AS TIMESTAMPTZ)", ["date"]),
        ("CAST({0} AS TIMESTAMPTZ)", ["timestamp"]),
        ("CAST({0} AS TIMESTAMPTZ(0))", ["timestamptz"]),
        ("date_trunc('week', {0})", ["timestamptz"]),
        ("date_trunc('month', {0})", ["date"]),
        ("coalesce({0}, {1})", ["timestamp", "timestamptz"]),
        ("greatest({0}, {1})", ["timestamptz", "date"]),
        ("({0} AT TIME ZONE 'Asia/Seoul')", ["timestamp"]),
        ("date_trunc('day', {0}, 'Europe/London')", ["timestamptz"]),
    ],
    "time": [
        ("CAST({0} AS TIME)", ["timestamp"]),
        ("CAST({0} AS TIME)", ["timestamptz"]),
        ("({0} + {1})", ["time", "interval"]),
        ("({0} - {1})", ["time", "interval"]),
    ],
    "interval": [
        ("({0} - {1})", ["timestamp", "timestamp"]),
        ("({0} - {1})", ["timestamptz", "timestamptz"]),
        ("({0} - {1})", ["timestamp", "timestamptz"]),
        ("({0} + {1})", ["interval", "interval"]),
        ("({0} - {1})", ["interval", "interval"]),
        ("(- {0})", ["interval"]),
        ("({0} * {1})", ["interval", "int4"]),
        ("({0} - {1})", ["time", "time"]),
        ("age({0}, {1})", ["timestamp", "timestamp"]),
        ("CAST({0} AS INTERVAL)", ["time"]),
    ],
    "integer[]": [
        ("ARRAY[{0}, {1}]", ["integer", "integer"]),
        ("({0} || {1})", ["integer[]", "integer[]"]),
        ("({0} || {1})", ["integer[]", "integer"]),
        ("({0} || {1})", ["integer", "integer[]"]),
        ("array_append({0}, {1})", ["integer[]", "integer"]),
        ("array_prepend({0}, {1})", ["integer", "integer[]"]),
        ("CAST({0} AS wholes)", ["integer[]"]),
        ("array_remove({0}, {1})", ["integer[]", "integer"]),
        ("array_replace({0}, {1}, {2})", ["integer[]", "integer", "integer"]),
        (
            "array_positions({0}, {1})",
            ["text[]", "text"],
            "CAST(array_positions({0}, {1}) AS BIGINT[])",
        ),
    ],
    "text[]": [
        ("ARRAY[{0}, {1}]", ["text", "text"]),
        ("({0} || {1})", ["text[]", "text[]"]),
        ("({0} || {1})", ["text[]", "typed_text"]),
        ("({0} || {1})", ["typed_text", "text[]"]),
        ("array_append({0}, {1})", ["text[]", "text"]),
        ("string_to_array({0}, {1})", ["text", "text"]),
        ("array_remove({0}, {1})", ["text[]", "text"]),
        ("CAST({0} AS TEXT[])", ["integer[]"]),
    ],
    "code": [
        ("CAST({0} AS CHAR(4))", ["text"]),
        ("CAST({0} AS BPCHAR)", ["text"]),
        ("CAST({0} AS CHAR(2))", ["code"]),
    ],
    "mood": [
        ("coalesce({0}, {1})", ["mood", "label"]),
        ("CASE WHEN {0} THEN {1} ELSE {2} END", ["boolean", "label", "mood"]),
        ("greatest({0}, {1}, {2})", ["mood", "label", "mood"]),
        ("CAST({0} AS mood)", ["mood_text"]),
        ("(({0})[{1}])", ["mood[]", "int4"]),
        ("enum_last(CAST({0} AS mood))", ["mood"]),
    ],
    "mood[]": [
        ("ARRAY[{0}, {1}]", ["mood", "label"]),
        ("({0} || {1})", ["mood[]", "labels"]),
        ("({0} || {1})", ["mood[]", "mood"]),
        ("({0} || {1})", ["mood", "mood[]"]),
        ("array_append({0}, {1})", ["mood[]", "label"]),
        ("array_remove({0}, {1})", ["mood[]", "label"]),
        ("array_replace({0}, {1}, {2})", ["mood[]", "label", "mood"]),
        ("enum_range(CAST({0} AS mood), {1})", ["mood", "label"]),
        ("CAST(CAST({0} AS TEXT[]) AS mood[])", ["mood[]"]),
    ],
    "jsonb": [
        ("to_jsonb({0})", ["mood"]),
        ("({0} -> {1})", ["jsonb", "key"]),
        ("({0} -> {1})", ["jsonb", "int4"]),
        ("({0} || {1})", ["jsonb", "jsonb"]),
        ("({0} #> {1})", ["jsonb", "text[]"]),
        ("to_jsonb({0})", ["integer"]),
        ("to_jsonb({0})", ["typed_text"]),
        ("to_jsonb({0})", ["text[]"]),
        ("to_jsonb({0})", ["timestamp"]),
        ("to_jsonb({0})", ["timestamptz"]),
        ("jsonb_build_object('a', {0}, 'b', {1})", ["integer", "typed_text"]),
        ("jsonb_build_array({0}, {1})", ["numeric", "boolean"]),
        ("jsonb_strip_nulls({0})", ["jsonb"]),
    ],
    "span": [
        ("int8range({0}, {1})", ["integer", "integer"]),
        ("int8range({0}, {1}, '(]')", ["small", "small"]),
        ("int8range(least({0}, {1}), greatest({0}, {1}), '[]')", ["small", "small"]),
        ("range_merge({0}, {1})", ["span", "span"]),
        ("range_merge({0})", ["spans"]),
        ("({0} + {1})", ["span", "span"]),
        ("({0} * {1})", ["span", "span"]),
        ("({0} - {1})", ["span", "span"]),
    ],
    "spans": [
        ("multirange({0})", ["span"]),
        ("int8multirange({0}, {1})", ["span", "span"]),
        ("int8multirange(VARIADIC ARRAY[{0}, {1}])", ["span", "span"]),
        ("CAST({0} AS INT8MULTIRANGE)", ["span"]),
        ("({0} + {1})", ["spans", "spans"]),
        ("({0} * {1})", ["spans", "spans"]),
        ("({0} - {1})", ["spans", "spans"]),
    ],
    "amounts": [
        ("numrange({0}, {1})", ["numeric", "numeric"]),
        ("numrange(least({0}, {1}), greatest({0}, {1}), '[]')", ["numeric", "numeric"]),
        ("({0} * {1})", ["amounts", "amounts"]),
        ("range_merge({0}, {1})", ["amounts", "amounts"]),
    ],
    "days": [
        ("daterange({0}, {1})", ["date", "date"]),
        ("daterange({0}, NULL)", ["date"]),
        ("daterange(NULL, {0}, '[]')", ["date"]),
        ("({0} * {1})", ["days", "days"]),
        ("range_merge({0}, {1})", ["days", "days"]),
    ],
    "bits": [
        ("({0} || {1})", ["bits", "bits"]),
        ("({0} & {1})", ["bits", "bits"]),
        ("({0} # {0})", ["bits"]),
        ("(~ {0})", ["bits"]),
        ("({0} << {1})", ["bits", "position"]),
        ("({0} >> {1})", ["bits", "int4"]),
        ("substring({0} FROM {1} FOR {2})", ["bits", "int4", "count"]),
        ("overlay({0} PLACING {1} FROM {2})", ["bits", "bits", "position"]),
        ("set_bit({0}, 0, 1)", ["bits"]),
        ("CAST({0} AS VARBIT(3))", ["bits"]),
        ("CAST(CAST({0} AS BIT(8)) AS VARBIT)", ["int4"]),
    ],
    "uuid": [
        ("CAST(md5({0}) AS UUID)", ["text"]),
        ("CAST(upper(CAST({0} AS TEXT)) AS UUID)", ["uuid"]),
    ],
    "tsvector": [
        ("to_tsvector('english', {0})", ["text"]),
        ("to_tsvector('simple', {0})", ["text"]),
        ("to_tsvector({0})", ["typed_text"]),
        ("to_tsvector({0})", ["jsonb"]),
        ("({0} || {1})", ["tsvector", "tsvector"]),
        ("setweight({0}, {1})", ["tsvector", "weight"]),
        ("strip({0})", ["tsvector"]),
        ("ts_delete({0}, 'a')", ["tsvector"]),
        ("ts_filter({0}, '{{a,d}}')", ["tsvector"]),
    ],
    "tsquery": [
        ("to_tsquery('english', {0})", ["query_text"]),
        ("to_tsquery('simple', {0})", ["query_text"]),
        ("to_tsquery({0})", ["query_text"]),
        ("plainto_tsquery({0})", ["typed_text"]),
        ("phraseto_tsquery('english', {0})", ["query_text"]),
        ("websearch_to_tsquery({0})", ["query_text"]),
        ("({0} && {1})", ["tsquery", "tsquery"]),
        ("({0} || {1})", ["tsquery", "tsquery"]),
        ("(!! {0})", ["tsquery"]),
        ("({0} <-> {1})", ["tsquery", "tsquery"]),
        ("tsquery_phrase({0}, {1}, {2})", ["tsquery", "tsquery", "count"]),
    ],
}

AGGREGATES = {
    "integer": [
        ("count(*)", []),
        ("count({0})", ["any"]),
        ("count(DISTINCT {0})", ["any"]),
        ("min({0})", ["integer"]),
        ("max({0})", ["integer"]),
        ("bit_and({0})", ["integer"]),
        ("bit_or({0})", ["integer"]),
    ],
    "numeric": [
        ("sum({0})", ["integer"]),
        ("avg({0})", ["integer"]),
        ("sum({0})", ["numeric"]),
        ("avg({0})", ["numeric"]),
        ("min({0})", ["numeric"]),
        ("sum(DISTINCT {0})", ["numeric"]),
        ("CAST(var_pop({0}) AS NUMERIC(30, 6))", ["int4"]),
        ("CAST(stddev({0}) AS NUMERIC(30, 6))", ["int4"]),
    ],
    "real": [
        ("max({0})", ["real"]),
        ("min({0})", ["real"]),
        ("percentile_cont(0.5) WITHIN GROUP (ORDER BY {0})", ["real"]),
        ("percentile_disc(0.3) WITHIN GROUP (ORDER BY {0})", ["real"]),
        ("sum({0})", ["exact_real"]),
        ("avg({0})", ["exact_real"]),
        ("covar_pop({0}, {1})", ["small_real", "small_real"]),
    ],
    "text": [
        ("min({0})", ["text"]),
        ("max({0})", ["text"]),
        ("string_agg({0}, ',' ORDER BY {1}, {0})", ["typed_text", "integer"]),
    ],
    "boolean": [("bool_and({0})", ["boolean"]), ("bool_or({0})", ["boolean"])],
    "date": [("min({0})", ["date"]), ("max({0})", ["date"])],
    "timestamp": [("min({0})", ["timestamp"]), ("max({0})", ["timestamp"])],
    "timestamptz": [("min({0})", ["timestamptz"]), ("max({0})", ["timestamptz"])],
    "time": [("max({0})", ["time"])],
    "interval": [("max({0})", ["interval"]), ("sum({0})", ["interval"])],
    "integer[]": [("array_agg({0} ORDER BY {0})", ["integer"]), ("max({0})", ["integer[]"])],
    "text[]": [("array_agg({0} ORDER BY {0} DESC)", ["typed_text"])],
    "jsonb": [("jsonb_agg({0} ORDER BY {0})", ["integer"])],
    "code": [("min({0})", ["code"]), ("max({0})", ["code"])],
    "mood": [
        ("min({0})", ["mood"]),
        ("max({0})", ["mood"]),
        ("percentile_disc(0.5) WITHIN GROUP (ORDER BY {0})", ["mood"]),
    ],
    "mood[]": [("array_agg({0} ORDER BY {0} DESC)", ["mood"]), ("max({0})", ["mood[]"])],
    "tsvector": [
        ("to_tsvector(string_agg({0}, ' ' ORDER BY {1}, {0}))", ["typed_text", "integer"])
    ],
    "tsquery": [("plainto_tsquery(min({0}))", ["typed_text"])],
    "span": [
        ("range_merge(range_agg({0}))", ["span"]),
        ("range_intersect_agg({0})", ["span"]),
        ("min({0})", ["span"]),
    ],
    "spans": [
        ("range_agg({0})", ["span"]),
        ("range_agg({0})", ["spans"]),
        ("range_intersect_agg({0})", ["spans"]),
    ],
    "amounts": [("range_intersect_agg({0})", ["amounts"]), ("max({0})", ["amounts"])],
    "days": [("range_merge(range_agg({0}))", ["days"]), ("max({0})", ["days"])],
    "bits": [("(array_agg({0} ORDER BY {0}))[1]", ["bits"])],
    "uuid": [("(array_agg({0} ORDER BY {0}))[1]", ["uuid"])],
}


# Expressions of a column that an index can have, and their types.
INDEXED = {
    "text": [("lower({0})", "text"), ("({0} || 'b')", "text"), ("length({0})", "integer")],
    "integer": [("({0} + 1)", "integer"), ("abs({0})", "integer"), ("({0} % 3)", "integer")],
    "numeric": [("round({0})", "numeric"), ("({0} * 2)", "numeric")],
    "boolean": [("(NOT {0})", "boolean"), ("coalesce({0}, false)", "boolean")],
    "date": [("({0} + 1)", "date")],
    "timestamp": [("CAST({0} AS DATE)", "date")],
    "timestamptz": [("({0} AT TIME ZONE 'Asia/Seoul')", "timestamp")],
}

# Those that a GIN index can have.
SEARCHED_TEXTS = ["to_tsvector('english', {0})", "to_tsvector('simple', {0})"]

# The types with values that a GIN index takes apart.
LISTED = ("integer[]", "text[]", "mood[]", "jsonb", "tsvector")


def domains_of(kind):
    """The domains whose values are of a type."""
    direct = [name for name, (base, _) in DOMAINS.items() if base == kind]
    return direct + [name for base in direct for name in domains_of(base)]


class Table:
    """A table, or a view that takes changes."""

    def __init__(self, name, columns, sizes=None, domains=None, base=None):
        self.name = name
        self.base = base or name  # The table that a change of a view changes.
        self.columns = columns  # Pairs of a name and a type.
        self.sizes = sizes or {}  # The types of the columns that have smaller numbers.
        self.domains = domains or {}  # Those of columns that have one.
        self.has_key = True  # Whether each `id` is there once.
        self.has_partitions = False
        self.generated = []  # Columns that no statement gives a value.
        self.conditions = []  # Those of its indexes.
        self.unique = []  # What ON CONFLICT can name beside the key.

    def declared(self, name, kind, side):
        """The type of a column, as CREATE TABLE has it."""
        return self.domains.get(name) or self.sizes.get(name, TYPES[kind][side])

    def scope(self, prefix=""):
        """The columns. PostgreSQL has no operator between arrays of two sizes of numbers."""
        nodes = []
        for name, kind in self.columns + self.generated:
            text = prefix + name
            is_small = self.sizes.get(name, "").endswith("[]")
            nodes.append(Node(kind, text, (), f"{text}::BIGINT[]" if is_small else text))
        return nodes


class Generator:
    def __init__(self, seed):
        self.random = random.Random(seed)
        self.tables = []
        self.stored = []  # Materialized views.
        self.prepared = []  # The name, the kind of the answer and the types of each.
        self.has_policies = False
        self.names = 0
        self.has_log = False

    # ── Values ──

    def literal(self, kind):
        value = self.random.choice(VALUES[kind])
        if kind in ("integer", "numeric"):
            return (
                Node(kind, f"({value})" if value[0] == "-" else value)
                if len(value) < 9
                else self.cast_literal(kind, value)
            )
        if kind == "boolean":
            return Node(kind, value)
        if kind in ("text", "mood", "code") and self.random.random() < 0.3:
            return Node(kind, f"'{value}'")
        return self.cast_literal(kind, value)

    def cast_literal(self, kind, value):
        forms = [f"CAST('{quoted(value)}' AS TYPE)"]
        forms.append(f"('{quoted(value)}'::TYPE)")
        if not kind.endswith("[]"):
            forms.append(f"TYPE '{quoted(value)}'")
            forms.append(f"$${value}$$::TYPE")
        text, pg = typed(kind, self.random.choice(forms))
        return Node(kind, text, (), pg)

    def special(self, kind, depth, scope):
        """A value for a place that does not take all values of a type."""
        choose = self.random.choice
        number = lambda values: Node("fixed", choose(values))
        if kind == "small":
            return self.small("integer", "1000", depth, scope)
        if kind == "small_numeric":
            return self.small("numeric", "1000000", depth, scope)
        if kind == "small_real":
            inner = self.expression("real", depth - 1, scope)
            return Node("fixed", "(CASE WHEN abs({0}) < 1e9 THEN {0} END)", [inner])
        if kind == "exact_real":
            # The sum of others depends on the order of the rows, and UNION tells two apart.
            inner = self.expression("real", depth - 1, scope)
            return Node("fixed", "(CASE WHEN abs({0}) < 1e9 THEN trunc({0}) / 8 END)", [inner])
        if kind == "int4":
            return number(["0", "1", "2", "3", "(-1)", "(-2)", "5"])
        if kind == "count":
            return number(["0", "1", "2", "3", "5"])
        if kind == "position":
            return number(["1", "2", "3", "4"])
        if kind == "nonzero":
            return number(["1", "2", "3", "(-2)", "7"])
        if kind == "nonzero_numeric":
            return number(["1", "2.0", "0.3", "(-7)", "1.25"])
        if kind == "nonzero_real":
            text, pg = typed("real", f"CAST('{choose(['2', '0.5', '-3', '7'])}' AS TYPE)")
            return Node("fixed", text, (), pg)
        if kind == "key":
            return number(["'a'", "'b'", "'c'", "'z'", "''"])
        if kind == "short":
            return number(["''", "'x'", "'ab'", "','", "'가'"])
        if kind == "like":
            return number(
                ["'%'", "'a%'", "'%b'", "'_'", "'%a_%'", "'a\\_c'", "''", "'%가%'", "'B%'"]
            )
        if kind == "pattern":
            return number(
                [
                    "'a'",
                    "'^a'",
                    "'b$'",
                    "'[a-c]+'",
                    "'(a|b)b?'",
                    "'.'",
                    "'\\d'",
                    "'x*'",
                    "'\\s'",
                    "'가'",
                ]
            )
        if kind == "label":
            return Node("fixed", f"'{choose(MOODS)}'")
        if kind == "labels":
            return Node("fixed", quoted(f"'{choose(VALUES['mood[]'])}'"))
        if kind == "mood_text":
            return Node("fixed", "CAST({0} AS TEXT)", [self.expression("mood", depth, scope)])
        if kind == "query_text":
            text = choose(QUERY_TEXTS)
            return Node("fixed", self.random.choice([f"'{text}'::TEXT", f"CAST('{text}' AS TEXT)"]))
        if kind == "query_literal":
            return Node("fixed", quoted(f"'{choose(VALUES['tsquery'])}'"))
        if kind == "weight":
            return number(["'A'", "'b'", "'C'", "'D'"])
        if kind == "typed_text":
            inner = self.expression("text", depth, scope)
            return Node("fixed", "CAST({0} AS TEXT)", [inner])
        if kind == "any":
            return self.expression(choose(list(TYPES)), depth, scope)
        raise KeyError(kind)

    def small(self, kind, limit, depth, scope):
        inner = self.expression(kind, depth - 1, scope)
        return Node("fixed", "({0} % " + limit + ")", [inner])

    def expression(self, kind, depth, scope):
        columns = [column for column in scope if column.type == kind]
        chance = self.random.random()
        if depth <= 0 or chance < 0.25:
            if columns and self.random.random() < 0.75:
                return self.random.choice(columns)
            return self.null(kind) if self.random.random() < 0.08 else self.literal(kind)
        if chance < 0.40:
            return self.generic(kind, depth, scope)
        if kind == "boolean" and chance < 0.75:
            return self.condition(depth, scope)
        return self.rule(self.random.choice(RULES[kind]), kind, depth, scope)

    def typed_expression(self, kind, depth, scope):
        """An expression whose type is `kind` where nothing around it says so."""
        text, pg = typed(kind, "CAST({0} AS TYPE)")
        return Node(kind, text, [self.expression(kind, depth, scope)], pg)

    def null(self, kind):
        text, pg = typed(kind, "CAST(NULL AS TYPE)")
        return Node(kind, text, (), pg)

    def rule(self, rule, kind, depth, scope):
        children = [self.argument(place, depth - 1, scope) for place in rule[1]]
        return Node(kind, rule[0], children, rule[2] if len(rule) > 2 else None)

    def argument(self, kind, depth, scope):
        return (
            self.expression(kind, depth, scope)
            if kind in TYPES
            else self.special(kind, depth, scope)
        )

    def generic(self, kind, depth, scope):
        value = lambda: self.expression(kind, depth - 1, scope)
        choice = self.random.choice([0, 1, 2, 5, 6, 7] if kind in SEARCHED else range(8))
        if choice == 0:
            return Node(
                kind,
                "CASE WHEN {0} THEN {1} ELSE {2} END",
                [self.expression("boolean", depth - 1, scope), value(), value()],
            )
        if choice == 1:
            return Node(
                kind,
                "CASE WHEN {0} THEN {1} WHEN {2} THEN {3} END",
                [
                    self.expression("boolean", depth - 1, scope),
                    value(),
                    self.expression("boolean", depth - 1, scope),
                    value(),
                ],
            )
        if choice == 2:
            return Node(kind, "coalesce({0}, {1})", [value(), value()])
        if choice == 3:
            return Node(kind, "nullif({0}, {1})", [value(), value()])
        if choice == 4:
            return Node(
                kind,
                self.random.choice(["greatest", "least"]) + "({0}, {1}, {2})",
                [value(), value(), value()],
            )
        if choice == 5 and kind != "real":
            text, pg = typed(kind, "CAST(CAST({0} AS TEXT) AS TYPE)")
            return Node(kind, text, [value()], pg)
        if choice == 6 and self.tables:
            return self.scalar_subquery(kind, depth, scope)
        subject = self.random.choice(["integer", "text"])
        return Node(
            kind,
            "CASE {0} WHEN {1} THEN {2} ELSE {3} END",
            [
                self.expression(subject, depth - 1, scope),
                self.expression(subject, 0, scope),
                value(),
                value(),
            ],
        )

    def simple_condition(self, scope):
        """A column and a value, as an index serves it, or two of them."""
        column = self.random.choice(scope)
        parts = [self.about(column)]
        known = self.known_condition(column, scope) if self.random.random() < 0.3 else None
        if known:
            return Node("boolean", "({0} AND {1})", [parts[0], known])
        if self.random.random() < 0.4:
            parts.append(self.about(self.random.choice([column, self.random.choice(scope)])))
        joined = self.random.choice([" AND ", " AND ", " OR "]).join(
            "{%d}" % i for i in range(len(parts))
        )
        return Node("boolean", f"({joined})", parts)

    def known_condition(self, column, scope):
        """The condition of an index of the table that a column is from."""
        prefix = column.text.rpartition(".")[0]
        own = {
            other.text.rpartition(".")[2]: other
            for other in scope
            if other.text.rpartition(".")[0] == prefix
        }
        tables = [
            table
            for table in self.tables
            if table.conditions
            and all(name in own and own[name].type == kind for name, kind in table.columns)
        ]
        if not tables:
            return None
        return moved(self.random.choice(self.random.choice(tables).conditions), own)

    def about(self, column):
        if column.type in INDEXED and self.random.random() < 0.25:
            text, kind = self.random.choice(INDEXED[column.type])
            column = Node(kind, text, [column])
        kind = column.type
        value = lambda: self.literal(kind)
        if kind == "text" and self.random.random() < 0.1:
            text = self.random.choice(SEARCHED_TEXTS)
            query = self.expression("tsquery", self.random.choice([0, 1, 2]), [])
            return Node("boolean", text + " @@ {1}", [column, query])
        if kind == "tsvector":
            if self.random.random() < 0.1:
                return Node("boolean", "{0} IS NOT NULL", [column])
            query = self.expression("tsquery", self.random.choice([0, 1, 2]), [])
            return Node("boolean", "{0} @@ {1}", [column, query])
        if kind in LISTED and self.random.random() < 0.5:
            return Node("boolean", "{0} @> {1}", [column, value()])
        choice = self.random.randrange(8)
        if choice < 4:
            sides = [column, value()]
            if choice == 3:
                sides.reverse()
            return Node(
                "boolean", "{0} " + self.random.choice(COMPARISONS + ["=", "="]) + " {1}", sides
            )
        if choice == 4:
            return Node("boolean", "{0} BETWEEN {1} AND {2}", [column, value(), value()])
        if choice == 5:
            return Node("boolean", "{0} IN ({1}, {2})", [column, value(), value()])
        if choice == 6:
            return Node("boolean", "{0} IS " + self.random.choice(["", "NOT "]) + "NULL", [column])
        return Node("boolean", "{0} NOT IN ({1}, {2})", [column, value(), value()])

    def condition(self, depth, scope):
        if scope and self.random.random() < 0.3:
            return self.simple_condition(scope)
        kind = self.random.choice(COLUMN_TYPES)
        value = lambda: self.expression(kind, depth - 1, scope)
        choice = self.random.randrange(11)
        if choice < 3:
            return Node(
                "boolean", "({0} " + self.random.choice(COMPARISONS) + " {1})", [value(), value()]
            )
        if choice == 3:
            return Node(
                "boolean", "({0} IS " + self.random.choice(["", "NOT "]) + "NULL)", [value()]
            )
        if choice == 4:
            return Node(
                "boolean",
                "({0} " + self.random.choice(["", "NOT "]) + "BETWEEN {1} AND {2})",
                # PostgreSQL compares a text twice, and it can be a mood one time only.
                [self.typed_expression(kind, depth - 1, scope), value(), value()],
            )
        if choice == 5:
            return Node(
                "boolean",
                "({0} " + self.random.choice(["", "NOT "]) + "IN ({1}, {2}, {3}))",
                [value(), value(), value(), value()],
            )
        if choice == 6:
            return Node(
                "boolean",
                "({0} IS " + self.random.choice(["", "NOT "]) + "DISTINCT FROM {1})",
                [value(), value()],
            )
        if not self.tables:
            return Node("boolean", "({0} = {1})", [value(), value()])
        table, alias, inner = self.source()
        condition = self.expression("boolean", depth - 1, inner + scope)
        if choice == 7:
            return Node(
                "boolean",
                self.random.choice(["", "NOT "])
                + "EXISTS (SELECT 1 FROM "
                + table.name
                + " "
                + alias
                + " WHERE {0})",
                [condition],
            )
        found = self.expression(kind, 0, inner)
        if choice == 9:
            operator = self.random.choice(COMPARISONS) + self.random.choice([" ANY ", " ALL "])
            return Node(
                "boolean",
                "({0} " + operator + f"(SELECT {{1}} FROM {table.name} {alias} WHERE {{2}}))",
                [value(), found, condition],
            )
        if choice == 10:
            other = self.random.choice(COLUMN_TYPES)
            values = [value(), self.expression(other, depth - 1, scope)]
            return Node(
                "boolean",
                "(({0}, {1}) "
                + self.random.choice(["", "NOT "])
                + f"IN (SELECT {{2}}, {{3}} FROM {table.name} {alias} WHERE {{4}}))",
                values + [found, self.expression(other, 0, inner), condition],
            )
        return Node(
            "boolean",
            "({0} "
            + self.random.choice(["", "NOT "])
            + "IN (SELECT {1} FROM "
            + table.name
            + " "
            + alias
            + " WHERE {2}))",
            [value(), found, condition],
        )

    def source(self, has_key=False):
        tables = self.tables + self.stored
        table = self.random.choice([t for t in tables if t.has_key or not has_key])
        self.names += 1
        alias = f"s{self.names}"
        return table, alias, table.scope(f"{alias}.")

    def scalar_subquery(self, kind, depth, scope):
        table, alias, inner = self.source()
        condition = self.expression("boolean", depth - 1, inner + scope)
        if kind in ("integer[]", "text[]", "mood[]") and self.random.random() < 0.5:
            element = self.typed_expression(kind[:-2], 0, inner + scope)
            query = f"ARRAY(SELECT {{0}} FROM {table.name} {alias} WHERE {{1}} ORDER BY 1)"
            return Node(kind, query, [element, condition])
        rule = self.random.choice(AGGREGATES[kind])
        children = [self.argument(place, 0, inner) for place in rule[1]] + [condition]
        head, name = "", table.name
        if self.random.random() < 0.15:
            self.names += 1
            name = f"w{self.names}"
            number = len(children)
            head = f"WITH {name} AS (SELECT * FROM {table.name} {alias} WHERE {{{number}}}) "
            children.append(self.expression("boolean", 1, inner + scope))
        place = len(rule[1])
        query = f"({head}SELECT {rule[0]} FROM {name} {alias} WHERE {{{place}}})"
        return Node(kind, query, children)

    # ── Statements ──

    def create_tables(self):
        labels = ", ".join(f"'{label}'" for label in MOODS)
        statements = [Node("run", f"CREATE TYPE mood AS ENUM ({labels})")]
        for domain, (kind, rest) in DOMAINS.items():
            base = TYPES[kind] if kind in TYPES else (kind, kind)
            texts = [f"CREATE DOMAIN {domain} AS {base[side]} {rest}" for side in (0, 1)]
            statements.append(Node("run", texts[0], (), texts[1]))
        for name in ("t", "u"):
            columns = [("id", "integer")]
            for i in range(self.random.randint(3, 6)):
                columns.append((f"c{i}", self.random.choice(COLUMN_TYPES + ["tsvector"])))
            sizes = {
                column: self.size(kind)
                for column, kind in columns
                if kind in ("integer", "integer[]", "numeric") and self.random.random() < 0.5
            }
            domains = {
                column: self.random.choice(fitting)
                for column, kind in columns[1:]
                if (fitting := domains_of(kind))
                and column not in sizes
                and self.random.random() < 0.3
            }
            table = Table(name, columns, sizes, domains)
            extra = self.constraints(table)
            key, place, parts_of_it = "id", "", []
            if self.random.random() < 0.25:
                key, place, parts_of_it = self.partitions(table)
                table.has_key = key == "id"
                table.has_partitions = True
                extra = [rule for rule in extra if not rule.startswith("UNIQUE")]
            if key:
                extra.append(f"PRIMARY KEY ({key})")
            values = []
            if self.random.random() < 0.2:
                kind = self.random.choice(["integer", "text", "boolean", "numeric"])
                values.append(self.fixed_expression(kind, table.scope()))
                rule = f"g {TYPES[kind][0]} GENERATED ALWAYS AS ({{0}}) STORED"
                extra.insert(0, rule)
                table.generated.append(("g", kind))
            texts = []
            for side in (0, 1):
                parts = [f"{own} {table.declared(own, kind, side)}" for own, kind in columns]
                texts.append(f"CREATE TABLE {name} ({', '.join(parts + extra)}){place}")
            statements.append(Node("run", texts[0], values, texts[1]))
            statements += parts_of_it
            for _ in range(self.random.randint(0, 3)):
                statements += self.index(table)
            if self.random.random() < 0.5:
                rows = [self.row(table, i) for i in range(1, self.random.randint(2, 14))]
                statements.append(
                    Node(
                        "run",
                        f"INSERT INTO {name} VALUES "
                        + ", ".join("{%d}" % i for i in range(len(rows))),
                        rows,
                    )
                )
            else:
                for i in range(1, self.random.randint(2, 25)):
                    statements.append(
                        Node("run", f"INSERT INTO {name} VALUES {{0}}", [self.row(table, i)])
                    )
            self.tables.append(table)
            if self.random.random() < 0.3:
                statements += self.more_rows(table)
        for table in self.tables:
            if self.random.random() < 0.25:
                statements += self.triggers(table)
        self.has_policies = self.random.random() < 0.15
        if self.has_policies:
            statements += self.policies()
        for _ in range(self.random.choice([0, 0, 1, 2])):
            statements.append(self.view())
            if self.has_policies:
                text = f"GRANT ALL ON {self.tables[-1].name} TO {READER}"
                statements.append(Node("run", text))
        if self.has_policies:
            # Silica has the policies for the owner too.
            statements.append(Node("run", f"SET ROLE {READER}"))
        elif self.random.random() < 0.25:
            statements += self.stored_view()
        return statements

    def more_rows(self, table):
        """Mixes the values of the rows, for the ways to read and to join that only pay for many."""
        names = ["id"] + [column for column, _ in table.columns[1:]]
        values = ["100 + row_number() OVER (ORDER BY a.id, b.id)"]
        values += [f"{self.random.choice('ab')}.{name}" for name in names[1:]]
        text = f"INSERT INTO {table.name} ({', '.join(names)}) SELECT {', '.join(values)}"
        text += f" FROM {table.name} a, {table.name} b"
        text += f" WHERE (a.id * 7 + b.id) % {self.random.choice([2, 3, 5])} = 0"
        text += f" ORDER BY a.id, b.id LIMIT {self.random.choice([50, 90, 150])}"
        statements = [Node("run", text + " ON CONFLICT DO NOTHING")]
        if self.random.random() < 0.5:
            statements.append(Node("run", f"ANALYZE {table.name}"))
        return statements

    def policies(self):
        """What lets another role see and change some of the rows."""
        statements = [Node("run", f"GRANT ALL ON SCHEMA public TO {READER}")]
        if self.has_log:
            statements.append(Node("run", f"GRANT ALL ON log TO {READER}"))
        for table in self.tables:
            statements.append(Node("run", f"GRANT ALL ON {table.name} TO {READER}"))
            if self.random.random() < 0.25:
                continue
            statements.append(Node("run", f"ALTER TABLE {table.name} ENABLE ROW LEVEL SECURITY"))
            for i in range(self.random.choice([1, 2, 2, 3])):
                statements.append(self.policy(table, is_first=i == 0))
        return statements

    def policy(self, table, is_first):
        self.names += 1
        command = self.random.choice(["", "", "SELECT", "INSERT", "UPDATE", "DELETE"])
        text = f"CREATE POLICY p{self.names} ON {table.name}"
        if is_first and self.random.random() < 0.9:
            command = ""  # Without one that gives rows nobody sees any.
        else:
            text += self.random.choice(["", "", "", " AS RESTRICTIVE"])
            text += f" FOR {command}" if command else ""
            # The role belongs to the second one of these and not to the last one.
            others = [f" TO {READER}", " TO pg_read_all_settings", " TO pg_read_all_data"]
            text += self.random.choice(["", ""] + others)
        children = []
        for word in ("USING", "WITH CHECK"):
            is_taken = command != "INSERT" if word == "USING" else command not in ("SELECT", "DELETE")
            if not is_taken or word == "WITH CHECK" and self.random.random() < 0.5:
                continue
            condition = self.policy_condition(table)
            # Most of the rows are seen.
            own = self.random.choice(["({%d}) IS NOT FALSE", "({%d}) OR id %% 3 <> 0", "{%d}"])
            text += f" {word} ({own % len(children)})"
            children.append(condition)
        return Node("run", text, children)

    def policy_condition(self, table):
        scope = table.scope()
        if self.random.random() < 0.6:
            return self.simple_condition(scope)
        # A policy that reads its own table has no end.
        tables = self.tables
        self.tables = [other for other in tables if other is not table and table.name == "t"]
        condition = self.expression("boolean", 1, scope)
        self.tables = tables
        return condition

    def stored_view(self):
        """A materialized view, whose rows stay as they are until a REFRESH."""
        table = self.random.choice(self.tables)
        self.names += 1
        name = f"m{self.names}"
        kinds = [self.random.choice(COLUMN_TYPES) for _ in range(self.random.randint(1, 3))]
        scope = table.scope()
        values = [self.typed_expression(kind, 2, scope) for kind in kinds]
        columns = [f"{{{i}}} AS c{i}" for i in range(len(kinds))]
        view = Table(name, [("id", "integer")] + [(f"c{i}", kind) for i, kind in enumerate(kinds)])
        view.has_key = table.has_key
        text = f"SELECT CAST(id AS BIGINT) AS id, {', '.join(columns)} FROM {table.name}"
        if self.random.random() < 0.5:
            text += f" WHERE {{{len(values)}}}"
            values.append(self.simple_condition(scope))
        text = f"CREATE MATERIALIZED VIEW {name} AS {text}"
        is_filled = self.random.random() < 0.9
        text += "" if is_filled else " WITH NO DATA"
        statements = [Node("run", text, values)]
        if view.has_key and self.random.random() < 0.6:
            statements.append(Node("run", f"CREATE UNIQUE INDEX {name}_id ON {name} (id)"))
        statements += self.index(view)
        self.stored.append(view)
        return statements

    def refresh(self):
        name = self.random.choice(self.stored).name
        word = self.random.choice(["", "", "CONCURRENTLY "])
        return [
            Node("run", f"REFRESH MATERIALIZED VIEW {word}{name}"),
            Node("select", f"SELECT * FROM {name}"),
        ]

    def triggers(self, table):
        """Triggers that change the new rows of a table, leave some out, or write into `log`."""
        statements = []
        if not self.has_log:
            self.has_log = True
            columns = "what TEXT, place TEXT, id BIGINT, old TEXT, new TEXT"
            statements.append(Node("run", f"CREATE TABLE log ({columns})"))
        for _ in range(self.random.choice([1, 1, 2])):
            self.names += 1
            name = f"g{self.names}"
            make = self.random.choice([self.changing_trigger, self.row_trigger, self.table_trigger])
            when, body = make(table)
            head = f"CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $fn$ BEGIN "
            text = head + body.text + " END $fn$"
            statements.append(Node("run", text, body.children, head + body.pg + " END $fn$"))
            places = when.text.replace("@", table.name, 1) + f" EXECUTE FUNCTION {name}()"
            text = f"CREATE TRIGGER {name} {places}"
            statements.append(Node("run", text, when.children))
        return statements

    def changing_trigger(self, table):
        new = table.scope("NEW.")
        name, kind = self.random.choice(table.columns[1:])
        children = [self.fitting(table, name, self.expression(kind, 1, new))]
        text = f"NEW.{name} := {{0}}; "
        if self.random.random() < 0.3:
            children.append(self.simple_condition(new))
            text += "IF {1} THEN RETURN NULL; END IF; "
        events = self.random.choice(["INSERT", "UPDATE", "INSERT OR UPDATE", f"UPDATE OF {name}"])
        when = f"BEFORE {events} ON @ FOR EACH ROW"
        conditions = []
        if self.random.random() < 0.4:
            conditions.append(self.simple_condition(new))
            when += " WHEN ({0})"
        return Node("when", when, conditions), Node("body", text + "RETURN NEW;", children)

    def row_trigger(self, table):
        name, _ = self.random.choice(table.columns[1:])
        events = self.random.choice(["INSERT OR UPDATE OR DELETE", "UPDATE", "DELETE OR INSERT"])
        values = f"TG_OP, TG_TABLE_NAME, coalesce(NEW.id, OLD.id), OLD.{name}, NEW.{name}"
        when = f"{self.random.choice(['AFTER', 'AFTER', 'BEFORE'])} {events} ON @ FOR EACH ROW"
        text = f"INSERT INTO log VALUES ({values}); "
        text += "IF TG_OP = 'DELETE' THEN RETURN OLD; END IF; RETURN NEW;"
        return Node("when", when), Node("body", text)

    def table_trigger(self, table):
        name, _ = self.random.choice(table.columns[1:])
        event = self.random.choice(["INSERT", "UPDATE", "DELETE"])
        kind = "OLD" if event == "DELETE" else self.random.choice(["NEW", "NEW", "OLD"])
        if event == "INSERT":
            kind = "NEW"
        when = f"AFTER {event} ON @ REFERENCING {kind} TABLE AS rows FOR EACH STATEMENT"
        values = f"TG_OP, TG_TABLE_NAME, count(*), min(id)::text, count({name})::text"
        text = f"INSERT INTO log SELECT {values} FROM rows; RETURN NULL;"
        return Node("when", when), Node("body", text)

    def fixed_expression(self, kind, scope):
        """An expression whose value does not depend on settings such as the time zone."""
        numbers = [column for column in scope if column.type == "integer"]
        texts = [column for column in scope if column.type == "text"]
        number = self.random.choice(numbers)
        if texts and self.random.random() < 0.5:
            text = self.random.choice(texts)
            forms = {
                "integer": "length({0})",
                "text": "upper({0}) || '!'",
                "boolean": "{0} LIKE 'a%'",
                "numeric": "length({0}) * 1.5",
            }
            return Node(kind, forms[kind], [text])
        forms = {
            "integer": "{0} % 7 + 1",
            "text": "CASE WHEN {0} > 1 THEN 'many' END",
            "boolean": "{0} IS NULL",
            "numeric": "coalesce({0} % 100, 0) / 8.0",
        }
        return Node(kind, forms[kind], [number])

    def partitions(self, table):
        """The primary key of a table that has its rows in partitions, what stands behind its
        columns, and the partitions. Without some of them, rows have no place."""
        name, kind = self.random.choice(
            [pair for pair in table.columns if pair[1] in PARTITIONED]
        )
        needs_key = table.name == "u" and not self.tables[0].has_key
        if needs_key or name in table.domains:
            name, kind = "id", "integer"
        key = "id" if name == "id" else self.random.choice(["", f"id, {name}", f"{name}, id"])
        # The hash of an enum is another one in Silica.
        methods = ["RANGE", "LIST"] if kind == "mood" else ["RANGE", "LIST", "HASH"]
        method = self.random.choice(methods)
        new = f"CREATE TABLE {table.name}_{{}} PARTITION OF {table.name} "
        if method == "HASH":
            count = self.random.choice([2, 3])
            texts = [f"FOR VALUES WITH (MODULUS {count}, REMAINDER {i})" for i in range(count)]
        elif method == "LIST":
            values = [f"'{value}'" for value in PARTITIONED[kind]]
            if name == "id":
                values = [str(number) for number in range(1, 15)]
            values += ["NULL"] if not key else []
            self.random.shuffle(values)
            middle = self.random.randint(1, len(values) - 1)
            lists = [", ".join(part) for part in (values[:middle], values[middle:])]
            texts = [f"FOR VALUES IN ({part})" for part in lists]
        else:
            edges = [f"'{value}'" for value in PARTITIONED[kind]]
            if name == "id":
                edges = [str(number) for number in sorted(self.random.sample(range(1, 20), 2))]
            edges = ["MINVALUE", *edges, "MAXVALUE"]
            texts = [f"FOR VALUES FROM ({a}) TO ({b})" for a, b in zip(edges, edges[1:])]
        if method != "HASH":
            if self.random.random() < 0.3:
                texts.pop(self.random.randrange(len(texts)))
            if self.random.random() < 0.6:
                texts.append("DEFAULT")
        statements = [Node("run", new.format(i) + text) for i, text in enumerate(texts)]
        if self.random.random() < 0.2:
            last = len(statements) - 1
            statements[last] = Node("run", statements[last].text + " PARTITION BY HASH (id)")
            for i in range(2):
                text = f"CREATE TABLE {table.name}_{last}_{i} PARTITION OF {table.name}_{last} "
                text += f"FOR VALUES WITH (MODULUS 2, REMAINDER {i})"
                statements.append(Node("run", text))
        return key, f" PARTITION BY {method} ({name})", statements

    def view(self):
        """A view of a table, or of another view, that takes changes."""
        table = self.random.choice(self.tables)
        self.names += 1
        name = f"v{self.names}"
        others = table.columns[1:]
        columns = self.random.sample(others, self.random.randint(3, len(others)))
        columns = [table.columns[0], *columns]
        kept = {column for column, _ in columns}
        view = Table(
            name,
            columns,
            {column: size for column, size in table.sizes.items() if column in kept},
            {column: domain for column, domain in table.domains.items() if column in kept},
            table.base,
        )
        options = " WITH (security_invoker = true)" if self.has_policies else ""
        text = f"CREATE VIEW {name}{options} AS SELECT {', '.join(name for name, _ in columns)}"
        text += f" FROM {table.name}"
        conditions = []
        if self.random.random() < 0.7:
            scope = table.scope()
            conditions.append(self.simple_condition(scope))
            text += " WHERE {0}"
        check = ["", "", " WITH CHECK OPTION", " WITH LOCAL CHECK OPTION"]
        view.has_key = table.has_key
        self.tables.append(view)
        return Node("run", text + self.random.choice(check), conditions)

    def index(self, table):
        """An index of a column or of expressions, for all rows or for some."""
        lists = [name for name, kind in table.columns if kind in LISTED]
        simple = [pair for pair in table.columns[1:] if pair[1] not in LISTED]
        is_list = bool(lists) and (not simple or self.random.random() < 0.3)
        if not is_list and not simple:
            return []
        self.names += 1
        parts = []
        width = min(len(simple), self.random.choice([1, 1, 2]))
        for name, kind in [] if is_list else self.random.sample(simple, width):
            if kind in INDEXED and self.random.random() < 0.4:
                name = self.random.choice(INDEXED[kind])[0].format(name)
            parts.append(name)
        # A part of the primary key makes a unique index that has some rows left.
        if not is_list and self.random.random() < 0.3:
            parts.append("(id % 4)")
        texts = [name for name, kind in table.columns if kind == "text"]
        if texts and self.random.random() < 0.15:
            is_list = True
            lists = [self.random.choice(SEARCHED_TEXTS).format(name) for name in texts]
        columns = f"USING gin ({self.random.choice(lists)})" if is_list else f"({', '.join(parts)})"
        condition = None
        if self.random.random() < 0.5:
            name, kind = self.random.choice(table.columns)
            condition = self.about(Node(kind, name))
            table.conditions.append(condition)
        where = " WHERE ({0})" if condition else ""
        children = [condition] if condition else []
        unique = "UNIQUE " if not is_list and self.random.random() < 0.3 else ""
        if unique:
            table.unique.append((columns + where, children))
        text = f"CREATE {unique}INDEX i{self.names} ON {table.name} {columns}{where}"
        return [Node("run", text, children)]

    def constraints(self, table):
        """Constraints that some of the rows break."""
        makers = (self.unique, self.check)
        return [make(table) for make in makers if self.random.random() < 0.3]

    def unique(self, table):
        simple = [name for name, kind in table.columns if "[]" not in kind and kind not in SEARCHED]
        names = self.random.sample(simple, min(len(simple), self.random.randint(1, 2)))
        return f"UNIQUE ({', '.join(names)})"

    def check(self, table):
        numbers = [name for name, kind in table.columns if kind in ("integer", "numeric", "real")]
        operator = self.random.choice(COMPARISONS)
        number = self.random.choice(["0", "1", "3"])
        return f"CHECK ({self.random.choice(numbers)} {operator} {number})"

    def other_constraint(self):
        """A new constraint for rows that can break it, or one less."""
        table = self.random.choice(self.tables)
        if self.random.random() < 0.3:
            rule = f"DROP CONSTRAINT IF EXISTS c{self.random.randint(1, self.names + 1)}"
        else:
            self.names += 1
            make = self.random.choice([self.unique, self.check, self.foreign_key])
            rule = f"ADD CONSTRAINT c{self.names} {make(table)}"
        return Node("run", f"ALTER TABLE {table.name} {rule}")

    def foreign_key(self, table):
        numbers = [name for name, kind in table.columns if kind == "integer"]
        rule = f"FOREIGN KEY ({self.random.choice(numbers)})"
        rule += f" REFERENCES {self.random.choice(self.tables).name} (id)"
        for event in ("DELETE", "UPDATE"):
            if self.random.random() < 0.5:
                rule += f" ON {event} {self.random.choice(ACTIONS)}"
        rule += self.random.choice(["", " DEFERRABLE", " DEFERRABLE INITIALLY DEFERRED"])
        # Most of the rows that are there break it. PostgreSQL has this not for partitions.
        is_valid = table.has_partitions or self.random.random() < 0.2
        return rule + ("" if is_valid else " NOT VALID")

    def new_values(self):
        """ALTER COLUMN ... TYPE for columns that keep their type and get other values."""
        table = self.random.choice(self.tables)
        columns = self.random.sample(table.columns[1:], self.random.randint(1, 3))
        scope = table.scope()
        values = [
            self.fitting(table, name, self.typed_expression(kind, 2, scope))
            for name, kind in columns
        ]
        self.names += 1
        rule = self.random.choice(
            [
                f"DROP CONSTRAINT IF EXISTS c{self.random.randint(1, self.names)}",
                f"ADD CONSTRAINT c{self.names} {self.check(table)}",
                f"ALTER {columns[0][0]} SET NOT NULL",
                f"ALTER {columns[0][0]} DROP NOT NULL",
            ]
        )
        texts = []
        for side in (0, 1):
            actions = [
                f"ALTER {name} TYPE {table.declared(name, kind, side)} USING {{{i}}}"
                for i, (name, kind) in enumerate(columns)
            ]
            actions.insert(0, rule)
            texts.append(f"ALTER TABLE {table.name} {', '.join(actions)}")
        return Node("run", texts[0], values, texts[1])

    def size(self, kind):
        """A smaller type for a column. The sum of a few values can be too large for it."""
        if kind == "numeric":
            return "NUMERIC(5, 2)"
        return self.random.choice(["SMALLINT", "INTEGER"]) + kind.removeprefix("integer")

    def fitting(self, table, name, value):
        """The value for a column. Few of them are too large for it."""
        size = table.sizes.get(name)
        if self.random.random() < 0.02:
            return value
        if value.type == "mood" and value.children:
            # PostgreSQL makes a TEXT of something like coalesce('ok', 'B').
            return Node("mood", "CAST({0} AS mood)", [value])
        if size is None:
            return value
        if size.endswith("[]"):
            return Node("fixed", "(CASE WHEN 1000 > ALL({0}) THEN {0} END)", [value])
        return Node("fixed", "({0} % 1000)", [value])

    def row(self, table, number):
        values = []
        for name, kind in table.columns:
            if name == "id":
                values.append(Node("fixed", str(number)))
            else:
                value = self.null(kind) if self.random.random() < 0.2 else self.literal(kind)
                values.append(self.fitting(table, name, value))
        return Node("fixed", "(" + ", ".join("{%d}" % i for i in range(len(values))) + ")", values)

    def from_clause(self, depth):
        """A node with the tables, and their columns."""
        if self.random.random() < 0.08:
            return self.tied_tables()
        node, scope = self.joined_tables(depth, self.random.choice([0, 0, 1, 1, 2]))
        if self.random.random() < 0.1:
            right, columns = self.joined_tables(depth, self.random.choice([0, 1, 1]))
            node, scope = Node("from", "{0}, {1}", [node, right]), scope + columns
        return node, scope

    def tied_tables(self):
        """Tables that are best joined in another order than the one of FROM."""
        tables = [self.table() for _ in range(self.random.choice([3, 3, 4]))]
        keys = [[c for c in columns if c.type == "integer"] for _, columns in tables]
        last = len(tables) - 1
        ties = [
            Node("on", "({0} = {1})", [self.random.choice(keys[i]), self.random.choice(keys[last])])
            for i in range(last)
        ]
        text = " CROSS JOIN ".join(f"{{{i}}}" for i in range(last))
        text += f" JOIN {{{last}}} ON "
        text += " AND ".join(f"{{{last + 1 + i}}}" for i in range(last))
        scope = [column for _, columns in tables for column in columns]
        return Node("from", text, [table for table, _ in tables] + ties), scope

    def joined_tables(self, depth, joins):
        """A table, and as many others that are joined to it."""
        node, scope = self.table()
        has_one_id = True  # Whether `id` alone means one column, so that USING can take it.
        for _ in range(joins):
            if has_one_id and self.random.random() < 0.15:
                node, scope = self.join_using(node, scope)
                continue
            has_one_id = False
            if self.random.random() < 0.1:
                right, columns = self.lateral(depth, scope)
                join = self.random.choice([" CROSS JOIN ", " JOIN ", " LEFT JOIN "])
                children = [node, right]
                if join != " CROSS JOIN ":
                    children.append(self.expression("boolean", depth, scope + columns))
                on = " ON {2}" if len(children) == 3 else ""
                node = Node("from", "{0}" + join + "{1}" + on, children)
                scope = scope + columns
                continue
            if self.random.random() < 0.1:
                right, columns = self.joined_tables(depth, 1)
                right = Node("from", "({0})", [right])
            else:
                right, columns = self.table()
            join = self.random.choice(
                ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN", "CROSS JOIN", "LEFT JOIN"]
            )
            if join == "CROSS JOIN":
                node = Node("from", "{0} CROSS JOIN {1}", [node, right])
            else:
                on = self.join_condition(depth, join, scope, columns)
                node = Node("from", "{0} " + join + " {1} ON {2}", [node, right, on])
            scope = scope + columns
        return node, scope

    def join_using(self, node, scope):
        """`node` with one more table, and the column that both share."""
        right, columns = self.table()
        self.names += 1
        shared = f"j{self.names}"
        join = self.random.choice(["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"])
        text = f"{{0}} {join} {{1}} USING (id) AS {shared}"
        columns = [*columns, Node("integer", f"{shared}.id")]
        return Node("from", text, [node, right]), scope + columns

    def lateral(self, depth, scope):
        """A query or a function that reads the tables in `scope`, and its columns."""
        table, inner_alias, inner = self.source()
        self.names += 1
        alias = f"s{self.names}"
        number = Node("integer", f"{alias}.id")  # Window functions and LIMIT order by it.
        choice = self.random.randrange(4)
        if choice == 3:
            kind = self.random.choice(COLUMN_TYPES)
            rows = [self.typed_expression(kind, depth - 1, scope) for _ in range(2)]
            text, pg = typed(
                kind, f"LATERAL (VALUES (1, CAST({{0}} AS TYPE)), (2, {{1}})) {alias} (id, x)"
            )
            return Node("from", text, rows, pg), [number, Node(kind, f"{alias}.x")]
        if choice < 2:
            kind = "integer" if choice == 0 else self.random.choice(["integer", "text", "mood"])
            if choice == 0:
                argument, call = self.expression("integer", depth - 1, scope), "{0} % 5"
                call = f"generate_series(CAST(1 AS TYPE), {call})"
            else:
                argument, call = self.expression(kind + "[]", depth, scope), "{0}"
                call = f"unnest(CAST({call} AS TYPE[]))"
            text, pg = typed(kind, call + f" WITH ORDINALITY AS {alias} (x, id)")
            return Node("from", text, [argument], pg), [number, Node(kind, f"{alias}.x")]
        kinds = [self.random.choice(COLUMN_TYPES) for _ in range(self.random.randint(1, 2))]
        children = [self.typed_expression(kind, depth - 1, inner + scope) for kind in kinds]
        children.append(self.expression("boolean", depth - 1, inner + scope))
        names = "".join(f", {{{i}}} AS x{i}" for i in range(len(kinds)))
        query = f"SELECT {inner_alias}.id{names} FROM {table.name} {inner_alias}"
        query += f" WHERE {{{len(kinds)}}}"
        columns = [Node(kind, f"{alias}.x{i}") for i, kind in enumerate(kinds)]
        return Node("from", f"LATERAL ({query}) {alias}", children), [number] + columns

    def table(self):
        table, alias, columns = self.source()
        return Node("from", f"{table.name} {alias}"), columns

    def join_condition(self, depth, join, left, right):
        # PostgreSQL has no FULL JOIN with other conditions.
        if join != "FULL JOIN" and self.random.random() < 0.3:
            return self.expression("boolean", depth, left + right)
        kind = self.random.choice(["integer", "integer", "text"])
        ours = [column for column in left if column.type == kind]
        theirs = [column for column in right if column.type == kind]
        if not ours or not theirs:
            ours, theirs = left[:1], right[:1]
        return Node("on", "({0} = {1})", [self.random.choice(ours), self.random.choice(theirs)])

    def select(self, depth, kinds=None, takes_star=False):
        """A SELECT and the types of its columns, without those of a `*`."""
        source, scope = self.from_clause(depth)
        kinds = kinds or [
            self.random.choice(COLUMN_TYPES) for _ in range(self.random.randint(1, 4))
        ]
        style = self.random.random()
        # PostgreSQL 16 takes a column that WHERE compares with a constant for that constant, and
        # a constant key as well, even where another grouping set has NULL in its place.
        has_sets = 0.70 <= style < 0.88 and self.random.random() < 0.2
        choose = self.random.choice
        children = [source]

        def add(node):
            children.append(node)
            return "{%d}" % (len(children) - 1)

        where = ""
        if not has_sets and self.random.random() < 0.7:
            condition = (
                self.simple_condition(scope)
                if self.random.random() < 0.4
                else self.expression("boolean", depth, scope)
            )
            where = " WHERE " + add(condition)
        tail = ""
        if style < 0.55:
            columns = [add(self.output(kind, depth, scope)) for kind in kinds]
            head = "SELECT " + self.random.choice(["", "", "", "DISTINCT "])
        elif style < 0.70:
            columns = [add(self.aggregate(kind, depth, scope)) for kind in kinds]
            head = "SELECT "
        elif style < 0.88:
            keys = [
                (
                    self.random.choice(scope)
                    if has_sets
                    else self.expression(self.random.choice(COLUMN_TYPES), choose([0, 1]), scope)
                )
                for _ in range(2 if has_sets else choose([1, 2]))
            ]
            keys = [key for key in keys if mentions_column(key)]
            places = [add(key) for key in keys]
            columns = []
            for kind in kinds:
                same = [i for i, key in enumerate(keys) if key.type == kind]
                columns.append(
                    places[same[0]]
                    if same and self.random.random() < 0.6
                    else add(self.aggregate(kind, depth, scope))
                )
            head = "SELECT "
            if places:
                sets = ["ROLLUP ({}, {})", "CUBE ({}, {})", "GROUPING SETS (({}), ({}), ())"]
                tail = " GROUP BY " + (
                    choose(sets).format(*places) if has_sets else ", ".join(places)
                )
            if self.random.random() < 0.3:
                tail += " HAVING " + add(
                    Node(
                        "boolean",
                        "({0} > {1})",
                        [self.aggregate("integer", depth, scope), self.literal("integer")],
                    )
                )
        else:
            columns = [add(self.window(kind, depth, scope)) for kind in kinds]
            head = "SELECT "
        self.names += 1
        names = [f"r{self.names}_{i}" for i in range(len(columns))]
        # Silica pads a CHAR(4) only where the type of an expression says that it is one.
        columns = [
            f"CAST({column} AS TEXT)" if kind == "code" else column
            for column, kind in zip(columns, kinds)
        ]
        text = (
            head
            + ", ".join(f"{column} AS {name}" for column, name in zip(columns, names))
            + (", *" if takes_star and style < 0.55 and self.random.random() < 0.3 else "")
            + " FROM {0}"
            + where
            + tail
        )
        return Node("select", text, children), kinds, names

    def output(self, kind, depth, scope):
        """An expression for a SELECT list, where a function can give a set of rows."""
        if kind not in ("integer", "text", "mood") or self.random.random() < 0.95:
            return self.expression(kind, depth, scope)
        if kind == "integer" and self.random.random() < 0.5:
            argument = self.expression("integer", depth - 1, scope)
            return Node(kind, "generate_series(1, {0} % 4)", [argument])
        array = self.expression(kind + "[]", depth - 1, scope)
        text, pg = typed(kind, "unnest(CAST({0} AS TYPE[]))")
        return Node(kind, text, [array], pg)

    def aggregate(self, kind, depth, scope):
        rule = self.random.choice(AGGREGATES[kind])
        children = [self.argument(place, depth - 1, scope) for place in rule[1]]
        if self.random.random() < 0.15:
            children.append(self.expression("boolean", depth - 1, scope))
            return Node("fixed", rule[0] + " FILTER (WHERE {%d})" % (len(children) - 1), children)
        return Node("fixed", rule[0], children)

    def distance_window(self, depth, scope):
        """An aggregate of the rows whose key is not far away. Rows with the same key have the same
        ones, so that the order needs nothing else."""
        key = self.random.choice(list(DISTANCES))
        edges = [f"{distance} {{side}}" for distance in DISTANCES[key]]
        start = self.random.choice(edges + ["UNBOUNDED {side}", "CURRENT ROW"])
        end = self.random.choice(edges + ["UNBOUNDED {side}", "CURRENT ROW"])
        frame = start.format(side="PRECEDING") + " AND " + end.format(side="FOLLOWING")
        direction = self.random.choice(["", " DESC", " NULLS FIRST", " DESC NULLS LAST"])
        call = self.random.choice(["count({0})", "max({0})", "min({0})", "count(*)"])
        children = [
            self.expression("integer", depth - 1, scope),
            self.expression(key, self.random.choice([0, 1]), scope),
        ]
        over = f" OVER (ORDER BY {{1}}{direction} RANGE BETWEEN {frame})"
        return Node("integer", call + over, children)

    def window(self, kind, depth, scope):
        if kind == "integer" and self.random.random() < 0.2:
            return self.distance_window(depth, scope)
        ids = [column for column in scope if column.text.endswith(".id")]
        if not all(table.has_key for table in self.tables):
            # Two rows can have the same id. Nobody sees in which order equal ones come.
            names = [column.text.removesuffix(".id") for column in ids]
            ids += [Node("text", f"CAST({name} AS TEXT)") for name in names if name[0] != "j"]
        order = ", ".join("{%d}" for _ in ids)
        children = [
            self.expression(kind, depth - 1, scope),
            self.expression(self.random.choice(COLUMN_TYPES), 0, scope),
            self.expression(self.random.choice(["integer", "text", "date", "numeric"]), 0, scope),
        ]
        first = len(children)
        children += ids
        order = order % tuple(range(first, first + len(ids)))
        partition = self.random.choice(["", "PARTITION BY {1} "])
        direction = self.random.choice(["", " DESC", " NULLS FIRST", " DESC NULLS LAST"])
        frame = self.random.choice(
            [
                "",
                "",
                " ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING",
                " ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
                " ROWS 2 PRECEDING",
            ]
        )
        over = f" OVER ({partition}ORDER BY {{2}}{direction}, {order}"
        choices = [
            "lag({0})",
            "lead({0}, 2)",
            "first_value({0})",
            "last_value({0})",
            "nth_value({0}, 2)",
        ]
        if kind == "text":
            children[0] = Node("fixed", "CAST({0} AS TEXT)", [children[0]])
        if kind == "integer":
            choices += [
                "row_number()",
                "rank()",
                "dense_rank()",
                "ntile(3)",
                "count({0})",
                "max({0})",
                "min({0})",
            ]
        if kind in ("text", "date", "timestamp", "timestamptz", "numeric", "interval", "mood"):
            choices += ["max({0})", "min({0})"]
        if kind == "numeric":
            choices += ["sum({0})", "avg({0})"]
        function = self.random.choice(choices)
        if not function.startswith(("first", "last", "nth", "count", "max", "min", "sum", "avg")):
            frame = ""
        return Node("fixed", function + over + frame + ")", children)

    def query(self):
        chance = self.random.random()
        if chance < 0.85:
            return self.plain_query()
        if chance < 0.88:
            return self.recursion()
        # Every query inside the statement can read the WITH query.
        source, alias, inner = self.source()
        self.names += 1
        kinds = [self.random.choice(COLUMN_TYPES) for _ in range(self.random.randint(1, 3))]
        columns = [(f"c{i}", kind) for i, kind in enumerate(kinds)]
        children = [self.typed_expression(kind, 1, inner) for kind in kinds]
        children.append(self.expression("boolean", 1, inner))
        # It can hide a table, which needs its schema then.
        hidden = self.random.choice(["t", "u", None, None, None])
        table = Table(hidden or f"w{self.names}", [("id", "integer")] + columns)
        places = ", ".join(f"{{{i}}}" for i in range(len(kinds)))
        names = ", ".join(name for name, _ in table.columns)
        text = (
            f"WITH {table.name} ({names}) AS (SELECT {alias}.id, {places}"
            f" FROM {source.name} {alias} WHERE {{{len(kinds)}}}) {{{len(kinds) + 1}}}"
        )
        tables = self.tables
        self.tables = [
            Table(f"public.{other.name}", other.columns, other.sizes)
            if other.name == hidden
            else other
            for other in tables
        ] + [table, table]
        node = self.plain_query()
        self.tables = tables
        return Node(node.type, text, children + [node])

    def recursion(self):
        """A WITH query that goes from row to row, and a query that reads it."""
        source, alias, inner = self.source(has_key=True)
        self.names += 1
        name = f"w{self.names}"
        kinds = [self.random.choice(COLUMN_TYPES) for _ in range(self.random.randint(1, 2))]
        columns = [("id", "integer"), *((f"c{i}", kind) for i, kind in enumerate(kinds))]
        table = Table(name, columns + [("depth", "integer")])
        other, beside, outer = self.source(has_key=True)
        outer += [Node(kind, f"{name}.{column}") for column, kind in table.columns]
        children = [self.typed_expression(kind, 1, inner) for kind in kinds]
        children.append(self.simple_condition(inner))
        children += [self.typed_expression(kind, 1, outer) for kind in kinds]
        if self.random.random() < 0.7:
            children.append(Node("boolean", "true"))
        else:
            children.append(self.expression("boolean", 1, outer))
        count = len(kinds)
        first = ", ".join(f"{{{i}}}" for i in range(count))
        second = ", ".join(f"{{{i}}}" for i in range(count + 1, 2 * count + 1))
        names = ", ".join(column for column, _ in table.columns)
        union = self.random.choice(["UNION ALL", "UNION ALL", "UNION"])
        # No two paths come to the same row, so that the ids are those of one row each.
        step = self.random.choice([2, 3, 4, -3])
        start = 1 if step > 0 else 7
        starts = f"{alias}.id BETWEEN {start} AND {start + abs(step) - 1}"
        text = (
            f"WITH RECURSIVE {name} ({names}) AS"
            f" (SELECT CAST({alias}.id AS BIGINT), {first}, CAST(1 AS BIGINT)"
            f" FROM {source.name} {alias} WHERE {starts} AND {{{count}}} {union}"
            f" SELECT CAST({beside}.id AS BIGINT), {second}, {name}.depth + 1 FROM {name}"
            f" JOIN {other.name} {beside} ON {beside}.id = {name}.id + {step}"
            f" WHERE {name}.depth < 4 AND {{{2 * count + 1}}}) {{{2 * count + 2}}}"
        )
        tables = self.tables
        self.tables = self.tables + [table, table]
        node = self.plain_query()
        self.tables = tables
        return Node(node.type, text, children + [node])

    def plain_query(self):
        depth = self.random.choice([1, 2, 2, 3])
        style = self.random.random()
        is_ordered = self.random.random() < 0.5
        # ORDER BY says nothing about the columns of a `*`.
        takes_star = style >= 0.25 and not is_ordered
        node, kinds, names = self.select(depth, takes_star=takes_star)
        if style < 0.15:
            other, _, _ = self.select(depth - 1, kinds)
            operator = self.random.choice(["UNION", "INTERSECT", "EXCEPT"])
            operator += self.random.choice(["", " ALL"])
            text = "{0} " + operator + " {1}"
            if self.random.random() < 0.3:
                keys = ", ".join(str(place) for place in range(1, len(kinds) + 1))
                text = f"({{0}} ORDER BY {keys} LIMIT 5) {operator} ({{1}})"
            node = Node("select", text, [node, other])
        elif style < 0.25:
            self.names += 1
            scope = [Node(kind, f"q{self.names}.{name}") for kind, name in zip(kinds, names)]
            condition = self.expression("boolean", 1, scope)
            text = f"SELECT * FROM ({{0}}) q{self.names} WHERE {{1}}"
            if self.random.random() < 0.5:
                text = f"WITH q{self.names} AS ({{0}}) SELECT * FROM q{self.names} WHERE {{1}}"
            node = Node("select", text, [node, condition])
        if is_ordered:
            places = list(range(1, len(kinds) + 1))
            self.random.shuffle(places)
            keys = ", ".join(
                f"{place}"
                + self.random.choice(["", " DESC", " NULLS FIRST", " DESC NULLS LAST", " ASC"])
                for place in places
            )
            text = "{0} ORDER BY " + keys
            if self.random.random() < 0.4:
                text += f" LIMIT {self.random.randint(0, 5)}" + self.random.choice(
                    ["", " OFFSET 1", " OFFSET 3"]
                )
            node = Node("ordered", text, [node])
        return node

    def merge(self, table):
        self.names += 1
        target = f"m{self.names}"
        source, alias, columns = self.source(has_key=True)
        scope = table.scope(f"{target}.")
        offset = self.random.choice([0, 0, 1, 5])
        text = f"MERGE INTO {table.name} {target} USING {source.name} {alias}"
        text += f" ON {target}.id = {alias}.id + {offset}"
        children = []

        def add(node):
            children.append(node)
            return f"{{{len(children) - 1}}}"

        def values(names, scope):
            given = [(name, self.expression(kind, 1, scope)) for name, kind in names]
            return [add(self.fitting(table, name, value)) for name, value in given]

        for _ in range(self.random.choice([1, 2, 2, 3])):
            is_matched = self.random.random() < 0.6
            own = scope + columns if is_matched else columns
            text += " WHEN MATCHED" if is_matched else " WHEN NOT MATCHED"
            if self.random.random() < 0.5:
                text += f" AND {add(self.expression('boolean', 1, own))}"
            text += " THEN "
            if self.random.random() < 0.15:
                text += "DO NOTHING"
            elif not is_matched:
                names = self.random.sample(table.columns[1:], self.random.randint(1, 2))
                listed = ", ".join(name for name, _ in names)
                places = ", ".join(values(names, own))
                text += f"INSERT (id, {listed}) VALUES ({alias}.id + {offset}, {places})"
            elif self.random.random() < 0.3:
                text += "DELETE"
            else:
                names = self.random.sample(table.columns[1:], self.random.randint(1, 2))
                places = values(names, own)
                text += "UPDATE SET "
                text += ", ".join(f"{name} = {place}" for (name, _), place in zip(names, places))
        return Node("run", text, children)

    def changes(self):
        """Some changes, and the rows that they leave."""
        statements = [self.change() for _ in range(self.random.randint(1, 3))]
        table = self.random.choice(self.tables)
        return statements + [Node("select", f"SELECT * FROM {table.name}")]

    def change(self):
        if self.random.random() < 0.15:
            return self.change_with_others()
        if self.random.random() < 0.07:
            # MERGE into a view is new in PostgreSQL 17.
            return self.merge(self.random.choice([t for t in self.tables if t.base == t.name]))
        table = self.random.choice(self.tables)
        if self.random.random() < 0.15:
            node = self.joined_change(table)
        else:
            node = self.plain_change(table)
        return self.returning(node) if self.random.random() < 0.4 else node

    @staticmethod
    def returning(node):
        """A change that gives its rows."""
        return Node(
            "returning", node.text + " RETURNING *", node.children, node.pg + " RETURNING *"
        )

    def change_with_others(self):
        """Changes inside WITH. All parts read the tables as they were before the statement. No two
        parts change one table, because PostgreSQL does not say which of them gets a row that both
        want, or an id."""
        self.names += 1
        first, second = f"w{self.names}", f"x{self.names}"
        free = {}
        for table in self.random.sample(self.tables, len(self.tables)):
            free.setdefault(table.base, table)
        free = list(free.values())
        has_key = free[-1].has_key
        parts = [self.returning(self.plain_change(free.pop()))]
        heads = [f"{first} AS ({{0}})"]
        if self.random.random() < 0.5:
            table = free.pop()
            if self.random.random() < 0.4:
                text = f"DELETE FROM {table.name} WHERE id IN (SELECT id + 1 FROM {first})"
                node = Node("run", text)
            else:
                node = self.plain_change(table)
            parts.append(self.returning(node))
            heads.append(f"{second} AS ({{1}})")
        head = "WITH " + ", ".join(heads) + " "
        style = self.random.random()
        if style < 0.2:
            return Node("returning", head + f"SELECT * FROM {first}", parts)
        if style < 0.4 or not free:
            counts = [f"(SELECT count(*) FROM {name})" for name in (first, second)[: len(parts)]]
            table = self.random.choice(self.tables)
            text = f"SELECT {table.name}.*, {', '.join(counts)} FROM {table.name}"
            return Node("returning", head + text, parts)
        place = len(parts)
        table = free.pop()
        if style < 0.6:
            text = f"DELETE FROM {table.name} WHERE id IN (SELECT id + {place} FROM {first})"
            return Node("returning", head + text + " RETURNING *", parts)
        if style < 0.8 and has_key:
            name, kind = self.random.choice(table.columns[1:])
            scope = table.scope(f"{table.name}.")
            parts.append(self.fitting(table, name, self.expression(kind, 1, scope)))
            text = (
                f"UPDATE {table.name} SET {name} = {{{place}}} FROM {first}"
                f" WHERE {first}.id = {table.name}.id RETURNING {table.name}.*"
            )
            return Node("returning", head + text, parts)
        parts.append(self.returning(self.plain_change(table)))
        return Node("returning", head + f"{{{place}}}", parts)

    def beside(self, table):
        """The start of an UPDATE or a DELETE with other tables: the name of the table that changes,
        the other tables, their conditions and all columns. A row has one partner at most, because
        PostgreSQL does not say which of several it takes."""
        self.names += 1
        alias = f"s{self.names}"
        scope = table.scope(f"{alias}.")
        tables, conditions = "", []
        for i in range(self.random.choice([1, 1, 2])):
            other, name, columns = self.source(has_key=True)
            keys = [column for column in scope if column.type == "integer"]
            partner = Node("on", f"({name}.id = {{0}})", [self.random.choice(keys)])
            if i > 0 and self.random.random() < 0.5:
                tables += " " + self.random.choice(["JOIN", "LEFT JOIN"])
                # The table that changes is not in reach here.
                first = scope[len(table.columns)]
                partner = Node("on", f"({name}.id = {{0}})", [first])
                tables += f" {other.name} {name} ON {partner.sql(0)}"
            else:
                tables += (", " if i > 0 else "") + f"{other.name} {name}"
                conditions.append(partner)
            scope += columns
        return f"{table.name} {self.random.choice(['', 'AS '])}{alias}", tables, conditions, scope

    def joined_change(self, table):
        target, tables, conditions, scope = self.beside(table)
        if self.random.random() < 0.7:
            conditions.append(self.expression("boolean", 2, scope))
        where = " AND ".join("({%d})" % i for i in range(len(conditions)))
        if self.random.random() < 0.3:
            return Node("run", f"DELETE FROM {target} USING {tables} WHERE {where}", conditions)
        columns = self.random.sample(table.columns[1:], self.random.randint(1, 2))
        sets, values = self.assignments(table, columns, scope, len(conditions))
        text = f"UPDATE {target} SET {sets} FROM {tables} WHERE {where}"
        return Node("run", text, conditions + values)

    def assignments(self, table, columns, scope, first):
        """The text behind SET, and its values. They begin at the place `first`."""
        names = [name for name, _ in columns]
        style = self.random.random()
        if style < 0.15:
            source, alias, inner = self.source()
            # Without a table, a name would mean a column of `source`.
            inner += [column for column in scope if "." in column.text]
            values = [
                self.fitting(table, name, self.typed_expression(kind, 1, inner))
                for name, kind in columns
            ]
            places = ", ".join("{%d}" % i for i in range(first, first + len(values)))
            query = f"SELECT {places} FROM {source.name} {alias} WHERE {alias}.id = "
            query += str(self.random.randint(1, 9))
            return f"({', '.join(names)}) = ({query})", values
        values = [
            self.fitting(table, name, self.expression(kind, 2, scope)) for name, kind in columns
        ]
        places = ["{%d}" % i for i in range(first, first + len(values))]
        if style < 0.3:
            return f"({', '.join(names)}) = ROW({', '.join(places)})", values
        return ", ".join(f"{name} = {place}" for name, place in zip(names, places)), values

    def plain_change(self, table):
        scope = table.scope()
        choice = self.random.random()
        condition = (
            self.simple_condition(scope)
            if self.random.random() < 0.6
            else self.expression("boolean", 2, scope)
        )
        if choice < 0.35:
            columns = self.random.sample(table.columns[1:], self.random.randint(1, 2))
            sets, values = self.assignments(table, columns, scope, 1)
            text = f"UPDATE {table.name} SET {sets} WHERE {{0}}"
            return Node("run", text, [condition] + values)
        if choice < 0.5:
            return Node("run", f"DELETE FROM {table.name} WHERE {{0}}", [condition])
        if choice < 0.6:
            columns = self.random.sample(table.columns[1:], self.random.randint(1, 3))
            names = ", ".join(name for name, _ in columns)
            source, alias, scope = self.source(has_key=True)
            place = self.random.choice([0, 3, 20])
            values = [
                self.fitting(table, name, self.expression(kind, 2, scope)) for name, kind in columns
            ]
            places = ", ".join("{%d}" % i for i in range(1, len(values) + 1))
            text = (
                f"INSERT INTO {table.name} (id, {names}) SELECT {alias}.id + {place}, {places}"
                f" FROM {source.name} {alias} WHERE {{0}} ON CONFLICT (id) DO NOTHING"
            )
            return Node("run", text, [self.expression("boolean", 2, scope)] + values)
        row = self.row(table, self.random.randint(1, 20))
        text = f"INSERT INTO {table.name} VALUES {{0}}"
        if table.unique and self.random.random() < 0.4:
            key, conditions = self.random.choice(table.unique)
            key = key.replace("{0}", "{1}")
        else:
            key = self.random.choice(["(id)", f"ON CONSTRAINT {table.name}_pkey"])
            conditions = []
        if choice < 0.8:
            if self.random.random() < 0.2:
                key, conditions = "", []
            return Node("run", f"{text} ON CONFLICT {key} DO NOTHING", [row] + conditions)
        name, kind = self.random.choice(table.columns[1:])
        scope = table.scope(f"{table.name}.") + table.scope("excluded.")
        children = [row] + conditions
        place = len(children)
        children.append(self.fitting(table, name, self.expression(kind, 1, scope)))
        text += f" ON CONFLICT {key} DO UPDATE SET {name} = {{{place}}}"
        if self.random.random() < 0.3:
            text += f" WHERE {{{place + 1}}}"
            children.append(self.expression("boolean", 1, scope))
        return Node("run", text, children)

    def sequence_options(self, is_new):
        """Options of a sequence, most of them with numbers so small that it comes to its end."""
        choices = [
            f"INCREMENT BY {self.random.choice([1, 2, 3, -1, -2, 0])}",
            f"MINVALUE {self.random.randint(-5, 3)}",
            f"MAXVALUE {self.random.randint(2, 9)}",
            f"START WITH {self.random.randint(-3, 7)}",
            self.random.choice(["NO MINVALUE", "NO MAXVALUE"]),
            self.random.choice(["CYCLE", "NO CYCLE"]),
        ]
        if not is_new:
            choices.append(self.random.choice(["RESTART", "RESTART WITH 3"]))
        options = self.random.sample(choices, self.random.randint(0 if is_new else 1, 4))
        return " ".join(options)

    def numbers(self):
        """Statements that take numbers from a sequence of their own, or from an identity column."""
        self.names += 1
        name = f"n{self.names}"
        has_table = self.random.random() < 0.5
        options = self.sequence_options(is_new=True)
        if has_table:
            kind = self.random.choice(["ALWAYS", "BY DEFAULT"])
            options = f"({options})" if options else ""
            column = f"id BIGINT GENERATED {kind} AS IDENTITY {options}"
            texts = [f"CREATE TABLE {name} ({column}, a INTEGER)"]
        else:
            texts = [f"CREATE SEQUENCE {name} {options}"]
        sequence = f"{name}_id_seq" if has_table else name
        for _ in range(self.random.randint(4, 14)):
            number = self.random.randint(-4, 9)
            choices = [
                f"SELECT nextval('{sequence}')",
                f"SELECT nextval('{sequence}') FROM generate_series(1, 3)",
                f"SELECT setval('{sequence}', {number}, {self.random.choice(['true', 'false'])})",
                f"SELECT currval('{sequence}'), lastval()",
                f"ALTER SEQUENCE {sequence} {self.sequence_options(is_new=False)}",
            ]
            if has_table:
                overriding = self.random.choice(["", "OVERRIDING SYSTEM VALUE "])
                kind = self.random.choice(["ALWAYS", "BY DEFAULT"])
                choices += [
                    f"INSERT INTO {name} (a) VALUES (1), (2) RETURNING *",
                    f"INSERT INTO {name} VALUES (DEFAULT, 3) RETURNING *",
                    f"INSERT INTO {name} {overriding}VALUES ({number}, 4) RETURNING *",
                    f"INSERT INTO {name} OVERRIDING USER VALUE VALUES ({number}, 5) RETURNING *",
                    f"UPDATE {name} SET id = DEFAULT WHERE a = 4 RETURNING *",
                    f"ALTER TABLE {name} ALTER id SET GENERATED {kind} SET CYCLE",
                    f"TRUNCATE {name} RESTART IDENTITY",
                ]
            some = [self.random.choice(choices) for _ in range(self.random.randint(1, 3))]
            if self.random.random() < 0.2:
                some = ["BEGIN", *some, self.random.choice(["COMMIT", "ROLLBACK"])]
            texts += some
        return [Node("select" if text.startswith("SELECT") else "run", text) for text in texts]

    def prepare(self):
        """A statement with parameters in the place of some values."""
        node = self.query() if self.random.random() < 0.7 else self.change()
        places = {}

        def replaced(part):
            if part.children:
                children = [replaced(child) for child in part.children]
                return Node(part.type, part.text, children, part.pg, part.is_value)
            if part.type not in TYPES or not LITERAL.match(part.text):
                return part
            # A value that GROUP BY repeats has to stay the same.
            if part.text not in places and self.random.random() < 0.5:
                places[part.text] = (f"${len(places) + 1}", part)
            return Node(part.type, places[part.text][0]) if part.text in places else part

        node = replaced(node)
        self.names += 1
        name = f"q{self.names}"
        kinds = [part.type for _, part in places.values()]
        texts = []
        for side in (0, 1):
            types = ", ".join(TYPES[kind][side] for kind in kinds)
            texts.append(f"PREPARE {name}" + (f" ({types})" if kinds else "") + " AS {0}")
        self.prepared.append((name, node.type, kinds))
        statement = Node("run", texts[0], [node], texts[1])
        first = self.execute(self.prepared[-1], [part for _, part in places.values()])
        return [statement, first, self.execute(self.prepared[-1])]

    def execute(self, prepared, values=None):
        name, answer, kinds = prepared
        if values is None:
            values = [self.expression(kind, self.random.choice([0, 0, 1]), []) for kind in kinds]
        places = ", ".join(f"{{{i}}}" for i in range(len(values)))
        return Node(answer, f"EXECUTE {name}" + (f"({places})" if values else ""), values)

    def session(self, count):
        statements = self.create_tables()
        for _ in range(count):
            chance = self.random.random()
            if chance < 0.02:
                statements.append(Node("run", "BEGIN"))
                if self.random.random() < 0.2:
                    time = self.random.choice(["DEFERRED", "IMMEDIATE"])
                    statements.append(Node("run", f"SET CONSTRAINTS ALL {time}"))
                for _ in range(self.random.choice([0, 0, 1, 2])):
                    statements += self.changes()
                    statements.append(Node("run", "SAVEPOINT a"))
                    statements += self.changes()
                    step = self.random.choice(["ROLLBACK TO a", "ROLLBACK TO a", "RELEASE a"])
                    statements.append(Node("run", step))
                statements += self.changes()
                statements.append(Node("run", self.random.choice(["COMMIT", "ROLLBACK"])))
            elif chance < 0.03:
                statements.append(self.other_constraint())
            elif chance < 0.035:
                statements.append(self.new_values())
            elif chance < 0.04:
                statements += self.numbers()
            elif chance < 0.055 and self.stored:
                statements += self.refresh()
            elif chance < 0.06 and not self.has_policies:
                options = self.random.choice(["ANALYZE, COSTS off", "COSTS off", "VERBOSE"])
                statements.append(Node("run", f"EXPLAIN ({options}) {{0}}", [self.query()]))
            elif chance < 0.2:
                statements.append(self.change())
                name = self.random.choice(self.tables).name
                if self.has_log and self.random.random() < 0.4:
                    name = "log"
                statements.append(Node("select", f"SELECT * FROM {name}"))
                if self.prepared and self.random.random() < 0.3:
                    statements.append(self.execute(self.random.choice(self.prepared)))
            elif chance < 0.24:
                statements += self.prepare()
            else:
                statements.append(self.query())
        return self.with_zones(statements)

    def with_zones(self, statements):
        """The statements in the time zones that a session goes through."""
        result = []
        for i, statement in enumerate(statements):
            if self.random.random() < (0.5 if i == 0 else 0.02):
                text = f"SET TIME ZONE '{self.random.choice(ZONES)}'"
                # A function of PostgreSQL keeps the times that it has read in another zone.
                result.append(Node("run", text, pg=f"{text}; DISCARD PLANS"))
            result.append(statement)
        return result


def moved(node, columns):
    """The same expression about the columns of another scope."""
    if not node.children:
        return columns.get(node.text, node)
    children = [moved(child, columns) for child in node.children]
    return Node(node.type, node.text, children, node.pg, node.is_value)


def mentions_column(node):
    return bool(re.fullmatch(r"\w+\.\w+", node.text)) or any(
        mentions_column(child) for child in node.children
    )


def smaller(node):
    """Statements like this one with a part that is simpler. Each has one change."""
    for index, child in enumerate(node.children):
        for part in simpler(child):
            yield node.with_child(index, part)


def simpler(node):
    """What can stand in the place of the node."""
    if node.type in TYPES:
        for descendant in descendants(node):
            if descendant.type == node.type:
                yield descendant
        if node.children:
            yield Generator(1).null(node.type)
            for value in VALUES[node.type][:4]:
                text, pg = typed(node.type, f"CAST('{quoted(value)}' AS TYPE)")
                yield Node(node.type, text, (), pg)
    elif (
        node.type == "fixed"
        and len(node.children) == 1
        and node.children[0].type in TYPES
        and "(" == node.text[0]
    ):
        yield node.children[0]
    yield from smaller(node)


def descendants(node):
    for child in node.children:
        yield child
        yield from descendants(child)
