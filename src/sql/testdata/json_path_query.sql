CREATE TABLE shop (doc JSONB);
INSERT INTO shop VALUES ('{"name": "Books", "open": true, "owner": null, "items": [{"title": "Zig", "price": 30, "tags": ["new", "code"]}, {"title": "Atlas", "price": 12.5, "tags": []}, {"title": "Notes", "price": "free"}], "address": {"city": "Seoul", "geo": {"lat": 37.5, "lon": 127}}}');
SELECT jsonb_path_query(doc, '$') = doc, jsonb_path_query(doc, 'strict $') = doc FROM shop;
--> t|t
SELECT jsonb_path_query(doc, '$.name') FROM shop;
--> "Books"
SELECT jsonb_path_query(doc, '$.nix') FROM shop;
SELECT jsonb_path_query(doc, 'strict $.nix') FROM shop;
--> ERROR 2203A: JSON object does not contain key "nix"
SELECT jsonb_path_query(doc, 'strict $.nix', silent => true) FROM shop;
SELECT jsonb_path_query(doc, '$.name.first') FROM shop;
SELECT jsonb_path_query(doc, 'strict $.name.first') FROM shop;
--> ERROR 2203A: jsonpath member accessor can only be applied to an object
SELECT jsonb_path_query(doc, 'strict $.name.*') FROM shop;
--> ERROR 2203C: jsonpath wildcard member accessor can only be applied to an object
SELECT jsonb_path_query(doc, 'strict $.name[0]') FROM shop;
--> ERROR 22039: jsonpath array accessor can only be applied to an array
SELECT jsonb_path_query(doc, 'strict $.name[*]') FROM shop;
--> ERROR 22039: jsonpath wildcard array accessor can only be applied to an array
SELECT jsonb_path_query(doc, '$.name[0]') FROM shop;
--> "Books"
SELECT jsonb_path_query(doc, '$.name[1]') FROM shop;
SELECT jsonb_path_query(doc, '$.name[*]') FROM shop;
--> "Books"
SELECT jsonb_path_query(doc, '$.items.title') FROM shop;
--> "Zig"
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*].title') FROM shop;
--> "Zig"
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, 'strict $.items.title') FROM shop;
--> ERROR 2203A: jsonpath member accessor can only be applied to an object
SELECT jsonb_path_query(doc, 'strict $.items[*].tags') FROM shop;
--> ERROR 2203A: JSON object does not contain key "tags"
SELECT jsonb_path_query(doc, 'strict $.items[*].tags', '{}', true) FROM shop;
--> ["new", "code"]
--> []
SELECT jsonb_path_query(doc, '$.items[0 to 1].tags[*]') FROM shop;
--> "new"
--> "code"
SELECT jsonb_path_query(doc, '$.items[last, 0].title') FROM shop;
--> "Notes"
--> "Zig"
SELECT jsonb_path_query(doc, '$.items[last - 1 to 9].title') FROM shop;
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, 'strict $.items[1 to 9].title') FROM shop;
--> ERROR 22033: jsonpath array subscript is out of bounds
SELECT jsonb_path_query(doc, 'strict $.items[2 to 1].title') FROM shop;
--> ERROR 22033: jsonpath array subscript is out of bounds
SELECT jsonb_path_query(doc, '$.items[2 to 1].title') FROM shop;
SELECT jsonb_path_query(doc, '$.items[1.9].title') FROM shop;
--> "Atlas"
SELECT jsonb_path_query(doc, '$.items[-1].title') FROM shop;
SELECT jsonb_path_query(doc, '$.items[$.address.geo.lat - 36].title') FROM shop;
--> "Atlas"
SELECT jsonb_path_query(doc, '$.items[$.name].title') FROM shop;
--> ERROR 22033: jsonpath array subscript is not a single numeric value
SELECT jsonb_path_query(doc, '$.items[3000000000].title') FROM shop;
--> ERROR 22033: jsonpath array subscript is out of integer range
SELECT jsonb_path_query(doc, '$.items[1 / 0].title') FROM shop;
--> ERROR 22012: division by zero
SELECT jsonb_path_query(doc, '$.items[1 / 0].title', silent => true) FROM shop;
SELECT jsonb_path_query(doc, '$.address.*') FROM shop;
--> {"lat": 37.5, "lon": 127}
--> "Seoul"
SELECT jsonb_path_query(doc, '$.address.*.*') FROM shop;
--> 37.5
--> 127
SELECT jsonb_path_query(doc, '$.items.*') FROM shop;
--> ["new", "code"]
--> 30
--> "Zig"
--> []
--> 12.5
--> "Atlas"
--> "free"
--> "Notes"
SELECT jsonb_path_query(doc, '$.address.**') FROM shop;
--> {"geo": {"lat": 37.5, "lon": 127}, "city": "Seoul"}
--> {"lat": 37.5, "lon": 127}
--> 37.5
--> 127
--> "Seoul"
SELECT jsonb_path_query(doc, '$.address.**{1}') FROM shop;
--> {"lat": 37.5, "lon": 127}
--> "Seoul"
SELECT jsonb_path_query(doc, '$.address.**{1 to last}') FROM shop;
--> {"lat": 37.5, "lon": 127}
--> 37.5
--> 127
--> "Seoul"
SELECT jsonb_path_query(doc, '$.address.**{last}') FROM shop;
--> 37.5
--> 127
--> "Seoul"
SELECT jsonb_path_query(doc, '$.address.**{2 to 1}') FROM shop;
SELECT jsonb_path_query(doc, '$.**.title') FROM shop;
--> "Zig"
--> "Atlas"
--> "Notes"
--> "Zig"
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, 'strict $.**.title') FROM shop;
--> "Zig"
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, 'strict $.**{0 to 1}.lat') FROM shop;
SELECT jsonb_path_query(doc, '$.**.lat ? (@ > 1)') FROM shop;
--> 37.5
SELECT jsonb_path_query(doc, '$.items[*] ? (@.price < 20).title') FROM shop;
--> "Atlas"
SELECT jsonb_path_query(doc, '$.items[*] ? (@.price > 1 && @.price < 40).title') FROM shop;
--> "Zig"
--> "Atlas"
SELECT jsonb_path_query(doc, '$.items[*] ? (!(@.price > 20)).title') FROM shop;
--> "Atlas"
SELECT jsonb_path_query(doc, '$.items[*] ? (@.price > 20 || @.title == "Notes").title') FROM shop;
--> "Zig"
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*] ? ((@.price > 0) is unknown).title') FROM shop;
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*] ? (exists (@.tags)).title') FROM shop;
--> "Zig"
--> "Atlas"
SELECT jsonb_path_query(doc, '$.items[*] ? (exists (@.tags[*])).title') FROM shop;
--> "Zig"
SELECT jsonb_path_query(doc, '$.items[*] ? (!exists (@.tags[*] ? (@ == "new"))).title') FROM shop;
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, 'strict $.items[*] ? (exists (@.tags)).title') FROM shop;
--> "Zig"
--> "Atlas"
SELECT jsonb_path_query(doc, 'strict $.items[*] ? ((exists (@.tags)) is unknown).title') FROM shop;
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*] ? (@.tags == "code").title') FROM shop;
--> "Zig"
SELECT jsonb_path_query(doc, 'strict $.items[0] ? (@.tags == "code").title') FROM shop;
SELECT jsonb_path_query(doc, '$.items[*] ? (@.title starts with "A").price') FROM shop;
--> 12.5
SELECT jsonb_path_query(doc, '$.items[*].title ? (@ starts with $x)', '{"x": "N"}') FROM shop;
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*].title ? (@ like_regex "^[a-n]" flag "i")') FROM shop;
--> "Atlas"
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*].title ? (@ like_regex "z")') FROM shop;
SELECT jsonb_path_query(doc, '$.items[*] ? (@.price == $p || @.price == $.address.geo.lat - 7.5).title', '{"p": "free"}') FROM shop;
--> "Zig"
--> "Notes"
SELECT jsonb_path_query(doc, '$.items[*] ? (@.price == $q).title', '{"p": 1}') FROM shop;
--> ERROR 42704: could not find jsonpath variable "q"
SELECT jsonb_path_query(doc, '$.items[*] ? (@.price == $q).title', '{"p": 1}', true) FROM shop;
--> ERROR 42704: could not find jsonpath variable "q"
SELECT jsonb_path_query(doc, '$.name', '[1]') FROM shop;
--> ERROR 22023: "vars" argument is not an object
SELECT jsonb_path_query(doc, '$x.y[1]', '{"x": {"y": [1, [2]]}}') FROM shop;
--> [2]
SELECT jsonb_path_query(doc, '$.* ? (@ == null)') FROM shop;
--> null
SELECT jsonb_path_query(doc, '$.* ? (@ != null)') FROM shop WHERE false;
SELECT jsonb_path_query(doc, '$.owner == null'), jsonb_path_query(doc, '$.owner != 1'), jsonb_path_query(doc, '$.owner < 1'), jsonb_path_query(doc, '$.open == true'), jsonb_path_query(doc, '$.open > false'), jsonb_path_query(doc, '$.name == 1'), jsonb_path_query(doc, '$.address == $.address') FROM shop;
--> true|true|false|true|true|null|null
SELECT jsonb_path_query(doc, '$.items[*].price * 2') FROM shop;
--> ERROR 22038: left operand of jsonpath operator * is not a single numeric value
SELECT jsonb_path_query(doc, '$.items[0].price * 2 + 1.25'), jsonb_path_query(doc, '$.items[0].price / 7'), jsonb_path_query(doc, '-$.items[0].price % 7'), jsonb_path_query(doc, '1 - 2 - 3'), jsonb_path_query(doc, '10 / 4 * 2') FROM shop;
--> 61.25|4.2857142857142857|-2|-4|5.0000000000000000
SELECT jsonb_path_query(doc, '$.name + 1') FROM shop;
--> ERROR 22038: left operand of jsonpath operator + is not a single numeric value
SELECT jsonb_path_query(doc, '1 - $.nix') FROM shop;
--> ERROR 22038: right operand of jsonpath operator - is not a single numeric value
SELECT jsonb_path_query(doc, '-$.items[*].price') FROM shop;
--> ERROR 2203B: operand of unary jsonpath operator - is not a numeric value
SELECT jsonb_path_query(doc, '+$.address.geo.*'), jsonb_path_query(doc, '-$.nix') FROM shop;
--> 37.5|NULL
--> 127|NULL
SELECT jsonb_path_query(doc, '1 / 0') FROM shop;
--> ERROR 22012: division by zero
SELECT jsonb_path_query(doc, '1 % 0', silent => true) FROM shop;
SELECT jsonb_path_query(doc, '$.*.type()'), jsonb_path_query(doc, '$.items.type()'), jsonb_path_query(doc, '($.name == 1).type()') FROM shop;
--> "string"|"array"|"null"
--> "boolean"|NULL|NULL
--> "array"|NULL|NULL
--> "null"|NULL|NULL
--> "object"|NULL|NULL
SELECT jsonb_path_query(doc, '$.items.size()'), jsonb_path_query(doc, '$.items[*].tags.size()'), jsonb_path_query(doc, '$.name.size()') FROM shop;
--> 3|2|1
--> NULL|0|NULL
SELECT jsonb_path_query(doc, 'strict $.name.size()') FROM shop;
--> ERROR 22039: jsonpath item method .size() can only be applied to an array
SELECT jsonb_path_query('[1.5, -1.5, 0.5, -0.5, 7, 0]', '$.floor()'), jsonb_path_query('[1.5, -1.5, 0.5, -0.5, 7, 0]', '$.ceiling()'), jsonb_path_query('[1.5, -1.5, 0.5, -0.5, 7, 0]', '$.abs()');
--> 1|2|1.5
--> -2|-1|1.5
--> 0|1|0.5
--> -1|0|0.5
--> 7|7|7
--> 0|0|0
SELECT jsonb_path_query(doc, '$.name.abs()') FROM shop;
--> ERROR 22036: jsonpath item method .abs() can only be applied to a numeric value
SELECT jsonb_path_query('["1.50", 2, "1e3", " 5 "]', '$.double()');
--> 1.5
--> 2
--> 1000
--> 5
SELECT jsonb_path_query(doc, '$.name.double()') FROM shop;
--> ERROR 22036: string argument of jsonpath item method .double() is not a valid representation of a double precision number
SELECT jsonb_path_query(doc, '$.open.double()') FROM shop;
--> ERROR 22036: jsonpath item method .double() can only be applied to a string or numeric value
SELECT jsonb_path_query('"infinity"', '$.double()');
--> ERROR 22036: string argument of jsonpath item method .double() is not a valid representation of a double precision number
SELECT jsonb_path_query(doc, '$.keyvalue().key') FROM shop;
--> "name"
--> "open"
--> "items"
--> "owner"
--> "address"
SELECT jsonb_path_query('{"a": 1, "bb": "x", "c": [2]}', '$.keyvalue()');
--> {"id": 0, "key": "a", "value": 1}
--> {"id": 0, "key": "c", "value": [2]}
--> {"id": 0, "key": "bb", "value": "x"}
SELECT jsonb_path_query('{"a": 1, "bb": "x"}', '$.keyvalue() ? (@.value == "x").key'), jsonb_path_query('{}', '$.keyvalue()');
--> "bb"|NULL
SELECT jsonb_path_query(doc, '$.name.keyvalue()') FROM shop;
--> ERROR 2203C: jsonpath item method .keyvalue() can only be applied to an object
SELECT jsonb_path_exists(doc, '$.items[*] ? (@.price > 20)'), jsonb_path_exists(doc, '$.items[*] ? (@.price > 40)'), jsonb_path_exists(doc, 'strict $.nix', '{}', true) FROM shop;
--> t|f|NULL
SELECT jsonb_path_exists(doc, 'strict $.nix') FROM shop;
--> ERROR 2203A: JSON object does not contain key "nix"
SELECT jsonb_path_exists(doc, 'lax $.items[*].tags'), jsonb_path_exists(doc, 'strict $.items[*].tags', silent => true) FROM shop;
--> t|NULL
SELECT jsonb_path_match(doc, '$.items[*].price > 20'), jsonb_path_match(doc, '$.owner'), jsonb_path_match(doc, '$.open') FROM shop;
--> t|NULL|t
SELECT jsonb_path_match(doc, '$.name') FROM shop;
--> ERROR 22038: single boolean result is expected
SELECT jsonb_path_match(doc, '$.items[*].price') FROM shop;
--> ERROR 22038: single boolean result is expected
SELECT jsonb_path_match(doc, '$.nix', silent => true), jsonb_path_match(doc, '$.name', silent => true) FROM shop;
--> NULL|NULL
SELECT jsonb_path_query_array(doc, '$.items[*].price'), jsonb_path_query_array(doc, '$.nix'), jsonb_path_query_first(doc, '$.items[*].price'), jsonb_path_query_first(doc, '$.nix') FROM shop;
--> [30, 12.5, "free"]|[]|30|NULL
SELECT jsonb_path_query_array(doc, 'strict $.items[*].tags', silent => true), jsonb_path_query_first(doc, 'strict $.items[*].tags', silent => true) FROM shop;
--> [["new", "code"], []]|["new", "code"]
SELECT jsonb_path_query_first(doc, 'strict $.items[*].tags') FROM shop;
--> ERROR 2203A: JSON object does not contain key "tags"
SELECT doc @? '$.items[*] ? (@.price > 20)', doc @? '$.nix', doc @? 'strict $.nix', doc @@ '$.items[*].price > 20', doc @@ '$.name', doc @@ '$.nix' FROM shop;
--> t|f|NULL|t|NULL|NULL
SELECT doc @? '$.a ? (@ == $x)' FROM shop;
--> f
SELECT jsonb_path_query('[[1, 2], [3, [4]]]', '$[*] ? (@ > 2)'), jsonb_path_query('[[1, 2], [3, [4]]]', '$[*][*]'), jsonb_path_query('[[1, 2], [3, [4]]]', '$[*] ? (@[*] > 2)');
--> 3|1|3
--> [4]|2|[4]
--> NULL|3|NULL
--> NULL|[4]|NULL
SELECT jsonb_path_query('[12345678901234567890.12, 1e30, 0.10]', '$[*]'), jsonb_path_query('[12345678901234567890.12, 1e30, 0.10]', '$[*] ? (@ > 5)'), jsonb_path_query('[0.10, 0.1]', '$[*] ? (@ == 0.100)');
--> 12345678901234567890.12|12345678901234567890.12|0.10
--> 1000000000000000000000000000000|1000000000000000000000000000000|0.1
--> 0.10|NULL|NULL
SELECT jsonb_path_query('["é", "z", "가"]', '$[*] ? (@ > "z")'), jsonb_path_query('["\"q\"", "a\\b"]', '$[*]'), jsonb_path_query('["\"q\"", "a\\b"]', '$[*] ? (@ == "a\\b")');
--> "é"|"\"q\""|"a\\b"
--> "가"|"a\\b"|NULL
SELECT jsonb_path_query('["2024-02-29", "12:30:00", "12:30:00+09", "2024-02-29 12:30:00", "2024-02-29T12:30:00.5+09:30", " 2024-3-1 "]', '$.datetime()'), jsonb_path_query('["2024-02-29", "12:30:00", "12:30:00+09", "2024-02-29 12:30:00", "2024-02-29T12:30:00.5+09:30", " 2024-3-1 "]', '$.datetime().type()');
--> "2024-02-29"|"date"
--> "12:30:00"|"time without time zone"
--> "12:30:00+09:00"|"time with time zone"
--> "2024-02-29T12:30:00"|"timestamp without time zone"
--> "2024-02-29T12:30:00.5+09:30"|"timestamp with time zone"
--> "2024-03-01"|"date"
SELECT jsonb_path_query('"2024-02-30"', '$.datetime()');
--> ERROR 22031: datetime format is not recognized: "2024-02-30"
SELECT jsonb_path_query('"24:00:00"', '$.datetime()');
--> ERROR 22031: datetime format is not recognized: "24:00:00"
SELECT jsonb_path_query('"2024-02-29 12:30"', '$.datetime()');
--> ERROR 22031: datetime format is not recognized: "2024-02-29 12:30"
SELECT jsonb_path_query('1', '$.datetime()');
--> ERROR 22031: jsonpath item method .datetime() can only be applied to a string
SELECT jsonb_path_query('"29/02/2024"', '$.datetime("DD/MM/YYYY")'), jsonb_path_query('"29/02/2024 13:05"', '$.datetime("DD/MM/YYYY HH24:MI")'), jsonb_path_query('"1:05 PM"', '$.datetime("HH12:MI AM")'), jsonb_path_query('"2024-02-29 13 -03:30"', '$.datetime("YYYY-MM-DD HH24 TZH:TZM")');
--> "2024-02-29"|"2024-02-29T13:05:00"|"13:05:00"|"2024-02-29T13:00:00-03:30"
SELECT jsonb_path_query('"29/02/2024 x"', '$.datetime("DD/MM/YYYY")');
--> ERROR 22007: trailing characters remain in input string after datetime format
SELECT jsonb_path_query('"29/02"', '$.datetime("DD/MM/YYYY")');
--> ERROR 22007: input string is too short for datetime format
SELECT jsonb_path_query('"29-02-2024"', '$.datetime("DD/MM/YYYY")');
--> ERROR 22007: unmatched format separator "/"
SELECT jsonb_path_query('"29-02-2024"', '$.datetime("DD/MM/YYYY")', silent => true);
SELECT jsonb_path_query('["2024-02-28", "2024-03-01", "2024-02-29 01:00:00", "10:00:00"]', '$.datetime() ? (@ > "2024-02-29".datetime())');
--> "2024-03-01"
--> "2024-02-29T01:00:00"
SELECT jsonb_path_query('["10:00:00", "12:30:00", "2024-03-01"]', '$.datetime() ? (@ >= "12:00:00".datetime())');
--> "12:30:00"
SELECT jsonb_path_query('["10:00:00+01", "10:00:00+02", "09:00:00+00"]', '$.datetime() ? (@ >= "10:00:00+01".datetime())');
--> "10:00:00+01:00"
--> "09:00:00+00:00"
SELECT jsonb_path_query('["2024-02-29 10:00:00+01"]', '$.datetime() ? (@ >= "2024-02-29".datetime())');
--> ERROR 0A000: cannot convert value from date to timestamptz without time zone usage
SELECT jsonb_path_query('["10:00:00+01"]', '$.datetime() ? (@ >= "10:00:00".datetime())');
--> ERROR 0A000: cannot convert value from time to timetz without time zone usage
SET TIME ZONE 'Asia/Seoul';
SELECT jsonb_path_query_tz('["2024-02-28 14:00:00+00", "2024-02-28 16:00:00+00", "2024-02-29"]', '$.datetime() ? (@ >= "2024-02-29".datetime())');
--> "2024-02-28T16:00:00+00:00"
--> "2024-02-29"
SELECT jsonb_path_query_tz('["10:00:00+08", "10:00:00+09", "10:00:00+10"]', '$.datetime() ? (@ >= "10:00:00".datetime())');
--> "10:00:00+08:00"
--> "10:00:00+09:00"
SELECT jsonb_path_exists_tz('"2024-02-29 00:00:00+09"', '$.datetime() ? (@ == "2024-02-29".datetime())'), jsonb_path_match_tz('"2024-02-29 00:00:00+09"', '$.datetime() < "2024-02-29".datetime()'), jsonb_path_query_first_tz('"2024-02-29"', '$.datetime()'), jsonb_path_query_array_tz('["2024-02-29"]', '$[*].datetime()');
--> t|f|"2024-02-29"|["2024-02-29"]
SELECT jsonb_path_query_array('{}', '(exists ($.**.abs())).type()');
--> ["boolean"]
SELECT jsonb_path_query_array('{"a": 1}', '(!($.a == 1)).type()');
--> ["boolean"]
SELECT jsonb_path_query_array('{"a": 1}', '(($.a == "x") is unknown).type()');
--> ["boolean"]
SELECT '((((($)))) + ((1))) * 2'::jsonpath;
--> (($ + 1) * 2)
SELECT '$ == 1 || $ == 2 || $ == 3 && $ == 4 && !($ == 5)'::jsonpath;
--> (($ == 1 || $ == 2) || ($ == 3 && $ == 4) && !($ == 5))
SELECT '- + - $.a.abs() - -1'::jsonpath;
--> (-(+(-$."a".abs())) - -1)
SELECT '1 + !($ == 1)'::jsonpath;
--> ERROR 42601: syntax error at or near "!" of jsonpath input
SELECT '$ == 1 == 2'::jsonpath;
--> ERROR 42601: syntax error at or near "==" of jsonpath input
SELECT 'exists ($ == 1)'::jsonpath;
--> ERROR 42601: syntax error at or near "==" of jsonpath input
SELECT 'last + @.a'::jsonpath;
--> ERROR 42601: LAST is allowed only in array subscripts
SELECT '$. 12ab == 12ab'::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '$. 12ab'::jsonpath;
--> $."12ab"
SELECT '$ "x"'::jsonpath;
--> ERROR 42601: syntax error at or near """ of jsonpath input
