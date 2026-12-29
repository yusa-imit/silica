SELECT jsonb_each('{"a":1,"b":2}');
--> (a,1)
--> (b,2)
SELECT (jsonb_each('{"a":1,"b":2}')).*;
--> a|1
--> b|2
SELECT (jsonb_each_text(j)).*, id FROM (VALUES (1, '{"x": "1", "y": null}'::jsonb), (2, '{}')) t(id, j);
--> x|1|1
--> y|NULL|1
SELECT id, (jsonb_each(j)).key FROM (VALUES (1, '{"x": "1", "y": null}'::jsonb), (2, '{}')) t(id, j) ORDER BY 2 DESC;
--> 1|y
--> 1|x
SELECT (jsonb_each('{"a":1,"b":2}')).nix;
--> ERROR 42703: could not identify column "nix" in record data type
SELECT pg_typeof(json_each('{"a":1}')), pg_typeof((json_each('{"a":1}')).value);
--> record|json
SELECT (json_each('{"a":[1, 2]}')).value -> 0;
--> 1
SELECT * FROM jsonb_to_recordset('[{"a":1,"b":"x"},{"a":2}]') AS x(a int, b text);
--> 1|x
--> 2|NULL
SELECT * FROM json_to_record('{"a":1,"b":"x"}') AS x(a int, b text);
--> 1|x
SELECT x.b, x.a + 1 FROM json_to_record('{"a":1,"b":"x"}') x(a int, b text);
--> x|2
SELECT * FROM jsonb_to_recordset('[{"a":1,"b":"x"},{"a":2}]') WITH ORDINALITY AS x(a int, b text);
--> ERROR 42601: WITH ORDINALITY cannot be used with a column definition list
SELECT * FROM jsonb_to_recordset('[{"a":[1,2],"b":{"c":1}},{"a":"{3,4}","b":"s"},{"a":[]},{"a":null}]') AS x(a int[], b jsonb);
--> {1,2}|{"c": 1}
--> {3,4}|"s"
--> {}|NULL
--> NULL|NULL
SELECT * FROM jsonb_to_recordset('[{"a":1.5,"b":{"c":1},"c":"2020-01-01","d":true}]') AS x(a numeric(5,1), b text, c date, d boolean);
--> 1.5|{"c": 1}|2020-01-01|t
SELECT * FROM json_to_recordset('[{"a":1.50,"b":{"c" : 1},"c":"2020-01-01 10:00","d":"yes"}]') AS x(a text, b json, c timestamp, d boolean);
--> 1.50|{"c" : 1}|2020-01-01 10:00:00|t
SELECT * FROM jsonb_to_recordset('[{"a":"x"}]') AS x(a int);
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT * FROM jsonb_to_recordset('[{"a":1.5}]') AS x(a int);
--> ERROR 22P02: invalid input syntax for type integer: "1.5"
SELECT * FROM jsonb_to_recordset('[{"a":"toolong"}]') AS x(a varchar(3));
--> ERROR 22001: value too long for type character varying(3)
SELECT * FROM jsonb_to_recordset('[{"a":5}]') AS x(a int[]);
--> ERROR 22P02: expected JSON array
SELECT * FROM jsonb_to_recordset('[{"a":{"b":1}}]') AS x(a int[]);
--> ERROR 22P02: expected JSON array
SELECT * FROM jsonb_to_recordset('[{"a":["x"]}]') AS x(a int[]);
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT * FROM jsonb_to_recordset('{"a":5}') AS x(a int);
--> ERROR 22023: cannot call jsonb_to_recordset on a non-array
SELECT * FROM jsonb_to_recordset('5') AS x(a int);
--> ERROR 22023: cannot call jsonb_to_recordset on a non-array
SELECT * FROM jsonb_to_recordset('[5]') AS x(a int);
--> ERROR 22023: argument of jsonb_to_recordset must be an array of objects
SELECT * FROM jsonb_to_recordset('null') AS x(a int);
--> ERROR 22023: cannot call jsonb_to_recordset on a non-array
SELECT * FROM json_to_recordset('null') AS x(a int);
--> ERROR 22023: cannot call json_to_recordset on a scalar
SELECT * FROM json_to_record(NULL) AS x(a int, b text);
--> NULL|NULL
SELECT * FROM jsonb_to_recordset(NULL) AS x(a int, b text);
SELECT * FROM json_to_recordset('{"a":5}') AS x(a int);
--> ERROR 22023: cannot call json_to_recordset on an object
SELECT * FROM json_to_recordset('[5]') AS x(a int);
--> ERROR 22023: argument of json_to_recordset must be an array of objects
SELECT * FROM json_to_record('{"a":5}');
--> ERROR 42601: a column definition list is required for functions returning "record"
SELECT * FROM json_to_record('{"a":5}') x;
--> ERROR 42601: a column definition list is required for functions returning "record"
SELECT * FROM json_to_record('{"a":5}') x(a);
--> ERROR 42601: a column definition list is required for functions returning "record"
SELECT * FROM jsonb_each('{"a":5}') x(a int, b text);
--> ERROR 42601: a column definition list is redundant for a function with OUT parameters
SELECT * FROM json_to_record('{"a":1,"a":2}') AS x(a int);
--> 2
SELECT * FROM json_to_record('{"A":1,"a b":2}') AS x("A" int, "a b" int, "a" int);
--> 1|2|NULL
CREATE TABLE people (id INT PRIMARY KEY, name TEXT, tags TEXT[]);
INSERT INTO people SELECT * FROM jsonb_to_recordset('[{"id":1,"name":"Ann","tags":["a","b"]},{"id":2,"name":"Bob"}]') AS x(id int, name text, tags text[]);
SELECT * FROM people ORDER BY id;
--> 1|Ann|{a,b}
--> 2|Bob|NULL
UPDATE people p SET name = x.name FROM json_to_recordset('[{"id":1,"name":"Eve"}]') AS x(id int, name text) WHERE p.id = x.id;
SELECT p.id, x.k FROM people p, jsonb_to_record(jsonb_build_object('k', p.name)) AS x(k text) ORDER BY 1;
--> 1|Eve
--> 2|Bob
SELECT p.id, x.* FROM people p LEFT JOIN LATERAL jsonb_to_recordset('[{"k": 1}]') AS x(k int) ON x.k = p.id ORDER BY 1;
--> 1|1
--> 2|NULL
SELECT regexp_matches('foobarbequebaz', '(bar)(beque)');
--> {bar,beque}
SELECT regexp_matches('foobarbequebazilbarfbonk', '(b[^b]+)(b[^b]+)', 'g');
--> {bar,beque}
--> {bazil,barf}
SELECT (regexp_matches('a1b2', '\d', 'g'))[1];
--> 1
--> 2
SELECT regexp_matches('abc', 'x*', 'g');
--> {""}
--> {""}
--> {""}
--> {""}
SELECT regexp_matches('abc', 'x', 'g');
SELECT regexp_matches(NULL, 'x', 'g');
SELECT id, regexp_matches(t, '(\w)(\d)?', 'gi') FROM (VALUES (1, 'a1 B2'), (2, '--'), (3, 'z')) v(id, t);
--> 1|{a,1}
--> 1|{B,2}
--> 3|{z,NULL}
SELECT * FROM regexp_matches('a=1,b=2', '(\w)=(\d)', 'g') AS m;
--> {a,1}
--> {b,2}
SELECT m[1] AS k, m[2] AS v FROM regexp_matches('a=1,b=2', '(\w)=(\d)', 'g') AS m;
--> a|1
--> b|2
SELECT array_agg(m[1]) FROM regexp_matches('a=1,b=2', '(\w)=(\d)', 'g') AS m;
--> {a,b}
SELECT (SELECT regexp_matches('abc', 'b'));
--> {b}
CREATE VIEW kv AS SELECT id, (jsonb_each(to_jsonb(p))).* FROM people p;
SELECT * FROM kv ORDER BY id, key;
--> 1|id|1
--> 1|name|"Eve"
--> 1|tags|["a", "b"]
--> 2|id|2
--> 2|name|"Bob"
--> 2|tags|null
SELECT pg_get_viewdef('kv'::regclass) IS NOT NULL;
--> t
CREATE VIEW rs AS SELECT * FROM jsonb_to_recordset('[{"a":1}]') AS x(a int, b numeric(4,2));
SELECT * FROM rs;
--> 1|NULL
