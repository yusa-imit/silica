CREATE TYPE spot AS (lat real, lon real);
CREATE TYPE addr AS (street text, city text, at spot, tags text[], spots spot[]);
CREATE DOMAIN pos AS integer CHECK (VALUE > 0);
CREATE DOMAIN need AS text NOT NULL;
CREATE TABLE p (id int, n numeric(4,1), v varchar(3), b boolean, d timestamptz, j json, k jsonb, a addr, l addr[], q pos, e int[]);
SET TimeZone = 'UTC';
SELECT * FROM jsonb_to_record('[1]') AS x(a int);
--> ERROR 22023: cannot call populate_composite on an array
SELECT * FROM json_to_record('[1]') AS x(a int);
--> ERROR 22023: cannot call populate_composite on an array
SELECT * FROM json_to_record('1') AS x(a int);
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT * FROM json_populate_record(NULL::addr, '[1]');
--> ERROR 22023: cannot call populate_composite on an array
SELECT * FROM json_populate_record(NULL::addr, '1');
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT * FROM json_populate_record(NULL::addr, '"x"');
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT * FROM json_populate_record(NULL::addr, 'null');
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT * FROM jsonb_populate_record(NULL::addr, 'null');
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT json_populate_record(NULL::addr, 'null') IS NULL;
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT json_populate_record(NULL::addr, '{}');
--> (,,,,)
SELECT json_populate_record(ROW('a','b',NULL,NULL,NULL)::addr, '{}');
--> (a,b,,,)
SELECT json_populate_record(ROW('a','b',NULL,NULL,NULL)::addr, '{"city": null}');
--> (a,,,,)
SELECT json_populate_record(ROW('a','b',NULL,NULL,NULL)::addr, NULL);
--> (a,b,,,)
SELECT json_populate_record(NULL::addr, NULL);
--> NULL
SELECT jsonb_populate_record(NULL::addr, '{"street": "s", "at": {"lat": 1.5}, "tags": ["a", null, "b"], "spots": [{"lat": 1, "lon": 2}, {"lon": 3}, null, "(4,5)"]}');
--> (s,,"(1.5,)","{a,NULL,b}","{""(1,2)"",""(,3)"",NULL,""(4,5)""}")
SELECT jsonb_populate_record(ROW('a','b',ROW(1,2),NULL,NULL)::addr, '{"at": {"lon": 9}}');
--> (a,b,"(1,9)",,)
SELECT jsonb_populate_record(ROW('a','b',ROW(1,2),NULL,NULL)::addr, '{"at": "(3,4)"}');
--> (a,b,"(3,4)",,)
SELECT jsonb_populate_record(NULL::addr, '{"at": [1]}');
--> ERROR 22023: cannot call populate_composite on an array
SELECT jsonb_populate_record(NULL::addr, '{"at": 1}');
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT jsonb_populate_record(NULL::addr, '{"at": "x"}');
--> ERROR 22P02: malformed record literal: "x"
SELECT jsonb_populate_record(NULL::addr, '{"spots": [1]}');
--> ERROR 22023: cannot call populate_composite on a scalar
SELECT jsonb_populate_record(NULL::addr, '{"spots": {"lat": 1}}');
--> ERROR 22P02: expected JSON array
SELECT jsonb_populate_record(NULL::addr, '{"tags": 5}');
--> ERROR 22P02: expected JSON array
SELECT * FROM jsonb_populate_record(NULL::p, '{"id": 1, "n": 12.34, "v": "abc", "b": true, "d": "2024-01-02T03:04:05Z", "j": {"a": [1]}, "k": {"b":  2}, "a": {"city": "Bern"}, "l": [{"city": "Rom"}], "q": 5, "e": [1,2]}');
--> 1|12.3|abc|t|2024-01-02 03:04:05+00|{"a": [1]}|{"b": 2}|(,Bern,,,)|{"(,Rom,,,)"}|5|{1,2}
SELECT * FROM json_populate_record(NULL::p, '{"id": 1, "n": 12.34, "v": "abc", "b": true, "d": "2024-01-02T03:04:05Z", "j": {"a":  [1]}, "k": {"b":  2}, "a": {"city": "Bern"}, "l": [{"city": "Rom"}], "q": 5, "e": [1,2]}');
--> 1|12.3|abc|t|2024-01-02 03:04:05+00|{"a":  [1]}|{"b": 2}|(,Bern,,,)|{"(,Rom,,,)"}|5|{1,2}
SELECT jsonb_populate_record(NULL::p, '{"v": "abcd"}');
--> ERROR 22001: value too long for type character varying(3)
SELECT jsonb_populate_record(NULL::p, '{"q": -5}');
--> ERROR 23514: value for domain pos violates check constraint "pos_check"
SELECT jsonb_populate_record(NULL::p, '{"id": 1.5}');
--> ERROR 22P02: invalid input syntax for type integer: "1.5"
SELECT jsonb_populate_record(NULL::p, '{"id": "7"}');
--> (7,,,,,,,,,,)
SELECT jsonb_populate_record(NULL::p, '{"b": 1}');
--> (,,,t,,,,,,,)
SELECT jsonb_populate_record(NULL::p, '{"n": 12345}');
--> ERROR 22003: numeric field overflow
SELECT (jsonb_populate_record(NULL::p, '{"a": {"city": "Bern"}}')).a.city;
--> Bern
SELECT (x).city, (x).street FROM (SELECT jsonb_populate_record(NULL::addr, '{"city": "Bern"}') AS x) q;
--> Bern|NULL
SELECT * FROM jsonb_populate_recordset(NULL::spot, '[{"lat": 1}, {"lon": 2}, {}]');
--> 1|NULL
--> NULL|2
--> NULL|NULL
SELECT * FROM jsonb_populate_recordset(NULL::spot, '[{"lat": 1}, {"lon": 2}, {}]') WITH ORDINALITY;
--> 1|NULL|1
--> NULL|2|2
--> NULL|NULL|3
SELECT * FROM jsonb_populate_recordset(ROW(7,8)::spot, '[{"lat": 1}, {"lon": 2}, {}]') AS s(a, b);
--> 1|8
--> 7|2
--> 7|8
SELECT s.lat, s FROM jsonb_populate_recordset(ROW(7,8)::spot, '[{"lat": 1}, {"lon": 2}, {}]') AS s;
--> 1|(1,8)
--> 7|(7,2)
--> 7|(7,8)
SELECT jsonb_populate_recordset(NULL::spot, '[{"lat": 1}, {"lon": 2}]');
--> (1,)
--> (,2)
SELECT (jsonb_populate_recordset(NULL::spot, '[{"lat": 1}, {"lon": 2}]')).lat;
--> 1
--> NULL
SELECT * FROM jsonb_populate_recordset(NULL::spot, NULL);
SELECT * FROM jsonb_populate_recordset(NULL::spot, '[]');
SELECT * FROM jsonb_populate_recordset(NULL::spot, '[1]');
--> ERROR 22023: argument of jsonb_populate_recordset must be an array of objects
SELECT * FROM jsonb_populate_recordset(NULL::spot, '[null]');
--> ERROR 22023: argument of jsonb_populate_recordset must be an array of objects
SELECT * FROM jsonb_populate_recordset(NULL::spot, '[[1]]');
--> ERROR 22023: argument of jsonb_populate_recordset must be an array of objects
SELECT * FROM jsonb_populate_recordset(NULL::spot, '{}');
--> ERROR 22023: cannot call jsonb_populate_recordset on a non-array
SELECT * FROM jsonb_populate_recordset(NULL::spot, '1');
--> ERROR 22023: cannot call jsonb_populate_recordset on a non-array
SELECT * FROM json_populate_recordset(NULL::spot, '[1]');
--> ERROR 22023: argument of json_populate_recordset must be an array of objects
SELECT * FROM json_populate_recordset(NULL::spot, '[null]');
--> ERROR 22023: argument of json_populate_recordset must be an array of objects
SELECT * FROM json_populate_recordset(NULL::spot, '[[1]]');
--> ERROR 22023: argument of json_populate_recordset must be an array of objects
SELECT * FROM json_populate_recordset(NULL::spot, '{}');
--> ERROR 22023: cannot call json_populate_recordset on an object
SELECT * FROM json_populate_recordset(NULL::spot, '1');
--> ERROR 22023: cannot call json_populate_recordset on a scalar
SELECT * FROM json_populate_recordset(NULL::spot, '{"a":1}');
--> ERROR 22023: cannot call json_populate_recordset on an object
SELECT * FROM jsonb_populate_record(NULL, '{"a":1}');
--> ERROR 42804: could not determine polymorphic type because input has type unknown
SELECT * FROM jsonb_populate_record(5, '{"a":1}');
--> ERROR 42804: first argument of jsonb_populate_record must be a row type
SELECT jsonb_populate_record(5, '{"a":1}');
--> ERROR 42804: first argument of jsonb_populate_record must be a row type
SELECT jsonb_populate_recordset(5, '[{"a":1}]');
--> ERROR 42804: first argument of jsonb_populate_recordset must be a row type
SELECT jsonb_populate_recordset(NULL, '[{"a":1}]');
--> ERROR 42804: could not determine polymorphic type because input has type unknown
SELECT jsonb_populate_record(NULL::spot);
--> ERROR 42883: function jsonb_populate_record(spot) does not exist
SELECT jsonb_populate_record(NULL::spot, 5);
--> ERROR 42883: function jsonb_populate_record(spot, integer) does not exist
SELECT jsonb_populate_record(NULL::spot, '{"lat":1}'::json);
--> ERROR 42883: function jsonb_populate_record(spot, json) does not exist
SELECT jsonb_populate_record(NULL::spot, '{"lat":1}'::jsonb);
--> (1,)
SELECT json_populate_record(NULL::spot, '{"lat":1}'::jsonb);
--> ERROR 42883: function json_populate_record(spot, jsonb) does not exist
SELECT jsonb_populate_record(NULL::spot, '{x');
--> ERROR 22P02: invalid input syntax for type json
SELECT * FROM jsonb_to_recordset('[{"a": {"city": "Rom", "at": {"lat": 1}}, "b": [{"lat": 5}]}, {"a": "(x,y,,,)"}]') AS x(a addr, b spot[]);
--> (,Rom,"(1,)",,)|{"(5,)"}
--> (x,y,,,)|NULL
CREATE TABLE docs (id int, doc jsonb);
INSERT INTO docs VALUES (1, '{"lat": 5, "lon": 6}'), (2, '{"lat": 7}'), (3, NULL);
SELECT id, r.* FROM docs, jsonb_populate_record(NULL::spot, doc) AS r ORDER BY id;
--> 1|5|6
--> 2|7|NULL
--> 3|NULL|NULL
SELECT id, r.* FROM docs, LATERAL jsonb_populate_recordset(NULL::spot, jsonb_build_array(doc, doc)) AS r WHERE doc IS NOT NULL ORDER BY id;
--> 1|5|6
--> 1|5|6
--> 2|7|NULL
--> 2|7|NULL
SELECT id, (jsonb_populate_record(NULL::spot, doc)).* FROM docs ORDER BY id;
--> 1|5|6
--> 2|7|NULL
--> 3|NULL|NULL
INSERT INTO p (id, a) SELECT 1, jsonb_populate_record(NULL::addr, '{"city": "Oslo"}') RETURNING id, a;
--> 1|(,Oslo,,,)
UPDATE p SET a = jsonb_populate_record(a, '{"street": "new"}') RETURNING id, a;
--> 1|(new,Oslo,,,)
PREPARE i (jsonb) AS INSERT INTO p SELECT * FROM jsonb_populate_recordset(NULL::p, $1) RETURNING id, v;
EXECUTE i ('[{"id": 5, "v": "x"}, {"id": 6}]');
--> 5|x
--> 6|NULL
SELECT pg_typeof(jsonb_populate_record(NULL::spot, '{}')), pg_typeof(jsonb_populate_record(NULL::p, '{}'));
--> spot|p
CREATE VIEW vv AS SELECT * FROM jsonb_populate_record(NULL::spot, '{"lat": 5}');
SELECT * FROM vv;
--> 5|NULL
DROP TYPE spot;
--> ERROR 2BP01: cannot drop type spot because other objects depend on it
SELECT to_json(jsonb_populate_record(NULL::addr, '{"city": "Bern", "at": {"lat": 1}}'));
--> {"street":null,"city":"Bern","at":{"lat":1,"lon":null},"tags":null,"spots":null}
SELECT p FROM p WHERE id = 5;
--> (5,,x,,,,,,,,)
SELECT to_jsonb(p) - 'a' FROM p WHERE id = 5;
--> {"b": null, "d": null, "e": null, "j": null, "k": null, "l": null, "n": null, "q": null, "v": "x", "id": 5}
UPDATE p SET (id, v) = (SELECT id, v FROM jsonb_populate_record(p, '{"v": "new"}')) WHERE id = 6 RETURNING id, v;
--> 6|new
SELECT * FROM jsonb_populate_record(NULL::spot, '{"lat": 5}') AS r(a), jsonb_populate_record(NULL::spot, '{"lat": 6}');
--> 5|NULL|6|NULL
SELECT jsonb_populate_record.lat FROM jsonb_populate_record(NULL::spot, '{"lat": 6}');
--> 6
SELECT json_populate_record FROM json_populate_record(NULL::spot, '{"lat": 6}');
--> (6,)
