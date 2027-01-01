SELECT '(1,2)'::point, '1,2'::point, ' ( 1.5 , -2e3 ) '::point, point(3, 4.5), point '(0.1,1e-7)', '(1e300,-0)'::point;
--> (1,2)|(1,2)|(1.5,-2000)|(3,4.5)|(0.1,1e-07)|(1e+300,-0)
SELECT '(1,2'::point;
--> ERROR 22P02: invalid input syntax for type point: "(1,2"
SELECT '1'::point;
--> ERROR 22P02: invalid input syntax for type point: "1"
SELECT '(1,2)x'::point;
--> ERROR 22P02: invalid input syntax for type point: "(1,2)x"
SELECT ''::point;
--> ERROR 22P02: invalid input syntax for type point: ""
SELECT '(a,b)'::point;
--> ERROR 22P02: invalid input syntax for type point: "(a,b)"
SELECT '(1,2,3)'::point;
--> ERROR 22P02: invalid input syntax for type point: "(1,2,3)"
SELECT '((1,2))'::point;
--> ERROR 22P02: invalid input syntax for type point: "((1,2))"
SELECT '(1e400,2)'::point;
--> ERROR 22003: "1e400" is out of range for type double precision
SELECT '(NaN,Infinity)'::point, '(inf,-inf)'::point;
--> (NaN,Infinity)|(Infinity,-Infinity)
SELECT ('(1,2)'::point)[0], ('(1,2)'::point)[1], ('(1,2)'::point)[2], ('(1,2)'::point)[0][1], ('(1,2)'::point)[NULL];
--> 1|2|NULL|NULL|NULL
SELECT ('(1,2)'::point)[0:1];
--> ERROR 0A000: slices of fixed-length arrays not implemented
SELECT '(1,2)'::point + '(3,4)'::point, '(1,2)'::point - '(3,4)'::point, '(1,2)'::point * '(3,4)'::point, '(1,2)'::point / '(3,4)'::point;
--> (4,6)|(-2,-2)|(-5,10)|(0.44,0.08)
SELECT '(1,2)'::point + '(3,4)', '(1,2)' - '(3,4)'::point;
--> (4,6)|(-2,-2)
SELECT '(1,2)'::point / '(0,0)'::point;
--> ERROR 22012: division by zero
SELECT '(1e300,0)'::point * '(1e300,0)'::point;
--> ERROR 22003: value out of range: overflow
SELECT '(1e-300,0)'::point * '(1e-300,0)'::point;
--> ERROR 22003: value out of range: underflow
SELECT '(1,2)'::point + 1;
--> ERROR 42883: operator does not exist: point + integer
SELECT '(1,2)'::point * 2;
--> ERROR 42883: operator does not exist: point * integer
SELECT '(0,0)'::point <-> '(3,4)'::point, '(0,0)'::point <-> '(3,4)', '(0,0)' <-> '(3,4)'::point;
--> 5|5|5
SELECT '(0,0)'::point <-> 5;
--> ERROR 42883: operator does not exist: point <-> integer
SELECT '(1,2)'::point ~= '(1,2)'::point, '(1,2)'::point ~= '(1,2.0000001)', '(1,2)'::point ~= '(1,2.1)', '(NaN,0)'::point ~= '(NaN,0)';
--> t|t|f|t
SELECT 1 ~= 1;
--> ERROR 42883: operator does not exist: integer ~= integer
SELECT '(1,2)'::point = '(1,2)'::point;
--> ERROR 42883: operator does not exist: point = point
SELECT '(1,2)'::point = '(1,2)';
--> ERROR 42883: operator does not exist: point = unknown
SELECT '(1,2)'::point <> '(1,2)'::point, '(1,2)'::point <> '(1,3)'::point, '(1,2)'::point <> '(1,2)';
--> f|t|f
SELECT '(1,2)'::point < '(1,2)'::point;
--> ERROR 42883: operator does not exist: point < point
SELECT '(1,2)'::point << '(2,2)'::point, '(1,2)'::point >> '(2,2)'::point, '(1,2)'::point << '(2,2)';
--> t|f|t
SELECT pg_typeof('(1,2)'::point), pg_typeof(('(1,2)'::point)[0]), pg_typeof('(0,0)'::point <-> '(3,4)'::point);
--> point|double precision|double precision
SELECT '(1,2)'::point::text, '(1,2)'::point || 'x';
--> (1,2)|(1,2)x
SELECT 1::point;
--> ERROR 42846: cannot cast type integer to point
SELECT '(1,2)'::point::int;
--> ERROR 42846: cannot cast type point to integer
SELECT - '(1,2)'::point;
--> ERROR 42883: operator does not exist: - point
SELECT point(1, NULL), point('1', '2'), point('(1,2)'), point(1, 2.5);
--> NULL|(1,2)|(1,2)|(1,2.5)
SELECT point('x', 1);
--> ERROR 22P02: invalid input syntax for type double precision: "x"
SELECT point(1, 2, 3);
--> ERROR 42883: function point(integer, integer, integer) does not exist
CREATE TABLE place (id int PRIMARY KEY, at point, old point DEFAULT '(0,0)', l point[]);
INSERT INTO place (id, at) VALUES (1, '(1,2)'), (2, point(3, 4)), (3, NULL), (4, '(-1,0.5)');
INSERT INTO place (id, at) VALUES (5, 5);
--> ERROR 42804: column "at" is of type point but expression is of type integer
SELECT * FROM place ORDER BY id;
--> 1|(1,2)|(0,0)|NULL
--> 2|(3,4)|(0,0)|NULL
--> 3|NULL|(0,0)|NULL
--> 4|(-1,0.5)|(0,0)|NULL
SELECT at[0], at[1], place.at[1] FROM place ORDER BY id;
--> 1|2|2
--> 3|4|4
--> NULL|NULL|NULL
--> -1|0.5|0.5
SELECT id, at <-> '(0,0)' AS d FROM place ORDER BY at <-> '(0,0)' LIMIT 2;
--> 4|1.118033988749895
--> 1|2.23606797749979
SELECT id FROM place WHERE at <-> point(1, 2) < 0.5;
--> 1
SELECT id FROM place WHERE at ~= '(3,4)';
--> 2
SELECT id FROM place WHERE at = '(3,4)';
--> ERROR 42883: operator does not exist: point = unknown
SELECT max(at) FROM place;
--> ERROR 42883: function max(point) does not exist
CREATE INDEX ON place (at);
--> ERROR 42704: data type point has no default operator class for access method "btree"
CREATE INDEX ON place USING hash (at);
--> ERROR 42704: data type point has no default operator class for access method "hash"
CREATE INDEX place_at ON place USING gist (at);
SELECT at FROM place WHERE id = 1 UNION ALL SELECT '(9,9)';
--> (1,2)
--> (9,9)
UPDATE place SET at = at + '(1,1)' WHERE id = 1 RETURNING at;
--> (2,3)
SELECT to_json(at), row_to_json(place) FROM place WHERE id = 2;
--> "(3,4)"|{"id":2,"at":"(3,4)","old":"(0,0)","l":null}
SELECT ARRAY['(1,2)', '(3,4)']::point[], '{"(1,2)","(3,4)"}'::point[], array_agg(at ORDER BY id) FROM place;
--> {"(1,2)","(3,4)"}|{"(1,2)","(3,4)"}|{"(2,3)","(3,4)",NULL,"(-1,0.5)"}
SELECT coalesce(at, '(9,9)') FROM place ORDER BY id;
--> (2,3)
--> (3,4)
--> (9,9)
--> (-1,0.5)
SELECT count(at), array_length(array_agg(at), 1) FROM place;
--> 3|4
SELECT typname, oid, typarray, typlen, typcategory, typelem FROM pg_type WHERE typname IN ('point', '_point') ORDER BY oid;
--> point|600|1017|16|G|701
--> _point|1017|0|-1|A|600
SELECT column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 'place' ORDER BY ordinal_position;
--> id|integer|int4
--> at|point|point
--> old|point|point
--> l|ARRAY|_point
CREATE FUNCTION away(point) RETURNS float8 LANGUAGE sql AS 'SELECT $1 <-> ''(0,0)''';
SELECT away('(3,4)'), away(at) FROM place WHERE id = 2;
--> 5|5
CREATE FUNCTION half(p point) RETURNS point LANGUAGE plpgsql AS $$ BEGIN RETURN point(p[0] / 2, p[1] / 2); END $$;
SELECT half('(3,4)'), (half(at))[0] FROM place WHERE id = 2;
--> (1.5,2)|1.5
CREATE VIEW near AS SELECT id, at <-> '(1,1)' AS d, at ~= '(3,4)' AS same FROM place;
SELECT * FROM near ORDER BY id;
--> 1|2.23606797749979|f
--> 2|3.6055512754639896|t
--> 3|NULL|NULL
--> 4|2.0615528128088303|f
CREATE DOMAIN north AS point CHECK (VALUE[1] >= 0);
SELECT '(1,2)'::north;
--> (1,2)
SELECT '(1,-2)'::north;
--> ERROR 23514: value for domain north violates check constraint "north_check"
SELECT CASE WHEN true THEN point(1,2) END;
--> (1,2)
SELECT x.p FROM (VALUES (point(1,2)), (NULL)) AS x (p);
--> (1,2)
--> NULL
SELECT money(5), money('$5'), macaddr('08002b010203'), regclass('pg_class'), name('abc'), oid('5'), int4range('[1,2]');
--> $5.00|$5.00|08:00:2b:01:02:03|pg_class|abc|5|[1,3)
SELECT macaddr(5);
--> ERROR 42883: function macaddr(integer) does not exist
