CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE TYPE hue AS ENUM ('red', 'blue');
SELECT coalesce(1, 'a'::text);
--> ERROR 42804: COALESCE types integer and text cannot be matched
SELECT coalesce('a'::text, 1);
--> ERROR 42804: COALESCE types text and integer cannot be matched
SELECT coalesce(NULL, 1, true);
--> ERROR 42804: COALESCE types integer and boolean cannot be matched
SELECT coalesce(1, 2.5, now());
--> ERROR 42804: COALESCE types numeric and timestamp with time zone cannot be matched
SELECT ARRAY[1, 'a'::text];
--> ERROR 42804: ARRAY types integer and text cannot be matched
SELECT ARRAY[1, 2.5, true];
--> ERROR 42804: ARRAY types numeric and boolean cannot be matched
SELECT ARRAY['a'::varchar, 1];
--> ERROR 42804: ARRAY types character varying and integer cannot be matched
SELECT CASE WHEN true THEN 1 ELSE 'a'::text END;
--> ERROR 42804: CASE types text and integer cannot be matched
SELECT CASE WHEN true THEN 1 WHEN false THEN 'a'::text END;
--> ERROR 42804: CASE types integer and text cannot be matched
SELECT CASE WHEN true THEN 1 WHEN false THEN true ELSE 2.5 END;
--> ERROR 42804: CASE types numeric and boolean cannot be matched
SELECT greatest(1, 'a'::text), 1;
--> ERROR 42804: GREATEST types integer and text cannot be matched
SELECT least(now(), 1);
--> ERROR 42804: LEAST types timestamp with time zone and integer cannot be matched
SELECT 1 UNION SELECT 'a'::text;
--> ERROR 42804: UNION types integer and text cannot be matched
SELECT 1, now() UNION ALL SELECT 2, 5;
--> ERROR 42804: UNION types timestamp with time zone and integer cannot be matched
SELECT 1 INTERSECT SELECT 'a'::text;
--> ERROR 42804: INTERSECT types integer and text cannot be matched
SELECT 1 EXCEPT SELECT true;
--> ERROR 42804: EXCEPT types integer and boolean cannot be matched
VALUES (1), ('a'::text);
--> ERROR 42804: VALUES types integer and text cannot be matched
VALUES (1, 'x'), (2, 'y'), (3, now()), ('a'::text, 1);
--> ERROR 42804: VALUES types integer and text cannot be matched
SELECT coalesce('sad'::mood, 'red'::hue);
--> ERROR 42846: COALESCE could not convert type hue to mood
SELECT coalesce('sad'::mood, 'x'::text);
--> ERROR 42804: COALESCE types mood and text cannot be matched
SELECT ARRAY['sad'::mood, 'red'::hue];
--> ERROR 42846: ARRAY could not convert type hue to mood
SELECT CASE WHEN true THEN 'sad'::mood ELSE 'red'::hue END;
--> ERROR 42846: CASE/WHEN could not convert type mood to hue
SELECT 'sad'::mood UNION SELECT 'red'::hue;
--> ERROR 42846: UNION could not convert type hue to mood
VALUES ('sad'::mood), ('red'::hue);
--> ERROR 42846: VALUES could not convert type hue to mood
SELECT greatest('sad'::mood, 'red'::hue);
--> ERROR 42846: GREATEST could not convert type hue to mood
SELECT 1 IN (1, 'a'::text);
--> ERROR 42883: operator does not exist: integer = text
SELECT 1 IN (1, 2.5, true);
--> ERROR 42883: operator does not exist: integer = boolean
SELECT nullif(1, 'a'::text);
--> ERROR 42883: operator does not exist: integer = text
SELECT coalesce(ARRAY[1], 2);
--> ERROR 42804: COALESCE types integer[] and integer cannot be matched
SELECT coalesce(ARRAY[1], ARRAY[2.5]);
--> {1}
SELECT coalesce('{}'::json, '{}'::jsonb);
--> ERROR 42846: COALESCE could not convert type jsonb to json
SELECT coalesce('1 day'::interval, '10:00'::time);
--> ERROR 42804: COALESCE types interval and time without time zone cannot be matched
SELECT coalesce(current_date, now()) IS NULL;
--> f
SELECT coalesce('a'::text, '\x00'::bytea);
--> ERROR 42804: COALESCE types text and bytea cannot be matched
SELECT coalesce(int4range(1,2), int8range(1,2));
--> ERROR 42846: COALESCE could not convert type int8range to int4range
SELECT coalesce(ROW(1,2), 1);
--> ERROR 42804: COALESCE types record and integer cannot be matched
SELECT lag(1, 1, 'a'::text) OVER ();
--> ERROR 42883: function lag(integer, integer, text) does not exist
SELECT * FROM (SELECT 1 AS a) x JOIN (SELECT 'a'::text AS a) y USING (a);
--> ERROR 42883: operator does not exist: integer = text
SELECT * FROM (SELECT 1 AS a) x FULL JOIN (SELECT true AS a) y USING (a);
--> ERROR 42883: operator does not exist: integer = boolean
SELECT 1 UNION SELECT 2 UNION SELECT 'a'::text;
--> ERROR 42804: UNION types integer and text cannot be matched
SELECT NULL UNION SELECT 1 UNION SELECT true;
--> ERROR 42804: UNION types integer and boolean cannot be matched
WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT 'a'::text FROM t) SELECT * FROM t;
--> ERROR 42804: UNION types integer and text cannot be matched
WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1.5 FROM t WHERE n < 3) SELECT * FROM t;
--> ERROR 42804: recursive query "t" column 1 has type integer in non-recursive term but type numeric overall
CREATE TABLE tt (a int, b text, c mood);
SELECT coalesce(a, b) FROM tt;
--> ERROR 42804: COALESCE types integer and text cannot be matched
SELECT CASE WHEN a = 1 THEN a WHEN a = 2 THEN b ELSE c END FROM tt;
--> ERROR 42804: CASE types mood and integer cannot be matched
SELECT coalesce(c, b) FROM tt;
--> ERROR 42804: COALESCE types mood and text cannot be matched
SELECT coalesce(b, c) FROM tt;
--> ERROR 42804: COALESCE types text and mood cannot be matched
SELECT a FROM tt UNION SELECT b FROM tt;
--> ERROR 42804: UNION types integer and text cannot be matched
SELECT array_agg(coalesce(a, c)) FROM tt;
--> ERROR 42804: COALESCE types integer and mood cannot be matched
CREATE VIEW vv AS SELECT coalesce(a, b) FROM tt;
--> ERROR 42804: COALESCE types integer and text cannot be matched
WITH RECURSIVE t(n, m) AS (SELECT 1, 'a'::varchar UNION ALL SELECT n + 1, m || 'x' FROM t WHERE n < 3) SELECT * FROM t;
--> 1|a
--> 2|ax
--> 3|axx
DROP TABLE tt;
DROP TYPE mood;
DROP TYPE hue;
