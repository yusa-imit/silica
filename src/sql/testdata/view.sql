-- What a view keeps when its tables change. See `answer_file_test.zig`.
CREATE TABLE t (id int PRIMARY KEY, n int, s text);
INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b');
CREATE TABLE u (id int, t_id int, v text);
INSERT INTO u VALUES (5, 1, 'x'), (6, 2, 'y');
CREATE VIEW bad AS SELECT * FROM nothing;
--> ERROR 42P01: relation "nothing" does not exist
CREATE VIEW bad AS SELECT nothing FROM t;
--> ERROR 42703: column "nothing" does not exist
CREATE VIEW star AS SELECT * FROM t;
CREATE VIEW stars AS SELECT u.*, t.* FROM t JOIN u ON u.t_id = t.id;
--> ERROR 42701: column "id" specified more than once
CREATE VIEW stars (a, b, c, d, e, f) AS SELECT u.*, t.* FROM t JOIN u ON u.t_id = t.id;
CREATE VIEW shared AS SELECT * FROM t JOIN u USING (id);
CREATE VIEW sub AS SELECT * FROM (SELECT * FROM t WHERE n > 5) AS q WHERE EXISTS (SELECT * FROM u WHERE u.t_id = q.id);
CREATE VIEW both_of AS SELECT * FROM t UNION ALL SELECT * FROM t WHERE id = 1;
CREATE VIEW cte AS WITH w AS (SELECT * FROM t) SELECT * FROM w;
CREATE VIEW fun AS SELECT * FROM generate_series(1, 2) AS g, unnest(ARRAY[1, 2]) WITH ORDINALITY AS q (x, o);
CREATE VIEW vals AS SELECT * FROM (VALUES (1, 'a')) AS v;
CREATE VIEW odd AS SELECT id AS "Id", n AS "select" FROM t;
CREATE VIEW over_odd AS SELECT * FROM odd;
ALTER TABLE t ADD COLUMN z int DEFAULT 5;
SELECT * FROM star ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM stars ORDER BY a;
--> 5|1|x|1|10|a
--> 6|2|y|2|20|b
SELECT * FROM shared;
SELECT * FROM sub ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM both_of ORDER BY id;
--> 1|10|a
--> 1|10|a
--> 2|20|b
SELECT * FROM cte ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM fun ORDER BY g, x;
--> 1|1|1
--> 1|2|2
--> 2|1|1
--> 2|2|2
SELECT * FROM vals;
--> 1|a
SELECT * FROM over_odd ORDER BY 1;
--> 1|10
--> 2|20
ALTER TABLE t DROP COLUMN z;
SELECT * FROM star ORDER BY id;
--> 1|10|a
--> 2|20|b
ALTER TABLE t DROP COLUMN n;
--> ERROR 2BP01: cannot drop column n of table t because other objects depend on it
ALTER TABLE u DROP COLUMN v;
--> ERROR 2BP01: cannot drop column v of table u because other objects depend on it
ALTER TABLE t ALTER COLUMN n TYPE bigint;
--> ERROR 0A000: cannot alter type of a column used by a view or rule
ALTER TABLE t RENAME COLUMN n TO amount;
SELECT * FROM star ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM stars ORDER BY a;
--> 5|1|x|1|10|a
--> 6|2|y|2|20|b
SELECT * FROM sub ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM over_odd ORDER BY 1;
--> 1|10
--> 2|20
ALTER TABLE t RENAME TO items;
SELECT * FROM star ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM stars ORDER BY a;
--> 5|1|x|1|10|a
--> 6|2|y|2|20|b
SELECT * FROM shared;
SELECT * FROM sub ORDER BY id;
--> 1|10|a
--> 2|20|b
SELECT * FROM cte ORDER BY id;
--> 1|10|a
--> 2|20|b
ALTER TABLE items RENAME COLUMN id TO nr;
SELECT * FROM shared;
SELECT * FROM star ORDER BY id;
--> 1|10|a
--> 2|20|b
CREATE SCHEMA app;
ALTER TABLE items SET SCHEMA app;
SELECT * FROM star ORDER BY id;
--> 1|10|a
--> 2|20|b
ALTER TABLE app.items SET SCHEMA public;
CREATE VIEW dep AS SELECT max(amount) AS m, s FROM items GROUP BY s HAVING count(nr) > 0 ORDER BY s;
ALTER TABLE items RENAME COLUMN s TO letter;
SELECT * FROM dep;
--> 10|a
--> 20|b
SELECT letter FROM dep;
--> ERROR 42703: column "letter" does not exist
ALTER VIEW dep RENAME TO deps;
ALTER VIEW deps RENAME COLUMN m TO most;
SELECT most FROM deps;
--> 10
--> 20
CREATE VIEW over_deps AS SELECT most, s FROM deps;
ALTER VIEW deps RENAME TO depends;
ALTER VIEW depends RENAME COLUMN most TO top;
SELECT * FROM over_deps;
--> 10|a
--> 20|b
ALTER TABLE depends RENAME COLUMN top TO most;
ALTER VIEW depends SET SCHEMA app;
SELECT * FROM over_deps;
--> 10|a
--> 20|b
ALTER VIEW IF EXISTS nothing RENAME TO x;
--> NOTICE: relation "nothing" does not exist, skipping
ALTER VIEW items RENAME TO x;
--> ERROR 42809: "items" is not a view
ALTER VIEW star RENAME TO stars;
--> ERROR 42P07: relation "stars" already exists
CREATE OR REPLACE VIEW odd AS SELECT nr AS "Id", amount AS "select", letter FROM items;
SELECT * FROM over_odd ORDER BY 1;
--> 1|10
--> 2|20
CREATE OR REPLACE VIEW odd AS SELECT nr AS "Id" FROM items;
--> ERROR 42P16: cannot drop columns from view
CREATE OR REPLACE VIEW odd AS SELECT nr AS x, amount AS "select", letter FROM items;
--> ERROR 42P16: cannot change name of view column "Id" to "x"
ALTER TABLE items DROP COLUMN letter CASCADE;
--> NOTICE: drop cascades to 10 other objects
SELECT viewname FROM pg_views WHERE schemaname IN ('public', 'app') ORDER BY 1;
--> fun
--> vals
DROP TABLE items;
DROP TABLE items CASCADE;
--> ERROR 42P01: table "items" does not exist
SELECT viewname FROM pg_views WHERE schemaname IN ('public', 'app') ORDER BY 1;
--> fun
--> vals
