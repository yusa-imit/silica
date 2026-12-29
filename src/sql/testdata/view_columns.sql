-- Views that can be written to, materialized views, and what CREATE VIEW and ALTER VIEW refuse.
CREATE TABLE t (id int PRIMARY KEY, n int, s text);
INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'b');
CREATE TABLE u (id int, t_id int, v text);
INSERT INTO u VALUES (1, 1, 'x'), (2, 2, 'y'), (7, 2, 'z');
CREATE VIEW nat AS SELECT * FROM t NATURAL JOIN u;
CREATE VIEW us AS SELECT id, t.n, u.v FROM t JOIN u USING (id) WHERE t.id > 0;
CREATE VIEW cor AS SELECT id, (SELECT v FROM u WHERE t_id = t.id ORDER BY v LIMIT 1) FROM t WHERE EXISTS (SELECT * FROM u WHERE t_id = n / 10);
CREATE VIEW small AS SELECT * FROM t WHERE n < 25 WITH CHECK OPTION;
CREATE VIEW small2 (a, b) AS SELECT id, n FROM t WHERE n < 25 WITH LOCAL CHECK OPTION;
CREATE VIEW al AS SELECT * FROM t AS a (x, y);
CREATE MATERIALIZED VIEW mv AS SELECT * FROM t;
CREATE MATERIALIZED VIEW mv2 (a, b, c) AS SELECT mv.*  FROM mv;
CREATE VIEW ofmv AS SELECT * FROM mv;
CREATE UNIQUE INDEX ON mv (id);
COMMENT ON VIEW small IS 'the small ones';
COMMENT ON COLUMN small.n IS 'less than 25';
ALTER TABLE t ADD COLUMN z int DEFAULT 5;
REFRESH MATERIALIZED VIEW mv;
SELECT * FROM mv;
--> 1|10|a
--> 2|20|b
--> 3|30|b
SELECT * FROM small ORDER BY id;
--> 1|10|a
--> 2|20|b
INSERT INTO small VALUES (4, 5, 'new');
INSERT INTO small VALUES (5, 50, 'new');
--> ERROR 44000: new row violates check option for view "small"
INSERT INTO small2 VALUES (6, 7);
INSERT INTO small2 VALUES (7, 70);
--> ERROR 44000: new row violates check option for view "small2"
UPDATE small SET n = 6 WHERE id = 4;
SELECT * FROM t ORDER BY id;
--> 1|10|a|5
--> 2|20|b|5
--> 3|30|b|5
--> 4|6|new|5
--> 6|7|NULL|5
ALTER TABLE t RENAME n TO amount;
ALTER TABLE t RENAME id TO nr;
INSERT INTO small (id, n) VALUES (8, 9);
INSERT INTO small2 VALUES (9, 90);
--> ERROR 44000: new row violates check option for view "small2"
UPDATE small2 SET b = 1 WHERE a = 8;
DELETE FROM small WHERE id = 8;
ALTER VIEW small RENAME TO tiny;
SELECT obj_description('tiny'::regclass), col_description('tiny'::regclass, 2);
--> the small ones|less than 25
ALTER VIEW tiny RENAME n TO less;
SELECT obj_description('tiny'::regclass), col_description('tiny'::regclass, 2);
--> the small ones|less than 25
SELECT * FROM tiny ORDER BY id;
--> 1|10|a
--> 2|20|b
--> 4|6|new
--> 6|7|NULL
INSERT INTO tiny (id, less) VALUES (10, 1);
ALTER MATERIALIZED VIEW mv RENAME TO stored;
ALTER MATERIALIZED VIEW stored RENAME n TO m;
REFRESH MATERIALIZED VIEW stored;
REFRESH MATERIALIZED VIEW mv2;
SELECT * FROM mv2 ORDER BY 1;
--> 1|10|a
--> 2|20|b
--> 3|30|b
--> 4|6|new
--> 6|7|NULL
--> 10|1|NULL
SELECT * FROM ofmv ORDER BY 1;
--> 1|10|a
--> 2|20|b
--> 3|30|b
--> 4|6|new
--> 6|7|NULL
--> 10|1|NULL
ALTER TABLE t DROP COLUMN amount;
--> ERROR 2BP01: cannot drop column amount of table t because other objects depend on it
ALTER TABLE t ALTER COLUMN s TYPE varchar(10);
--> ERROR 0A000: cannot alter type of a column used by a view or rule
ALTER TABLE t ALTER COLUMN z TYPE bigint;
ALTER VIEW tiny ADD COLUMN x int;
--> ERROR 42809: ALTER action ADD COLUMN cannot be performed on relation "tiny"
ALTER VIEW tiny ALTER COLUMN id SET NOT NULL;
--> ERROR 42809: ALTER action ALTER COLUMN ... SET NOT NULL cannot be performed on relation "tiny"
ALTER VIEW tiny DROP COLUMN id;
--> ERROR 42809: ALTER action DROP COLUMN cannot be performed on relation "tiny"
ALTER TABLE tiny ADD COLUMN x int;
--> ERROR 42809: ALTER action ADD COLUMN cannot be performed on relation "tiny"
ALTER VIEW tiny RENAME id TO less;
--> ERROR 42701: column "less" of relation "tiny" already exists
ALTER VIEW tiny RENAME nix TO x;
--> ERROR 42703: column "nix" does not exist
ALTER VIEW stored RENAME TO x;
--> ERROR 42809: "stored" is not a view
ALTER MATERIALIZED VIEW tiny RENAME TO x;
--> ERROR 42809: "tiny" is not a materialized view
ALTER TABLE t DROP COLUMN amount CASCADE;
--> NOTICE: drop cascades to 9 other objects
SELECT viewname FROM pg_views WHERE schemaname = 'public' ORDER BY 1;
SELECT matviewname FROM pg_matviews ORDER BY 1;
CREATE VIEW a AS SELECT 1 AS x;
CREATE VIEW b AS SELECT * FROM a;
CREATE OR REPLACE VIEW a AS SELECT x, 2 AS y FROM b;
CREATE VIEW dup AS SELECT 1 AS x, 2 AS x;
--> ERROR 42701: column "x" specified more than once
CREATE VIEW dup (a) AS SELECT 1 AS x, 2 AS a;
--> ERROR 42701: column "a" specified more than once
CREATE VIEW unk AS SELECT 'x' AS q, NULL AS w;
CREATE VIEW many (a, b, c) AS SELECT 1 AS x, 2 AS a;
--> ERROR 42601: CREATE VIEW specifies more column names than columns
CREATE VIEW t AS SELECT 1 AS x;
--> ERROR 42P07: relation "t" already exists
CREATE OR REPLACE VIEW t AS SELECT 1 AS x;
--> ERROR 42809: "t" is not a view
CREATE VIEW x.y AS SELECT 1 AS x;
--> ERROR 3F000: schema "x" does not exist
