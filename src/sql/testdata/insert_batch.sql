CREATE TABLE a (id SERIAL PRIMARY KEY, n INTEGER CHECK (n < 5000), t TEXT DEFAULT 'x', twice INTEGER GENERATED ALWAYS AS (n * 2) STORED);
INSERT INTO a (n) SELECT i FROM generate_series(1, 3500) i;
SELECT count(*), sum(id), sum(n), sum(twice), min(t) FROM a;
--> 3500|6126750|6126750|12253500|x
INSERT INTO a (n, t) SELECT n, 'again ' || n FROM a WHERE n <= 2500;
SELECT count(*), sum(id), count(DISTINCT t), max(t) FROM a;
--> 6000|18003000|2501|x
INSERT INTO a (n) SELECT i FROM generate_series(3000, 7500) i;
--> ERROR 23514: new row for relation "a" violates check constraint "a_n_check"
SELECT count(*), sum(id) FROM a;
--> 6000|18003000
INSERT INTO a (id, n) SELECT i, 1 FROM generate_series(20000, 22000) i UNION ALL SELECT 20500, 2;
--> ERROR 23505: duplicate key value violates unique constraint "a_pkey"
SELECT count(*), max(id) FROM a;
--> 6000|6000
INSERT INTO a (n) SELECT CASE WHEN i = 2100 THEN 1 / (i - 2100) ELSE i END FROM generate_series(1, 2200) i;
--> ERROR 22012: division by zero
SELECT count(*) FROM a;
--> 6000
BEGIN;
INSERT INTO a (id, n) SELECT i, 0 FROM generate_series(30001, 31000) i;
INSERT INTO a (id, n) SELECT i, 0 FROM generate_series(31001, 32001) i;
INSERT INTO a (id, n, t) SELECT id + 10000, n, 'copy' FROM a WHERE id > 30000 AND id % 2 = 1;
SELECT count(*), sum(id) FROM a WHERE id > 30000;
--> 3002|103075002
ROLLBACK;
SELECT count(*), sum(n) FROM a;
--> 6000|9253000
CREATE TABLE b (LIKE a INCLUDING ALL);
INSERT INTO b (id, n, t) SELECT a.id, a.n, x.t FROM a JOIN a x ON x.id = a.id + 1;
SELECT count(*), min(t), max(t) FROM b;
--> 5999|again 1|x
INSERT INTO b SELECT * FROM b WHERE id < 0;
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "twice"
INSERT INTO b (id, n) SELECT 50000 + id, (SELECT count(*) FROM b x WHERE x.id < b.id AND x.id < 10) FROM b WHERE id < 1500;
SELECT count(*), sum(n) FROM b WHERE id > 50000;
--> 1499|13446
CREATE TABLE seen (n INTEGER);
CREATE FUNCTION look() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO seen SELECT count(*) FROM b; RETURN NULL; END $$;
CREATE TRIGGER t AFTER INSERT ON b FOR EACH STATEMENT EXECUTE FUNCTION look();
INSERT INTO b (id, n) SELECT 100000 + i, 0 FROM generate_series(1, 2100) i;
SELECT * FROM seen;
--> 9598
CREATE TABLE child (id INTEGER PRIMARY KEY, b_id INTEGER REFERENCES b);
INSERT INTO child SELECT i, 100000 + i FROM generate_series(1, 2100) i;
INSERT INTO child SELECT i, 100000 + i FROM generate_series(2101, 4000) i;
--> ERROR 23503: insert or update on table "child" violates foreign key constraint "child_b_id_fkey"
SELECT count(*) FROM child;
--> 2100
CREATE TABLE later (id INTEGER PRIMARY KEY DEFERRABLE, n INTEGER);
INSERT INTO later SELECT i, i FROM generate_series(1, 1500) i;
INSERT INTO later SELECT i % 3000 + 1501, i FROM generate_series(1, 3001) i;
--> ERROR 23505: duplicate key value violates unique constraint "later_pkey"
SELECT count(*) FROM later;
--> 1500
CREATE VIEW small AS SELECT id, n FROM a WHERE n < 10 WITH CHECK OPTION;
INSERT INTO small SELECT 60000 + i, i % 10 FROM generate_series(1, 1200) i;
INSERT INTO small SELECT 70000 + i, i / 120 FROM generate_series(1, 1200) i;
--> ERROR 44000: new row violates check option for view "small"
SELECT count(*), sum(n) FROM small WHERE id > 60000;
--> 1200|5400
CREATE FUNCTION rows_of_a() RETURNS BIGINT LANGUAGE plpgsql AS $$ BEGIN RETURN (SELECT count(*) FROM a); END $$;
SELECT count(*) FROM a;
--> 7200
INSERT INTO a (id, n, t) SELECT 80000 + i, 1, rows_of_a() FROM generate_series(1, 3) i;
SELECT t FROM a WHERE id > 80000 ORDER BY id;
--> 7200
--> 7201
--> 7202
