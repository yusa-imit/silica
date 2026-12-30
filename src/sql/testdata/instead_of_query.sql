CREATE TABLE t (id int PRIMARY KEY, v text);
INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c');
CREATE VIEW tv AS SELECT id, upper(v) AS v, id * 10 AS big FROM t;
CREATE FUNCTION nothing() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'depth % argv %', pg_trigger_depth(), TG_ARGV; RETURN COALESCE(NEW, OLD); END $$;
CREATE TRIGGER w INSTEAD OF INSERT OR UPDATE OR DELETE ON tv FOR EACH ROW EXECUTE FUNCTION nothing();
CREATE TRIGGER d AFTER INSERT ON t FOR EACH ROW WHEN (pg_trigger_depth() = 0) EXECUTE FUNCTION nothing();
INSERT INTO t VALUES (4, 'd');
--> NOTICE: depth 1 argv <NULL>
SELECT * FROM tv ORDER BY id;
--> 1|A|10
--> 2|B|20
--> 3|C|30
--> 4|D|40
DELETE FROM tv WHERE ctid = '(0,1)';
--> ERROR 42703: column "ctid" does not exist
UPDATE ONLY tv SET v = 'x' WHERE id = 1;
--> NOTICE: depth 1 argv <NULL>
CREATE VIEW j AS SELECT a.id AS a_id, b.id AS b_id, a.v AS a_v, b.v AS b_v FROM t a JOIN t b ON b.id = a.id + 1;
CREATE TRIGGER j INSTEAD OF UPDATE ON j FOR EACH ROW EXECUTE FUNCTION nothing();
UPDATE j SET a_v = b_v || a_v WHERE a_id < 3 RETURNING *;
--> NOTICE: depth 1 argv <NULL>
--> NOTICE: depth 1 argv <NULL>
--> 1|2|ba|b
--> 2|3|cb|c
UPDATE j x SET a_v = y.a_v FROM j y WHERE y.a_id = x.b_id RETURNING x.a_id, x.a_v, y.b_v;
--> NOTICE: depth 1 argv <NULL>
--> NOTICE: depth 1 argv <NULL>
--> 1|b|c
--> 2|c|d
DELETE FROM j;
--> ERROR 55000: cannot delete from view "j"
BEGIN;
SAVEPOINT s;
UPDATE j SET a_id = 'x';
--> ERROR 22P02: invalid input syntax for type integer: "x"
ROLLBACK TO s;
UPDATE j SET a_id = 5 WHERE a_id = 1 RETURNING *;
--> NOTICE: depth 1 argv <NULL>
--> 5|2|a|b
COMMIT;
CREATE TABLE log (n serial, what text);
CREATE FUNCTION logs() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO log (what) VALUES (TG_OP || (SELECT count(*) FROM log)); IF TG_OP = 'DELETE' THEN RETURN OLD; END IF; RETURN NEW; END $$;
CREATE VIEW lv AS SELECT * FROM log;
CREATE TRIGGER l INSTEAD OF INSERT OR UPDATE OR DELETE ON lv FOR EACH ROW EXECUTE FUNCTION logs();
INSERT INTO lv (what) SELECT 'x' FROM generate_series(1, 3) RETURNING n, what;
--> NULL|x
--> NULL|x
--> NULL|x
UPDATE lv SET what = what || (SELECT count(*) FROM log) RETURNING what;
--> INSERT03
--> INSERT13
--> INSERT23
DELETE FROM lv RETURNING *;
--> 1|INSERT0
--> 2|INSERT1
--> 3|INSERT2
--> 4|UPDATE3
--> 5|UPDATE4
--> 6|UPDATE5
SELECT * FROM log ORDER BY n;
--> 1|INSERT0
--> 2|INSERT1
--> 3|INSERT2
--> 4|UPDATE3
--> 5|UPDATE4
--> 6|UPDATE5
--> 7|DELETE6
--> 8|DELETE7
--> 9|DELETE8
--> 10|DELETE9
--> 11|DELETE10
--> 12|DELETE11
