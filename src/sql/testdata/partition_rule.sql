CREATE TABLE p (id INTEGER, r INTEGER, x TEXT, PRIMARY KEY (id, r)) PARTITION BY LIST (r);
CREATE TABLE p1 PARTITION OF p FOR VALUES IN (1);
CREATE TABLE p2 PARTITION OF p FOR VALUES IN (2) PARTITION BY RANGE (id);
CREATE TABLE p2a PARTITION OF p2 FOR VALUES FROM (0) TO (10);
CREATE TABLE p2b PARTITION OF p2 FOR VALUES FROM (10) TO (20);
CREATE TABLE c (n INTEGER, id INTEGER, r INTEGER, FOREIGN KEY (id, r) REFERENCES p ON DELETE CASCADE ON UPDATE CASCADE);
INSERT INTO p VALUES (1, 1, 'a'), (1, 2, 'b'), (11, 2, 'c'), (2, 1, 'd');
INSERT INTO c VALUES (1, 1, 1), (2, 1, 2), (3, 11, 2), (4, NULL, 3), (5, 2, 1);
INSERT INTO c VALUES (6, 3, 1);
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_id_r_fkey"
INSERT INTO c VALUES (6, 3, 9);
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_id_r_fkey"
SELECT tableoid::regclass, * FROM p ORDER BY 2, 3;
--> p1|1|1|a
--> p2a|1|2|b
--> p1|2|1|d
--> p2b|11|2|c
UPDATE p SET id = 12 WHERE id = 1 AND r = 2;
SELECT * FROM c ORDER BY n;
--> 1|1|1
--> 2|12|2
--> 3|11|2
--> 4|NULL|3
--> 5|2|1
UPDATE p SET r = 2 WHERE id = 2;
SELECT * FROM c ORDER BY n;
--> 1|1|1
--> 2|12|2
--> 3|11|2
--> 4|NULL|3
--> 5|2|2
DELETE FROM p WHERE id = 11;
SELECT * FROM c ORDER BY n;
--> 1|1|1
--> 2|12|2
--> 4|NULL|3
--> 5|2|2
DELETE FROM p1;
SELECT * FROM c ORDER BY n;
--> 2|12|2
--> 4|NULL|3
--> 5|2|2
TRUNCATE p;
--> ERROR 0A000: cannot truncate a table referenced in a foreign key constraint
CREATE TABLE r (id INTEGER PRIMARY KEY, x TEXT);
CREATE TABLE q (n INTEGER, id INTEGER REFERENCES r ON DELETE SET NULL ON UPDATE CASCADE, y TEXT) PARTITION BY RANGE (id);
CREATE TABLE q1 PARTITION OF q FOR VALUES FROM (1) TO (10);
CREATE TABLE q2 PARTITION OF q FOR VALUES FROM (10) TO (20);
INSERT INTO r VALUES (1, 'a'), (2, 'b'), (11, 'c'), (3, 'd');
INSERT INTO q VALUES (1, 1), (2, 2), (3, 11);
INSERT INTO q VALUES (1, 7);
--> ERROR 23503: insert or update on table "q1" violates foreign key constraint "q_id_fkey"
INSERT INTO q1 VALUES (1, 7);
--> ERROR 23503: insert or update on table "q1" violates foreign key constraint "q_id_fkey"
UPDATE r SET id = 12 WHERE id = 1;
SELECT tableoid::regclass, * FROM q ORDER BY n;
--> q2|1|12|NULL
--> q1|2|2|NULL
--> q2|3|11|NULL
DELETE FROM r WHERE id = 2;
--> ERROR 23514: no partition of relation "q" found for row
CREATE TABLE qd PARTITION OF q DEFAULT;
DELETE FROM r WHERE id = 2;
SELECT tableoid::regclass, * FROM q ORDER BY n;
--> q2|1|12|NULL
--> qd|2|NULL|NULL
--> q2|3|11|NULL
UPDATE r SET id = 55 WHERE id = 12;
SELECT tableoid::regclass, * FROM q ORDER BY n;
--> qd|1|55|NULL
--> qd|2|NULL|NULL
--> q2|3|11|NULL
CREATE FUNCTION tell() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % old % new %', TG_NAME, TG_WHEN, TG_OP, TG_TABLE_NAME, OLD, NEW; RETURN COALESCE(NEW, OLD); END $$;
CREATE TRIGGER row_after AFTER INSERT OR UPDATE OR DELETE ON q FOR EACH ROW EXECUTE FUNCTION tell();
CREATE TRIGGER row_before BEFORE INSERT OR UPDATE OR DELETE ON q FOR EACH ROW EXECUTE FUNCTION tell();
CREATE TRIGGER stmt_after AFTER INSERT OR UPDATE OR DELETE ON q FOR EACH STATEMENT EXECUTE FUNCTION tell();
CREATE TRIGGER stmt_before BEFORE INSERT OR UPDATE OR DELETE ON q FOR EACH STATEMENT EXECUTE FUNCTION tell();
CREATE TRIGGER leaf_stmt BEFORE INSERT OR UPDATE OR DELETE ON q1 FOR EACH STATEMENT EXECUTE FUNCTION tell();
CREATE TRIGGER leaf_row BEFORE INSERT OR UPDATE OR DELETE ON q1 FOR EACH ROW EXECUTE FUNCTION tell();
INSERT INTO q VALUES (5, 3, 'e'), (6, 11, 'f');
--> NOTICE: stmt_before BEFORE INSERT q old <NULL> new <NULL>
--> NOTICE: leaf_row BEFORE INSERT q1 old <NULL> new (5,3,e)
--> NOTICE: row_before BEFORE INSERT q1 old <NULL> new (5,3,e)
--> NOTICE: row_before BEFORE INSERT q2 old <NULL> new (6,11,f)
--> NOTICE: row_after AFTER INSERT q1 old <NULL> new (5,3,e)
--> NOTICE: row_after AFTER INSERT q2 old <NULL> new (6,11,f)
--> NOTICE: stmt_after AFTER INSERT q old <NULL> new <NULL>
UPDATE q SET y = 'z' WHERE n = 5;
--> NOTICE: stmt_before BEFORE UPDATE q old <NULL> new <NULL>
--> NOTICE: leaf_row BEFORE UPDATE q1 old (5,3,e) new (5,3,z)
--> NOTICE: row_before BEFORE UPDATE q1 old (5,3,e) new (5,3,z)
--> NOTICE: row_after AFTER UPDATE q1 old (5,3,e) new (5,3,z)
--> NOTICE: stmt_after AFTER UPDATE q old <NULL> new <NULL>
UPDATE q SET id = 11 WHERE n = 5;
--> NOTICE: stmt_before BEFORE UPDATE q old <NULL> new <NULL>
--> NOTICE: leaf_row BEFORE UPDATE q1 old (5,3,z) new (5,11,z)
--> NOTICE: row_before BEFORE UPDATE q1 old (5,3,z) new (5,11,z)
--> NOTICE: leaf_row BEFORE DELETE q1 old (5,3,z) new <NULL>
--> NOTICE: row_before BEFORE DELETE q1 old (5,3,z) new <NULL>
--> NOTICE: row_before BEFORE INSERT q2 old <NULL> new (5,11,z)
--> NOTICE: row_after AFTER DELETE q1 old (5,3,z) new <NULL>
--> NOTICE: row_after AFTER INSERT q2 old <NULL> new (5,11,z)
--> NOTICE: stmt_after AFTER UPDATE q old <NULL> new <NULL>
DELETE FROM q WHERE n = 5;
--> NOTICE: stmt_before BEFORE DELETE q old <NULL> new <NULL>
--> NOTICE: row_before BEFORE DELETE q2 old (5,11,z) new <NULL>
--> NOTICE: row_after AFTER DELETE q2 old (5,11,z) new <NULL>
--> NOTICE: stmt_after AFTER DELETE q old <NULL> new <NULL>
INSERT INTO q1 VALUES (7, 3, 'g');
--> NOTICE: leaf_stmt BEFORE INSERT q1 old <NULL> new <NULL>
--> NOTICE: leaf_row BEFORE INSERT q1 old <NULL> new (7,3,g)
--> NOTICE: row_before BEFORE INSERT q1 old <NULL> new (7,3,g)
--> NOTICE: row_after AFTER INSERT q1 old <NULL> new (7,3,g)
UPDATE r SET id = 13 WHERE id = 3;
--> NOTICE: stmt_before BEFORE UPDATE q old <NULL> new <NULL>
--> NOTICE: leaf_row BEFORE UPDATE q1 old (7,3,g) new (7,13,g)
--> NOTICE: row_before BEFORE UPDATE q1 old (7,3,g) new (7,13,g)
--> NOTICE: leaf_row BEFORE DELETE q1 old (7,3,g) new <NULL>
--> NOTICE: row_before BEFORE DELETE q1 old (7,3,g) new <NULL>
--> NOTICE: row_before BEFORE INSERT q2 old <NULL> new (7,13,g)
--> NOTICE: row_after AFTER DELETE q1 old (7,3,g) new <NULL>
--> NOTICE: row_after AFTER INSERT q2 old <NULL> new (7,13,g)
--> NOTICE: stmt_after AFTER UPDATE q old <NULL> new <NULL>
DELETE FROM r WHERE id = 13;
--> NOTICE: stmt_before BEFORE UPDATE q old <NULL> new <NULL>
--> NOTICE: row_before BEFORE UPDATE q2 old (7,13,g) new (7,,g)
--> NOTICE: row_before BEFORE DELETE q2 old (7,13,g) new <NULL>
--> NOTICE: row_before BEFORE INSERT qd old <NULL> new (7,,g)
--> NOTICE: row_after AFTER DELETE q2 old (7,13,g) new <NULL>
--> NOTICE: row_after AFTER INSERT qd old <NULL> new (7,,g)
--> NOTICE: stmt_after AFTER UPDATE q old <NULL> new <NULL>
SELECT tableoid::regclass, * FROM q ORDER BY n;
--> qd|1|55|NULL
--> qd|2|NULL|NULL
--> q2|3|11|NULL
--> q2|6|11|f
--> qd|7|NULL|g
