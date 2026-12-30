CREATE TABLE m (id INTEGER NOT NULL, city INTEGER NOT NULL DEFAULT 1, name TEXT DEFAULT 'none', total INTEGER GENERATED ALWAYS AS (id * 2) STORED, PRIMARY KEY (id, city), CHECK (id < 1000), UNIQUE (city, name)) PARTITION BY LIST (city);
CREATE TABLE m1 PARTITION OF m (name DEFAULT 'one', CHECK (id <> 13)) FOR VALUES IN (1);
CREATE TABLE m2 PARTITION OF m FOR VALUES IN (2, 3);
INSERT INTO m (id) VALUES (1) RETURNING *;
--> 1|1|none|2
INSERT INTO m1 (id) VALUES (2) RETURNING *;
--> 2|1|one|4
INSERT INTO m (id, name) VALUES (13, 'x');
--> ERROR 23514: new row for relation "m1" violates check constraint "m1_id_check"
INSERT INTO m (id, name) VALUES (1300, 'x');
--> ERROR 23514: new row for relation "m1" violates check constraint "m_id_check"
INSERT INTO m (id, name) VALUES (NULL, 'x');
--> ERROR 23502: null value in column "id" of relation "m1" violates not-null constraint
INSERT INTO m (id, name) VALUES (1, 'x');
--> ERROR 23505: duplicate key value violates unique constraint "m1_pkey"
INSERT INTO m (id, name) VALUES (3, 'one');
--> ERROR 23505: duplicate key value violates unique constraint "m1_city_name_key"
INSERT INTO m (id, name) VALUES (1, 'x') ON CONFLICT DO NOTHING;
INSERT INTO m (id, name) VALUES (1, 'x'), (5, 'y') ON CONFLICT (id, city) DO UPDATE SET name = excluded.name || '!' RETURNING *, tableoid::regclass;
--> 1|1|x!|2|m1
--> 5|1|y|10|m1
INSERT INTO m (id, city, name) VALUES (1, 2, 'x'), (1, 3, 'y') ON CONFLICT (id, city) DO UPDATE SET name = excluded.name || '!' RETURNING *, tableoid::regclass;
--> 1|2|x|2|m2
--> 1|3|y|2|m2
INSERT INTO m (id, city, name) VALUES (1, 2, 'x'), (1, 3, 'y') ON CONFLICT (id, city) DO UPDATE SET city = 1;
--> ERROR 0A000: invalid ON UPDATE specification
INSERT INTO m (id, city, name) VALUES (1, 2, 'x'), (1, 3, 'y') ON CONFLICT ON CONSTRAINT m_pkey DO UPDATE SET name = 'q' || excluded.city;
SELECT * FROM m ORDER BY city, id;
--> 1|1|x!|2
--> 2|1|one|4
--> 5|1|y|10
--> 1|2|q2|2
--> 1|3|q3|2
SELECT m.*, m2.name FROM m JOIN m2 ON m.id = m2.id ORDER BY 1, 2, 5;
--> 1|1|x!|2|q2
--> 1|1|x!|2|q3
--> 1|2|q2|2|q2
--> 1|2|q2|2|q3
--> 1|3|q3|2|q2
--> 1|3|q3|2|q3
CREATE VIEW v AS SELECT id, name, city FROM m WHERE city < 3;
SELECT * FROM v WHERE id = 1 ORDER BY city;
--> 1|x!|1
--> 1|q2|2
UPDATE v SET name = 'view' WHERE id = 1 AND city = 2;
INSERT INTO v VALUES (77, 'by view', 2);
DELETE FROM v WHERE id = 5;
SELECT * FROM v ORDER BY city, id;
--> 1|x!|1
--> 2|one|1
--> 1|view|2
--> 77|by view|2
SELECT id FROM m WHERE city IN (SELECT 2) ORDER BY 1;
--> 1
--> 77
SELECT id FROM m WHERE EXISTS (SELECT 1 FROM m2 WHERE m2.id = m.id) ORDER BY 1;
--> 1
--> 1
--> 1
--> 77
SELECT (SELECT count(*) FROM m AS i WHERE i.city = o.city), o.* FROM m o ORDER BY city, id;
--> 2|1|1|x!|2
--> 2|2|1|one|4
--> 2|1|2|view|2
--> 2|77|2|by view|154
--> 1|1|3|q3|2
SELECT city, count(*), sum(total) FROM m GROUP BY city ORDER BY city;
--> 1|2|6
--> 2|2|156
--> 3|1|2
SELECT DISTINCT city FROM m ORDER BY 1;
--> 1
--> 2
--> 3
SELECT id, row_number() OVER (PARTITION BY city ORDER BY id) FROM m ORDER BY city, id;
--> 1|1
--> 2|2
--> 1|1
--> 77|2
--> 1|1
BEGIN;
SELECT * FROM m WHERE id = 1 ORDER BY city FOR UPDATE;
--> 1|1|x!|2
--> 1|2|view|2
--> 1|3|q3|2
DECLARE c CURSOR FOR SELECT * FROM m WHERE id = 1 FOR UPDATE;
FETCH 1 FROM c;
--> 1|1|x!|2
UPDATE m SET name = 'cur' WHERE CURRENT OF c;
CLOSE c;
SELECT * FROM m WHERE id = 1 ORDER BY city;
--> 1|1|cur|2
--> 1|2|view|2
--> 1|3|q3|2
ROLLBACK;
PREPARE s (INTEGER) AS SELECT * FROM m WHERE city = $1 ORDER BY id;
EXECUTE s (1);
--> 1|1|x!|2
--> 2|1|one|4
EXECUTE s (2);
--> 1|2|view|2
--> 77|2|by view|154
EXECUTE s (9);
SELECT m FROM m WHERE id = 1 AND city = 1;
--> (1,1,x!,2)
SELECT row_to_json(m) FROM m WHERE id = 1 AND city = 2;
--> {"id":1,"city":2,"name":"view","total":2}
SELECT * FROM ONLY m;
SELECT count(*) FROM ONLY m1;
--> 2
UPDATE ONLY m SET name = 'none';
DELETE FROM ONLY m;
SELECT * FROM m TABLESAMPLE BERNOULLI (100) ORDER BY city, id;
--> 1|1|x!|2
--> 2|1|one|4
--> 1|2|view|2
--> 77|2|by view|154
--> 1|3|q3|2
CREATE TABLE copy_of AS SELECT * FROM m;
SELECT count(*) FROM copy_of;
--> 5
INSERT INTO m SELECT id + 100, city, name || id FROM m;
SELECT count(*) FROM m;
--> 10
MERGE INTO m USING copy_of AS s ON s.id = m.id AND s.city = m.city WHEN MATCHED THEN DELETE;
SELECT count(*) FROM m;
--> 5
UPDATE m SET city = 1 WHERE id = 101;
--> ERROR 23505: duplicate key value violates unique constraint "m1_pkey"
UPDATE m SET id = id + 1;
SELECT * FROM m ORDER BY city, id;
--> 102|1|x!1|204
--> 103|1|one2|206
--> 102|2|view1|204
--> 178|2|by view77|356
--> 102|3|q31|204
WITH moved AS (DELETE FROM m WHERE city = 1 RETURNING *) INSERT INTO m (id, city, name) SELECT id, 2, name || 'm' FROM moved RETURNING id, city, name;
--> ERROR 23505: duplicate key value violates unique constraint "m2_pkey"
SELECT * FROM m ORDER BY city, id;
--> 102|1|x!1|204
--> 103|1|one2|206
--> 102|2|view1|204
--> 178|2|by view77|356
--> 102|3|q31|204
