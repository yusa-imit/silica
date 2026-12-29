CREATE TYPE addr AS (street text, city text);
CREATE TYPE pt AS (x int, y int);
CREATE TABLE p (id int primary key, home addr DEFAULT ROW('d','D'), at pt UNIQUE);
INSERT INTO p (id, at) VALUES (1, '(1,2)'), (2, ROW(2,1)), (3, NULL);
INSERT INTO p (id, at) VALUES (4, '(1,2)');
--> ERROR 23505: duplicate key value violates unique constraint "p_at_key"
INSERT INTO p (id, at) VALUES (4, '(1,)') RETURNING *;
--> 4|(d,D)|(1,)
INSERT INTO p (id, at) VALUES (5, '(1,)') RETURNING at;
--> ERROR 23505: duplicate key value violates unique constraint "p_at_key"
SELECT * FROM p ORDER BY at;
--> 1|(d,D)|(1,2)
--> 4|(d,D)|(1,)
--> 2|(d,D)|(2,1)
--> 3|(d,D)|NULL
SELECT * FROM p WHERE at = '(1,2)'::pt;
--> 1|(d,D)|(1,2)
SELECT * FROM p WHERE at < ROW(2,0)::pt ORDER BY at DESC;
--> 4|(d,D)|(1,)
--> 1|(d,D)|(1,2)
SELECT * FROM p WHERE at IN (ROW(2,1)::pt, ROW(1,2)::pt) ORDER BY id;
--> 1|(d,D)|(1,2)
--> 2|(d,D)|(2,1)
CREATE TABLE k (a pt PRIMARY KEY, b text);
INSERT INTO k VALUES (ROW(1,1),'a'), (ROW(1,2),'b'), (ROW(-1,5),'c');
INSERT INTO k VALUES (ROW(1,1),'a');
--> ERROR 23505: duplicate key value violates unique constraint "k_pkey"
INSERT INTO k VALUES (ROW(1,1),'z') ON CONFLICT (a) DO UPDATE SET b = excluded.b || (excluded.a).x;
SELECT * FROM k ORDER BY a;
--> (-1,5)|c
--> (1,1)|z1
--> (1,2)|b
SELECT b FROM k WHERE a = '(1,2)';
--> ERROR 0A000: input of anonymous composite types is not implemented
CREATE TABLE f (id int, a pt REFERENCES k);
INSERT INTO f VALUES (1, '(1,2)');
INSERT INTO f VALUES (2, '(7,2)');
--> ERROR 23503: insert or update on table "f" violates foreign key constraint "f_a_fkey"
DELETE FROM k WHERE b = 'b';
--> ERROR 23503: update or delete on table "k" violates foreign key constraint "f_a_fkey" on table "f"
CREATE INDEX ON p (home);
SELECT id FROM p WHERE (home).city = 'D' ORDER BY id;
--> 1
--> 2
--> 3
--> 4
CREATE TABLE c AS SELECT id, home, (home).city, at FROM p;
SELECT * FROM c ORDER BY id;
--> 1|(d,D)|D|(1,2)
--> 2|(d,D)|D|(2,1)
--> 3|(d,D)|D|NULL
--> 4|(d,D)|D|(1,)
WITH w AS (SELECT home, at FROM p) SELECT (home).street, (w.at).x FROM w ORDER BY 2, 1;
--> d|1
--> d|1
--> d|2
--> d|NULL
SELECT home FROM p WHERE id = 1 UNION ALL SELECT ROW('u','v')::addr;
--> (d,D)
--> (u,v)
SELECT home FROM p WHERE id < 3 UNION SELECT home FROM p WHERE id = 2;
--> (d,D)
SELECT DISTINCT home FROM p;
--> (d,D)
SELECT home, count(*) FROM p GROUP BY home;
--> (d,D)|4
SELECT array_agg(at ORDER BY id) FROM p;
--> {"(1,2)","(2,1)",NULL,"(1,)"}
SELECT unnest(array_agg(at ORDER BY id)) FROM p;
--> (1,2)
--> (2,1)
--> NULL
--> (1,)
SELECT (unnest(array_agg(at ORDER BY id))).x FROM p;
--> 1
--> 2
--> NULL
--> 1
SELECT * FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]);
--> 1|2
--> 3|4
SELECT * FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]) AS q;
--> 1|2
--> 3|4
SELECT q FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]) AS q;
--> (1,2)
--> (3,4)
SELECT x FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]);
--> 1
--> 3
SELECT to_jsonb(home), row_to_json(home), json_agg(at) OVER () FROM p WHERE id < 3 ORDER BY id;
--> {"city": "D", "street": "d"}|{"street":"d","city":"D"}|[{"x":1,"y":2}, 
-->  {"x":2,"y":1}]
--> {"city": "D", "street": "d"}|{"street":"d","city":"D"}|[{"x":1,"y":2}, 
-->  {"x":2,"y":1}]
UPDATE p SET home = ROW('n', NULL) WHERE id = 1 RETURNING (home).*, home IS NULL, home IS NOT NULL;
--> n|NULL|f|f
UPDATE p SET home = NULL WHERE id = 2 RETURNING (home).*, home IS NULL;
--> NULL|NULL|t
CREATE VIEW v AS SELECT id, (home).*, at FROM p;
SELECT * FROM v ORDER BY id;
--> 1|n|NULL|(1,2)
--> 2|NULL|NULL|(2,1)
--> 3|d|D|NULL
--> 4|d|D|(1,)
MERGE INTO p USING (VALUES (1, ROW('m','M')::addr), (9, ROW('o','O')::addr)) AS s (id, h) ON p.id = s.id WHEN MATCHED THEN UPDATE SET home = s.h WHEN NOT MATCHED THEN INSERT (id, home) VALUES (s.id, s.h);
SELECT id, home FROM p ORDER BY id;
--> 1|(m,M)
--> 2|NULL
--> 3|(d,D)
--> 4|(d,D)
--> 9|(o,O)
ALTER TABLE p ADD COLUMN g text GENERATED ALWAYS AS ((home).city || '!') STORED;
SELECT id, g FROM p ORDER BY id;
--> 1|M!
--> 2|NULL
--> 3|D!
--> 4|D!
--> 9|O!
ALTER TABLE p ADD CONSTRAINT ch CHECK ((at).x < 10);
INSERT INTO p (id, at) VALUES (10, '(10,2)');
--> ERROR 23514: new row for relation "p" violates check constraint "ch"
SELECT row_number() OVER (ORDER BY at), lag(at) OVER (ORDER BY at) FROM p ORDER BY 1;
--> 1|NULL
--> 2|(1,2)
--> 3|(1,)
--> 4|(2,1)
--> 5|NULL
SELECT a.id, b.id FROM p a JOIN p b ON a.at = b.at ORDER BY 1;
--> 1|1
--> 2|2
--> 4|4
SELECT pg_typeof(at), at::text, length(at::text) FROM p WHERE id = 1;
--> pt|(1,2)|5
SELECT ROW(1,2)::pt = ROW(1,2), ROW(1,2)::pt IS DISTINCT FROM ROW(1,3)::pt;
--> t|t
SELECT NULL::pt, (NULL::pt).x, ROW(NULL,NULL)::pt IS NULL, '(,)'::pt IS NULL;
--> NULL|NULL|t|t
SELECT '(1,2)'::text::pt, '(1,2)'::pt::text;
--> (1,2)|(1,2)
SELECT concat(at, '/', home) FROM p WHERE id = 1;
--> (1,2)/(m,M)
SELECT format('%s', at) FROM p WHERE id = 1;
--> (1,2)
