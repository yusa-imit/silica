CREATE TYPE pt AS (x int, y int);
CREATE TYPE addr AS (street text, city text, at pt);
CREATE TABLE p (id int primary key, home addr, pts pt[]);
INSERT INTO p VALUES (1, '(a,"b c","(1,2)")'), (2, '(,,)'), (3, ROW('q','r',NULL));
ALTER TABLE p ALTER COLUMN home SET NOT NULL;
ALTER TABLE p ALTER COLUMN home TYPE text;
SELECT home FROM p ORDER BY id;
--> (a,"b c","(1,2)")
--> (,,)
--> (q,r,)
ALTER TABLE p ALTER COLUMN home TYPE addr;
--> ERROR 42804: column "home" cannot be cast automatically to type addr
ALTER TABLE p ALTER COLUMN home TYPE addr USING home::addr;
SELECT (home).city FROM p ORDER BY id;
--> b c
--> NULL
--> r
ALTER TABLE p ADD COLUMN o addr DEFAULT ROW('d','e',ROW(1,2));
SELECT id, o, (o).at.y FROM p ORDER BY id LIMIT 2;
--> 1|(d,e,"(1,2)")|2
--> 2|(d,e,"(1,2)")|2
ALTER TABLE p ALTER COLUMN o SET DEFAULT '(k,l,)';
INSERT INTO p (id, home) VALUES (77, '(,,)') RETURNING o;
--> (k,l,)
UPDATE p SET o = DEFAULT WHERE id = 1 RETURNING o;
--> (k,l,)
SELECT column_name, column_default, data_type, udt_name FROM information_schema.columns WHERE table_name = 'p' ORDER BY ordinal_position;
--> id|NULL|integer|int4
--> home|NULL|USER-DEFINED|addr
--> pts|NULL|ARRAY|_pt
--> o|'(k,l,)'::addr|USER-DEFINED|addr
ALTER TABLE p ALTER COLUMN pts TYPE pt USING pts[1];
ALTER TABLE p RENAME COLUMN home TO house;
SELECT (house).city FROM p WHERE id = 1;
--> b c
CREATE TABLE q (LIKE p INCLUDING ALL);
INSERT INTO q SELECT * FROM p;
SELECT * FROM q ORDER BY id;
--> 1|(a,"b c","(1,2)")|NULL|(k,l,)
--> 2|(,,)|NULL|(d,e,"(1,2)")
--> 3|(q,r,)|NULL|(d,e,"(1,2)")
--> 77|(,,)|NULL|(k,l,)
CREATE TABLE e (a addr[] DEFAULT ARRAY[ROW('a','b',ROW(1,2))::addr], CHECK (cardinality(a) < 3));
INSERT INTO e DEFAULT VALUES RETURNING a, a[1].at.x;
--> {"(a,b,\"(1,2)\")"}|1
INSERT INTO e VALUES (ARRAY[NULL,NULL,NULL]::addr[]);
--> ERROR 23514: new row for relation "e" violates check constraint "e_a_check"
CREATE INDEX pi ON p (((house).at.x));
SELECT id FROM p WHERE (house).at.x = 1;
--> 1
CREATE UNIQUE INDEX pu ON p (o);
--> ERROR 23505: could not create unique index "pu"
INSERT INTO p (id, house, o) VALUES (100, '(,,)', '(k,l,)');
INSERT INTO p (id, house, o) VALUES (100, '(,,)', '(k,l,"(1,1)")'), (101, '(,,)', '(k,l,"(1,1)")');
--> ERROR 23505: duplicate key value violates unique constraint "p_pkey"
CREATE DOMAIN good AS addr CHECK ((VALUE).city <> 'bad');
SELECT '(a,b,)'::good, ('(a,b,)'::good).city;
--> (a,b,)|b
SELECT '(a,bad,)'::good;
--> ERROR 23514: value for domain good violates check constraint "good_check"
CREATE TABLE g (x good);
INSERT INTO g VALUES ('(a,b,)');
INSERT INTO g VALUES ('(a,bad,)');
--> ERROR 23514: value for domain good violates check constraint "good_check"
SELECT (x).city, x FROM g;
--> b|(a,b,)
UPDATE g SET x.city = 'bad';
--> ERROR 23514: value for domain good violates check constraint "good_check"
UPDATE g SET x.city = 'ok' RETURNING x;
--> (a,ok,)
SELECT ((SELECT house FROM p WHERE id = 1)).city;
--> b c
SELECT ((((ROW('a','b',NULL)::addr)))).city;
--> b
