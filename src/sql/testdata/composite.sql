CREATE TYPE addr AS (street text, city text, zip int);
CREATE TYPE addr AS (a int);
--> ERROR 42710: type "addr" already exists
CREATE TYPE e0 AS ();
CREATE TYPE dup AS (a int, a text);
--> ERROR 42701: column "a" specified more than once
CREATE TYPE ser AS (a serial);
--> ERROR 42704: type "serial" does not exist
CREATE TYPE nix AS (a nothere);
--> ERROR 42704: type "nothere" does not exist
CREATE TABLE p (id int primary key, home addr, others addr[]);
INSERT INTO p VALUES (1, ROW('Main 1','Bern',3000), ARRAY[ROW('a','b',1)::addr, ROW('c','d',2)::addr]);
INSERT INTO p VALUES (2, ('Side 2','Rome',NULL), '{"(x,y,3)"}');
INSERT INTO p VALUES (3, '(Third,"New York",10001)', NULL);
INSERT INTO p (id) VALUES (4);
INSERT INTO p VALUES (5, ROW(NULL,NULL,NULL), '{}');
SELECT * FROM p ORDER BY id;
--> 1|("Main 1",Bern,3000)|{"(a,b,1)","(c,d,2)"}
--> 2|("Side 2",Rome,)|{"(x,y,3)"}
--> 3|(Third,"New York",10001)|NULL
--> 4|NULL|NULL
--> 5|(,,)|{}
SELECT id, (home).city FROM p ORDER BY id;
--> 1|Bern
--> 2|Rome
--> 3|New York
--> 4|NULL
--> 5|NULL
SELECT id, (p.home).city, (p.home).zip + 1 FROM p WHERE (home).zip > 1 ORDER BY id;
--> 1|Bern|3001
--> 3|New York|10002
SELECT (home).* FROM p ORDER BY id;
--> Main 1|Bern|3000
--> Side 2|Rome|NULL
--> Third|New York|10001
--> NULL|NULL|NULL
--> NULL|NULL|NULL
SELECT id, (p.home).* FROM p ORDER BY id;
--> 1|Main 1|Bern|3000
--> 2|Side 2|Rome|NULL
--> 3|Third|New York|10001
--> 4|NULL|NULL|NULL
--> 5|NULL|NULL|NULL
SELECT id FROM p WHERE home IS NULL ORDER BY id;
--> 4
--> 5
SELECT id FROM p WHERE home IS NOT NULL ORDER BY id;
--> 1
--> 3
SELECT id FROM p WHERE home = ROW('Main 1','Bern',3000)::addr;
--> 1
SELECT id FROM p WHERE home = '("Main 1",Bern,3000)';
--> ERROR 0A000: input of anonymous composite types is not implemented
SELECT id FROM p WHERE (home).city = 'Bern';
--> 1
SELECT id FROM p ORDER BY home DESC;
--> 4
--> 5
--> 3
--> 2
--> 1
SELECT id, others[1], (others[1]).city FROM p ORDER BY id;
--> 1|(a,b,1)|b
--> 2|(x,y,3)|y
--> 3|NULL|NULL
--> 4|NULL|NULL
--> 5|NULL|NULL
SELECT (home).nix FROM p;
--> ERROR 42703: column "nix" not found in data type addr
SELECT (id).city FROM p;
--> ERROR 42809: column notation .city applied to type integer, which is not a composite type
SELECT home::text FROM p ORDER BY id;
--> ("Main 1",Bern,3000)
--> ("Side 2",Rome,)
--> (Third,"New York",10001)
--> NULL
--> (,,)
SELECT ('(a,b,3)'::addr).city;
--> b
SELECT '(a,b)'::addr;
--> ERROR 22P02: malformed record literal: "(a,b)"
SELECT '(a,b,3,4)'::addr;
--> ERROR 22P02: malformed record literal: "(a,b,3,4)"
SELECT 'a,b,3'::addr;
--> ERROR 22P02: malformed record literal: "a,b,3"
SELECT '(a,b,3) x'::addr;
--> ERROR 22P02: malformed record literal: "(a,b,3) x"
SELECT '(a,"b,3)'::addr;
--> ERROR 22P02: malformed record literal: "(a,"b,3)"
SELECT '(a,b,x)'::addr;
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT ROW(1,2)::addr;
--> ERROR 42846: cannot cast type record to addr
SELECT ROW(1,2,3,4)::addr;
--> ERROR 42846: cannot cast type record to addr
SELECT ROW(1,2,true)::addr;
--> (1,2,1)
SELECT ROW('a','b',true)::addr;
--> (a,b,1)
SELECT ROW(1,2,3)::addr;
--> (1,2,3)
SELECT 5::addr;
--> ERROR 42846: cannot cast type integer to addr
SELECT 'x'::text::addr;
--> ERROR 22P02: malformed record literal: "x"
SELECT pg_typeof(home), pg_typeof(others), pg_typeof((home).zip) FROM p LIMIT 1;
--> addr|addr[]|integer
INSERT INTO p VALUES (6, ROW(1,2));
--> ERROR 42846: cannot cast type record to addr
INSERT INTO p VALUES (6, 5);
--> ERROR 42804: column "home" is of type addr but expression is of type integer
INSERT INTO p VALUES (6, 'x');
--> ERROR 22P02: malformed record literal: "x"
INSERT INTO p SELECT 7, home FROM p WHERE id = 1;
INSERT INTO p SELECT 8, others[1] FROM p WHERE id = 1;
SELECT * FROM p WHERE id > 5 ORDER BY id;
--> 7|("Main 1",Bern,3000)|NULL
--> 8|(a,b,1)|NULL
UPDATE p SET home = ROW('u','v',9) WHERE id = 7;
SELECT * FROM p WHERE id > 5 ORDER BY id;
--> 7|(u,v,9)|NULL
--> 8|(a,b,1)|NULL
SELECT to_json(home), row_to_json(home), to_jsonb(others) FROM p WHERE id = 1;
--> {"street":"Main 1","city":"Bern","zip":3000}|{"street":"Main 1","city":"Bern","zip":3000}|[{"zip": 1, "city": "b", "street": "a"}, {"zip": 2, "city": "d", "street": "c"}]
SELECT row_to_json(p) FROM p WHERE id = 1;
--> {"id":1,"home":{"street":"Main 1","city":"Bern","zip":3000},"others":[{"street":"a","city":"b","zip":1},{"street":"c","city":"d","zip":2}]}
SELECT home, count(*) FROM p GROUP BY home ORDER BY 1;
--> ("Main 1",Bern,3000)|1
--> ("Side 2",Rome,)|1
--> (Third,"New York",10001)|1
--> (a,b,1)|1
--> (u,v,9)|1
--> (,,)|1
--> NULL|1
SELECT DISTINCT (home).city FROM p ORDER BY 1;
--> Bern
--> New York
--> Rome
--> b
--> v
--> NULL
DROP TYPE addr;
--> ERROR 2BP01: cannot drop type addr because other objects depend on it
DROP TABLE p;
DROP TYPE addr;
DROP TYPE addr;
--> ERROR 42704: type "addr" does not exist
DROP TYPE IF EXISTS addr;
--> NOTICE: type "addr" does not exist, skipping
DROP TYPE e0;
