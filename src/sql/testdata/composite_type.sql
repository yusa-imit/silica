CREATE TYPE mood AS ENUM ('sad','ok');
CREATE TYPE geo AS (lat float8, lon float8);
CREATE TYPE addr AS (street text, city text, at geo, m mood);
CREATE TABLE p (id int primary key, home addr, others addr[]);
INSERT INTO p VALUES (1, ROW('Main 1','Bern',ROW(1.5,2),'ok'), ARRAY[ROW('a','b',NULL,'sad')::addr]);
INSERT INTO p VALUES (2, '(x,y,"(3,4)",sad)', NULL), (3, NULL, NULL);
SELECT id, (home).at, ((home).at).lat, (home).m FROM p ORDER BY id;
--> 1|(1.5,2)|1.5|ok
--> 2|(3,4)|3|sad
--> 3|NULL|NULL|NULL
SELECT id, (p.home).at.lat FROM p ORDER BY id;
--> 1|1.5
--> 2|3
--> 3|NULL
CREATE VIEW v AS SELECT id, (home).city, (home).m AS mm, home FROM p WHERE (home).city <> 'zz';
SELECT * FROM v ORDER BY id;
--> 1|Bern|ok|("Main 1",Bern,"(1.5,2)",ok)
--> 2|y|sad|(x,y,"(3,4)",sad)
CREATE VIEW w AS SELECT id, (home).* FROM p;
SELECT * FROM w ORDER BY id;
--> 1|Main 1|Bern|(1.5,2)|ok
--> 2|x|y|(3,4)|sad
--> 3|NULL|NULL|NULL|NULL
CREATE INDEX pc ON p (((home).city));
ALTER TABLE p ADD CONSTRAINT cc CHECK ((home).city <> 'nope');
INSERT INTO p VALUES (4, ROW('a','nope',NULL,NULL));
--> ERROR 23514: new row for relation "p" violates check constraint "cc"
ALTER TYPE mood RENAME VALUE 'ok' TO 'fine';
SELECT * FROM p ORDER BY id;
--> 1|("Main 1",Bern,"(1.5,2)",fine)|{"(a,b,,sad)"}
--> 2|(x,y,"(3,4)",sad)|NULL
--> 3|NULL|NULL
ALTER TYPE addr RENAME ATTRIBUTE city TO town;
SELECT * FROM v ORDER BY id;
--> 1|Bern|fine|("Main 1",Bern,"(1.5,2)",fine)
--> 2|y|sad|(x,y,"(3,4)",sad)
SELECT id, (home).town FROM p ORDER BY id;
--> 1|Bern
--> 2|y
--> 3|NULL
SELECT id, (home).city FROM p ORDER BY id;
--> ERROR 42703: column "city" not found in data type addr
INSERT INTO p VALUES (4, ROW('a','nope',NULL,NULL));
--> ERROR 23514: new row for relation "p" violates check constraint "cc"
ALTER TYPE addr RENAME ATTRIBUTE nix TO town;
--> ERROR 42703: column "nix" does not exist
ALTER TYPE addr RENAME ATTRIBUTE town TO street;
--> ERROR 42701: column "street" of relation "addr" already exists
ALTER TYPE addr ADD ATTRIBUTE zip int;
SELECT home, others, row_to_json(home) FROM p ORDER BY id;
--> ("Main 1",Bern,"(1.5,2)",fine,)|{"(a,b,,sad,)"}|{"street":"Main 1","town":"Bern","at":{"lat":1.5,"lon":2},"m":"fine","zip":null}
--> (x,y,"(3,4)",sad,)|NULL|{"street":"x","town":"y","at":{"lat":3,"lon":4},"m":"sad","zip":null}
--> NULL|NULL|NULL
SELECT * FROM v ORDER BY id;
--> 1|Bern|fine|("Main 1",Bern,"(1.5,2)",fine,)
--> 2|y|sad|(x,y,"(3,4)",sad,)
SELECT * FROM w ORDER BY id;
--> 1|Main 1|Bern|(1.5,2)|fine
--> 2|x|y|(3,4)|sad
--> 3|NULL|NULL|NULL|NULL
ALTER TYPE addr ADD ATTRIBUTE zip int;
--> ERROR 42701: column "zip" of relation "addr" already exists
ALTER TYPE addr DROP ATTRIBUTE town;
--> ERROR 2BP01: cannot drop column town of composite type addr because other objects depend on it
ALTER TYPE addr DROP ATTRIBUTE nix;
--> ERROR 42703: column "nix" of relation "addr" does not exist
ALTER TYPE addr DROP ATTRIBUTE IF EXISTS nix;
--> NOTICE: column "nix" of relation "addr" does not exist, skipping
ALTER TYPE addr ALTER ATTRIBUTE zip TYPE text;
--> ERROR 0A000: cannot alter type "addr" because column "p.others" uses it
ALTER TYPE geo ALTER ATTRIBUTE lat TYPE text;
--> ERROR 0A000: cannot alter type "geo" because column "p.others" uses it
DROP TYPE mood;
--> ERROR 2BP01: cannot drop type mood because other objects depend on it
DROP TYPE geo;
--> ERROR 2BP01: cannot drop type geo because other objects depend on it
DROP TYPE addr;
--> ERROR 2BP01: cannot drop type addr because other objects depend on it
ALTER TYPE addr DROP ATTRIBUTE town CASCADE;
--> NOTICE: drop cascades to 4 other objects
SELECT * FROM p ORDER BY id;
--> 1|("Main 1","(1.5,2)",fine,)|{"(a,,sad,)"}
--> 2|(x,"(3,4)",sad,)|NULL
--> 3|NULL|NULL
ALTER TYPE addr RENAME TO address;
ALTER TYPE geo RENAME TO point2;
SELECT id, (home).at FROM p ORDER BY id;
--> 1|(1.5,2)
--> 2|(3,4)
--> 3|NULL
INSERT INTO p VALUES (9, ROW('q',ROW(1,1),NULL,5));
SELECT * FROM p ORDER BY id;
--> 1|("Main 1","(1.5,2)",fine,)|{"(a,,sad,)"}
--> 2|(x,"(3,4)",sad,)|NULL
--> 3|NULL|NULL
--> 9|(q,"(1,1)",,5)|NULL
DROP TYPE mood CASCADE;
--> NOTICE: drop cascades to column m of composite type address
SELECT * FROM p ORDER BY id;
--> 1|("Main 1","(1.5,2)",)|{"(a,,)"}
--> 2|(x,"(3,4)",)|NULL
--> 3|NULL|NULL
--> 9|(q,"(1,1)",5)|NULL
DROP TYPE point2 CASCADE;
--> NOTICE: drop cascades to column at of composite type address
SELECT * FROM p ORDER BY id;
--> 1|("Main 1",)|{"(a,)"}
--> 2|(x,)|NULL
--> 3|NULL|NULL
--> 9|(q,5)|NULL
ALTER TYPE address ADD ATTRIBUTE me address;
--> ERROR 42P16: composite type address cannot be made a member of itself
ALTER TYPE address ADD VALUE 'x';
--> ERROR 42809: address is not an enum
ALTER TYPE address SET SCHEMA nosuch;
--> ERROR 3F000: schema "nosuch" does not exist
CREATE SCHEMA app;
ALTER TYPE address SET SCHEMA app;
SELECT home::app.address FROM p ORDER BY id;
--> ("Main 1",)
--> (x,)
--> NULL
--> (q,5)
SELECT home::address FROM p;
--> ERROR 42704: type "address" does not exist
CREATE TYPE other AS (street text, zip int);
SELECT home::other FROM p;
--> ERROR 42846: cannot cast type app.address to other
UPDATE p SET home = ROW('a',1)::other;
--> ERROR 42804: column "home" is of type app.address but expression is of type other
SELECT home = ROW('q',5)::other FROM p ORDER BY id;
--> f
--> f
--> NULL
--> t
CREATE TABLE address (a int);
CREATE TYPE address AS (a int);
--> ERROR 42710: type "address" already exists
ALTER TYPE address ADD ATTRIBUTE b int;
--> ERROR 42809: "address" is not a composite type
DROP TYPE address;
--> ERROR 2BP01: cannot drop type address because table address requires it
CREATE DOMAIN od AS other;
CREATE TABLE t2 (o od);
INSERT INTO t2 VALUES (ROW('a',1)), ('(b,2)');
SELECT (o).street, o FROM t2;
--> a|(a,1)
--> b|(b,2)
DROP TYPE other;
--> ERROR 2BP01: cannot drop type other because other objects depend on it
DROP TYPE app.address CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT * FROM p ORDER BY id;
--> 1
--> 2
--> 3
--> 9
