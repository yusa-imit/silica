-- Functions in SQL that give rows, with OUT, INOUT and VARIADIC.
CREATE TABLE users (id int primary key, name text, age int);
INSERT INTO users VALUES (1,'ann',30),(2,'bob',20),(3,'cat',NULL);
CREATE FUNCTION adults(min int) RETURNS TABLE(uid int, uname text) LANGUAGE sql STABLE AS $$ SELECT id, name FROM users WHERE age >= min ORDER BY id $$;
SELECT * FROM adults(18);
--> 1|ann
--> 2|bob
SELECT a.uname FROM adults(25) a;
--> ann
SELECT a.* FROM adults(18) AS a(x, y);
--> 1|ann
--> 2|bob
SELECT x FROM adults(18) AS a(x);
--> 1
--> 2
SELECT * FROM adults(18) WITH ORDINALITY;
--> 1|ann|1
--> 2|bob|2
SELECT * FROM adults(18) WITH ORDINALITY AS a(x, y, n);
--> 1|ann|1
--> 2|bob|2
SELECT adults(18);
--> (1,ann)
--> (2,bob)
SELECT id, adults(age) FROM users;
--> 1|(1,ann)
--> 2|(1,ann)
--> 2|(2,bob)
SELECT count(*) FROM adults(18);
--> 2
SELECT u.id, a.* FROM users u, adults(u.age) a ORDER BY u.id, a.uid;
--> 1|1|ann
--> 2|1|ann
--> 2|2|bob
SELECT u.id, a.* FROM users u LEFT JOIN LATERAL adults(u.age) a ON true ORDER BY u.id, a.uid;
--> 1|1|ann
--> 2|1|ann
--> 2|2|bob
--> 3|NULL|NULL
CREATE FUNCTION names() RETURNS SETOF text LANGUAGE sql AS $$ SELECT name FROM users ORDER BY id $$;
SELECT * FROM names();
--> ann
--> bob
--> cat
SELECT * FROM names() n;
--> ann
--> bob
--> cat
SELECT n FROM names() n;
--> ann
--> bob
--> cat
SELECT names();
--> ann
--> bob
--> cat
SELECT upper(names());
--> ANN
--> BOB
--> CAT
SELECT names(), id FROM users WHERE id < 3;
--> ann|1
--> bob|1
--> cat|1
--> ann|2
--> bob|2
--> cat|2
CREATE FUNCTION allusers() RETURNS SETOF users LANGUAGE sql AS $$ SELECT * FROM users ORDER BY id $$;
SELECT * FROM allusers();
--> 1|ann|30
--> 2|bob|20
--> 3|cat|NULL
SELECT u.name FROM allusers() u WHERE u.age > 20;
--> ann
SELECT allusers();
--> (1,ann,30)
--> (2,bob,20)
--> (3,cat,)
CREATE FUNCTION oneuser(i int) RETURNS users LANGUAGE sql AS $$ SELECT * FROM users WHERE id = i $$;
SELECT * FROM oneuser(2);
--> 2|bob|20
SELECT oneuser(2);
--> (2,bob,20)
SELECT * FROM oneuser(9);
--> NULL|NULL|NULL
SELECT oneuser(9);
--> NULL
SELECT oneuser(id) FROM users;
--> (1,ann,30)
--> (2,bob,20)
--> (3,cat,)
CREATE FUNCTION rec() RETURNS SETOF record LANGUAGE sql AS $$ SELECT id, name FROM users ORDER BY id $$;
SELECT * FROM rec() AS t(a int, b text);
--> 1|ann
--> 2|bob
--> 3|cat
SELECT * FROM rec() AS (a int, b text);
--> 1|ann
--> 2|bob
--> 3|cat
SELECT b FROM rec() AS t(a int, b text) WHERE a > 1;
--> bob
--> cat
SELECT * FROM rec();
--> ERROR 42601: a column definition list is required for functions returning "record"
SELECT rec();
--> (1,ann)
--> (2,bob)
--> (3,cat)
SELECT * FROM rec() AS t(a int);
--> ERROR 42P13: return type mismatch in function declared to return record
SELECT * FROM rec() AS t(a int, b text, c int);
--> ERROR 42P13: return type mismatch in function declared to return record
SELECT * FROM names() AS t(a text);
--> ERROR 42601: a column definition list is only allowed for functions returning "record"
SELECT * FROM adults(1) AS t(a int, b text);
--> ERROR 42601: a column definition list is redundant for a function with OUT parameters
CREATE FUNCTION mm(OUT lo int, OUT hi int) LANGUAGE sql AS $$ SELECT min(age), max(age) FROM users $$;
SELECT * FROM mm();
--> 20|30
SELECT mm();
--> (20,30)
SELECT lo FROM mm();
--> 20
SELECT (mm()).hi;
--> 30
SELECT (mm()).*;
--> 20|30
CREATE FUNCTION one(OUT total bigint) LANGUAGE sql AS $$ SELECT count(*) FROM users $$;
SELECT * FROM one();
--> 3
SELECT one();
--> 3
SELECT total + 1 FROM one();
--> 4
SELECT * FROM one() x;
--> 3
CREATE FUNCTION incr(INOUT x int, y int DEFAULT 1) LANGUAGE sql AS $$ SELECT x + y $$;
SELECT incr(5);
--> 6
SELECT * FROM incr(5, 10);
--> 15
SELECT * FROM incr(y => 3, x => 1);
--> 4
CREATE FUNCTION addall(VARIADIC nums int[]) RETURNS bigint LANGUAGE sql AS $$ SELECT sum(n) FROM unnest(nums) n $$;
SELECT addall(1, 2, 3);
--> 6
SELECT addall(1);
--> 1
SELECT addall(VARIADIC ARRAY[4, 5]);
--> 9
SELECT * FROM addall(1, 2);
--> 3
CREATE FUNCTION joinall(sep text, VARIADIC parts text[]) RETURNS text LANGUAGE sql AS $$ SELECT array_to_string(parts, sep) $$;
SELECT joinall('-', 'a', 'b', 'c');
--> a-b-c
SELECT joinall('-', name, 'x') FROM users;
--> ann-x
--> bob-x
--> cat-x
SELECT * FROM users WHERE id IN (SELECT uid FROM adults(25));
--> 1|ann|30
SELECT (u).id, (u).name FROM users u ORDER BY 1;
--> 1|ann
--> 2|bob
--> 3|cat
SELECT (u).* FROM users u ORDER BY 1;
--> 1|ann|30
--> 2|bob|20
--> 3|cat|NULL
SELECT (x.u).name FROM (SELECT u FROM users u) x ORDER BY 1;
--> ann
--> bob
--> cat
SELECT (ROW(1, 'a')).f1;
--> 1
SELECT (oneuser(2)).name;
--> bob
SELECT (oneuser(9)).name;
--> NULL
SELECT (oneuser(2)).nothing;
--> ERROR 42703: column "nothing" not found in data type users
