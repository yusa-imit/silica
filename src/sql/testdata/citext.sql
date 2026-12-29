CREATE TABLE early (e citext);
--> ERROR 42704: type "citext" does not exist
CREATE EXTENSION citext;
CREATE TABLE users (id int PRIMARY KEY, email citext NOT NULL UNIQUE, name text, tags citext[]);
INSERT INTO users VALUES (1, 'Ada@Example.com', 'ada@example.com', '{Red,BLUE}'), (2, 'bob@example.com', 'Bob', '{red}'), (3, 'ÉMILE@example.com', 'x', NULL);
INSERT INTO users VALUES (4, 'ADA@EXAMPLE.COM', 'again', NULL);
--> ERROR 23505: duplicate key value violates unique constraint "users_email_key"
INSERT INTO users VALUES (4, 'émile@EXAMPLE.com', 'again', NULL);
--> ERROR 23505: duplicate key value violates unique constraint "users_email_key"
SELECT id, email FROM users ORDER BY id;
--> 1|Ada@Example.com
--> 2|bob@example.com
--> 3|ÉMILE@example.com
SELECT id, email FROM users WHERE email = 'ada@example.COM';
--> 1|Ada@Example.com
SELECT id, email FROM users WHERE email = 'ada@example.COM'::text;
SELECT id, email FROM users WHERE email = 'ada@example.COM'::citext;
--> 1|Ada@Example.com
SELECT id FROM users WHERE email = 'Ada@Example.com'::text;
--> 1
SELECT id FROM users WHERE email = name ORDER BY id;
SELECT id FROM users WHERE name = email ORDER BY id;
SELECT id FROM users WHERE email::text = 'ada@example.com';
SELECT id FROM users WHERE email IN ('ADA@example.com', 'BOB@example.com') ORDER BY id;
--> 1
--> 2
SELECT id FROM users WHERE email IN ('ADA@example.com', 'BOB@example.com'::text) ORDER BY id;
SELECT id FROM users WHERE email = ANY(ARRAY['ADA@example.com','bob@example.com']) ORDER BY id;
--> 2
SELECT id FROM users WHERE email = ANY('{ADA@example.com,BOB@example.com}') ORDER BY id;
--> 1
--> 2
SELECT id FROM users WHERE email = ANY('{ADA@example.com,BOB@example.com}'::citext[]) ORDER BY id;
--> 1
--> 2
SELECT id FROM users WHERE 'blue' = ANY(tags);
--> 1
SELECT id FROM users WHERE 'blue'::text = ANY(tags);
SELECT id FROM users WHERE 'blue'::citext = ANY(tags);
--> 1
SELECT id FROM users WHERE email LIKE 'ADA%';
--> 1
SELECT id FROM users WHERE email NOT LIKE 'ADA%' ORDER BY id;
--> 2
--> 3
SELECT id FROM users WHERE email ILIKE 'ADA%';
--> 1
SELECT id FROM users WHERE email LIKE 'ADA%'::text;
--> 1
SELECT id FROM users WHERE email ~ '^ADA';
--> 1
SELECT id FROM users WHERE email !~ '^ADA' ORDER BY id;
--> 2
--> 3
SELECT id FROM users WHERE email ~* '^ADA';
--> 1
SELECT id FROM users WHERE email ~ '^ADA'::text;
--> 1
SELECT id FROM users WHERE name ~ '^ADA';
SELECT id FROM users WHERE email SIMILAR TO 'ADA%';
--> 1
SELECT id FROM users WHERE email > 'B' ORDER BY id;
--> 2
--> 3
SELECT id FROM users WHERE email BETWEEN 'A' AND 'c' ORDER BY id;
--> 1
--> 2
SELECT email FROM users ORDER BY email;
--> Ada@Example.com
--> bob@example.com
--> ÉMILE@example.com
SELECT email FROM users ORDER BY email DESC;
--> ÉMILE@example.com
--> bob@example.com
--> Ada@Example.com
SELECT min(email), max(email), count(email) FROM users;
--> Ada@Example.com|ÉMILE@example.com|3
SELECT pg_typeof(email), pg_typeof(tags), pg_typeof(max(email)) FROM users GROUP BY email, tags ORDER BY 1 LIMIT 1;
--> citext|citext[]|citext
SELECT pg_typeof(email || 'x'), pg_typeof(lower(email)), pg_typeof(coalesce(email, 'x')), pg_typeof(coalesce(email, name)) FROM users LIMIT 1;
--> text|text|citext|text
SELECT lower(email), upper(email), length(email), email || '!' FROM users WHERE id = 1;
--> ada@example.com|ADA@EXAMPLE.COM|15|Ada@Example.com!
SELECT 'a'::citext = 'A', 'a'::citext = 'A'::citext, 'a'::citext = 'A'::text, 'A'::text = 'a'::citext;
--> t|t|f|f
SELECT 'a'::citext <> 'A', 'a'::citext < 'B', 'B'::citext > 'a', 'b'::citext <= 'B';
--> f|t|t|t
SELECT 'É'::citext = 'é', 'я'::citext = 'Я', 'ß'::citext = 'SS';
--> t|t|f
SELECT DISTINCT x FROM (VALUES ('a'::citext), ('b'), ('c')) v(x) ORDER BY x;
--> a
--> b
--> c
SELECT count(DISTINCT x) FROM (VALUES ('a'::citext), ('A'), ('b')) v(x);
--> 2
SELECT count(*) FROM (VALUES ('a'::citext), ('A'), ('b')) v(x) GROUP BY x ORDER BY 1;
--> 1
--> 2
SELECT CASE WHEN 'a'::citext = 'A' THEN 'same' ELSE 'other' END;
--> same
SELECT CASE 'a'::citext WHEN 'A' THEN 'same' ELSE 'other' END;
--> same
SELECT nullif('a'::citext, 'A'), nullif('a'::citext, 'A'::text);
--> NULL|a
SELECT greatest('a'::citext, 'B'), least('a'::citext, 'B');
--> B|a
SELECT 'a'::citext IS DISTINCT FROM 'A', 'a'::citext IS NOT DISTINCT FROM 'A';
--> f|t
SELECT ('a'::citext, 1) = ('A', 1), ('a'::citext, 1) IN (('A', 1), ('b', 2));
--> t|t
SELECT 5::citext, true::citext, '5'::citext::int, 1.5::citext, date '2024-01-02'::citext, 'x'::varchar(3)::citext;
--> 5|true|5|1.5|2024-01-02|x
SELECT 'abc'::citext::char(2), 'abc'::citext::varchar(2);
--> ab|ab
SELECT array_agg(email ORDER BY email), string_agg(email, ',' ORDER BY email) FROM users;
--> {Ada@Example.com,bob@example.com,ÉMILE@example.com}|Ada@Example.com,bob@example.com,ÉMILE@example.com
SELECT ARRAY['a'::citext, 'B'], ARRAY['a'::citext] = ARRAY['A'::citext], '{a,b}'::citext[] = '{A,B}';
--> {a,B}|t|t
SELECT ARRAY['a'::citext] || 'B'::citext, array_append(ARRAY['a'::citext], 'B'), array_position(ARRAY['a'::citext, 'b'], 'B');
--> {a,B}|{a,B}|2
SELECT tags @> '{RED}', tags && '{blue}'::citext[] FROM users ORDER BY id;
--> t|t
--> t|f
--> NULL|NULL
SELECT to_json(email), to_jsonb(email), json_build_object('e', email) FROM users WHERE id = 1;
--> "Ada@Example.com"|"Ada@Example.com"|{"e" : "Ada@Example.com"}
SELECT row_to_json(u) FROM (SELECT id, email FROM users WHERE id = 1) u;
--> {"id":1,"email":"Ada@Example.com"}
SELECT format('%s %L %I', email, email, email) FROM users WHERE id = 1;
--> Ada@Example.com 'Ada@Example.com' "Ada@Example.com"
