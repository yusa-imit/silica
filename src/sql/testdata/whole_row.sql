-- The name of a table as a whole row of it.
CREATE TABLE users (id int primary key, name text, "Age" int);
CREATE TABLE posts (id int, user_id int, title text);
CREATE TABLE plain (a int, b int);
INSERT INTO users VALUES (1, 'ann', 30), (2, 'b "b', NULL), (3, 'cy', 5);
INSERT INTO posts VALUES (10, 1, 'x'), (11, 1, 'y'), (12, 2, 'z'), (13, NULL, 'w');
INSERT INTO plain VALUES (1, NULL), (NULL, NULL), (7, 8);
SELECT u FROM users u ORDER BY id;
--> (1,ann,30)
--> (2,"b ""b",)
--> (3,cy,5)
SELECT users FROM users ORDER BY id;
--> (1,ann,30)
--> (2,"b ""b",)
--> (3,cy,5)
SELECT to_jsonb(u) FROM users u ORDER BY id;
--> {"id": 1, "Age": 30, "name": "ann"}
--> {"id": 2, "Age": null, "name": "b \"b"}
--> {"id": 3, "Age": 5, "name": "cy"}
SELECT row_to_json(u), row_to_json(u.*) FROM users u ORDER BY id;
--> {"id":1,"name":"ann","Age":30}|{"id":1,"name":"ann","Age":30}
--> {"id":2,"name":"b \"b","Age":null}|{"id":2,"name":"b \"b","Age":null}
--> {"id":3,"name":"cy","Age":5}|{"id":3,"name":"cy","Age":5}
SELECT json_agg(u ORDER BY u.id) FROM users u;
--> [{"id":1,"name":"ann","Age":30}, 
-->  {"id":2,"name":"b \"b","Age":null}, 
-->  {"id":3,"name":"cy","Age":5}]
SELECT jsonb_agg(u.* ORDER BY u.id DESC) FROM users u;
--> [{"id": 3, "Age": 5, "name": "cy"}, {"id": 2, "Age": null, "name": "b \"b"}, {"id": 1, "Age": 30, "name": "ann"}]
SELECT json_agg(t) FROM (SELECT id, name AS nm FROM users ORDER BY id) t;
--> [{"id":1,"nm":"ann"}, 
-->  {"id":2,"nm":"b \"b"}, 
-->  {"id":3,"nm":"cy"}]
SELECT count(u), count(DISTINCT u) FROM users u;
--> 3|3
SELECT u.id, (SELECT json_agg(p ORDER BY p.id) FROM posts p WHERE p.user_id = u.id) FROM users u ORDER BY 1;
--> 1|[{"id":10,"user_id":1,"title":"x"}, 
-->  {"id":11,"user_id":1,"title":"y"}]
--> 2|[{"id":12,"user_id":2,"title":"z"}]
--> 3|NULL
SELECT u.id, to_json(p) FROM users u LEFT JOIN posts p ON p.user_id = u.id ORDER BY u.id, p.id;
--> 1|{"id":10,"user_id":1,"title":"x"}
--> 1|{"id":11,"user_id":1,"title":"y"}
--> 2|{"id":12,"user_id":2,"title":"z"}
--> 3|NULL
SELECT p.id, u, count(u) OVER () FROM posts p LEFT JOIN users u ON p.user_id = u.id ORDER BY 1;
--> 10|(1,ann,30)|3
--> 11|(1,ann,30)|3
--> 12|(2,"b ""b",)|3
--> 13|NULL|3
SELECT u.id, count(p) FROM users u LEFT JOIN posts p ON p.user_id = u.id GROUP BY u.id ORDER BY 1;
--> 1|2
--> 2|1
--> 3|0
SELECT u.id, x, to_json(x) FROM users u LEFT JOIN plain x ON x.a = u.id ORDER BY 1;
--> 1|(1,)|{"a":1,"b":null}
--> 2|NULL|NULL
--> 3|NULL|NULL
SELECT u.id, x, to_json(x) FROM users u LEFT JOIN plain x ON x.a IS NULL ORDER BY 1;
--> 1|(,)|{"a":null,"b":null}
--> 2|(,)|{"a":null,"b":null}
--> 3|(,)|{"a":null,"b":null}
SELECT u.id, s, to_json(s) FROM users u LEFT JOIN LATERAL (SELECT max(p.id) AS last FROM posts p WHERE p.user_id = u.id) s ON true ORDER BY 1;
--> 1|(11)|{"last":11}
--> 2|(12)|{"last":12}
--> 3|()|{"last":null}
SELECT u.id, s, to_json(s) FROM users u LEFT JOIN LATERAL (SELECT p.id AS last FROM posts p WHERE p.user_id = u.id ORDER BY 1 DESC LIMIT 1) s ON true ORDER BY 1;
--> 1|(11)|{"last":11}
--> 2|(12)|{"last":12}
--> 3|NULL|NULL
SELECT p, u FROM posts p FULL JOIN users u ON p.user_id = u.id ORDER BY p.id, u.id;
--> (10,1,x)|(1,ann,30)
--> (11,1,y)|(1,ann,30)
--> (12,2,z)|(2,"b ""b",)
--> (13,,w)|NULL
--> NULL|(3,cy,5)
SELECT p, u FROM posts p RIGHT JOIN users u ON p.user_id = u.id ORDER BY p.id, u.id;
--> (10,1,x)|(1,ann,30)
--> (11,1,y)|(1,ann,30)
--> (12,2,z)|(2,"b ""b",)
--> NULL|(3,cy,5)
SELECT (u).name, (u)."Age" FROM users u ORDER BY 1;
--> ann|30
--> b "b|NULL
--> cy|5
SELECT ROW(u.*, 1), ROW(u, 1) FROM users u ORDER BY u.id;
--> (1,ann,30,1)|("(1,ann,30)",1)
--> (2,"b ""b",,1)|("(2,""b """"b"",)",1)
--> (3,cy,5,1)|("(3,cy,5)",1)
SELECT ROW(p.*) FROM posts p LEFT JOIN users u ON p.user_id = u.id ORDER BY p.id;
--> (10,1,x)
--> (11,1,y)
--> (12,2,z)
--> (13,,w)
SELECT ROW(u.*) FROM posts p LEFT JOIN users u ON p.user_id = u.id ORDER BY p.id;
--> (1,ann,30)
--> (1,ann,30)
--> (2,"b ""b",)
--> (,,)
SELECT u IS NULL, u IS NOT NULL, u.* IS NULL FROM posts p LEFT JOIN users u ON p.user_id = u.id ORDER BY p.id;
--> f|t|f
--> f|t|f
--> f|f|f
--> t|f|t
SELECT x IS NULL, x IS NOT NULL, x.* IS NOT DISTINCT FROM ROW(1, NULL::int) FROM plain x ORDER BY x;
--> f|f|t
--> f|t|f
--> t|f|f
SELECT a.id, b.id FROM users a JOIN users b ON a = b ORDER BY 1;
--> 1|1
--> 2|2
--> 3|3
SELECT a.id, b.id FROM users a JOIN users b ON a.* = b.* ORDER BY 1;
--> 1|1
--> 2|2
--> 3|3
WITH w AS (SELECT id, title FROM posts) SELECT to_jsonb(w) FROM w ORDER BY w.id;
--> {"id": 10, "title": "x"}
--> {"id": 11, "title": "y"}
--> {"id": 12, "title": "z"}
--> {"id": 13, "title": "w"}
WITH w (a, b) AS (SELECT id, title FROM posts) SELECT to_jsonb(q) FROM w q ORDER BY q.a;
--> {"a": 10, "b": "x"}
--> {"a": 11, "b": "y"}
--> {"a": 12, "b": "z"}
--> {"a": 13, "b": "w"}
SELECT to_json(v) FROM (VALUES (1, 'a'), (2, 'b')) v (x, y);
--> {"x":1,"y":"a"}
--> {"x":2,"y":"b"}
SELECT to_json(g) FROM generate_series(1, 2) g;
--> 1
--> 2
SELECT to_json(g) FROM generate_series(1, 2) WITH ORDINALITY g (n, place);
--> {"n":1,"place":1}
--> {"n":2,"place":2}
SELECT u.name, to_jsonb(u) FROM users u GROUP BY u.id ORDER BY u.id;
--> ann|{"id": 1, "Age": 30, "name": "ann"}
--> b "b|{"id": 2, "Age": null, "name": "b \"b"}
--> cy|{"id": 3, "Age": 5, "name": "cy"}
SELECT max(u.id), u FROM users u GROUP BY u ORDER BY u;
--> 1|(1,ann,30)
--> 2|(2,"b ""b",)
--> 3|(3,cy,5)
SELECT DISTINCT u FROM users u ORDER BY u DESC;
--> (3,cy,5)
--> (2,"b ""b",)
--> (1,ann,30)
UPDATE users SET name = 'Z' WHERE id = 3 RETURNING to_jsonb(users);
--> {"id": 3, "Age": 5, "name": "Z"}
UPDATE users u SET name = 'Y' WHERE id = 3 RETURNING u;
--> (3,Y,5)
DELETE FROM users u WHERE id = 3 RETURNING row_to_json(u);
--> {"id":3,"name":"Y","Age":5}
INSERT INTO users VALUES (3, 'new', 1) RETURNING users, to_json(users);
--> (3,new,1)|{"id":3,"name":"new","Age":1}
SELECT to_jsonb(u) - 'name' || '{"k": 1}' FROM users u ORDER BY id;
--> {"k": 1, "id": 1, "Age": 30}
--> {"k": 1, "id": 2, "Age": null}
--> {"k": 1, "id": 3, "Age": 1}
SELECT u::text, length(u::text) FROM users u ORDER BY id;
--> (1,ann,30)|10
--> (2,"b ""b",)|12
--> (3,new,1)|9
SELECT nope FROM users u;
--> ERROR 42703: column "nope" does not exist
SELECT x.* FROM users u;
--> ERROR 42P01: missing FROM-clause entry for table "x"
SELECT count(x.*) FROM users u;
--> ERROR 42P01: missing FROM-clause entry for table "x"
SELECT to_json(users) FROM users u;
--> ERROR 42703: column "users" does not exist
SELECT coalesce(u, NULL) FROM users u ORDER BY id;
--> (1,ann,30)
--> (2,"b ""b",)
--> (3,new,1)
SELECT CASE WHEN u.id = 1 THEN u END FROM users u ORDER BY id;
--> (1,ann,30)
--> NULL
--> NULL
CREATE VIEW vu AS SELECT u.id, to_jsonb(u) AS doc FROM users u;
SELECT * FROM vu ORDER BY id;
--> 1|{"id": 1, "Age": 30, "name": "ann"}
--> 2|{"id": 2, "Age": null, "name": "b \"b"}
--> 3|{"id": 3, "Age": 1, "name": "new"}
SELECT v FROM vu v ORDER BY id;
--> (1,"{""id"": 1, ""Age"": 30, ""name"": ""ann""}")
--> (2,"{""id"": 2, ""Age"": null, ""name"": ""b \\""b""}")
--> (3,"{""id"": 3, ""Age"": 1, ""name"": ""new""}")
SELECT json_build_object('user', u, 'posts', (SELECT coalesce(json_agg(p), '[]') FROM posts p WHERE p.user_id = u.id)) FROM users u ORDER BY u.id;
--> {"user" : {"id":1,"name":"ann","Age":30}, "posts" : [{"id":10,"user_id":1,"title":"x"}, 
-->  {"id":11,"user_id":1,"title":"y"}]}
--> {"user" : {"id":2,"name":"b \"b","Age":null}, "posts" : [{"id":12,"user_id":2,"title":"z"}]}
--> {"user" : {"id":3,"name":"new","Age":1}, "posts" : []}
SELECT array_agg(p ORDER BY p.id) FROM posts p;
--> {"(10,1,x)","(11,1,y)","(12,2,z)","(13,,w)"}
SELECT * FROM posts p JOIN users u USING (id);
SELECT p FROM posts p JOIN (SELECT 10 AS id, 5 AS z) u USING (id);
--> (10,1,x)
SELECT name FROM (SELECT 1 AS a) name;
--> (1)
SELECT u FROM users u WHERE (u) IS NOT NULL ORDER BY u.id;
--> (1,ann,30)
--> (3,new,1)
CREATE TABLE log (doc jsonb);
INSERT INTO log SELECT to_jsonb(u) FROM users u;
SELECT * FROM log ORDER BY doc->>'id';
--> {"id": 1, "Age": 30, "name": "ann"}
--> {"id": 2, "Age": null, "name": "b \"b"}
--> {"id": 3, "Age": 1, "name": "new"}
SELECT bool_and(u IS NOT NULL), min(u.id) FROM users u;
--> f|1
SELECT u, row_number() OVER (ORDER BY u DESC) FROM users u ORDER BY 2;
--> (3,new,1)|1
--> (2,"b ""b",)|2
--> (1,ann,30)|3
SELECT EXISTS (SELECT u) FROM users u ORDER BY id;
--> t
--> t
--> t
SELECT (SELECT to_jsonb(u)) FROM users u ORDER BY id;
--> {"id": 1, "Age": 30, "name": "ann"}
--> {"id": 2, "Age": null, "name": "b \"b"}
--> {"id": 3, "Age": 1, "name": "new"}
SELECT lag(u) OVER (ORDER BY u.id) FROM users u ORDER BY u.id;
--> NULL
--> (1,ann,30)
--> (2,"b ""b",)
