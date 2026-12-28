-- Whole rows of tables in functions, joins, changes and other places.
CREATE TABLE users (id int primary key, name text, "Age" int);
CREATE TABLE posts (id int, user_id int, title text);
CREATE TABLE audit (who text, doc jsonb);
INSERT INTO users VALUES (1, 'ann', 30), (2, 'bo', NULL), (3, 'cy', 5);
INSERT INTO posts VALUES (10, 1, 'x'), (11, 1, 'y'), (12, 2, 'z'), (13, NULL, 'w');
SELECT array_to_json(array_agg(u ORDER BY u.id)) FROM users u;
--> [{"id":1,"name":"ann","Age":30},{"id":2,"name":"bo","Age":null},{"id":3,"name":"cy","Age":5}]
SELECT array_to_json(array_agg(row_to_json(t))) FROM (SELECT id FROM users ORDER BY id) t;
--> [{"id":1},{"id":2},{"id":3}]
SELECT u.id, e.key, e.value FROM users u, jsonb_each(to_jsonb(u)) e ORDER BY 1, 2;
--> 1|Age|30
--> 1|id|1
--> 1|name|"ann"
--> 2|Age|null
--> 2|id|2
--> 2|name|"bo"
--> 3|Age|5
--> 3|id|3
--> 3|name|"cy"
SELECT u.id, e.* FROM users u CROSS JOIN LATERAL jsonb_each_text(to_jsonb(u)) AS e (k, v) WHERE v IS NOT NULL ORDER BY 1, 2;
--> 1|Age|30
--> 1|id|1
--> 1|name|ann
--> 2|id|2
--> 2|name|bo
--> 3|Age|5
--> 3|id|3
--> 3|name|cy
SELECT u.id, (SELECT string_agg(value, ',' ORDER BY key) FROM jsonb_each_text(to_jsonb(u))) FROM users u ORDER BY 1;
--> 1|30,1,ann
--> 2|2,bo
--> 3|5,3,cy
SELECT json_object_agg(u.id, u ORDER BY u.id) FROM users u;
--> { "1" : {"id":1,"name":"ann","Age":30}, "2" : {"id":2,"name":"bo","Age":null}, "3" : {"id":3,"name":"cy","Age":5} }
SELECT json_agg(u.* ORDER BY u.id) FILTER (WHERE u.id > 1) FROM users u;
--> [{"id":2,"name":"bo","Age":null}, 
-->  {"id":3,"name":"cy","Age":5}]
SELECT to_jsonb(u) || jsonb_build_object('posts', (SELECT count(p) FROM posts p WHERE p.user_id = u.id)) FROM users u ORDER BY u.id;
--> {"id": 1, "Age": 30, "name": "ann", "posts": 2}
--> {"id": 2, "Age": null, "name": "bo", "posts": 1}
--> {"id": 3, "Age": 5, "name": "cy", "posts": 0}
SELECT 'x' || u, concat(u, '-'), format('%s', u) FROM users u ORDER BY u.id;
--> x(1,ann,30)|(1,ann,30)-|(1,ann,30)
--> x(2,bo,)|(2,bo,)-|(2,bo,)
--> x(3,cy,5)|(3,cy,5)-|(3,cy,5)
SELECT DISTINCT ON (u) u, p.id FROM users u JOIN posts p ON p.user_id = u.id ORDER BY u, p.id;
--> (1,ann,30)|10
--> (2,bo,)|12
SELECT u.id FROM users u GROUP BY u.id HAVING count(u) = 1 ORDER BY 1;
--> 1
--> 2
--> 3
SELECT first_value(u) OVER (ORDER BY id DESC), id FROM users u ORDER BY id;
--> (3,cy,5)|1
--> (3,cy,5)|2
--> (3,cy,5)|3
SELECT to_json(b) FROM users a LEFT JOIN (posts p JOIN users b ON p.user_id = b.id) ON a.id = p.id - 9 ORDER BY a.id;
--> {"id":1,"name":"ann","Age":30}
--> {"id":1,"name":"ann","Age":30}
--> {"id":2,"name":"bo","Age":null}
SELECT a.id, p, b FROM users a LEFT JOIN (posts p LEFT JOIN users b ON p.user_id = b.id AND b.id = 2) ON a.id = p.user_id ORDER BY a.id, p.id;
--> 1|(10,1,x)|NULL
--> 1|(11,1,y)|NULL
--> 2|(12,2,z)|(2,bo,)
--> 3|NULL|NULL
SELECT g, u FROM generate_series(1, 2) g RIGHT JOIN users u ON u.id = g ORDER BY u.id;
--> 1|(1,ann,30)
--> 2|(2,bo,)
--> NULL|(3,cy,5)
SELECT to_json(g), u FROM generate_series(1, 4) WITH ORDINALITY g (n) FULL JOIN users u ON u.id = g.n ORDER BY u.id, g.n;
--> {"n":1,"ordinality":1}|(1,ann,30)
--> {"n":2,"ordinality":2}|(2,bo,)
--> {"n":3,"ordinality":3}|(3,cy,5)
--> {"n":4,"ordinality":4}|NULL
WITH w AS (SELECT user_id, count(*) AS n FROM posts GROUP BY user_id) SELECT u.id, w, to_json(w) FROM users u LEFT JOIN w ON w.user_id = u.id ORDER BY 1;
--> 1|(1,2)|{"user_id":1,"n":2}
--> 2|(2,1)|{"user_id":2,"n":1}
--> 3|NULL|NULL
CREATE VIEW counts AS SELECT user_id, count(*) AS n FROM posts GROUP BY user_id;
SELECT u.id, c, to_json(c) FROM users u LEFT JOIN counts c ON c.user_id = u.id ORDER BY 1;
--> 1|(1,2)|{"user_id":1,"n":2}
--> 2|(2,1)|{"user_id":2,"n":1}
--> 3|NULL|NULL
SELECT u.id, v FROM users u LEFT JOIN (VALUES (1, NULL), (NULL, NULL)) v (a, b) ON v.a = u.id OR (v.a IS NULL AND u.id = 2) ORDER BY 1;
--> 1|(1,)
--> 2|(,)
--> 3|NULL
SELECT to_json(u) FROM users u UNION ALL SELECT to_json(p) FROM posts p WHERE id = 10;
--> {"id":1,"name":"ann","Age":30}
--> {"id":2,"name":"bo","Age":null}
--> {"id":3,"name":"cy","Age":5}
--> {"id":10,"user_id":1,"title":"x"}
SELECT to_jsonb(u) FROM users u UNION SELECT to_jsonb(p) FROM posts p WHERE id = 10 ORDER BY 1;
--> {"id": 1, "Age": 30, "name": "ann"}
--> {"id": 2, "Age": null, "name": "bo"}
--> {"id": 3, "Age": 5, "name": "cy"}
--> {"id": 10, "title": "x", "user_id": 1}
UPDATE posts SET title = to_jsonb(u)->>'name' FROM users u WHERE u.id = posts.user_id RETURNING posts, u;
--> (10,1,ann)|(1,ann,30)
--> (11,1,ann)|(1,ann,30)
--> (12,2,bo)|(2,bo,)
UPDATE posts p SET title = 'q' FROM users u LEFT JOIN audit a ON a.who = u.name WHERE u.id = p.user_id AND u.id = 2 RETURNING p, to_json(a), to_json(u);
--> (12,2,q)|NULL|{"id":2,"name":"bo","Age":null}
DELETE FROM posts p USING users u WHERE u.id = p.user_id AND u.id = 2 RETURNING to_json(p), u;
--> {"id":12,"user_id":2,"title":"q"}|(2,bo,)
INSERT INTO users VALUES (1, 'dup', 1) ON CONFLICT (id) DO UPDATE SET name = to_jsonb(excluded)->>'name' || (to_jsonb(users)->>'name') RETURNING users;
--> (1,dupann,30)
MERGE INTO users u USING posts p ON u.id = p.id WHEN NOT MATCHED THEN INSERT VALUES (p.id, p::text, 0);
SELECT * FROM users ORDER BY id;
--> 1|dupann|30
--> 2|bo|NULL
--> 3|cy|5
--> 10|(10,1,ann)|0
--> 11|(11,1,ann)|0
--> 13|(13,,w)|0
CREATE FUNCTION keep() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO audit SELECT TG_OP, to_jsonb(o) FROM (SELECT NEW.*) o; RETURN NULL; END $$;
CREATE TRIGGER keep AFTER INSERT ON posts FOR EACH ROW EXECUTE FUNCTION keep();
INSERT INTO posts VALUES (20, 1, 'new');
SELECT * FROM audit;
--> INSERT|{"id": 20, "title": "new", "user_id": 1}
CREATE FUNCTION doc_of(n int) RETURNS jsonb LANGUAGE sql STABLE AS $$ SELECT to_jsonb(u) FROM users u WHERE u.id = n $$;
SELECT doc_of(1), doc_of(99);
--> {"id": 1, "Age": 30, "name": "dupann"}|NULL
CREATE FUNCTION doc_pl(n int) RETURNS jsonb LANGUAGE plpgsql AS $$ DECLARE d jsonb; r record; u int := 5; BEGIN SELECT to_jsonb(x) INTO d FROM users x WHERE x.id = n; FOR r IN SELECT y.id, to_json(y) AS j FROM users y ORDER BY y.id LIMIT 2 LOOP RAISE NOTICE '% %', r.id, r.j; END LOOP; RETURN d; END $$;
SELECT doc_pl(3);
--> NOTICE: 1 {"id":1,"name":"dupann","Age":30}
--> NOTICE: 2 {"id":2,"name":"bo","Age":null}
--> {"id": 3, "Age": 5, "name": "cy"}
SELECT row_to_json(u, true) FROM users u WHERE id = 1;
--> {"id":1,
-->  "name":"dupann",
-->  "Age":30}
SELECT to_json(x) FROM (SELECT u.id, p AS post FROM users u JOIN posts p ON p.user_id = u.id) x;
--> {"id":1,"post":{"id":10,"user_id":1,"title":"ann"}}
--> {"id":1,"post":{"id":11,"user_id":1,"title":"ann"}}
--> {"id":1,"post":{"id":20,"user_id":1,"title":"new"}}
SELECT to_json(x) FROM (SELECT u AS person, 1 AS one FROM users u WHERE id = 1) x;
--> {"person":{"id":1,"name":"dupann","Age":30},"one":1}
SELECT (SELECT to_json(z) FROM (SELECT u.id, u.name) z) FROM users u ORDER BY u.id;
--> {"id":1,"name":"dupann"}
--> {"id":2,"name":"bo"}
--> {"id":3,"name":"cy"}
--> {"id":10,"name":"(10,1,ann)"}
--> {"id":11,"name":"(11,1,ann)"}
--> {"id":13,"name":"(13,,w)"}
SELECT to_json(u) FROM (users u JOIN posts p ON p.user_id = u.id) ORDER BY p.id;
--> {"id":1,"name":"dupann","Age":30}
--> {"id":1,"name":"dupann","Age":30}
--> {"id":1,"name":"dupann","Age":30}
SELECT u.id FROM users u WHERE EXISTS (SELECT 1 FROM audit a WHERE a.doc->>'user_id' = to_jsonb(u)->>'id');
--> 1
SELECT max(to_jsonb(u)->>'name') FROM users u;
--> dupann
SELECT u.name, count(p.*) FROM users u LEFT JOIN posts p ON p.user_id = u.id GROUP BY u.name ORDER BY 1;
--> (10,1,ann)|0
--> (11,1,ann)|0
--> (13,,w)|0
--> bo|0
--> cy|0
--> dupann|3
SELECT x.a, x FROM (SELECT 1 AS a, 2 AS a) x;
--> ERROR 42702: column reference "a" is ambiguous
SELECT x FROM (SELECT 1 AS a, 2 AS b) x WHERE x IN (ROW(1, 2), ROW(3, 4));
--> (1,2)
SELECT x FROM (SELECT 1 AS a, 2 AS b) x WHERE x = ANY (SELECT y FROM (SELECT 1 AS a, 2 AS b) y);
--> (1,2)
SELECT greatest(a, b), a < b FROM (SELECT 1 AS x) a, (SELECT 2 AS x) b;
--> (2)|t
SELECT to_json(u) FROM ONLY users u WHERE id = 1;
--> {"id":1,"name":"dupann","Age":30}
SELECT u.u FROM users u;
--> ERROR 42703: column u.u does not exist
SELECT "U" FROM users "U" WHERE id = 1;
--> (1,dupann,30)
SELECT to_jsonb("U".*) FROM users "U" WHERE id = 1;
--> {"id": 1, "Age": 30, "name": "dupann"}
SELECT to_jsonb(public.users) FROM users WHERE id = 1;
--> ERROR 42P01: missing FROM-clause entry for table "public"
SELECT u.id, json_agg(p ORDER BY p.id) FROM users u LEFT JOIN posts p ON p.user_id = u.id GROUP BY u.id ORDER BY 1;
--> 1|[{"id":10,"user_id":1,"title":"ann"}, 
-->  {"id":11,"user_id":1,"title":"ann"}, 
-->  {"id":20,"user_id":1,"title":"new"}]
--> 2|[null]
--> 3|[null]
--> 10|[null]
--> 11|[null]
--> 13|[null]
SELECT u.id, coalesce(json_agg(p ORDER BY p.id) FILTER (WHERE p.id IS NOT NULL), '[]') FROM users u LEFT JOIN posts p ON p.user_id = u.id GROUP BY u.id ORDER BY 1;
--> 1|[{"id":10,"user_id":1,"title":"ann"}, 
-->  {"id":11,"user_id":1,"title":"ann"}, 
-->  {"id":20,"user_id":1,"title":"new"}]
--> 2|[]
--> 3|[]
--> 10|[]
--> 11|[]
--> 13|[]
SELECT array_to_json('{1,2,NULL}'::int[]), array_to_json(ARRAY['a', 'b'], true), array_to_json(NULL::int[]);
--> [1,2,null]|["a",
-->  "b"]|NULL
SELECT array_to_json(array_agg(u ORDER BY u.id), true) FROM users u;
--> [{"id":1,"name":"dupann","Age":30},
-->  {"id":2,"name":"bo","Age":null},
-->  {"id":3,"name":"cy","Age":5},
-->  {"id":10,"name":"(10,1,ann)","Age":0},
-->  {"id":11,"name":"(11,1,ann)","Age":0},
-->  {"id":13,"name":"(13,,w)","Age":0}]
SELECT row_to_json(NULL), row_to_json(ROW(1, 'x')), row_to_json(ROW(1, ROW(2, 3)), true);
--> NULL|{"f1":1,"f2":"x"}|{"f1":1,
-->  "f2":{"f1":2,"f2":3}}
