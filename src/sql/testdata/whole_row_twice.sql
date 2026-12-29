SELECT q FROM (SELECT 1 AS a, 2 AS a) q;
--> (1,2)
SELECT to_json(q) FROM (SELECT 1 AS a, 2 AS a) q;
--> {"a":1,"a":2}
SELECT q.* FROM (SELECT 1 AS a, 2 AS a) q;
--> 1|2
SELECT ROW(q.*) FROM (SELECT 1 AS a, 2 AS a) q;
--> (1,2)
SELECT count(q), array_agg(q) FROM (SELECT 1 AS a, 2 AS a) q;
--> 1|{"(1,2)"}
SELECT q::text FROM (SELECT 1 AS a, 2 AS a, 3 AS b) q;
--> (1,2,3)
SELECT q = q2 FROM (SELECT 1 AS a, 2 AS a) q, (SELECT 1 AS a, 3 AS a) q2;
--> f
SELECT DISTINCT q FROM (VALUES (1, 2), (1, 3)) q (a, a);
--> (1,2)
--> (1,3)
SELECT * FROM (SELECT 1 AS a, 2 AS a) q WHERE q IS NOT NULL;
--> 1|2
WITH q AS (SELECT 1 AS a, 2 AS a) SELECT q, q.* FROM q;
--> (1,2)|1|2
SELECT ROW(q.*, 7) FROM (SELECT 1 AS a, 2 AS a) q;
--> (1,2,7)
SELECT q, r FROM (SELECT 1 AS id) r LEFT JOIN (SELECT 2 AS a, 3 AS a) q ON q IS NULL;
--> NULL|(1)
SELECT q, r FROM (SELECT 1 AS id) r LEFT JOIN (SELECT 2 AS a, 3 AS a) q ON true;
--> (2,3)|(1)
CREATE TABLE a (id int primary key, x text);
CREATE TABLE b (id int primary key, a_id int, y text);
INSERT INTO a VALUES (1, 'one'), (2, 'two'), (3, 'three');
INSERT INTO b VALUES (1, 1, 'b1'), (2, 1, 'b2'), (3, 9, 'b3');
SELECT row_to_json(q) FROM (SELECT * FROM a JOIN b ON a.id = b.a_id ORDER BY b.id) q;
--> {"id":1,"x":"one","id":1,"a_id":1,"y":"b1"}
--> {"id":1,"x":"one","id":2,"a_id":1,"y":"b2"}
SELECT row_to_json(q) FROM (SELECT * FROM a JOIN b ON a.id = b.a_id WHERE b.id = 2) q WHERE q.x = 'one';
--> {"id":1,"x":"one","id":2,"a_id":1,"y":"b2"}
SELECT json_agg(q ORDER BY q.y DESC) FROM (SELECT * FROM a JOIN b ON a.id = b.a_id) q;
--> [{"id":1,"x":"one","id":2,"a_id":1,"y":"b2"}, 
-->  {"id":1,"x":"one","id":1,"a_id":1,"y":"b1"}]
SELECT q, q.x FROM (SELECT * FROM a, b) q WHERE q.a_id = 9 ORDER BY q;
--> (1,one,3,9,b3)|one
--> (2,two,3,9,b3)|two
--> (3,three,3,9,b3)|three
SELECT *, q FROM (SELECT * FROM a, b) q WHERE q.a_id = 9 ORDER BY q;
--> 1|one|3|9|b3|(1,one,3,9,b3)
--> 2|two|3|9|b3|(2,two,3,9,b3)
--> 3|three|3|9|b3|(3,three,3,9,b3)
SELECT q FROM a, LATERAL (SELECT a.id, b.id FROM b WHERE b.a_id = a.id) q ORDER BY 1;
--> (1,1)
--> (1,2)
SELECT q FROM a LEFT JOIN LATERAL (SELECT a.id, b.id FROM b WHERE b.a_id = a.id) q ON true ORDER BY 1;
--> (1,1)
--> (1,2)
--> NULL
--> NULL
WITH q AS (SELECT * FROM a JOIN b ON a.id = b.a_id) SELECT q FROM q, a WHERE a.id = 1 ORDER BY q;
--> (1,one,1,1,b1)
--> (1,one,2,1,b2)
SELECT q FROM (SELECT * FROM a JOIN b ON a.id = b.a_id) q GROUP BY q ORDER BY q;
--> (1,one,1,1,b1)
--> (1,one,2,1,b2)
SELECT DISTINCT ON (q.x) q FROM (SELECT * FROM a JOIN b ON a.id = b.a_id) q ORDER BY q.x, q.y DESC;
--> (1,one,2,1,b2)
SELECT q FROM (SELECT a.*, b.* FROM a FULL JOIN b ON a.id = b.a_id) q ORDER BY q;
--> (1,one,1,1,b1)
--> (1,one,2,1,b2)
--> (2,two,,,)
--> (3,three,,,)
--> (,,3,9,b3)
SELECT (SELECT q FROM (SELECT * FROM a JOIN b ON a.id = b.a_id AND b.id = a2.id) q) FROM a a2 ORDER BY a2.id;
--> (1,one,1,1,b1)
--> (1,one,2,1,b2)
--> NULL
SELECT row_number() OVER (ORDER BY q), q FROM (SELECT * FROM a JOIN b ON a.id = b.a_id) q;
--> 1|(1,one,1,1,b1)
--> 2|(1,one,2,1,b2)
CREATE TABLE c AS SELECT to_jsonb(q) AS j FROM (SELECT * FROM a JOIN b ON a.id = b.a_id) q;
SELECT * FROM c ORDER BY j;
--> {"x": "one", "y": "b1", "id": 1, "a_id": 1}
--> {"x": "one", "y": "b2", "id": 2, "a_id": 1}
UPDATE a SET x = q::text FROM (SELECT a_id, id AS a_id FROM b) q WHERE a.id = 2 AND q::text = '(9,3)' RETURNING x;
--> (9,3)
SELECT q, q.* FROM (SELECT 1 AS id) r LEFT JOIN (SELECT 2 AS a, 3 AS b) q ON true;
--> (2,3)|2|3
SELECT q, * FROM (SELECT 1 AS id) r LEFT JOIN (SELECT 2 AS a, 3 AS b) q ON true;
--> (2,3)|1|2|3
SELECT q, * FROM (SELECT 1 AS id) r LEFT JOIN (SELECT 2 AS a, 3 AS a) q ON false;
--> NULL|1|NULL|NULL
INSERT INTO b SELECT 10, 20, q::text FROM (SELECT a.id, b.id FROM a JOIN b ON a.id = b.a_id) q WHERE q::text = '(1,2)' RETURNING *;
--> 10|20|(1,2)
SELECT q FROM unnest(ARRAY[1, 2], ARRAY['a', 'b']) q (x, x);
--> (1,a)
--> (2,b)
SELECT to_json(q) FROM (VALUES (1, 2), (3, 4)) q (k, k);
--> {"k":1,"k":2}
--> {"k":3,"k":4}
SELECT array_agg(q) FROM (SELECT a.id, b.id FROM a JOIN b ON a.id = b.a_id ORDER BY b.id) q;
--> {"(1,1)","(1,2)"}
SELECT q IS NULL, q IS NOT NULL FROM (SELECT NULL AS a, 1 AS a) q;
--> f|f
