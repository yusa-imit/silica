CREATE TABLE a (id int primary key, x text);
CREATE TABLE b (id int primary key, a_id int, y text);
INSERT INTO a VALUES (1, 'one'), (2, 'two'), (3, 'three');
INSERT INTO b VALUES (1, 1, 'b1'), (2, 1, 'b2'), (3, 9, 'b3');
SELECT q.* FROM (a JOIN b ON a.id = b.a_id) AS q (aid, x, bid) ORDER BY bid;
--> 1|one|1|1|b1
--> 1|one|2|1|b2
SELECT q.x, q.y FROM (a JOIN b ON a.id = b.a_id) q ORDER BY y;
--> one|b1
--> one|b2
SELECT q.id FROM (a JOIN b ON a.id = b.a_id) q;
--> ERROR 42702: column reference "id" is ambiguous
SELECT * FROM (a JOIN b USING (id)) q ORDER BY id;
--> 1|one|1|b1
--> 2|two|1|b2
--> 3|three|9|b3
SELECT q.id, q.x FROM (a FULL JOIN b USING (id)) q ORDER BY id;
--> 1|one
--> 2|two
--> 3|three
SELECT * FROM (a LEFT JOIN b ON a.id = b.a_id) q (i, x, j, k, y) WHERE j IS NULL ORDER BY i;
--> 2|two|NULL|NULL|NULL
--> 3|three|NULL|NULL|NULL
SELECT c.x, q.y FROM a c LEFT JOIN (a JOIN b ON a.id = b.a_id) AS q (i, x, j) ON c.id = q.i ORDER BY 1, 2;
--> one|b1
--> one|b2
--> three|NULL
--> two|NULL
SELECT * FROM (a NATURAL JOIN b) AS n ORDER BY id;
--> 1|one|1|b1
--> 2|two|1|b2
--> 3|three|9|b3
SELECT q FROM (a JOIN b ON a.id = b.a_id) q ORDER BY q;
--> (1,one,1,1,b1)
--> (1,one,2,1,b2)
SELECT row_to_json(q) FROM (a JOIN b ON a.id = b.a_id) q (id, x, b_id) ORDER BY b_id;
--> {"id":1,"x":"one","b_id":1,"a_id":1,"y":"b1"}
--> {"id":1,"x":"one","b_id":2,"a_id":1,"y":"b2"}
SELECT count(*) FROM ((a JOIN b ON a.id = b.a_id) JOIN b c ON c.id = a.id) q;
--> 2
CREATE VIEW v AS SELECT q.aid, q.y FROM (a JOIN b ON a.id = b.a_id) AS q (aid, x, bid);
SELECT * FROM v ORDER BY y;
--> 1|b1
--> 1|b2
ALTER TABLE a RENAME COLUMN x TO xx;
SELECT * FROM v ORDER BY y;
--> 1|b1
--> 1|b2
UPDATE b SET y = q.xx FROM (a JOIN b ON a.id = b.a_id) q (id, xx, bid) WHERE q.bid = b.id RETURNING b.*;
--> 1|1|one
--> 2|1|one
