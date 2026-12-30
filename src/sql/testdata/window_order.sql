CREATE TABLE scores (id INTEGER PRIMARY KEY, team TEXT, points INTEGER, note TEXT);
INSERT INTO scores VALUES (1, 'red', 30, 'a'), (2, 'blue', 10, NULL), (3, 'red', 20, NULL), (4, 'blue', 40, 'd'), (5, 'green', 5, NULL), (6, 'blue', 25, 'f');
SELECT id, rank() OVER (ORDER BY points DESC) FROM scores;
--> 4|1
--> 1|2
--> 6|3
--> 3|4
--> 2|5
--> 5|6
SELECT id, row_number() OVER (PARTITION BY team ORDER BY points), sum(points) OVER (PARTITION BY team ORDER BY points) FROM scores;
--> 2|1|10
--> 6|2|35
--> 4|3|75
--> 5|1|5
--> 3|1|20
--> 1|2|50
SELECT team, points, points - lag(points) OVER w AS more, count(*) OVER w FROM scores WINDOW w AS (PARTITION BY team ORDER BY points);
--> blue|10|NULL|1
--> blue|25|15|2
--> blue|40|15|3
--> green|5|NULL|1
--> red|20|NULL|1
--> red|30|10|2
SELECT id, row_number() OVER (ORDER BY points) FROM scores LIMIT 2;
--> 5|1
--> 2|2
SELECT * FROM (SELECT id, row_number() OVER (PARTITION BY team ORDER BY points DESC) AS place FROM scores) q WHERE place = 1;
--> 4|1
--> 5|1
--> 1|1
SELECT id, note, first_value(note) OVER (ORDER BY points), last_value(note) OVER (ORDER BY points) FROM scores;
--> 5|NULL|NULL|NULL
--> 2|NULL|NULL|NULL
--> 3|NULL|NULL|NULL
--> 6|f|NULL|f
--> 1|a|NULL|a
--> 4|d|NULL|d
SELECT id, nth_value(points, 2) OVER (ORDER BY points ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM scores;
--> 5|10
--> 2|10
--> 3|20
--> 6|25
--> 1|30
--> 4|40
SELECT id, max(note) OVER (ORDER BY points DESC), string_agg(note, '-') OVER (ORDER BY points DESC) FROM scores;
--> 4|d|d
--> 1|d|d-a
--> 6|f|d-a-f
--> 3|f|d-a-f
--> 2|f|d-a-f
--> 5|f|d-a-f
SELECT id, lead(id, points / 10, -1) OVER (ORDER BY id) FROM scores;
--> 1|4
--> 2|3
--> 3|5
--> 4|-1
--> 5|5
--> 6|-1
SELECT id, ntile(2) OVER (ORDER BY points), percent_rank() OVER (ORDER BY points), dense_rank() OVER (ORDER BY points) FROM scores;
--> 5|1|0|1
--> 2|1|0.2|2
--> 3|1|0.4|3
--> 6|2|0.6|4
--> 1|2|0.8|5
--> 4|2|1|6
SELECT team, sum(points), rank() OVER (ORDER BY sum(points) DESC) FROM scores GROUP BY team;
--> blue|75|1
--> red|50|2
--> green|5|3
SELECT id, count(*) OVER () FROM scores WHERE points > 100;
SELECT id, upper(team), row_number() OVER (ORDER BY upper(team), length(note), id) FROM scores;
--> 4|BLUE|1
--> 6|BLUE|2
--> 2|BLUE|3
--> 5|GREEN|4
--> 1|RED|5
--> 3|RED|6
SELECT id, row_number() OVER (ORDER BY points) FROM scores ORDER BY id DESC;
--> 6|4
--> 5|1
--> 4|6
--> 3|3
--> 2|2
--> 1|5
DROP TABLE scores;
