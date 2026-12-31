CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
CREATE TABLE people (id int PRIMARY KEY, name text UNIQUE, team int, friend int, feels mood, born date, score numeric);
CREATE TABLE notes (id int PRIMARY KEY, person int, author text, kind int NOT NULL, feels mood, day date, weight numeric, code char(6));
INSERT INTO people SELECT g, 'p' || g, g % 100, nullif(g % 7, 0), (ARRAY['sad', 'ok', 'happy'])[1 + g % 3]::mood, date '2020-01-01' + g, g + 0.5 FROM generate_series(1, 400) g;
INSERT INTO notes SELECT g, CASE WHEN g % 50 > 0 THEN 1 + g % 390 END, 'p' || (g % 500), g % 20, (ARRAY['sad', 'ok', 'happy'])[1 + g % 3]::mood, date '2020-01-01' + g % 600, g % 40 + 0.50, 'c' || g % 90 FROM generate_series(1, 4000) g;
CREATE INDEX notes_person ON notes (person);
CREATE INDEX notes_author ON notes (author, kind);
CREATE INDEX notes_kind ON notes (kind);
CREATE INDEX notes_feels ON notes (feels);
CREATE INDEX notes_day ON notes (day);
CREATE INDEX notes_weight ON notes (weight);
CREATE INDEX notes_code ON notes (code);
CREATE INDEX people_team ON people (team);
ANALYZE;
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people WHERE team = 95 AND id NOT IN (SELECT person FROM notes) ORDER BY id;
SELECT id FROM people WHERE team = 95 AND id NOT IN (SELECT person FROM notes WHERE person IS NOT NULL) ORDER BY id;
--> 395
SELECT id FROM people WHERE team = 95 AND id NOT IN (SELECT person FROM notes WHERE kind = 3) ORDER BY id;
--> 95
--> 195
--> 295
--> 395
SELECT id, id IN (SELECT person FROM notes) FROM people WHERE id > 385 ORDER BY id;
--> 386|t
--> 387|t
--> 388|t
--> 389|t
--> 390|t
--> 391|NULL
--> 392|NULL
--> 393|NULL
--> 394|NULL
--> 395|NULL
--> 396|NULL
--> 397|NULL
--> 398|NULL
--> 399|NULL
--> 400|NULL
SELECT id, id IN (SELECT person FROM notes WHERE weight > 3 AND person > 0) FROM people WHERE id > 385 ORDER BY id;
--> 386|t
--> 387|t
--> 388|t
--> 389|t
--> 390|t
--> 391|f
--> 392|f
--> 393|f
--> 394|f
--> 395|f
--> 396|f
--> 397|f
--> 398|f
--> 399|f
--> 400|f
SELECT id, id IN (SELECT person FROM notes WHERE weight > 100) FROM people WHERE id < 4 ORDER BY id;
--> 1|f
--> 2|f
--> 3|f
SELECT id, id NOT IN (SELECT kind FROM notes WHERE weight > 3) FROM people WHERE id BETWEEN 17 AND 23 ORDER BY id;
--> 17|f
--> 18|f
--> 19|f
--> 20|t
--> 21|t
--> 22|t
--> 23|t
SELECT id, friend, friend IN (SELECT person FROM notes) FROM people WHERE id < 9 ORDER BY id;
--> 1|1|t
--> 2|2|t
--> 3|3|t
--> 4|4|t
--> 5|5|t
--> 6|6|t
--> 7|NULL|NULL
--> 8|1|t
SELECT id, friend, friend IN (SELECT person FROM notes WHERE weight > 100) FROM people WHERE id < 9 ORDER BY id;
--> 1|1|f
--> 2|2|f
--> 3|3|f
--> 4|4|f
--> 5|5|f
--> 6|6|f
--> 7|NULL|f
--> 8|1|f
SELECT id, friend, friend NOT IN (SELECT kind FROM notes WHERE weight > 38) FROM people WHERE id < 9 ORDER BY id;
--> 1|1|t
--> 2|2|t
--> 3|3|t
--> 4|4|t
--> 5|5|t
--> 6|6|t
--> 7|NULL|NULL
--> 8|1|t
SELECT NULL::int IN (SELECT person FROM notes), NULL::int IN (SELECT person FROM notes WHERE id < 0);
--> NULL|f
SELECT '17' IN (SELECT person FROM notes), '1700' IN (SELECT person FROM notes WHERE person > 0);
--> t|f
SELECT 'x' IN (SELECT person FROM notes);
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT 'ok' IN (SELECT feels FROM notes), 'happy' NOT IN (SELECT feels FROM notes WHERE id % 3 = 0);
--> t|t
SELECT 'wild' IN (SELECT feels FROM notes);
--> ERROR 22P02: invalid input value for enum mood: "wild"
SELECT 3 IN (SELECT person FROM notes), 3.0 IN (SELECT person FROM notes), 3.5 IN (SELECT person FROM notes WHERE person > 0);
--> t|t|f
SELECT id, score IN (SELECT weight FROM notes), score::float8 IN (SELECT weight FROM notes), id IN (SELECT weight FROM notes) FROM people WHERE id > 36 AND id < 43 ORDER BY id;
--> 37|t|t|f
--> 38|t|t|f
--> 39|t|t|f
--> 40|f|f|f
--> 41|f|f|f
--> 42|f|f|f
SELECT id, id + 0.5 IN (SELECT weight FROM notes) FROM people WHERE id > 36 AND id < 43 ORDER BY id;
--> 37|t
--> 38|t
--> 39|t
--> 40|f
--> 41|f
--> 42|f
SELECT id, born IN (SELECT day FROM notes WHERE kind = 4), born::timestamp IN (SELECT day FROM notes WHERE kind = 4), born + interval '1 hour' IN (SELECT day FROM notes WHERE kind = 4) FROM people WHERE id IN (1, 4, 5, 24, 25) ORDER BY id;
--> 1|f|f|f
--> 4|t|t|f
--> 5|f|f|f
--> 24|t|t|f
--> 25|f|f|f
SELECT id, name IN (SELECT author FROM notes WHERE kind = 7), feels IN (SELECT feels FROM notes WHERE kind = 7 AND id < 20) FROM people WHERE id < 10 ORDER BY id;
--> 1|f|t
--> 2|f|f
--> 3|f|f
--> 4|f|t
--> 5|f|f
--> 6|f|f
--> 7|t|t
--> 8|f|f
--> 9|f|f
SELECT 'c7' IN (SELECT code FROM notes), 'c7    ' IN (SELECT code FROM notes), 'c7'::text IN (SELECT code FROM notes), 'c7  '::text IN (SELECT code FROM notes);
--> t|t|t|f
SELECT id FROM people WHERE team = 7 AND id IN (SELECT id FROM notes WHERE id % 2 = 1) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people notes WHERE team = 7 AND id IN (SELECT person FROM notes WHERE notes.kind = 7) ORDER BY id;
SELECT id FROM people n WHERE team = 7 AND id IN (SELECT person FROM notes n WHERE n.id > 3000) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people WHERE team = 7 AND id IN (SELECT team + 100 FROM notes) ORDER BY id;
--> 107
SELECT id FROM people WHERE team = 7 AND id IN (SELECT team FROM notes) ORDER BY id;
--> 7
SELECT id FROM people p WHERE team < 9 AND id IN (SELECT person FROM notes n WHERE n.feels = p.feels) ORDER BY id;
SELECT id FROM people p WHERE team < 9 AND id NOT IN (SELECT person FROM notes n WHERE n.feels = p.feels AND n.kind = p.team) ORDER BY id;
--> 1
--> 2
--> 3
--> 4
--> 5
--> 6
--> 7
--> 8
--> 101
--> 102
--> 103
--> 104
--> 105
--> 106
--> 107
--> 108
--> 201
--> 202
--> 203
--> 204
--> 205
--> 206
--> 207
--> 208
--> 301
--> 302
--> 303
--> 304
--> 305
--> 306
--> 307
--> 308
SELECT id, id IN (SELECT person FROM notes n WHERE n.kind = p.friend) FROM people p WHERE id < 16 ORDER BY id;
--> 1|f
--> 2|f
--> 3|f
--> 4|f
--> 5|f
--> 6|f
--> 7|f
--> 8|f
--> 9|f
--> 10|f
--> 11|f
--> 12|f
--> 13|f
--> 14|f
--> 15|f
SELECT id FROM people WHERE team = 7 AND id IN (SELECT DISTINCT person FROM notes WHERE kind > 4 ORDER BY person) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes WHERE kind > 4 ORDER BY person LIMIT 40) ORDER BY id;
--> 7
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes GROUP BY person HAVING count(*) > 10) ORDER BY id;
--> 7
SELECT id FROM people WHERE team = 7 AND id IN (SELECT n.person FROM notes n JOIN people f ON f.name = n.author WHERE f.team = 8) ORDER BY id;
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes UNION SELECT 307) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people WHERE team = 7 AND id IN (WITH w AS (SELECT * FROM notes) SELECT person FROM w WHERE kind = 7) ORDER BY id;
WITH notes AS (SELECT 107 AS person) SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes) ORDER BY id;
--> 107
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes WHERE author IN (SELECT name FROM people WHERE team = 14)) ORDER BY id;
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes n WHERE kind > (SELECT avg(kind) FROM notes o WHERE o.person = n.person)) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people WHERE team = 7 AND (id, friend) IN (SELECT person, kind FROM notes) ORDER BY id;
--> 307
SELECT id FROM people WHERE team = 7 AND (id, friend) NOT IN (SELECT person, kind FROM notes) ORDER BY id;
--> 107
--> 207
SELECT id FROM people WHERE team = 7 AND id IN (SELECT person FROM notes WHERE 1 / (id - 4001) < 5) ORDER BY id;
--> 7
--> 107
--> 207
--> 307
SELECT id FROM people WHERE team = 7 AND id IN (SELECT nothing FROM notes) ORDER BY id;
--> ERROR 42703: column "nothing" does not exist
SELECT id FROM people WHERE id IN (SELECT person FROM notes WHERE kind = 6) ORDER BY id LIMIT 5;
--> 7
--> 17
--> 27
--> 37
--> 47
SELECT id FROM people WHERE id NOT IN (SELECT person FROM notes WHERE kind = 6 AND person > 0) ORDER BY id DESC LIMIT 5;
--> 400
--> 399
--> 398
--> 397
--> 396
SELECT id FROM people WHERE id IN (SELECT person FROM notes WHERE kind = 6 AND person > 380) ORDER BY id LIMIT 5;
--> 387
SELECT count(*), sum(id) FROM people WHERE id IN (SELECT person FROM notes WHERE kind = 6);
--> 39|7683
SELECT count(*), sum(id) FROM notes WHERE author IN (SELECT name FROM people WHERE team > 50);
--> 1568|3096800
SELECT count(*), sum(id) FROM notes WHERE author NOT IN (SELECT name FROM people WHERE team > 50);
--> 2432|4905200
SELECT count(*) FILTER (WHERE friend IN (SELECT person FROM notes)), count(*) FILTER (WHERE id NOT IN (SELECT person FROM notes)) FROM people;
--> 343|0
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p77') ORDER BY id;
--> 76
--> 466
--> 856
--> 1246
--> 1636
--> 2026
--> 2416
--> 2806
--> 3196
--> 3586
--> 3976
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE n.person = p.id AND p.name = 'p77' AND p.team = 77) AND kind < 12 ORDER BY id;
--> 466
--> 1246
--> 2026
--> 2806
--> 3586
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = n.author AND p.team = 77) ORDER BY id;
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.team = 77 AND p.friend < n.kind) ORDER BY id;
--> 176
--> 276
--> 376
--> 566
--> 666
--> 956
--> 1056
--> 1156
--> 1346
--> 1446
--> 1736
--> 1836
--> 1936
--> 2126
--> 2226
--> 2516
--> 2616
--> 2716
--> 2906
--> 3006
--> 3296
--> 3396
--> 3496
--> 3686
--> 3786
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id + 1 = n.person AND p.team = 77) ORDER BY id LIMIT 7;
--> 77
--> 177
--> 277
--> 377
--> 467
--> 567
--> 667
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person + 1 AND p.team = 77) ORDER BY id LIMIT 7;
--> 75
--> 175
--> 275
--> 375
--> 465
--> 565
--> 665
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p JOIN people f ON f.id = p.friend WHERE p.id = n.person AND f.name = 'p3' AND p.team = 10) ORDER BY id;
--> 9
--> 399
--> 789
--> 1179
--> 1569
--> 1959
--> 2349
--> 2739
--> 3129
--> 3519
--> 3909
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.friend = n.person AND p.team = 10) ORDER BY id LIMIT 7;
--> 1
--> 2
--> 4
--> 391
--> 392
--> 394
--> 781
SELECT count(*) FROM notes n WHERE NOT EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p77');
--> 3989
SELECT count(*) FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person);
--> 3920
SELECT count(*) FROM notes n WHERE EXISTS (SELECT count(*) FROM people p WHERE p.id = n.person AND p.name = 'p77');
--> 4000
SELECT count(*) FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p77' LIMIT 0);
--> 0
SELECT count(*) FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p77' OFFSET 1);
--> 0
SELECT id FROM notes n WHERE EXISTS (SELECT max(id) FROM people p WHERE p.id = n.person AND p.name = 'p77' GROUP BY team) ORDER BY id LIMIT 3;
--> 76
--> 466
--> 856
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.name = n.author AND p.team = 77) AND n.kind = 17 ORDER BY id;
--> 77
--> 177
--> 277
--> 377
--> 577
--> 677
--> 777
--> 877
--> 1077
--> 1177
--> 1277
--> 1377
--> 1577
--> 1677
--> 1777
--> 1877
--> 2077
--> 2177
--> 2277
--> 2377
--> 2577
--> 2677
--> 2777
--> 2877
--> 3077
--> 3177
--> 3277
--> 3377
--> 3577
--> 3677
--> 3777
--> 3877
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.team = 77) AND EXISTS (SELECT 1 FROM people p WHERE p.name = n.author AND p.team = 87) ORDER BY id;
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.team = 77) OR id = 5 ORDER BY id LIMIT 5;
--> 5
--> 76
--> 176
--> 276
--> 376
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND EXISTS (SELECT 1 FROM people f WHERE f.id = p.friend AND f.name = 'p4') AND p.team = 11) ORDER BY id;
--> 10
--> 790
--> 1180
--> 1570
--> 1960
--> 2740
--> 3130
--> 3520
--> 3910
SELECT p.id, n.id FROM people p LEFT JOIN notes n ON n.person = p.id AND EXISTS (SELECT 1 FROM people f WHERE f.name = n.author AND f.team = p.team) WHERE p.team = 77 ORDER BY 1, 2;
--> 77|NULL
--> 177|NULL
--> 277|NULL
--> 377|NULL
SELECT id FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p77') ORDER BY id DESC LIMIT 2;
--> 3976
--> 3586
UPDATE notes SET kind = -1 WHERE person IN (SELECT id FROM people WHERE name = 'p77') RETURNING id;
--> 76
--> 466
--> 856
--> 1246
--> 1636
--> 2026
--> 2416
--> 2806
--> 3196
--> 3586
--> 3976
UPDATE notes n SET kind = -2 WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p78') RETURNING id;
--> 77
--> 467
--> 857
--> 1247
--> 1637
--> 2027
--> 2417
--> 2807
--> 3197
--> 3587
--> 3977
DELETE FROM people WHERE team = 7 AND id IN (SELECT person FROM notes WHERE kind = 6) RETURNING id;
--> 7
--> 107
--> 207
--> 307
DELETE FROM notes n WHERE EXISTS (SELECT 1 FROM people p WHERE p.id = n.person AND p.name = 'p79') RETURNING id;
--> 78
--> 468
--> 858
--> 1248
--> 1638
--> 2028
--> 2418
--> 2808
--> 3198
--> 3588
--> 3978
INSERT INTO people SELECT 1000 + id, 'q' || id FROM notes WHERE id < 200 AND person NOT IN (SELECT id FROM people) RETURNING id;
--> 1006
--> 1106
CREATE VIEW seen AS SELECT person AS id, id AS person FROM notes;
SELECT id FROM people WHERE team = 8 AND id IN (SELECT id FROM seen) ORDER BY id;
--> 8
--> 108
--> 208
--> 308
SELECT id FROM people WHERE team = 95 AND id NOT IN (SELECT id FROM seen) ORDER BY id;
SELECT id FROM people WHERE team = 8 AND id IN (SELECT person FROM seen WHERE person > 200) ORDER BY id;
--> 208
--> 308
DROP INDEX notes_person;
CREATE INDEX notes_some ON notes (person) WHERE kind = 6;
SELECT id FROM people WHERE team = 8 AND id IN (SELECT person FROM notes WHERE kind = 6) ORDER BY id;
SELECT id FROM people WHERE team = 8 AND id IN (SELECT person FROM notes) ORDER BY id;
--> 8
--> 108
--> 208
--> 308
