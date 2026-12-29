CREATE TYPE geo AS (lat float8, lon float8);
CREATE TYPE addr AS (street varchar(5), city text, at geo, n int, tags text[], data jsonb);
CREATE TABLE p (id int primary key, home addr, others addr[], l int[]);
INSERT INTO p (id, home) VALUES (1, ROW('a','b',ROW(1,2),3,ARRAY['x','y'],'{"k":1}')), (2, NULL);
UPDATE p SET home.city = 'Seoul' RETURNING id, home;
--> 1|(a,Seoul,"(1,2)",3,"{x,y}","{""k"": 1}")
--> 2|(,Seoul,,,,)
UPDATE p SET home.at.lat = 37.5, home.at.lon = 127 WHERE id = 1 RETURNING home;
--> (a,Seoul,"(37.5,127)",3,"{x,y}","{""k"": 1}")
UPDATE p SET home.at.lat = 1 WHERE id = 2 RETURNING home;
--> (,Seoul,"(1,)",,,)
UPDATE p SET home.tags = ARRAY['x','y'] WHERE id = 2;
UPDATE p SET home.tags[2] = 'z', home.n = (home).n + 1 RETURNING home;
--> (a,Seoul,"(37.5,127)",4,"{x,z}","{""k"": 1}")
--> (,Seoul,"(1,)",,"{x,z}",)
UPDATE p SET home.data['k'] = '5' WHERE id = 1 RETURNING home;
--> (a,Seoul,"(37.5,127)",4,"{x,z}","{""k"": 5}")
UPDATE p SET others[1].city = 'o', others[2] = ROW('q','r',NULL,1,NULL,NULL) WHERE id = 1 RETURNING others;
--> {"(,o,,,,)","(q,r,,1,,)"}
UPDATE p SET others[2].at.lon = 9 WHERE id = 1 RETURNING others[2], (others[2].at).lon;
--> (q,r,"(,9)",1,,)|9
UPDATE p SET home.nix = 1;
--> ERROR 42703: cannot assign to field "nix" of column "home" because there is no such column in data type addr
UPDATE p SET home.at.nix = 1;
--> ERROR 42703: cannot assign to field "nix" of column "at" because there is no such column in data type geo
UPDATE p SET id.x = 1;
--> ERROR 42804: cannot assign to field "x" of column "id" because its type integer is not a composite type
UPDATE p SET home.city.x = 1;
--> ERROR 42804: cannot assign to field "x" of column "city" because its type text is not a composite type
UPDATE p SET home.n = 'abc';
--> ERROR 22P02: invalid input syntax for type integer: "abc"
UPDATE p SET home.n = true;
--> ERROR 42804: subfield "n" is of type integer but expression is of type boolean
UPDATE p SET home.n = '12' WHERE id = 2 RETURNING home;
--> (,Seoul,"(1,)",12,"{x,z}",)
UPDATE p SET home.street = 'much too long';
--> ERROR 22001: value too long for type character varying(5)
UPDATE p SET home.city = DEFAULT;
--> ERROR 0A000: cannot set a subfield to DEFAULT
UPDATE p SET home.city = 5;
UPDATE p SET home.at = ROW(5,6) WHERE id = 2 RETURNING home;
--> (,5,"(5,6)",12,"{x,z}",)
UPDATE p SET home.at = '(7,8)' WHERE id = 2 RETURNING home;
--> (,5,"(7,8)",12,"{x,z}",)
UPDATE p SET home.at = 5;
--> ERROR 42804: subfield "at" is of type geo but expression is of type integer
UPDATE p SET home.city = NULL, home.n = NULL WHERE id = 2 RETURNING home;
--> (,,"(7,8)",,"{x,z}",)
UPDATE p SET (home.city, home.n) = ('c', 4) WHERE id = 2 RETURNING home;
--> (,c,"(7,8)",4,"{x,z}",)
UPDATE p SET (home.city, home.n) = (SELECT 'd', 5) WHERE id = 2 RETURNING home;
--> (,d,"(7,8)",5,"{x,z}",)
UPDATE p SET home.city = upper((home).city) || id WHERE id = 1 RETURNING home;
--> (a,51,"(37.5,127)",4,"{x,z}","{""k"": 5}")
UPDATE p SET p.id = 5;
--> ERROR 42703: column "p" of relation "p" does not exist
INSERT INTO p (id, home.city, home.n) VALUES (3, 'x', 4), (4, 'y', NULL) RETURNING id, home;
--> 3|(,x,,4,,)
--> 4|(,y,,,,)
INSERT INTO p (id, home.at.lat, home.at.lon, l[1], l[2]) VALUES (5, 1, 2, 10, 20) RETURNING id, home, l;
--> 5|(,,"(1,2)",,,)|{10,20}
INSERT INTO p (id, home.city, home.street) SELECT 6, 'm', 's' RETURNING id, home;
--> 6|(s,m,,,,)
INSERT INTO p (id, home.city, home.street) SELECT id + 10, (home).city, (home).street FROM p WHERE id < 3 ORDER BY id RETURNING id, home;
--> 11|(a,51,,,,)
--> 12|(,d,,,,)
INSERT INTO p (id, home.nix) VALUES (7, 1);
--> ERROR 42703: cannot assign to field "nix" of column "home" because there is no such column in data type addr
INSERT INTO p (id, id.x) VALUES (7, 1);
--> ERROR 42701: column "id" specified more than once
INSERT INTO p (id, home.city) VALUES (7);
--> ERROR 42601: INSERT has more target columns than expressions
INSERT INTO p (id, home.city) VALUES (7, 'a', 'b');
--> ERROR 42601: INSERT has more expressions than target columns
INSERT INTO p (id, home.city) VALUES (7, DEFAULT);
--> ERROR 0A000: cannot set a subfield to DEFAULT
INSERT INTO p (id, home.n) VALUES (7, true);
--> ERROR 42804: subfield "n" is of type integer but expression is of type boolean
INSERT INTO p (id, home.city) VALUES (1, 'new') ON CONFLICT (id) DO UPDATE SET home.city = (excluded.home).city RETURNING id, home;
--> 1|(a,new,"(37.5,127)",4,"{x,z}","{""k"": 5}")
INSERT INTO p (id, others[1].city) VALUES (8, 'k') RETURNING others;
--> {"(,k,,,,)"}
MERGE INTO p USING (VALUES (1, 'mm'), (20, 'nn')) AS s (id, c) ON p.id = s.id WHEN MATCHED THEN UPDATE SET home.city = s.c WHEN NOT MATCHED THEN INSERT (id, home.city) VALUES (s.id, s.c);
SELECT id, (home).city FROM p ORDER BY id;
--> 1|mm
--> 2|d
--> 3|x
--> 4|y
--> 5|NULL
--> 6|m
--> 8|NULL
--> 11|51
--> 12|d
--> 20|nn
