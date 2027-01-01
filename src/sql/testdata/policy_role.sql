CREATE ROLE nick;
CREATE ROLE ann;
CREATE ROLE bob;
CREATE ROLE crew;
CREATE ROLE seer BYPASSRLS;
GRANT crew TO bob;
CREATE TABLE t (id int PRIMARY KEY, who text, n int);
INSERT INTO t VALUES (1, 'ann', 10), (2, 'bob', 20), (3, 'crew', 30), (4, 'all', 40);
GRANT ALL ON t TO ann, bob, crew, seer, nick;
ALTER TABLE t ENABLE ROW LEVEL SECURITY;
CREATE POLICY pa ON t TO ann USING (who = 'ann');
CREATE POLICY pg ON t FOR SELECT TO crew USING (who = 'crew');
CREATE POLICY pall ON t FOR SELECT USING (who = 'all');
CREATE POLICY pcur ON t FOR UPDATE TO bob, ann USING (n >= 20) WITH CHECK (n < 100);
SET ROLE ann;
SELECT * FROM t ORDER BY id;
--> 1|ann|10
--> 4|all|40
UPDATE t SET n = n + 1 RETURNING *;
--> 1|ann|11
--> 4|all|41
UPDATE t SET n = 500 WHERE id = 1;
INSERT INTO t VALUES (5, 'ann', 5);
INSERT INTO t VALUES (6, 'bob', 5);
--> ERROR 42501: new row violates row-level security policy for table "t"
DELETE FROM t WHERE id >= 4 RETURNING id;
--> 5
SET ROLE bob;
SELECT * FROM t ORDER BY id;
--> 3|crew|30
--> 4|all|41
UPDATE t SET n = n + 1 RETURNING *;
--> 3|crew|31
--> 4|all|42
UPDATE t SET n = n + 1;
INSERT INTO t VALUES (7, 'bob', 5);
--> ERROR 42501: new row violates row-level security policy for table "t"
DELETE FROM t RETURNING id;
SET ROLE crew;
SELECT * FROM t ORDER BY id;
--> 3|crew|32
--> 4|all|43
UPDATE t SET n = 0 RETURNING id;
SET ROLE seer;
SELECT * FROM t ORDER BY id;
--> 1|ann|500
--> 2|bob|20
--> 3|crew|32
--> 4|all|43
SET ROLE nick;
SELECT * FROM t ORDER BY id;
--> 4|all|43
SET row_security = off;
SELECT * FROM t ORDER BY id;
--> ERROR 42501: query would be affected by row-level security policy for table "t"
INSERT INTO t VALUES (9, 'x', 1);
--> ERROR 42501: query would be affected by row-level security policy for table "t"
RESET ROLE;
SELECT count(*) FROM t;
--> 4
SET ROLE seer;
SELECT count(*) FROM t;
--> 4
RESET ROLE;
SET row_security = on;
SELECT polname, polcmd, polpermissive, polroles::regrole[] FROM pg_policy ORDER BY polname;
--> pa|*|t|{ann}
--> pall|r|t|{-}
--> pcur|w|t|{bob,ann}
--> pg|r|t|{crew}
SELECT schemaname, tablename, policyname, permissive, roles, cmd FROM pg_policies ORDER BY policyname;
--> public|t|pa|PERMISSIVE|{ann}|ALL
--> public|t|pall|PERMISSIVE|{public}|SELECT
--> public|t|pcur|PERMISSIVE|{ann,bob}|UPDATE
--> public|t|pg|PERMISSIVE|{crew}|SELECT
CREATE POLICY p1 ON t TO nobody USING (true);
--> ERROR 42704: role "nobody" does not exist
CREATE POLICY p1 ON t TO ann, PUBLIC, bob USING (true);
--> WARNING: ignoring specified roles other than PUBLIC
SELECT roles FROM pg_policies WHERE policyname = 'p1';
--> {public}
CREATE POLICY p1 ON t USING (true);
--> ERROR 42710: policy "p1" for table "t" already exists
CREATE POLICY p2 ON t TO CURRENT_USER USING (true);
CREATE POLICY p3 ON t FOR INSERT USING (true);
--> ERROR 42601: only WITH CHECK expression allowed for INSERT
CREATE POLICY p3 ON t FOR SELECT WITH CHECK (true);
--> ERROR 42601: WITH CHECK cannot be applied to SELECT or DELETE
CREATE POLICY p3 ON t FOR DELETE WITH CHECK (true);
--> ERROR 42601: WITH CHECK cannot be applied to SELECT or DELETE
CREATE POLICY p3 ON nix USING (true);
--> ERROR 42P01: relation "nix" does not exist
CREATE POLICY p3 ON t USING (nix);
--> ERROR 42703: column "nix" does not exist
CREATE POLICY p3 ON t USING (id);
--> ERROR 42804: argument of POLICY must be type boolean, not type integer
ALTER POLICY nix ON t TO ann;
--> ERROR 42704: policy "nix" for table "t" does not exist
ALTER POLICY p1 ON nix TO ann;
--> ERROR 42P01: relation "nix" does not exist
ALTER POLICY p1 ON t TO bob;
ALTER POLICY p1 ON t USING (id = 1);
ALTER POLICY p1 ON t WITH CHECK (id = 2);
ALTER POLICY p1 ON t TO PUBLIC;
SELECT roles, cmd FROM pg_policies WHERE policyname = 'p1';
--> {public}|ALL
ALTER POLICY p1 ON t RENAME TO pa;
--> ERROR 42710: policy "pa" for table "t" already exists
ALTER POLICY p1 ON t RENAME TO px;
ALTER POLICY p1 ON t RENAME TO py;
--> ERROR 42704: policy "p1" for table "t" does not exist
COMMENT ON POLICY px ON t IS 'hello';
ALTER POLICY px ON t RENAME TO pz;
SELECT polname, obj_description(oid, 'pg_policy') FROM pg_policy WHERE polname LIKE 'p_' ORDER BY polname;
--> p2|NULL
--> pa|NULL
--> pg|NULL
--> pz|hello
CREATE POLICY ins ON t FOR INSERT WITH CHECK (true);
ALTER POLICY ins ON t USING (true);
--> ERROR 42601: only WITH CHECK expression allowed for INSERT
CREATE POLICY sel ON t FOR SELECT USING (true);
ALTER POLICY sel ON t WITH CHECK (true);
--> ERROR 42601: only USING expression allowed for SELECT, DELETE
ALTER POLICY sel ON t USING (nix);
--> ERROR 42703: column "nix" does not exist
SET ROLE ann;
ALTER POLICY sel ON t USING (true);
--> ERROR 42501: must be owner of table t
DROP POLICY sel ON t;
--> ERROR 42501: must be owner of relation t
RESET ROLE;
DROP ROLE ann;
--> ERROR 2BP01: role "ann" cannot be dropped because some objects depend on it
ALTER ROLE crew RENAME TO team;
SELECT policyname, roles FROM pg_policies WHERE policyname IN ('pg', 'pcur') ORDER BY 1;
--> pcur|{ann,bob}
--> pg|{team}
REVOKE ALL ON t FROM ann, bob;
DROP ROLE ann;
--> ERROR 2BP01: role "ann" cannot be dropped because some objects depend on it
DROP OWNED BY ann;
SELECT policyname, roles FROM pg_policies WHERE policyname IN ('pg', 'pcur', 'pa') ORDER BY 1;
--> pcur|{bob}
--> pg|{team}
DROP ROLE ann;
DROP TABLE t;
DROP ROLE nick, bob, seer, team;
CREATE ROLE eve;
CREATE ROLE fay;
CREATE TABLE t (id int PRIMARY KEY, who text, n int);
INSERT INTO t VALUES (1, 'eve', 10), (2, 'fay', 20), (3, 'x', 30);
ALTER TABLE t OWNER TO eve;
ALTER TABLE t ENABLE ROW LEVEL SECURITY;
ALTER TABLE t FORCE ROW LEVEL SECURITY;
CREATE POLICY pe ON t TO eve USING (who = 'eve');
CREATE POLICY pf ON t TO fay USING (who = 'fay');
CREATE POLICY pu ON t FOR SELECT USING (n > 25 AND current_user = 'fay');
SET ROLE eve;
CREATE VIEW ve AS SELECT id, who, n FROM t;
--> ERROR 42501: permission denied for schema public
CREATE FUNCTION fe() RETURNS bigint LANGUAGE sql SECURITY DEFINER AS 'SELECT count(*) FROM t';
--> ERROR 42501: permission denied for schema public
CREATE FUNCTION fi() RETURNS bigint LANGUAGE sql AS 'SELECT count(*) FROM t';
--> ERROR 42501: permission denied for schema public
SELECT id FROM t ORDER BY id;
--> 1
SELECT id FROM ve ORDER BY id;
--> ERROR 42P01: relation "ve" does not exist
GRANT ALL ON t, ve TO fay;
--> ERROR 42P01: relation "ve" does not exist
SET ROLE fay;
SELECT id FROM t ORDER BY id;
--> ERROR 42501: permission denied for table t
SELECT id FROM ve ORDER BY id;
--> ERROR 42P01: relation "ve" does not exist
SELECT fe(), fi();
--> ERROR 42883: function fe() does not exist
INSERT INTO ve VALUES (4, 'fay', 1);
--> ERROR 42P01: relation "ve" does not exist
INSERT INTO ve VALUES (4, 'eve', 1);
--> ERROR 42P01: relation "ve" does not exist
INSERT INTO t VALUES (5, 'eve', 1);
--> ERROR 42501: permission denied for table t
INSERT INTO t VALUES (5, 'fay', 1);
--> ERROR 42501: permission denied for table t
UPDATE ve SET n = n + 1 RETURNING id;
--> ERROR 42P01: relation "ve" does not exist
UPDATE t SET n = n + 1 RETURNING id;
--> ERROR 42501: permission denied for table t
DELETE FROM ve RETURNING id;
--> ERROR 42P01: relation "ve" does not exist
INSERT INTO t VALUES (5, 'fay', 2) ON CONFLICT (id) DO UPDATE SET n = 7 RETURNING id, n;
--> ERROR 42501: permission denied for table t
INSERT INTO t VALUES (1, 'fay', 2) ON CONFLICT (id) DO UPDATE SET n = 7 RETURNING id, n;
--> ERROR 42501: permission denied for table t
MERGE INTO t USING (VALUES (2), (3)) v(i) ON t.id = v.i WHEN MATCHED THEN UPDATE SET n = 99 WHEN NOT MATCHED THEN INSERT VALUES (v.i + 10, 'fay', 0);
--> ERROR 42501: permission denied for table t
SELECT * FROM t ORDER BY id;
--> ERROR 42501: permission denied for table t
SET row_security = off;
SELECT * FROM ve;
--> ERROR 42P01: relation "ve" does not exist
SELECT fi();
--> ERROR 42883: function fi() does not exist
RESET row_security;
RESET ROLE;
DROP TABLE t CASCADE;
DROP OWNED BY eve, fay;
DROP ROLE eve, fay;
-- ON CONFLICT with a target looks for the row that is there, so the new row has to be one that the
-- role can read.
CREATE ROLE gil;
CREATE TABLE t (id INT PRIMARY KEY, a INT);
INSERT INTO t VALUES (1, 1), (2, 2);
ALTER TABLE t ENABLE ROW LEVEL SECURITY;
CREATE POLICY p ON t FOR INSERT TO gil WITH CHECK (a < 50);
CREATE POLICY q ON t FOR SELECT TO gil USING (a < 5);
CREATE POLICY r ON t FOR UPDATE TO gil USING (a < 10) WITH CHECK (a < 30);
GRANT ALL ON t TO gil;
CREATE VIEW v WITH (security_invoker) AS SELECT * FROM t;
GRANT ALL ON v TO gil;
SET ROLE gil;
INSERT INTO t VALUES (3, 9);
INSERT INTO t VALUES (4, 9) ON CONFLICT DO NOTHING;
INSERT INTO t VALUES (5, 9) ON CONFLICT (id) DO NOTHING;
--> ERROR 42501: new row violates row-level security policy for table "t"
INSERT INTO t VALUES (5, 9) ON CONFLICT ON CONSTRAINT t_pkey DO NOTHING;
--> ERROR 42501: new row violates row-level security policy for table "t"
INSERT INTO t VALUES (1, 9) ON CONFLICT (id) DO NOTHING;
--> ERROR 42501: new row violates row-level security policy for table "t"
INSERT INTO v VALUES (5, 9) ON CONFLICT (id) DO NOTHING;
--> ERROR 42501: new row violates row-level security policy for table "t"
INSERT INTO t VALUES (6, 9) ON CONFLICT (id) DO UPDATE SET a = 3;
--> ERROR 42501: new row violates row-level security policy for table "t"
INSERT INTO t VALUES (1, 3) ON CONFLICT (id) DO UPDATE SET a = 9;
--> ERROR 42501: new row violates row-level security policy for table "t"
INSERT INTO t VALUES (3, 3) ON CONFLICT (id) DO UPDATE SET a = 1;
--> ERROR 42501: new row violates row-level security policy (USING expression) for table "t"
INSERT INTO t VALUES (7, 4) ON CONFLICT (id) DO UPDATE SET a = 1;
INSERT INTO t VALUES (8, 4) ON CONFLICT (id) DO NOTHING;
INSERT INTO t SELECT 9, 9 WHERE false ON CONFLICT (id) DO NOTHING;
RESET ROLE;
ALTER TABLE t DISABLE ROW LEVEL SECURITY;
SELECT * FROM t ORDER BY id;
--> 1|1
--> 2|2
--> 3|9
--> 4|9
--> 7|4
--> 8|4
DROP TABLE t CASCADE;
--> NOTICE: drop cascades to view v
DROP OWNED BY gil;
DROP ROLE gil;
