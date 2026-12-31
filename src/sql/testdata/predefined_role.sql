SELECT rolname, rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin, rolreplication, rolconnlimit, rolbypassrls, oid FROM pg_roles WHERE rolname LIKE 'pg\_%' ORDER BY rolname;
--> pg_checkpoint|f|t|f|f|f|f|-1|f|4544
--> pg_create_subscription|f|t|f|f|f|f|-1|f|6304
--> pg_database_owner|f|t|f|f|f|f|-1|f|6171
--> pg_execute_server_program|f|t|f|f|f|f|-1|f|4571
--> pg_monitor|f|t|f|f|f|f|-1|f|3373
--> pg_read_all_data|f|t|f|f|f|f|-1|f|6181
--> pg_read_all_settings|f|t|f|f|f|f|-1|f|3374
--> pg_read_all_stats|f|t|f|f|f|f|-1|f|3375
--> pg_read_server_files|f|t|f|f|f|f|-1|f|4569
--> pg_signal_backend|f|t|f|f|f|f|-1|f|4200
--> pg_stat_scan_tables|f|t|f|f|f|f|-1|f|3377
--> pg_use_reserved_connections|f|t|f|f|f|f|-1|f|4550
--> pg_write_all_data|f|t|f|f|f|f|-1|f|6182
--> pg_write_server_files|f|t|f|f|f|f|-1|f|4570
SELECT r.rolname, m.rolname, a.admin_option, a.inherit_option, a.set_option FROM pg_auth_members a JOIN pg_roles r ON r.oid = a.roleid JOIN pg_roles m ON m.oid = a.member ORDER BY 1, 2;
--> pg_read_all_settings|pg_monitor|f|t|t
--> pg_read_all_stats|pg_monitor|f|t|t
--> pg_stat_scan_tables|pg_monitor|f|t|t
CREATE ROLE ann;
CREATE ROLE bob;
CREATE ROLE eve;
CREATE SCHEMA app;
CREATE TABLE app.t (id int PRIMARY KEY, v text);
CREATE TABLE u (id int);
CREATE VIEW app.w AS SELECT * FROM app.t;
CREATE SEQUENCE app.s;
INSERT INTO app.t VALUES (1, 'x');
GRANT pg_read_all_data TO ann;
GRANT pg_write_all_data TO bob;
GRANT pg_monitor TO eve;
SELECT has_table_privilege('ann', 'app.t', 'select'), has_table_privilege('ann', 'app.t', 'insert'), has_table_privilege('ann', 'app.t', 'select with grant option'), has_schema_privilege('ann', 'app', 'usage'), has_schema_privilege('ann', 'app', 'create'), has_sequence_privilege('ann', 'app.s', 'select'), has_sequence_privilege('ann', 'app.s', 'usage');
--> t|f|f|t|f|t|f
SELECT has_table_privilege('bob', 'app.t', 'select'), has_table_privilege('bob', 'app.t', 'insert'), has_table_privilege('bob', 'app.t', 'update'), has_table_privilege('bob', 'app.t', 'delete'), has_table_privilege('bob', 'app.t', 'truncate'), has_schema_privilege('bob', 'app', 'usage'), has_sequence_privilege('bob', 'app.s', 'update'), has_sequence_privilege('bob', 'app.s', 'usage');
--> f|t|t|t|f|t|t|f
SELECT has_column_privilege('ann', 'app.t', 'v', 'select'), has_any_column_privilege('bob', 'app.t', 'insert'), has_column_privilege('bob', 'app.t', 'v', 'select');
--> t|t|f
SELECT pg_has_role('eve', 'pg_monitor', 'member'), pg_has_role('eve', 'pg_read_all_stats', 'usage'), pg_has_role('eve', 'pg_read_all_data', 'member'), pg_has_role('pg_monitor', 'pg_stat_scan_tables', 'member');
--> t|t|f|t
SET ROLE ann;
SELECT * FROM app.t;
--> 1|x
SELECT v FROM app.w;
--> x
SELECT last_value FROM app.s;
--> 1
SELECT nextval('app.s');
--> ERROR 42501: permission denied for sequence s
INSERT INTO app.t VALUES (2, 'y');
--> ERROR 42501: permission denied for table t
SELECT * FROM u;
SELECT id FROM app.t FOR UPDATE;
--> ERROR 42501: permission denied for table t
CREATE TABLE app.no (id int);
--> ERROR 42501: permission denied for schema app
TRUNCATE app.t;
--> ERROR 42501: permission denied for table t
RESET ROLE;
SET ROLE bob;
INSERT INTO app.t VALUES (3, 'z');
SELECT * FROM app.t;
--> ERROR 42501: permission denied for table t
UPDATE app.t SET v = 'q';
UPDATE app.t SET v = 'q' WHERE id = 1;
--> ERROR 42501: permission denied for table t
DELETE FROM app.t;
TRUNCATE app.t;
--> ERROR 42501: permission denied for table t
SELECT setval('app.s', 5);
--> 5
SELECT nextval('app.s');
--> 6
RESET ROLE;
SET ROLE eve;
SELECT * FROM app.t;
--> ERROR 42501: permission denied for schema app
COPY u FROM '/tmp/sch/none';
--> ERROR 42501: permission denied to COPY from a file
COPY u TO '/tmp/sch/none2';
--> ERROR 42501: permission denied to COPY to a file
SET ROLE pg_monitor;
SELECT current_user;
--> pg_monitor
SET ROLE pg_read_all_data;
RESET ROLE;
SET ROLE pg_read_all_data;
SELECT count(*) FROM app.t;
--> 0
SELECT current_user;
--> pg_read_all_data
RESET ROLE;
INSERT INTO app.t VALUES (1, 'x');
ALTER TABLE app.t ENABLE ROW LEVEL SECURITY;
SET ROLE ann;
SELECT * FROM app.t;
RESET ROLE;
GRANT SELECT ON u TO pg_monitor;
CREATE POLICY p ON app.t TO pg_read_all_data USING (true);
SELECT polname, polroles::regrole[] FROM pg_policy;
--> p|{pg_read_all_data}
SET ROLE ann;
SELECT * FROM app.t;
--> 1|x
SET ROLE eve;
SELECT * FROM u;
RESET ROLE;
DROP ROLE pg_monitor;
--> ERROR 2BP01: cannot drop role pg_monitor because it is required by the database system
ALTER ROLE pg_monitor LOGIN;
--> ERROR 42939: role name "pg_monitor" is reserved
ALTER ROLE pg_monitor RENAME TO x;
--> ERROR 42939: role name "pg_monitor" is reserved
ALTER ROLE pg_monitor SET work_mem = '1MB';
--> ERROR 42939: role name "pg_monitor" is reserved
ALTER ROLE ann RENAME TO pg_ann;
--> ERROR 42939: role name "pg_ann" is reserved
CREATE ROLE pg_new;
--> ERROR 42939: role name "pg_new" is reserved
GRANT ann TO pg_database_owner;
--> ERROR XX000: role "pg_database_owner" cannot be a member of any role
GRANT pg_database_owner TO ann;
--> ERROR XX000: role "pg_database_owner" cannot have explicit members
GRANT ann TO pg_monitor;
REVOKE ann FROM pg_monitor;
GRANT pg_monitor TO pg_read_all_stats;
--> ERROR 0LP01: role "pg_monitor" is a member of role "pg_read_all_stats"
ALTER TABLE u OWNER TO pg_monitor;
SELECT tableowner FROM pg_tables WHERE tablename = 'u';
--> pg_monitor
REASSIGN OWNED BY pg_monitor TO ann;
--> ERROR 2BP01: cannot reassign ownership of objects owned by role pg_monitor because they are required by the database system
SELECT tableowner FROM pg_tables WHERE tablename = 'u';
--> pg_monitor
DROP OWNED BY pg_monitor;
--> ERROR 2BP01: cannot drop objects owned by role pg_monitor because they are required by the database system
SELECT 'pg_monitor'::regrole, 'pg_read_all_data'::regrole::oid, 3373::regrole;
--> pg_monitor|6181|pg_monitor
REVOKE pg_read_all_data FROM ann;
SET ROLE ann;
SELECT * FROM app.t;
--> ERROR 42501: permission denied for schema app
RESET ROLE;
DROP OWNED BY ann, bob, eve;
DROP SCHEMA app CASCADE;
--> NOTICE: drop cascades to 3 other objects
DROP TABLE u;
DROP ROLE ann, bob, eve;
