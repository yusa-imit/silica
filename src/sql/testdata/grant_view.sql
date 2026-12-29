-- What the information schema tells about privileges. See `answer_file_test.zig`.
CREATE ROLE g_reader;
CREATE ROLE g_two;
CREATE TABLE t (id serial PRIMARY KEY, name text);
CREATE VIEW v AS SELECT id AS k FROM t;
CREATE FUNCTION f(int) RETURNS int LANGUAGE sql AS 'SELECT 1';
CREATE DOMAIN posint AS int CHECK (VALUE > 0);
GRANT SELECT, INSERT ON t TO g_reader WITH GRANT OPTION;
GRANT UPDATE (name) ON t TO g_reader;
GRANT SELECT ON v TO PUBLIC;
GRANT USAGE ON SEQUENCE t_id_seq TO g_reader;
REVOKE EXECUTE ON FUNCTION f(int) FROM PUBLIC;
GRANT g_reader TO g_two WITH ADMIN OPTION;
SELECT replace(grantor, current_user, 'me') AS grantor, replace(grantee, current_user, 'me') AS grantee, table_schema, table_name, privilege_type, is_grantable, with_hierarchy FROM information_schema.table_privileges WHERE table_name IN ('t', 'v') ORDER BY 4, 2, 5;
--> me|g_reader|public|t|INSERT|YES|NO
--> me|g_reader|public|t|SELECT|YES|YES
--> me|me|public|t|DELETE|YES|NO
--> me|me|public|t|INSERT|YES|NO
--> me|me|public|t|REFERENCES|YES|NO
--> me|me|public|t|SELECT|YES|YES
--> me|me|public|t|TRIGGER|YES|NO
--> me|me|public|t|TRUNCATE|YES|NO
--> me|me|public|t|UPDATE|YES|NO
--> me|PUBLIC|public|v|SELECT|NO|YES
--> me|me|public|v|DELETE|YES|NO
--> me|me|public|v|INSERT|YES|NO
--> me|me|public|v|REFERENCES|YES|NO
--> me|me|public|v|SELECT|YES|YES
--> me|me|public|v|TRIGGER|YES|NO
--> me|me|public|v|TRUNCATE|YES|NO
--> me|me|public|v|UPDATE|YES|NO
SELECT count(*) FROM information_schema.role_table_grants WHERE table_name IN ('t', 'v');
--> 17
SELECT replace(grantee, current_user, 'me') AS grantee, table_name, column_name, privilege_type, is_grantable FROM information_schema.column_privileges WHERE table_name IN ('t', 'v') ORDER BY 2, 3, 1, 4;
--> g_reader|t|id|INSERT|YES
--> g_reader|t|id|SELECT|YES
--> me|t|id|INSERT|YES
--> me|t|id|REFERENCES|YES
--> me|t|id|SELECT|YES
--> me|t|id|UPDATE|YES
--> g_reader|t|name|INSERT|YES
--> g_reader|t|name|SELECT|YES
--> g_reader|t|name|UPDATE|NO
--> me|t|name|INSERT|YES
--> me|t|name|REFERENCES|YES
--> me|t|name|SELECT|YES
--> me|t|name|UPDATE|YES
--> PUBLIC|v|k|SELECT|NO
--> me|v|k|INSERT|YES
--> me|v|k|REFERENCES|YES
--> me|v|k|SELECT|YES
--> me|v|k|UPDATE|YES
SELECT count(*) FROM information_schema.role_column_grants WHERE table_name IN ('t', 'v');
--> 18
SELECT replace(grantee, current_user, 'me') AS grantee, specific_schema, routine_name, privilege_type, is_grantable FROM information_schema.routine_privileges WHERE routine_name = 'f' ORDER BY 1;
--> me|public|f|EXECUTE|YES
SELECT replace(grantee, current_user, 'me') AS grantee, object_schema, object_name, object_type, privilege_type, is_grantable FROM information_schema.usage_privileges WHERE object_schema = 'public' ORDER BY 3, 1;
--> PUBLIC|public|posint|DOMAIN|USAGE|NO
--> me|public|posint|DOMAIN|USAGE|YES
--> g_reader|public|t_id_seq|SEQUENCE|USAGE|NO
--> me|public|t_id_seq|SEQUENCE|USAGE|YES
SELECT * FROM information_schema.applicable_roles WHERE grantee LIKE 'g_%';
--> g_two|g_reader|YES
SELECT * FROM information_schema.administrable_role_authorizations WHERE grantee LIKE 'g_%';
--> g_two|g_reader|YES
DROP TABLE t CASCADE;
--> NOTICE: drop cascades to view v
DROP ROLE g_reader, g_two;
