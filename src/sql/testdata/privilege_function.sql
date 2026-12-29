-- has_table_privilege and its like, pg_has_role, aclexplode and acldefault. See
-- `answer_file_test.zig`.
CREATE ROLE g_reader;
CREATE ROLE "g odd";
CREATE ROLE g_all SUPERUSER;
CREATE SCHEMA app;
CREATE TABLE t (id serial PRIMARY KEY, name text);
CREATE VIEW v AS SELECT id AS k FROM t;
CREATE FUNCTION f(int) RETURNS int LANGUAGE sql AS 'SELECT 1';
CREATE TYPE mood AS ENUM ('a');
GRANT SELECT, INSERT ON t TO g_reader, "g odd" WITH GRANT OPTION;
GRANT UPDATE (name) ON t TO g_reader;
GRANT SELECT ON t TO PUBLIC;
GRANT USAGE ON SCHEMA app TO g_reader;
REVOKE EXECUTE ON FUNCTION f(int) FROM PUBLIC;
SELECT relname, g.rolname, privilege_type, is_grantable FROM pg_class c CROSS JOIN LATERAL aclexplode(c.relacl) a LEFT JOIN pg_roles g ON g.oid = a.grantee WHERE relname = 't' AND (g.rolname IS NULL OR g.rolname LIKE 'g%') ORDER BY 2, 3;
--> t|g odd|INSERT|t
--> t|g odd|SELECT|t
--> t|g_reader|INSERT|t
--> t|g_reader|SELECT|t
--> t|NULL|SELECT|f
SELECT a.privilege_type, a.is_grantable FROM pg_class c, aclexplode(coalesce(c.relacl, acldefault('r', c.relowner))) a WHERE relname = 'v' ORDER BY 1;
--> DELETE|f
--> INSERT|f
--> REFERENCES|f
--> SELECT|f
--> TRIGGER|f
--> TRUNCATE|f
--> UPDATE|f
SELECT attname, a.privilege_type, a.grantee::regrole FROM pg_attribute, LATERAL aclexplode(attacl) AS a WHERE attrelid = 't'::regclass;
--> name|UPDATE|g_reader
SELECT * FROM aclexplode(NULL);
SELECT privilege_type, n FROM aclexplode(acldefault('T', 10)) WITH ORDINALITY AS a(grantor, grantee, privilege_type, is_grantable, n) WHERE grantee = 0;
--> USAGE|1
SELECT acldefault('q', 10);
--> ERROR XX000: unrecognized object type abbreviation: q
SELECT has_table_privilege('g_reader', 't', 'SELECT'), has_table_privilege('g_reader', 't', 'SELECT WITH GRANT OPTION'), has_table_privilege('g_reader', 't', 'DELETE'), has_table_privilege('g_reader', 't', 'delete , Insert');
--> t|t|f|t
SELECT has_table_privilege('public', 't', 'SELECT'), has_table_privilege('public', 't', 'INSERT'), has_table_privilege('g_all', 't', 'DELETE'), has_table_privilege('t', 'TRUNCATE');
--> t|f|t|t
SELECT has_table_privilege('g_reader'::regrole, 't'::regclass, 'INSERT'), has_table_privilege(1::oid, 't', 'SELECT');
--> t|t
SELECT has_table_privilege('g_reader', 123456::oid, 'SELECT');
--> NULL
SELECT has_column_privilege('g_reader', 't', 'name', 'UPDATE'), has_column_privilege('g_reader', 't', 'id', 'UPDATE'), has_column_privilege('g_reader', 't', 'id', 'SELECT'), has_column_privilege('g_reader', 't', 2::smallint, 'UPDATE');
--> t|f|t|t
SELECT has_column_privilege('g_reader', 't', 'nix', 'UPDATE');
--> ERROR 42703: column "nix" of relation "t" does not exist
SELECT has_column_privilege('g_reader', 't', 'name', 'DELETE');
--> ERROR 22023: unrecognized privilege type: "DELETE"
SELECT has_any_column_privilege('g_reader', 't', 'UPDATE'), has_any_column_privilege('g_reader', 't', 'REFERENCES'), has_any_column_privilege('g_reader', 'v', 'SELECT');
--> t|f|f
SELECT has_schema_privilege('g_reader', 'app', 'USAGE'), has_schema_privilege('g_reader', 'app', 'CREATE'), has_schema_privilege('app', 'CREATE'), has_schema_privilege('g_reader', 'pg_catalog', 'USAGE'), has_schema_privilege('g_reader', 'pg_catalog', 'CREATE');
--> t|f|t|t|f
SELECT has_schema_privilege('g_reader', 'nix', 'USAGE');
--> ERROR 3F000: schema "nix" does not exist
SELECT has_function_privilege('g_reader', 'f(int)', 'EXECUTE'), has_function_privilege('f(int)', 'EXECUTE');
--> f|t
SELECT has_function_privilege('g_reader', 'nix(int)', 'EXECUTE');
--> ERROR 42883: function "nix(int)" does not exist
SELECT has_sequence_privilege('g_reader', 't_id_seq', 'USAGE'), has_sequence_privilege('t_id_seq', 'SELECT, UPDATE');
--> f|t
SELECT has_sequence_privilege('g_reader', 't', 'USAGE');
--> ERROR 42809: "t" is not a sequence
SELECT has_type_privilege('g_reader', 'mood', 'USAGE'), has_type_privilege('g_reader', 'int4', 'USAGE');
--> t|t
SELECT has_database_privilege('g_reader', current_database(), 'CONNECT'), has_database_privilege('g_reader', current_database(), 'CREATE'), has_database_privilege('g_reader', current_database(), 'TEMP, TEMPORARY');
--> t|f|t
SELECT has_language_privilege('g_reader', 'plpgsql', 'USAGE'), has_language_privilege('g_reader', 'sql', 'USAGE');
--> t|t
SELECT has_language_privilege('g_reader', 'nix', 'USAGE');
--> ERROR 42704: language "nix" does not exist
SELECT has_tablespace_privilege('g_reader', 'pg_default', 'CREATE'), has_tablespace_privilege('pg_default', 'CREATE');
--> f|t
SELECT has_tablespace_privilege('g_reader', 'nix', 'CREATE');
--> ERROR 42704: tablespace "nix" does not exist
SELECT has_table_privilege('g_reader', 'pg_class', 'SELECT'), has_table_privilege('g_reader', 'pg_class', 'INSERT');
--> t|f
SELECT has_table_privilege('g_reader', 't', 'USAGE');
--> ERROR 22023: unrecognized privilege type: "USAGE"
SELECT has_table_privilege('g_reader', 't', '');
--> ERROR 22023: unrecognized privilege type: ""
SELECT pg_has_role('g_reader', 'g_all', 'MEMBER'), pg_has_role('g_all', 'g_reader', 'USAGE'), pg_has_role('g_reader', 'USAGE');
--> f|t|t
SELECT pg_has_role('g_reader', 'nix', 'MEMBER');
--> ERROR 42704: role "nix" does not exist
SELECT pg_has_role('g_reader', 'g_all', 'FLY');
--> ERROR 22023: unrecognized privilege type: "FLY"
GRANT g_reader TO "g odd" WITH ADMIN OPTION;
SELECT pg_has_role('g odd', 'g_reader', 'MEMBER WITH ADMIN OPTION'), pg_has_role('g odd', 'g_reader', 'MEMBER'), pg_has_role('g_reader', 'g_reader', 'MEMBER WITH ADMIN OPTION');
--> t|t|f
SELECT nspname, replace(nspacl::text, current_user, 'me') FROM pg_namespace WHERE nspname = 'app';
--> app|{me=UC/me,g_reader=U/me}
DROP OWNED BY g_reader, "g odd", g_all;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'v') ORDER BY 1;
--> t|{me=arwdDxt/me,=r/me}
--> v|NULL
DROP ROLE g_reader, "g odd", g_all;
SELECT grantor, grantee, privilege_type, is_grantable FROM information_schema.table_privileges WHERE table_name = 'nix';
