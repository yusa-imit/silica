-- ALTER DEFAULT PRIVILEGES, and what new objects get by it. See `answer_file_test.zig`.
CREATE ROLE g_owner;
CREATE ROLE g_reader;
CREATE ROLE g_writer;
CREATE SCHEMA app;
ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO g_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA app GRANT SELECT, INSERT ON TABLES TO g_writer;
ALTER DEFAULT PRIVILEGES IN SCHEMA app GRANT USAGE ON SEQUENCES TO g_writer;
ALTER DEFAULT PRIVILEGES REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
ALTER DEFAULT PRIVILEGES IN SCHEMA app GRANT EXECUTE ON FUNCTIONS TO g_writer;
ALTER DEFAULT PRIVILEGES GRANT USAGE ON TYPES TO g_reader;
ALTER DEFAULT PRIVILEGES GRANT USAGE ON SCHEMAS TO g_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA app GRANT USAGE ON SCHEMAS TO g_reader;
--> ERROR 0LP01: cannot use IN SCHEMA clause when using GRANT/REVOKE ON SCHEMAS
ALTER DEFAULT PRIVILEGES FOR ROLE g_owner GRANT SELECT ON TABLES TO g_reader;
ALTER DEFAULT PRIVILEGES FOR USER g_owner IN SCHEMA app GRANT ALL ON TABLES TO g_reader WITH GRANT OPTION;
ALTER DEFAULT PRIVILEGES FOR ROLE nix GRANT SELECT ON TABLES TO g_reader;
--> ERROR 42704: role "nix" does not exist
ALTER DEFAULT PRIVILEGES IN SCHEMA nix GRANT SELECT ON TABLES TO g_reader;
--> ERROR 3F000: schema "nix" does not exist
ALTER DEFAULT PRIVILEGES GRANT USAGE ON TABLES TO g_reader;
--> ERROR 0LP01: invalid privilege type USAGE for relation
ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO nix;
--> ERROR 42704: role "nix" does not exist
SELECT replace(defaclrole::regrole::text, current_user, 'me'), defaclnamespace::regnamespace, defaclobjtype, replace(defaclacl::text, current_user, 'me') FROM pg_default_acl ORDER BY 1, 2, 3;
--> g_owner|-|r|{g_owner=arwdDxt/g_owner,g_reader=r/g_owner}
--> g_owner|app|r|{g_reader=a*r*w*d*D*x*t*/g_owner}
--> me|-|T|{=U/me,me=U/me,g_reader=U/me}
--> me|-|f|{me=X/me}
--> me|-|n|{me=UC/me,g_reader=U/me}
--> me|-|r|{me=arwdDxt/me,g_reader=r/me}
--> me|app|S|{g_writer=U/me}
--> me|app|f|{g_writer=X/me}
--> me|app|r|{g_writer=ar/me}
CREATE TABLE t (id serial);
CREATE TABLE app.t (id serial);
CREATE VIEW app.v AS SELECT 1 AS x;
CREATE FUNCTION f() RETURNS int LANGUAGE sql AS 'SELECT 1';
CREATE FUNCTION app.f() RETURNS int LANGUAGE sql AS 'SELECT 1';
CREATE TYPE mood AS ENUM ('a');
CREATE SCHEMA later;
SELECT n.nspname, relname, replace(relacl::text, current_user, 'me') FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE nspname IN ('app', 'public') ORDER BY 1, 2;
--> app|t|{me=arwdDxt/me,g_reader=r/me,g_writer=ar/me}
--> app|t_id_seq|{me=rwU/me,g_writer=U/me}
--> app|v|{me=arwdDxt/me,g_reader=r/me,g_writer=ar/me}
--> public|t|{me=arwdDxt/me,g_reader=r/me}
--> public|t_id_seq|NULL
SELECT n.nspname, proname, replace(proacl::text, current_user, 'me') FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace WHERE nspname IN ('app', 'public') ORDER BY 1, 2;
--> app|f|{me=X/me,g_writer=X/me}
--> public|f|{me=X/me}
SELECT typname, replace(typacl::text, current_user, 'me') FROM pg_type WHERE typname = 'mood';
--> mood|{=U/me,me=U/me,g_reader=U/me}
SELECT nspname, replace(nspacl::text, current_user, 'me') FROM pg_namespace WHERE nspname = 'later';
--> later|{me=UC/me,g_reader=U/me}
ALTER DEFAULT PRIVILEGES REVOKE SELECT ON TABLES FROM g_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA app REVOKE ALL ON TABLES FROM g_writer;
ALTER DEFAULT PRIVILEGES GRANT EXECUTE ON FUNCTIONS TO PUBLIC;
SELECT replace(defaclrole::regrole::text, current_user, 'me'), defaclnamespace::regnamespace, defaclobjtype, replace(defaclacl::text, current_user, 'me') FROM pg_default_acl ORDER BY 1, 2, 3;
--> g_owner|-|r|{g_owner=arwdDxt/g_owner,g_reader=r/g_owner}
--> g_owner|app|r|{g_reader=a*r*w*d*D*x*t*/g_owner}
--> me|-|T|{=U/me,me=U/me,g_reader=U/me}
--> me|-|n|{me=UC/me,g_reader=U/me}
--> me|app|S|{g_writer=U/me}
--> me|app|f|{g_writer=X/me}
DROP ROLE g_owner;
--> ERROR 2BP01: role "g_owner" cannot be dropped because some objects depend on it
DROP ROLE g_writer;
--> ERROR 2BP01: role "g_writer" cannot be dropped because some objects depend on it
DROP OWNED BY g_reader;
SELECT replace(defaclrole::regrole::text, current_user, 'me'), defaclnamespace::regnamespace, defaclobjtype, replace(defaclacl::text, current_user, 'me') FROM pg_default_acl ORDER BY 1, 2, 3;
--> me|app|S|{g_writer=U/me}
--> me|app|f|{g_writer=X/me}
DROP OWNED BY g_writer, g_owner;
SELECT count(*) FROM pg_default_acl;
--> 0
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'v', 't_id_seq') ORDER BY 1, 2;
--> t|{me=arwdDxt/me}
--> t|{me=arwdDxt/me}
--> t_id_seq|{me=rwU/me}
--> t_id_seq|NULL
--> v|{me=arwdDxt/me}
DROP ROLE g_reader, g_writer, g_owner;
