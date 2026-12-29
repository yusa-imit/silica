-- GRANT and REVOKE for all kinds of objects. See `answer_file_test.zig`.
CREATE ROLE g_reader;
CREATE ROLE g_writer;
CREATE ROLE "G Odd";
CREATE TABLE t (id int, n int, s text);
CREATE TABLE u (id int);
CREATE VIEW v AS SELECT * FROM t;
CREATE SEQUENCE sq;
CREATE SCHEMA app;
CREATE TABLE app.a (id int);
CREATE TYPE mood AS ENUM ('a');
CREATE DOMAIN pos AS int CHECK (VALUE > 0);
CREATE FUNCTION f(a int) RETURNS int LANGUAGE sql AS 'SELECT a';
CREATE PROCEDURE p() LANGUAGE sql AS 'SELECT 1';
GRANT SELECT ON t TO g_reader;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u', 'v', 'sq') ORDER BY 1;
--> sq|NULL
--> t|{me=arwdDxt/me,g_reader=r/me}
--> u|NULL
--> v|NULL
GRANT INSERT, UPDATE ON t, u TO g_reader, g_writer;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u', 'v', 'sq') ORDER BY 1;
--> sq|NULL
--> t|{me=arwdDxt/me,g_reader=arw/me,g_writer=aw/me}
--> u|{me=arwdDxt/me,g_reader=aw/me,g_writer=aw/me}
--> v|NULL
GRANT ALL ON t TO g_writer WITH GRANT OPTION;
GRANT ALL PRIVILEGES ON TABLE v TO "G Odd";
GRANT SELECT ON v TO PUBLIC;
GRANT USAGE, SELECT ON SEQUENCE sq TO g_reader;
GRANT ALL ON SEQUENCE sq TO g_writer;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u', 'v', 'sq') ORDER BY 1;
--> sq|{me=rwU/me,g_reader=rU/me,g_writer=rwU/me}
--> t|{me=arwdDxt/me,g_reader=arw/me,g_writer=a*r*w*d*D*x*t*/me}
--> u|{me=arwdDxt/me,g_reader=aw/me,g_writer=aw/me}
--> v|{me=arwdDxt/me,"\"G Odd\"=arwdDxt/me",=r/me}
REVOKE INSERT ON t FROM g_reader;
REVOKE GRANT OPTION FOR SELECT ON t FROM g_writer;
REVOKE ALL ON u FROM g_reader, g_writer;
REVOKE UPDATE ON u FROM g_reader;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u', 'v', 'sq') ORDER BY 1;
--> sq|{me=rwU/me,g_reader=rU/me,g_writer=rwU/me}
--> t|{me=arwdDxt/me,g_reader=rw/me,g_writer=a*rw*d*D*x*t*/me}
--> u|{me=arwdDxt/me}
--> v|{me=arwdDxt/me,"\"G Odd\"=arwdDxt/me",=r/me}
GRANT SELECT (id, n), UPDATE (s) ON t TO g_reader;
GRANT SELECT (id), INSERT (id) ON t TO "G Odd";
SELECT attname, replace(attacl::text, current_user, 'me') FROM pg_attribute WHERE attrelid = 't'::regclass AND attnum > 0 ORDER BY attnum;
--> id|{g_reader=r/me,"\"G Odd\"=ar/me"}
--> n|{g_reader=r/me}
--> s|{g_reader=w/me}
GRANT SELECT (nix) ON t TO g_reader;
--> ERROR 42703: column "nix" of relation "t" does not exist
GRANT DELETE (id) ON t TO g_reader;
--> ERROR 0LP01: invalid privilege type DELETE for column
GRANT ALL (n) ON t TO g_writer;
REVOKE SELECT (id) ON t FROM g_reader;
SELECT attname, replace(attacl::text, current_user, 'me') FROM pg_attribute WHERE attrelid = 't'::regclass AND attnum > 0 ORDER BY attnum;
--> id|{"\"G Odd\"=ar/me"}
--> n|{g_reader=r/me,g_writer=arwx/me}
--> s|{g_reader=w/me}
REVOKE SELECT ON t FROM g_reader;
SELECT attname, replace(attacl::text, current_user, 'me') FROM pg_attribute WHERE attrelid = 't'::regclass AND attnum > 0 ORDER BY attnum;
--> id|{"\"G Odd\"=ar/me"}
--> n|{g_writer=arwx/me}
--> s|{g_reader=w/me}
GRANT SELECT ON nix TO g_reader;
--> ERROR 42P01: relation "nix" does not exist
GRANT SELECT ON t TO nix;
--> ERROR 42704: role "nix" does not exist
GRANT NIX ON t TO g_reader;
--> ERROR 42601: unrecognized privilege type "nix"
GRANT USAGE ON t TO g_reader;
--> ERROR 0LP01: invalid privilege type USAGE for table
GRANT EXECUTE ON t TO g_reader;
--> ERROR 0LP01: invalid privilege type EXECUTE for relation
GRANT SELECT ON sq TO g_reader;
GRANT INSERT ON sq TO g_reader;
--> WARNING: sequence "sq" only supports USAGE, SELECT, and UPDATE privileges
GRANT INSERT ON SEQUENCE sq TO g_reader;
--> ERROR 0LP01: invalid privilege type INSERT for sequence
GRANT USAGE ON SEQUENCE t TO g_reader;
--> ERROR 42809: "t" is not a sequence
GRANT TRUNCATE, REFERENCES, TRIGGER ON t TO g_reader;
GRANT EXECUTE ON FUNCTION f(int) TO g_reader;
GRANT EXECUTE ON FUNCTION f TO g_writer;
GRANT EXECUTE ON FUNCTION f(text) TO g_writer;
--> ERROR 42883: function f(text) does not exist
GRANT EXECUTE ON FUNCTION nix() TO g_writer;
--> ERROR 42883: function nix() does not exist
GRANT EXECUTE ON FUNCTION p() TO g_writer;
--> ERROR 42809: p() is not a function
GRANT EXECUTE ON PROCEDURE p() TO g_writer;
GRANT EXECUTE ON ROUTINE p(), f(int) TO g_writer;
GRANT SELECT ON FUNCTION f(int) TO g_writer;
--> ERROR 0LP01: invalid privilege type SELECT for function
SELECT proname, replace(proacl::text, current_user, 'me') FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f|{=X/me,me=X/me,g_reader=X/me,g_writer=X/me}
--> p|{=X/me,me=X/me,g_writer=X/me}
REVOKE ALL ON FUNCTION f(int) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION p() FROM PUBLIC;
--> ERROR 42809: p() is not a function
REVOKE EXECUTE ON PROCEDURE p() FROM PUBLIC;
SELECT proname, replace(proacl::text, current_user, 'me') FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f|{me=X/me,g_reader=X/me,g_writer=X/me}
--> p|{me=X/me,g_writer=X/me}
GRANT USAGE ON SCHEMA app TO g_reader;
GRANT ALL ON SCHEMA app TO g_writer;
GRANT USAGE, CREATE ON SCHEMA app, public TO "G Odd";
GRANT SELECT ON SCHEMA app TO "G Odd";
--> ERROR 0LP01: invalid privilege type SELECT for schema
GRANT USAGE ON SCHEMA nix TO "G Odd";
--> ERROR 3F000: schema "nix" does not exist
SELECT nspname, replace(nspacl::text, current_user, 'me') FROM pg_namespace WHERE nspname IN ('app') ORDER BY 1;
--> app|{me=UC/me,g_reader=U/me,g_writer=UC/me,"\"G Odd\"=UC/me"}
GRANT USAGE ON TYPE mood TO g_reader;
GRANT USAGE ON DOMAIN pos TO g_reader;
GRANT USAGE ON DOMAIN mood TO g_reader;
--> ERROR 42809: "mood" is not a domain
GRANT USAGE ON TYPE pos TO g_reader;
GRANT ALL ON TYPE mood TO g_writer;
GRANT USAGE ON TYPE nix TO g_reader;
--> ERROR 42704: type "nix" does not exist
REVOKE ALL ON TYPE mood FROM PUBLIC;
SELECT typname, replace(typacl::text, current_user, 'me') FROM pg_type WHERE typname IN ('mood', 'pos') ORDER BY 1;
--> mood|{me=U/me,g_reader=U/me,g_writer=U/me}
--> pos|{=U/me,me=U/me,g_reader=U/me}
GRANT SELECT ON ALL TABLES IN SCHEMA public TO "G Odd";
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO "G Odd";
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO "G Odd";
GRANT EXECUTE ON ALL PROCEDURES IN SCHEMA public, app TO "G Odd";
GRANT EXECUTE ON ALL ROUTINES IN SCHEMA app TO "G Odd";
GRANT ALL ON ALL TABLES IN SCHEMA app TO g_reader, g_writer;
GRANT SELECT ON ALL TABLES IN SCHEMA nix TO g_reader;
--> ERROR 3F000: schema "nix" does not exist
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u', 'v', 'sq', 'a') ORDER BY 1;
--> a|{me=arwdDxt/me,g_reader=arwdDxt/me,g_writer=arwdDxt/me}
--> sq|{me=rwU/me,g_reader=rU/me,g_writer=rwU/me,"\"G Odd\"=U/me"}
--> t|{me=arwdDxt/me,g_reader=wDxt/me,g_writer=a*rw*d*D*x*t*/me,"\"G Odd\"=r/me"}
--> u|{me=arwdDxt/me,"\"G Odd\"=r/me"}
--> v|{me=arwdDxt/me,"\"G Odd\"=arwdDxt/me",=r/me}
SELECT proname, replace(proacl::text, current_user, 'me') FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f|{me=X/me,g_reader=X/me,g_writer=X/me,"\"G Odd\"=X/me"}
--> p|{me=X/me,g_writer=X/me,"\"G Odd\"=X/me"}
REVOKE ALL ON ALL TABLES IN SCHEMA app FROM g_reader CASCADE;
REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM "G Odd" RESTRICT;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u', 'v', 'sq', 'a') ORDER BY 1;
--> a|{me=arwdDxt/me,g_writer=arwdDxt/me}
--> sq|{me=rwU/me,g_reader=rU/me,g_writer=rwU/me,"\"G Odd\"=U/me"}
--> t|{me=arwdDxt/me,g_reader=wDxt/me,g_writer=a*rw*d*D*x*t*/me}
--> u|{me=arwdDxt/me}
--> v|{me=arwdDxt/me,=r/me}
GRANT USAGE ON LANGUAGE plpgsql TO g_reader;
GRANT USAGE ON LANGUAGE sql TO g_reader;
GRANT USAGE ON LANGUAGE nix TO g_reader;
--> ERROR 42704: language "nix" does not exist
GRANT CREATE ON TABLESPACE pg_default TO g_reader;
GRANT CREATE ON TABLESPACE nix TO g_reader;
--> ERROR 42704: tablespace "nix" does not exist
GRANT SELECT ON t TO CURRENT_USER;
GRANT SELECT ON u TO GROUP g_reader;
GRANT SELECT ON u TO g_reader GRANTED BY CURRENT_USER;
GRANT SELECT ON u TO g_reader GRANTED BY g_writer;
--> ERROR 0A000: grantor must be current user
GRANT SELECT ON u TO PUBLIC WITH GRANT OPTION;
--> ERROR 0LP01: grant options can only be granted to roles
REVOKE ALL ON u FROM CURRENT_USER;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'u') ORDER BY 1;
--> t|{me=arwdDxt/me,g_reader=wDxt/me,g_writer=a*rw*d*D*x*t*/me}
--> u|{g_reader=r/me}
ALTER TABLE u RENAME TO uu;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'uu') ORDER BY 1;
--> t|{me=arwdDxt/me,g_reader=wDxt/me,g_writer=a*rw*d*D*x*t*/me}
--> uu|{g_reader=r/me}
DROP ROLE g_reader;
--> ERROR 2BP01: role "g_reader" cannot be dropped because some objects depend on it
DROP OWNED BY g_reader;
DROP ROLE g_reader;
SELECT relname, replace(relacl::text, current_user, 'me') FROM pg_class WHERE relname IN ('t', 'uu', 'sq') ORDER BY 1;
--> sq|{me=rwU/me,g_writer=rwU/me,"\"G Odd\"=U/me"}
--> t|{me=arwdDxt/me,g_writer=a*rw*d*D*x*t*/me}
--> uu|{}
DROP OWNED BY g_writer, "G Odd";
DROP ROLE g_writer, "G Odd";
SELECT count(*) FROM pg_roles WHERE rolname IN ('g_reader', 'g_writer', 'G Odd');
--> 0
