CREATE ROLE oa;
CREATE ROLE ob;
CREATE TABLE t (id serial PRIMARY KEY, n int);
CREATE VIEW v AS SELECT id FROM t;
CREATE MATERIALIZED VIEW mv AS SELECT id FROM t;
CREATE SEQUENCE s;
CREATE TYPE mood AS ENUM ('a', 'b');
CREATE TYPE pair AS (a int, b int);
CREATE DOMAIN dom AS int CHECK (value > 0);
CREATE FUNCTION f(int) RETURNS int LANGUAGE sql AS 'SELECT $1';
CREATE PROCEDURE p() LANGUAGE sql AS 'SELECT 1';
CREATE SCHEMA app;
CREATE SCHEMA AUTHORIZATION ob;
CREATE SCHEMA own AUTHORIZATION oa;
CREATE INDEX t_n ON t (n);
ALTER TABLE t OWNER TO oa;
ALTER VIEW v OWNER TO oa;
ALTER MATERIALIZED VIEW mv OWNER TO ob;
ALTER SEQUENCE s OWNER TO oa;
ALTER SEQUENCE t_id_seq OWNER TO ob;
--> ERROR 0A000: cannot change owner of sequence "t_id_seq"
ALTER TYPE mood OWNER TO oa;
ALTER TYPE pair OWNER TO oa;
ALTER DOMAIN dom OWNER TO ob;
ALTER FUNCTION f(int) OWNER TO oa;
ALTER PROCEDURE p() OWNER TO ob;
ALTER SCHEMA app OWNER TO oa;
SELECT typname, typowner::regrole, typacl FROM pg_type WHERE typname IN ('mood', '_mood', 'pair', '_pair', 'dom', '_dom', 't', '_t', 'v') ORDER BY typname;
--> _dom|ob|NULL
--> _mood|oa|NULL
--> _pair|oa|NULL
--> _t|oa|NULL
--> dom|ob|NULL
--> mood|oa|NULL
--> pair|oa|NULL
--> t|oa|NULL
--> v|oa|NULL
SELECT proname, proowner::regrole, proacl FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f|oa|NULL
--> p|ob|NULL
SELECT nspname, nspowner::regrole, nspacl FROM pg_namespace WHERE nspname IN ('app', 'own', 'ob') ORDER BY 1;
--> app|oa|NULL
--> ob|ob|NULL
--> own|oa|NULL
SELECT tablename, tableowner FROM pg_tables WHERE schemaname = 'public' ORDER BY 1;
--> t|oa
SELECT viewname, viewowner FROM pg_views WHERE schemaname = 'public' ORDER BY 1;
--> v|oa
SELECT matviewname, matviewowner FROM pg_matviews;
--> mv|ob
SELECT sequencename, sequenceowner FROM pg_sequences ORDER BY 1;
--> s|oa
--> t_id_seq|oa
SELECT schema_name, schema_owner FROM information_schema.schemata WHERE schema_name IN ('app', 'own', 'ob') ORDER BY 1;
--> app|oa
--> ob|ob
--> own|oa
GRANT SELECT ON t TO ob;
SELECT relacl FROM pg_class WHERE relname = 't';
--> {oa=arwdDxt/oa,ob=r/oa}
GRANT INSERT (n) ON t TO ob;
SELECT attacl FROM pg_attribute WHERE attrelid = 't'::regclass AND attname = 'n';
--> {ob=a/oa}
ALTER TABLE t OWNER TO ob;
SELECT relacl FROM pg_class WHERE relname = 't';
--> {ob=arwdDxt/ob}
SELECT attacl FROM pg_attribute WHERE attrelid = 't'::regclass AND attname = 'n';
--> {ob=a/ob}
SELECT relowner::regrole FROM pg_class WHERE relname = 't_id_seq';
--> ob
REVOKE ALL ON t FROM ob;
SELECT relacl FROM pg_class WHERE relname = 't';
--> {}
GRANT EXECUTE ON FUNCTION f(int) TO ob;
SELECT proacl FROM pg_proc WHERE proname = 'f';
--> {=X/oa,oa=X/oa,ob=X/oa}
DROP ROLE oa;
--> ERROR 2BP01: role "oa" cannot be dropped because some objects depend on it
DROP ROLE ob;
--> ERROR 2BP01: role "ob" cannot be dropped because some objects depend on it
ALTER TABLE t ADD COLUMN k serial;
SELECT relowner::regrole FROM pg_class WHERE relname = 't_k_seq';
--> ob
CREATE SEQUENCE lone;
ALTER SEQUENCE lone OWNED BY t.n;
--> ERROR 55000: sequence must have same owner as table it is linked to
ALTER ROLE oa RENAME TO oc;
SELECT relname, relowner::regrole FROM pg_class WHERE relname IN ('v', 's') ORDER BY 1;
--> s|oc
--> v|oc
SELECT relname, relkind, relowner::regrole, relacl FROM pg_class WHERE relname IN ('t', 't_id_seq', 't_pkey', 't_n', 'v', 'mv', 's', 'pair') ORDER BY relname;
--> mv|m|ob|NULL
--> pair|c|oc|NULL
--> s|S|oc|NULL
--> t|r|ob|{}
--> t_id_seq|S|ob|NULL
--> t_n|i|ob|NULL
--> t_pkey|i|ob|NULL
--> v|v|oc|NULL
SELECT has_table_privilege('oc', 'v', 'SELECT'), has_table_privilege('ob', 'v', 'SELECT'), has_table_privilege('ob', 'mv', 'UPDATE');
--> t|f|t
SELECT has_schema_privilege('ob', 'public', 'CREATE'), has_schema_privilege('ob', 'public', 'USAGE'), has_schema_privilege('oc', 'app', 'CREATE');
--> f|t|t
REASSIGN OWNED BY oc TO ob;
SELECT relname, relowner::regrole FROM pg_class WHERE relname IN ('v', 's', 't', 'mv') ORDER BY 1;
--> mv|ob
--> s|ob
--> t|ob
--> v|ob
SELECT nspname, nspowner::regrole FROM pg_namespace WHERE nspname IN ('app', 'own', 'ob') ORDER BY 1;
--> app|ob
--> ob|ob
--> own|ob
DROP ROLE oc;
DROP OWNED BY oc;
--> ERROR 42704: role "oc" does not exist
DROP ROLE oc;
--> ERROR 42704: role "oc" does not exist
DROP OWNED BY ob;
SELECT relname FROM pg_class WHERE relname IN ('t', 't_id_seq', 't_pkey', 't_n', 'v', 'mv', 's', 'pair') ORDER BY relname;
SELECT proname FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
SELECT typname FROM pg_type WHERE typname IN ('mood', 'pair', 'dom') ORDER BY typname;
SELECT nspname FROM pg_namespace WHERE nspname IN ('app', 'own', 'ob') ORDER BY 1;
DROP ROLE ob;
ALTER TABLE nothing OWNER TO claude;
--> ERROR 42P01: relation "nothing" does not exist
ALTER TABLE IF EXISTS nothing OWNER TO claude;
--> NOTICE: relation "nothing" does not exist, skipping
CREATE ROLE od;
CREATE TABLE a (id int PRIMARY KEY);
ALTER TABLE a OWNER TO od;
CREATE VIEW va AS SELECT * FROM a;
DROP OWNED BY od;
--> ERROR 2BP01: cannot drop table a because other objects depend on it
DROP OWNED BY od CASCADE;
--> NOTICE: drop cascades to view va
CREATE TABLE b (id int);
ALTER INDEX a_pkey OWNER TO od;
--> ERROR 42P01: relation "a_pkey" does not exist
CREATE INDEX b_id ON b (id);
ALTER INDEX b_id OWNER TO od;
--> WARNING: cannot change owner of index "b_id"
ALTER TYPE b OWNER TO od;
--> ERROR 42809: b is a table's row type
DROP ROLE od;
