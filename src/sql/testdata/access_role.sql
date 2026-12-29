CREATE ROLE chief SUPERUSER;
CREATE ROLE ann LOGIN CREATEROLE;
CREATE ROLE bob LOGIN;
CREATE ROLE crew;
CREATE ROLE nina NOINHERIT;
GRANT crew TO bob;
GRANT crew TO nina;
CREATE TABLE t (id INTEGER);
SET SESSION AUTHORIZATION bob;
GRANT crew TO ann;
--> ERROR 42501: permission denied to grant role "crew"
GRANT chief TO ann;
--> ERROR 42501: permission denied to grant role "chief"
REVOKE crew FROM nina;
--> ERROR 42501: permission denied to revoke role "crew"
ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO ann;
ALTER DEFAULT PRIVILEGES FOR ROLE ann GRANT SELECT ON TABLES TO bob;
--> ERROR 42501: permission denied to change default privileges
ALTER DEFAULT PRIVILEGES FOR ROLE crew GRANT SELECT ON TABLES TO bob;
DROP OWNED BY ann;
--> ERROR 42501: permission denied to drop objects
REASSIGN OWNED BY ann TO bob;
--> ERROR 42501: permission denied to reassign objects
REASSIGN OWNED BY bob TO ann;
--> ERROR 42501: must be able to SET ROLE "ann"
REASSIGN OWNED BY crew TO bob;
ALTER ROLE bob PASSWORD 'x';
ALTER ROLE bob NOLOGIN;
--> ERROR 42501: permission denied to alter role
ALTER ROLE bob RENAME TO nobody;
--> ERROR 0A000: session user cannot be renamed
ALTER ROLE ann PASSWORD 'x';
--> ERROR 42501: permission denied to alter role
DROP ROLE bob;
--> ERROR 42501: permission denied to drop role
DROP ROLE ann;
--> ERROR 42501: permission denied to drop role
CREATE ROLE new1;
--> ERROR 42501: permission denied to create role
RESET SESSION AUTHORIZATION;
SET SESSION AUTHORIZATION ann;
CREATE ROLE new1;
CREATE ROLE new2 SUPERUSER;
--> ERROR 42501: permission denied to create role
CREATE ROLE new2 CREATEDB;
--> ERROR 42501: permission denied to create role
CREATE ROLE new2 REPLICATION;
--> ERROR 42501: permission denied to create role
CREATE ROLE new2 BYPASSRLS;
--> ERROR 42501: permission denied to create role
CREATE ROLE new2 CREATEROLE;
ALTER ROLE new1 NOLOGIN;
ALTER ROLE new1 SUPERUSER;
--> ERROR 42501: permission denied to alter role
ALTER ROLE new1 CREATEDB;
--> ERROR 42501: permission denied to alter role
ALTER ROLE new1 NOCREATEDB;
--> ERROR 42501: permission denied to alter role
ALTER ROLE bob NOLOGIN;
--> ERROR 42501: permission denied to alter role
ALTER ROLE chief NOLOGIN;
--> ERROR 42501: permission denied to alter role
ALTER ROLE new1 RENAME TO new3;
ALTER ROLE bob RENAME TO new4;
--> ERROR 42501: permission denied to rename role
GRANT new3 TO bob;
GRANT crew TO bob;
--> ERROR 42501: permission denied to grant role "crew"
SET ROLE new3;
SELECT current_user, session_user;
--> new3|ann
RESET ROLE;
DROP ROLE bob;
--> ERROR 42501: permission denied to drop role
DROP ROLE chief;
--> ERROR 42501: permission denied to drop role
DROP ROLE ann;
--> ERROR 55006: current user cannot be dropped
DROP ROLE new3;
DROP ROLE new2;
SHOW is_superuser;
--> off
RESET SESSION AUTHORIZATION;
SHOW is_superuser;
--> on
SET SESSION AUTHORIZATION nina;
SELECT has_table_privilege('t', 'SELECT');
--> f
SET ROLE crew;
SELECT current_user, session_user;
--> crew|nina
RESET ALL;
SELECT current_user, session_user;
--> crew|nina
SET SESSION AUTHORIZATION nina;
SELECT current_user, session_user;
--> nina|nina
SET SESSION AUTHORIZATION crew;
RESET SESSION AUTHORIZATION;
SELECT current_user = session_user;
--> t
