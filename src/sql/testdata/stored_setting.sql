CREATE ROLE ann LOGIN;
CREATE ROLE boss CREATEROLE LOGIN;
CREATE ROLE grp;
GRANT grp TO boss WITH ADMIN OPTION;
ALTER ROLE ann SET search_path = app, public;
ALTER ROLE ann SET statement_timeout TO '5s';
ALTER ROLE ann SET timezone TO 'Asia/Seoul';
ALTER ROLE ann SET nothing = 1;
--> ERROR 42704: unrecognized configuration parameter "nothing"
ALTER ROLE ann SET statement_timeout = 'abc';
--> ERROR 22023: invalid value for parameter "statement_timeout": "abc"
ALTER ROLE ann SET server_version = '1';
--> ERROR 55P02: parameter "server_version" cannot be changed
ALTER ROLE nobody SET timezone = 'UTC';
--> ERROR 42704: role "nobody" does not exist
ALTER ROLE nobody RESET ALL;
--> ERROR 42704: role "nobody" does not exist
ALTER USER ann SET work_mem = '8MB';
ALTER ROLE ALL SET lock_timeout = '1s';
SELECT rolname, rolconfig FROM pg_roles WHERE rolname IN ('ann', 'grp') ORDER BY 1;
--> ann|{"search_path=app, public",statement_timeout=5s,TimeZone=Asia/Seoul,work_mem=8MB}
--> grp|NULL
SELECT usename, useconfig FROM pg_user WHERE usename = 'ann';
--> ann|{"search_path=app, public",statement_timeout=5s,TimeZone=Asia/Seoul,work_mem=8MB}
SELECT setrole::regrole, setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> -|{lock_timeout=1s}
--> ann|{"search_path=app, public",statement_timeout=5s,TimeZone=Asia/Seoul,work_mem=8MB}
ALTER ROLE ann RESET timezone;
ALTER ROLE ann RESET nothing;
--> ERROR 42704: unrecognized configuration parameter "nothing"
ALTER ROLE ann RESET a.zz;
ALTER ROLE ann SET statement_timeout TO DEFAULT;
SET search_path = app, "My app";
ALTER ROLE ann SET search_path FROM CURRENT;
RESET search_path;
ALTER ROLE ann SET statement_timeout FROM CURRENT;
ALTER ROLE ann SET nothing FROM CURRENT;
--> ERROR 42704: unrecognized configuration parameter "nothing"
SELECT setrole::regrole, setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> -|{lock_timeout=1s}
--> ann|{"search_path=app, \"My app\"",work_mem=8MB,statement_timeout=0}
SET ROLE ann;
SHOW work_mem;
--> 4MB
ALTER ROLE ann SET work_mem = '5MB';
ALTER ROLE grp SET work_mem = '5MB';
--> ERROR 42501: permission denied to alter role
ALTER ROLE grp RESET ALL;
--> ERROR 42501: permission denied to alter role
ALTER ROLE ALL SET work_mem = '5MB';
--> ERROR 42501: permission denied to alter setting
ALTER ROLE ALL RESET ALL;
--> ERROR 42501: permission denied to alter setting
ALTER ROLE ann SET a.c = 5;
--> ERROR 42501: permission denied to set parameter "a.c"
RESET ROLE;
SELECT setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> {lock_timeout=1s}
--> {"search_path=app, \"My app\"",work_mem=5MB,statement_timeout=0}
SET ROLE ann;
ALTER ROLE ann RESET ALL;
RESET ROLE;
SET ROLE boss;
ALTER ROLE grp SET work_mem = '6MB';
ALTER ROLE grp SET a.c = 6;
--> ERROR 42501: permission denied to set parameter "a.c"
ALTER ROLE ann SET work_mem = '6MB';
--> ERROR 42501: permission denied to alter role
RESET ROLE;
SELECT setrole::regrole, setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> -|{lock_timeout=1s}
--> grp|{work_mem=6MB}
ALTER ROLE ann SET role = 'grp';
ALTER ROLE ann SET TIME ZONE 'UTC';
ALTER ROLE ann SET NAMES 'UTF8';
ALTER ROLE ann SET "a.b" = 'x=y';
ALTER ROLE ann SET a.b = 'x y';
ALTER ROLE ann SET search_path TO "$user", 'My app', x;
SELECT unnest(rolconfig) FROM pg_roles WHERE rolname = 'ann';
--> role=grp
--> TimeZone=UTC
--> client_encoding=UTF8
--> a.b=x y
--> search_path="$user", "My app", x
ALTER ROLE ann SET search_path TO '';
ALTER ROLE ann RESET a.b;
SELECT unnest(rolconfig) FROM pg_roles WHERE rolname = 'ann';
--> role=grp
--> TimeZone=UTC
--> client_encoding=UTF8
--> search_path=""
ALTER ROLE ann RENAME TO bea;
ALTER ROLE ALL RESET ALL;
SELECT setrole::regrole, setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> bea|{role=grp,TimeZone=UTC,client_encoding=UTF8,"search_path=\"\""}
--> grp|{work_mem=6MB}
DROP ROLE bea, boss;
SELECT setrole::regrole, setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> grp|{work_mem=6MB}
BEGIN;
ALTER ROLE grp RESET ALL;
ROLLBACK;
SELECT setrole::regrole, setconfig FROM pg_db_role_setting ORDER BY setrole::regrole::text;
--> grp|{work_mem=6MB}
DROP ROLE grp;
SELECT count(*) FROM pg_db_role_setting;
--> 0
