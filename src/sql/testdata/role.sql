-- Roles, who belongs to whom, and the role of a session. See `answer_file_test.zig`.
CREATE ROLE z_plain;
CREATE USER z_user;
CREATE GROUP z_group;
CREATE ROLE z_all WITH SUPERUSER CREATEDB CREATEROLE NOINHERIT LOGIN REPLICATION BYPASSRLS CONNECTION LIMIT 5 ENCRYPTED PASSWORD 'x' VALID UNTIL '2030-01-01 00:00:00+00';
CREATE USER z_two PASSWORD NULL NOLOGIN;
CREATE ROLE z_in IN ROLE z_plain, z_group;
CREATE ROLE z_with ROLE z_user, z_two ADMIN z_all;
CREATE ROLE z_old IN GROUP z_group USER z_user;
SELECT rolname, rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin, rolreplication, rolbypassrls, rolconnlimit, rolvaliduntil FROM pg_roles WHERE rolname LIKE 'z\_%' ORDER BY rolname;
--> z_all|t|f|t|t|t|t|t|5|2030-01-01 00:00:00+00
--> z_group|f|t|f|f|f|f|f|-1|NULL
--> z_in|f|t|f|f|f|f|f|-1|NULL
--> z_old|f|t|f|f|f|f|f|-1|NULL
--> z_plain|f|t|f|f|f|f|f|-1|NULL
--> z_two|f|t|f|f|f|f|f|-1|NULL
--> z_user|f|t|f|f|t|f|f|-1|NULL
--> z_with|f|t|f|f|f|f|f|-1|NULL
SELECT r.rolname, m.rolname, admin_option FROM pg_auth_members a JOIN pg_roles r ON r.oid = a.roleid JOIN pg_roles m ON m.oid = a.member WHERE m.rolname LIKE 'z\_%' ORDER BY 1, 2;
--> z_group|z_in|f
--> z_group|z_old|f
--> z_old|z_user|f
--> z_plain|z_in|f
--> z_with|z_all|t
--> z_with|z_two|f
--> z_with|z_user|f
CREATE ROLE z_plain;
--> ERROR 42710: role "z_plain" already exists
CREATE ROLE z_x LOGIN NOLOGIN;
--> ERROR 42601: conflicting or redundant options
CREATE ROLE z_x LOGIN LOGIN;
--> ERROR 42601: conflicting or redundant options
CREATE ROLE z_x CONNECTION LIMIT -2;
--> ERROR 22023: invalid connection limit: -2
CREATE ROLE z_x VALID UNTIL 'someday';
--> ERROR 22007: invalid input syntax for type timestamp with time zone: "someday"
CREATE ROLE z_x IN ROLE nix;
--> ERROR 42704: role "nix" does not exist
CREATE ROLE z_x FLY;
--> ERROR 42601: unrecognized role option "fly"
CREATE ROLE z_x UNENCRYPTED PASSWORD 'x';
--> ERROR 0A000: UNENCRYPTED PASSWORD is no longer supported
CREATE ROLE public;
--> ERROR 42939: role name "public" is reserved
CREATE ROLE none;
--> ERROR 42939: role name "none" is reserved
CREATE ROLE "public";
--> ERROR 42939: role name "public" is reserved
CREATE ROLE pg_x;
--> ERROR 42939: role name "pg_x" is reserved
CREATE ROLE current_user;
--> ERROR 42939: CURRENT_USER cannot be used as a role name here
DROP USER z_x;
--> ERROR 42704: role "z_x" does not exist
ALTER ROLE z_plain LOGIN CREATEDB CONNECTION LIMIT 3;
ALTER USER z_user WITH NOLOGIN PASSWORD 'abc';
ALTER ROLE z_user PASSWORD NULL;
ALTER ROLE z_user PASSWORD '';
--> NOTICE: empty string is not a valid password, clearing password
ALTER ROLE z_user PASSWORD 'a' PASSWORD NULL;
--> ERROR 42601: conflicting or redundant options
SHOW password_encryption;
--> scram-sha-256
ALTER ROLE nix LOGIN;
--> ERROR 42704: role "nix" does not exist
ALTER ROLE z_plain;
ALTER GROUP z_group ADD USER z_user, z_two;
ALTER GROUP z_group DROP USER z_two;
ALTER ROLE z_plain RENAME TO z_simple;
ALTER USER z_simple RENAME TO z_user;
--> ERROR 42710: role "z_user" already exists
ALTER ROLE nix RENAME TO z_9;
--> ERROR 42704: role "nix" does not exist
ALTER ROLE z_simple RENAME TO pg_9;
--> ERROR 42939: role name "pg_9" is reserved
SELECT rolname, rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin, rolreplication, rolbypassrls, rolconnlimit, rolvaliduntil FROM pg_roles WHERE rolname LIKE 'z\_%' ORDER BY rolname;
--> z_all|t|f|t|t|t|t|t|5|2030-01-01 00:00:00+00
--> z_group|f|t|f|f|f|f|f|-1|NULL
--> z_in|f|t|f|f|f|f|f|-1|NULL
--> z_old|f|t|f|f|f|f|f|-1|NULL
--> z_simple|f|t|f|t|t|f|f|3|NULL
--> z_two|f|t|f|f|f|f|f|-1|NULL
--> z_user|f|t|f|f|f|f|f|-1|NULL
--> z_with|f|t|f|f|f|f|f|-1|NULL
SELECT r.rolname, m.rolname, admin_option FROM pg_auth_members a JOIN pg_roles r ON r.oid = a.roleid JOIN pg_roles m ON m.oid = a.member WHERE m.rolname LIKE 'z\_%' ORDER BY 1, 2;
--> z_group|z_in|f
--> z_group|z_old|f
--> z_group|z_user|f
--> z_old|z_user|f
--> z_simple|z_in|f
--> z_with|z_all|t
--> z_with|z_two|f
--> z_with|z_user|f
GRANT z_simple TO PUBLIC;
--> ERROR 42704: role "public" does not exist
GRANT public TO z_simple;
--> ERROR 42704: role "public" does not exist
GRANT z_simple, z_group TO z_all, z_two;
GRANT z_simple TO z_all WITH ADMIN OPTION;
GRANT z_all TO z_simple;
--> ERROR 0LP01: role "z_all" is a member of role "z_simple"
GRANT z_all TO z_all;
--> ERROR 0LP01: role "z_all" is a member of role "z_all"
GRANT z_group TO CURRENT_USER;
GRANT z_user TO z_two WITH ADMIN TRUE;
GRANT z_user TO z_two WITH ADMIN FALSE;
GRANT z_user TO z_in GRANTED BY CURRENT_USER;
REVOKE ADMIN OPTION FOR z_simple FROM z_all;
REVOKE z_simple, z_group FROM z_two CASCADE;
REVOKE z_simple FROM nix;
--> ERROR 42704: role "nix" does not exist
REVOKE nix FROM z_all;
--> ERROR 42704: role "nix" does not exist
SELECT r.rolname, m.rolname, admin_option FROM pg_auth_members a JOIN pg_roles r ON r.oid = a.roleid JOIN pg_roles m ON m.oid = a.member WHERE m.rolname LIKE 'z\_%' ORDER BY 1, 2;
--> z_group|z_all|f
--> z_group|z_in|f
--> z_group|z_old|f
--> z_group|z_user|f
--> z_old|z_user|f
--> z_simple|z_all|f
--> z_simple|z_in|f
--> z_user|z_in|f
--> z_user|z_two|f
--> z_with|z_all|t
--> z_with|z_two|f
--> z_with|z_user|f
SELECT pg_has_role('z_all', 'z_simple', 'MEMBER'), pg_has_role('z_simple', 'z_all', 'USAGE');
--> t|f
CREATE TABLE t (id int);
GRANT SELECT ON t TO z_group;
SELECT has_table_privilege('z_group', 't', 'SELECT'), has_table_privilege('z_user', 't', 'SELECT'), has_table_privilege('z_two', 't', 'SELECT'), has_table_privilege('z_all', 't', 'INSERT');
--> t|t|t|t
SELECT has_table_privilege('nix', 't', 'SELECT');
--> ERROR 42704: role "nix" does not exist
SELECT has_table_privilege('z_group', 'nix', 'SELECT');
--> ERROR 42P01: relation "nix" does not exist
SELECT has_table_privilege('z_group', 't', 'FLY');
--> ERROR 22023: unrecognized privilege type: "FLY"
SELECT has_table_privilege('z_group', 't', 'INSERT, SELECT'), has_table_privilege('z_group', 't', 'SELECT WITH GRANT OPTION');
--> t|f
DROP ROLE z_simple, z_group;
--> ERROR 2BP01: role "z_group" cannot be dropped because some objects depend on it
DROP ROLE z_simple, nix;
--> ERROR 42704: role "nix" does not exist
DROP ROLE IF EXISTS z_simple, nix;
--> NOTICE: role "nix" does not exist, skipping
DROP ROLE CURRENT_USER;
--> ERROR 22023: cannot use special role specifier in DROP ROLE
DROP ROLE public;
--> ERROR 22023: cannot use special role specifier in DROP ROLE
DROP TABLE t;
DROP ROLE z_group;
DROP USER z_user;
DROP GROUP IF EXISTS z_two, z_in, z_with, z_old;
SELECT rolname FROM pg_roles WHERE rolname LIKE 'z\_%' ORDER BY rolname;
--> z_all
SELECT count(*) FROM pg_auth_members a WHERE NOT EXISTS (SELECT 1 FROM pg_roles r WHERE r.oid = a.roleid) OR NOT EXISTS (SELECT 1 FROM pg_roles m WHERE m.oid = a.member);
--> 0
DROP ROLE z_all;
SELECT current_user = session_user, current_role = current_user;
--> t|t
SHOW role;
--> none
SET ROLE NONE;
SET ROLE z_nix;
--> ERROR 22023: role "z_nix" does not exist
RESET ROLE;
SET SESSION AUTHORIZATION DEFAULT;
SET SESSION AUTHORIZATION z_nix;
--> ERROR 22023: role "z_nix" does not exist
RESET SESSION AUTHORIZATION;
SET SESSION ROLE NONE;
SET role = 'none';
