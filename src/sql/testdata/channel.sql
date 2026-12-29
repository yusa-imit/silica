SELECT * FROM pg_listening_channels();
LISTEN jobs;
LISTEN "Other jobs";
LISTEN jobs;
SELECT * FROM pg_listening_channels() ORDER BY 1;
--> Other jobs
--> jobs
SELECT count(*) FROM pg_listening_channels() AS c(name) WHERE name LIKE '%jobs';
--> 2
NOTIFY others;
NOTIFY others, 'a text with ''quotes''';
NOTIFY others, $$another$$;
NOTIFY others, E'tab\t';
SELECT pg_notify('others', 'x') IS NULL;
--> f
SELECT pg_notify('others', NULL) IS NULL;
--> f
SELECT pg_notify('', 'x');
--> ERROR 22023: channel name cannot be empty
SELECT pg_notify(NULL, 'x');
--> ERROR 22023: channel name cannot be empty
SELECT pg_notify(repeat('a', 63), 'x') IS NULL;
--> f
SELECT pg_notify(repeat('a', 64), 'x');
--> ERROR 22023: channel name too long
SELECT pg_notify('others', repeat('a', 7999)) IS NULL;
--> f
SELECT pg_notify('others', repeat('a', 8000));
--> ERROR 22023: payload string too long
SELECT pg_notify('others');
--> ERROR 42883: function pg_notify(unknown) does not exist
SELECT pg_notification_queue_usage();
--> 0
SELECT pg_typeof(pg_notification_queue_usage());
--> double precision
SELECT pg_typeof(pg_listening_channels());
--> text
--> text
BEGIN READ ONLY;
LISTEN more;
NOTIFY others, 'x';
SELECT * FROM pg_listening_channels() ORDER BY 1;
--> Other jobs
--> jobs
COMMIT;
SELECT * FROM pg_listening_channels() ORDER BY 1;
--> Other jobs
--> jobs
--> more
BEGIN;
UNLISTEN *;
SELECT count(*) FROM pg_listening_channels();
--> 3
SAVEPOINT s;
LISTEN again;
ROLLBACK TO s;
COMMIT;
SELECT count(*) FROM pg_listening_channels();
--> 0
UNLISTEN nothing;
LISTEN aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;
--> NOTICE: identifier "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" will be truncated to "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SELECT length(name) FROM pg_listening_channels() AS c(name);
--> 63
UNLISTEN aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab;
--> NOTICE: identifier "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab" will be truncated to "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SELECT count(*) FROM pg_listening_channels();
--> 0
LISTEN "가나다라마바사아자차카타파하가나다라마바사아자차카타파하";
--> NOTICE: identifier "가나다라마바사아자차카타파하가나다라마바사아자차카타파하" will be truncated to "가나다라마바사아자차카타파하가나다라마바사"
SELECT length(name) FROM pg_listening_channels() AS c(name);
--> 21
DO $$ BEGIN LISTEN block; NOTIFY block, 'x'; PERFORM pg_notify('block', 'y'); UNLISTEN *; END $$;
DO $$ BEGIN EXECUTE format('NOTIFY %I, %L', 'a b', 'it''s'); EXECUTE 'LISTEN ' || quote_ident('A b'); END $$;
SELECT * FROM pg_listening_channels();
--> A b
CREATE FUNCTION tell(text) RETURNS void LANGUAGE sql AS 'NOTIFY jobs; SELECT pg_notify(''jobs'', $1)';
SELECT tell('x') IS NULL AS told;
--> t
CREATE FUNCTION hear() RETURNS void LANGUAGE sql AS 'LISTEN heard';
SELECT count(hear());
--> 0
SELECT * FROM pg_listening_channels() ORDER BY 1;
--> A b
--> heard
DISCARD ALL;
SELECT count(*) FROM pg_listening_channels();
--> 0
CREATE TABLE notify (listen INTEGER, unlisten INTEGER);
INSERT INTO notify VALUES (1, 2);
SELECT listen, unlisten FROM notify AS listen;
--> 1|2
DROP TABLE notify;
