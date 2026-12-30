CREATE ROLE owner_of_views;
CREATE ROLE reader;
CREATE TABLE notes (id INTEGER PRIMARY KEY, person TEXT, body TEXT);
INSERT INTO notes VALUES (1, 'reader', 'mine'), (2, 'owner_of_views', 'yours'), (3, 'reader', 'mine too');
ALTER TABLE notes ENABLE ROW LEVEL SECURITY;
CREATE POLICY own ON notes USING (person = current_user);
CREATE POLICY all_of_owner ON notes TO owner_of_views USING (true);
GRANT SELECT ON notes TO owner_of_views;
GRANT CREATE ON SCHEMA public TO owner_of_views;
SET ROLE owner_of_views;
CREATE VIEW by_owner AS SELECT id, body FROM notes;
CREATE VIEW by_reader WITH (security_invoker = true) AS SELECT id, body FROM notes;
CREATE VIEW over_reader AS SELECT id FROM by_reader;
CREATE VIEW reader_over_owner WITH (security_barrier, security_invoker) AS SELECT id FROM by_owner;
CREATE VIEW reader_over_reader WITH (security_invoker = true) AS SELECT id FROM by_reader;
GRANT SELECT ON by_owner, by_reader, over_reader, reader_over_owner, reader_over_reader TO reader;
SELECT relname, reloptions FROM pg_class WHERE relkind = 'v' AND relnamespace = 'public'::regnamespace ORDER BY 1;
--> by_owner|NULL
--> by_reader|{security_invoker=true}
--> over_reader|NULL
--> reader_over_owner|{security_barrier=true,security_invoker=true}
--> reader_over_reader|{security_invoker=true}
SET ROLE reader;
SELECT * FROM by_owner ORDER BY id;
--> 1|mine
--> 2|yours
--> 3|mine too
SELECT * FROM by_reader ORDER BY id;
--> ERROR 42501: permission denied for table notes
SELECT * FROM over_reader ORDER BY id;
--> ERROR 42501: permission denied for table notes
SELECT * FROM reader_over_owner ORDER BY id;
--> 1
--> 2
--> 3
SELECT * FROM reader_over_reader ORDER BY id;
--> ERROR 42501: permission denied for table notes
RESET ROLE;
GRANT SELECT (id, person) ON notes TO reader;
SET ROLE reader;
SELECT * FROM by_reader ORDER BY id;
--> ERROR 42501: permission denied for table notes
SELECT id FROM by_reader ORDER BY id;
--> ERROR 42501: permission denied for table notes
RESET ROLE;
GRANT SELECT ON notes TO reader;
SET ROLE reader;
SELECT * FROM by_owner ORDER BY id;
--> 1|mine
--> 2|yours
--> 3|mine too
SELECT * FROM by_reader ORDER BY id;
--> 1|mine
--> 3|mine too
SELECT * FROM over_reader ORDER BY id;
--> 1
--> 3
SELECT * FROM reader_over_owner ORDER BY id;
--> 1
--> 2
--> 3
SELECT * FROM reader_over_reader ORDER BY id;
--> 1
--> 3
SELECT r.id FROM by_reader r JOIN by_owner o USING (id) ORDER BY 1;
--> 1
--> 3
RESET ROLE;
GRANT UPDATE, DELETE, INSERT ON by_owner, by_reader TO reader;
GRANT UPDATE, DELETE, INSERT ON notes TO owner_of_views;
SET ROLE reader;
UPDATE by_reader SET body = 'new' WHERE id = 1;
--> ERROR 42501: permission denied for table notes
DELETE FROM by_reader WHERE id = 1;
--> ERROR 42501: permission denied for table notes
INSERT INTO by_reader VALUES (4, 'new');
--> ERROR 42501: permission denied for table notes
UPDATE by_owner SET body = 'new' WHERE id < 3 RETURNING id;
--> 1
--> 2
RESET ROLE;
GRANT UPDATE ON notes TO reader;
SET ROLE reader;
UPDATE by_reader SET body = 'newer' WHERE id = 3 RETURNING *;
--> 3|newer
UPDATE by_reader SET body = 'newer' WHERE id = 2 RETURNING *;
SET ROLE owner_of_views;
ALTER VIEW by_reader SET (security_invoker = false);
ALTER VIEW by_owner SET (security_invoker = true, check_option = local);
SELECT relname, reloptions FROM pg_class WHERE relname LIKE 'by%' ORDER BY 1;
--> by_owner|{security_invoker=true,check_option=local}
--> by_reader|{security_invoker=false}
SET ROLE reader;
SELECT * FROM by_reader ORDER BY id;
--> 1|new
--> 2|new
--> 3|newer
SELECT * FROM by_owner ORDER BY id;
--> 1|new
--> 3|newer
SET ROLE owner_of_views;
ALTER VIEW by_reader RESET (security_invoker);
ALTER VIEW by_owner RESET (check_option);
SELECT relname, reloptions FROM pg_class WHERE relname LIKE 'by%' ORDER BY 1;
--> by_owner|{security_invoker=true}
--> by_reader|NULL
ALTER VIEW by_owner RENAME TO renamed;
CREATE OR REPLACE VIEW by_reader WITH (security_invoker) AS SELECT id, body FROM notes;
SELECT relname, reloptions FROM pg_class WHERE relname IN ('by_reader', 'renamed') ORDER BY 1;
--> by_reader|{security_invoker=true}
--> renamed|{security_invoker=true}
CREATE OR REPLACE VIEW by_reader AS SELECT id, body FROM notes;
SELECT relname, reloptions FROM pg_class WHERE relname IN ('by_reader', 'renamed') ORDER BY 1;
--> by_reader|NULL
--> renamed|{security_invoker=true}
SET ROLE reader;
SELECT * FROM renamed ORDER BY id;
--> 1|new
--> 3|newer
SELECT * FROM by_reader ORDER BY id;
--> 1|new
--> 2|new
--> 3|newer
