CREATE TABLE lg (id int, rels regclass[]);
CREATE TABLE w (id int);
INSERT INTO lg VALUES (1, '{w,lg}');
SELECT array_append(rels, 'w') FROM lg;
--> {w,lg,w}
SELECT rels || 'w' FROM lg;
--> ERROR 22P02: malformed array literal: "w"
SELECT array_prepend('w', rels), array_position(rels, 'lg'), array_remove(rels, 'w'), array_replace(rels, 'w', 'lg') FROM lg;
--> {w,w,lg}|2|{lg}|{lg,lg}
SELECT rels @> ARRAY['w'::regclass], 'w'::regclass = ANY (rels) FROM lg;
--> t|t
CREATE TABLE d (id int, r regclass DEFAULT 'w', rs regclass[] DEFAULT '{w}', t regtype DEFAULT 'int4'::regtype, x text DEFAULT 'w'::regclass);
INSERT INTO d (id) VALUES (1) RETURNING *;
--> 1|w|{w}|integer|w
INSERT INTO d VALUES (2, DEFAULT, DEFAULT, DEFAULT, 'w'::regclass) RETURNING *;
--> 2|w|{w}|integer|w
ALTER TABLE d ADD y regclass DEFAULT 'lg';
SELECT * FROM d;
--> 1|w|{w}|integer|w|lg
--> 2|w|{w}|integer|w|lg
ALTER TABLE d ALTER r TYPE text;
SELECT * FROM d;
--> 1|w|{w}|integer|w|lg
--> 2|w|{w}|integer|w|lg
SELECT * FROM d;
--> 1|w|{w}|integer|w|lg
--> 2|w|{w}|integer|w|lg
SELECT * FROM d;
--> 1|w|{w}|integer|w|lg
--> 2|w|{w}|integer|w|lg
CREATE TABLE e (r regclass CHECK (r <> 'lg'::regclass), t regtype CHECK (t IN ('int4'::regtype, 'text'::regtype)));
INSERT INTO e VALUES ('lg', 'int4');
--> ERROR 23514: new row for relation "e" violates check constraint "e_r_check"
INSERT INTO e VALUES ('w', 'int8');
--> ERROR 23514: new row for relation "e" violates check constraint "e_t_check"
INSERT INTO e VALUES ('w', 'text') RETURNING e;
--> (w,text)
CREATE DOMAIN tab AS regclass CHECK (VALUE <> 'lg'::regclass);
SELECT 'w'::tab, 'w'::tab::text;
--> w|w
SELECT 'lg'::tab;
--> ERROR 23514: value for domain tab violates check constraint "tab_check"
CREATE INDEX ON e (r);
SELECT * FROM e WHERE r = 'w'::regclass;
--> w|text
CREATE UNIQUE INDEX ON e (r);
INSERT INTO e VALUES ('w', 'text');
--> ERROR 23505: duplicate key value violates unique constraint "e_r_idx1"
CREATE TABLE g (r regclass GENERATED ALWAYS AS ('w'::regclass) STORED, t text GENERATED ALWAYS AS ('int4'::regtype::text) STORED, i int);
--> ERROR 42P17: generation expression is not immutable
INSERT INTO g (i) VALUES (1) RETURNING *;
--> ERROR 42P01: relation "g" does not exist
