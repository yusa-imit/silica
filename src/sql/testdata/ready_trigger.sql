CREATE TABLE t (id int, a text, b varchar(30), v tsvector, cfg regconfig, n int, d date);
CREATE TRIGGER x BEFORE INSERT OR UPDATE ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.english', a, b);
INSERT INTO t (id, a, b) VALUES (1, 'The quick foxes', 'jumped over'), (2, NULL, 'dogs dogs'), (3, NULL, NULL);
SELECT id, v FROM t ORDER BY id;
--> 1|'fox':3 'jump':4 'quick':2
--> 2|'dog':1,2
--> 3|
UPDATE t SET a = 'lazy cats' WHERE id = 1 RETURNING v;
--> 'cat':2 'jump':3 'lazi':1
UPDATE t SET n = 5 WHERE id = 1 RETURNING v;
--> 'cat':2 'jump':3 'lazi':1
UPDATE t SET v = NULL, n = 5 WHERE id = 1 RETURNING v;
--> NULL
UPDATE t SET a = a WHERE id = 1 RETURNING v;
--> 'cat':2 'jump':3 'lazi':1
SELECT pg_get_triggerdef(oid) FROM pg_trigger WHERE tgname = 'x';
--> CREATE TRIGGER x BEFORE INSERT OR UPDATE ON public.t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger('v', 'pg_catalog.english', 'a', 'b')
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger_column(v, cfg, a);
INSERT INTO t (id, a, cfg) VALUES (4, 'running dogs', 'english'), (5, 'running dogs', 'simple') RETURNING id, v;
--> 4|'dog':2 'run':1
--> 5|'dogs':2 'running':1
INSERT INTO t (id, a) VALUES (6, 'running dogs');
--> ERROR 22004: configuration column "cfg" must not be null
DROP TRIGGER x ON t;
CREATE TRIGGER x AFTER INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.english', a, b);
INSERT INTO t (id) VALUES (7);
--> ERROR XX000: tsvector_update_trigger: must be fired BEFORE event
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.english', a, b);
INSERT INTO t (id) VALUES (7);
--> ERROR XX000: tsvector_update_trigger: must be fired for row
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE DELETE ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.english', a, b);
DELETE FROM t WHERE id = 1;
--> ERROR XX000: tsvector_update_trigger: must be fired for INSERT or UPDATE
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'english', a);
INSERT INTO t (id) VALUES (7);
--> ERROR 22023: text search configuration name "english" must be schema-qualified
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.klingon', a);
INSERT INTO t (id) VALUES (7);
--> ERROR 42704: text search configuration "pg_catalog.klingon" does not exist
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(w, 'pg_catalog.english', a);
INSERT INTO t (id) VALUES (7);
--> ERROR 42703: tsvector column "w" does not exist
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(a, 'pg_catalog.english', a);
INSERT INTO t (id) VALUES (7);
--> ERROR 42804: column "a" is not of tsvector type
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.english', n);
INSERT INTO t (id) VALUES (7);
--> ERROR 42804: column "n" is not of a character type
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v, 'pg_catalog.english', zz);
INSERT INTO t (id) VALUES (7);
--> ERROR 42703: column "zz" does not exist
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger(v);
INSERT INTO t (id) VALUES (7);
--> ERROR XX000: tsvector_update_trigger: arguments must be tsvector_field, ts_config, text_field1, ...)
DROP TRIGGER x ON t;
CREATE TRIGGER x BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tsvector_update_trigger_column(v, q, a);
INSERT INTO t (id) VALUES (7);
--> ERROR 42703: configuration column "q" does not exist
DROP TRIGGER x ON t;
CREATE TABLE u (id int, a text);
INSERT INTO u VALUES (1, 'x'), (2, NULL), (3, 'z');
CREATE TRIGGER z BEFORE UPDATE ON u FOR EACH ROW EXECUTE FUNCTION suppress_redundant_updates_trigger();
UPDATE u SET a = a;
UPDATE u SET a = 'x' RETURNING *;
--> 2|x
--> 3|x
UPDATE u SET a = 'x' RETURNING *;
DROP TRIGGER z ON u;
CREATE TRIGGER z BEFORE INSERT ON u FOR EACH ROW EXECUTE FUNCTION suppress_redundant_updates_trigger();
INSERT INTO u VALUES (4);
--> ERROR 39P01: suppress_redundant_updates_trigger: must be called on update
DROP TRIGGER z ON u;
CREATE TRIGGER z AFTER UPDATE ON u FOR EACH ROW EXECUTE FUNCTION suppress_redundant_updates_trigger();
UPDATE u SET a = 'x';
--> ERROR 39P01: suppress_redundant_updates_trigger: must be called before update
DROP TRIGGER z ON u;
CREATE TRIGGER z BEFORE UPDATE ON u FOR EACH STATEMENT EXECUTE FUNCTION suppress_redundant_updates_trigger();
UPDATE u SET a = 'x';
--> ERROR 39P01: suppress_redundant_updates_trigger: must be called for each row
DROP TRIGGER z ON u;
CREATE TRIGGER z BEFORE UPDATE ON u FOR EACH ROW EXECUTE FUNCTION pg_catalog.suppress_redundant_updates_trigger();
CREATE TRIGGER y BEFORE UPDATE ON u FOR EACH ROW EXECUTE FUNCTION lower();
--> ERROR 42883: function lower() does not exist
CREATE TRIGGER y BEFORE UPDATE ON u FOR EACH ROW EXECUTE FUNCTION nothing();
--> ERROR 42883: function nothing() does not exist
CREATE TABLE m (id int, a text, at timestamp, atz timestamptz);
INSERT INTO m VALUES (1, 'x');
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
--> ERROR 42883: function moddatetime() does not exist
CREATE EXTENSION moddatetime;
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
CREATE TRIGGER r BEFORE UPDATE ON m FOR EACH ROW EXECUTE PROCEDURE public.moddatetime('atz');
UPDATE m SET a = 'y' RETURNING id, a, at = now(), atz = now();
--> 1|y|t|t
SELECT at = atz, at IS NULL FROM m;
--> t|f
SELECT tgname, pg_get_triggerdef(oid) FROM pg_trigger WHERE tgrelid = 'm'::regclass ORDER BY 1;
--> q|CREATE TRIGGER q BEFORE UPDATE ON public.m FOR EACH ROW EXECUTE FUNCTION moddatetime('at')
--> r|CREATE TRIGGER r BEFORE UPDATE ON public.m FOR EACH ROW EXECUTE FUNCTION moddatetime('atz')
DROP EXTENSION moddatetime;
--> ERROR 2BP01: cannot drop extension moddatetime because other objects depend on it
DROP TRIGGER q ON m;
DROP TRIGGER r ON m;
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(a);
UPDATE m SET a = 'z';
--> ERROR 09000: attribute "a" of "m" must be type TIMESTAMP or TIMESTAMPTZ
DROP TRIGGER q ON m;
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(b);
UPDATE m SET a = 'z';
--> ERROR 09000: "m" has no attribute "b"
DROP TRIGGER q ON m;
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at, atz);
UPDATE m SET a = 'z';
--> ERROR XX000: moddatetime (m): A single argument was expected
DROP TRIGGER q ON m;
CREATE TRIGGER q AFTER UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
UPDATE m SET a = 'z';
--> ERROR XX000: moddatetime: must be fired before event
DROP TRIGGER q ON m;
CREATE TRIGGER q BEFORE UPDATE ON m EXECUTE FUNCTION moddatetime(at);
UPDATE m SET a = 'z';
--> ERROR XX000: moddatetime: must be fired for row
DROP TRIGGER q ON m;
CREATE TRIGGER q BEFORE INSERT ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
INSERT INTO m VALUES (2);
--> ERROR XX000: moddatetime: cannot process INSERT events
DROP TRIGGER q ON m;
CREATE TRIGGER q BEFORE DELETE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
DELETE FROM m;
--> ERROR XX000: moddatetime: cannot process DELETE events
DROP EXTENSION moddatetime CASCADE;
--> NOTICE: drop cascades to trigger q on table m
CREATE SCHEMA extensions;
CREATE EXTENSION moddatetime SCHEMA extensions;
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
--> ERROR 42883: function moddatetime() does not exist
CREATE TRIGGER q BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION extensions.moddatetime(at);
UPDATE m SET a = 'k' RETURNING at = now();
--> t
SET search_path = public, extensions;
CREATE TRIGGER r BEFORE UPDATE ON m FOR EACH ROW EXECUTE FUNCTION moddatetime(atz);
UPDATE m SET a = 'k' RETURNING atz = now();
--> t
SET search_path = '';
CREATE TRIGGER s BEFORE UPDATE ON public.m FOR EACH ROW EXECUTE FUNCTION suppress_redundant_updates_trigger();
CREATE TRIGGER s BEFORE UPDATE ON public.m FOR EACH ROW EXECUTE FUNCTION nothing();
--> ERROR 42883: function nothing() does not exist
CREATE TRIGGER s BEFORE UPDATE ON public.m FOR EACH ROW EXECUTE FUNCTION moddatetime(at);
--> ERROR 42883: function moddatetime() does not exist
DROP EXTENSION moddatetime;
--> ERROR 2BP01: cannot drop extension moddatetime because other objects depend on it
DROP EXTENSION moddatetime CASCADE;
--> NOTICE: drop cascades to 2 other objects
