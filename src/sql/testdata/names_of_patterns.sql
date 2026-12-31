CREATE TABLE visits (id INTEGER, at INTEGER, page TEXT);
INSERT INTO visits VALUES (1, 1, 'home'), (1, 2, NULL), (1, 3, 'cart'), (2, 1, NULL), (2, 2, 'help');
CREATE FUNCTION first_step(a anyelement, b anyelement) RETURNS anyelement LANGUAGE sql IMMUTABLE STRICT AS 'SELECT $1';
CREATE FUNCTION last_step(a anyelement, b anyelement) RETURNS anyelement LANGUAGE sql IMMUTABLE STRICT AS 'SELECT $2';
CREATE AGGREGATE first(anyelement) (sfunc = first_step, stype = anyelement);
CREATE AGGREGATE last(anyelement) (sfunc = last_step, stype = anyelement);
SELECT id, first(page ORDER BY at), last(page ORDER BY at), last(at) FROM visits GROUP BY id ORDER BY id;
--> 1|home|cart|3
--> 2|help|help|2
SELECT id, at, first(page) OVER (PARTITION BY id ORDER BY at) FROM visits ORDER BY id, at;
--> 1|1|home
--> 1|2|home
--> 1|3|home
--> 2|1|NULL
--> 2|2|help
CREATE FUNCTION next(i INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT i + 1';
CREATE FUNCTION prev(i INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT i - 1';
SELECT next(1), prev(1), next(prev(5));
--> 2|0|5
SELECT classifier(1);
--> ERROR 42883: function classifier(integer) does not exist
SELECT match_number();
--> ERROR 42883: function match_number() does not exist
SELECT id FROM visits match_recognize ORDER BY match_recognize.id, at LIMIT 1;
--> 1
SELECT * FROM visits MATCH_RECOGNIZE (PATTERN (a+) DEFINE a AS a.id > 0);
--> ERROR 42601: syntax error at or near "("
