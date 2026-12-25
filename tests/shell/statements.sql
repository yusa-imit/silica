-- Two statements on one line, a literal over several lines, and ';' in places where it ends nothing.
CREATE TABLE t (id INTEGER, a TEXT); INSERT INTO t VALUES (1, 'one'); -- the last one; really
INSERT INTO t VALUES (2, 'first;
  -- not a comment

  last  ');
/* a comment; with
   two lines */ INSERT INTO t
VALUES (3, 'three') ;; INSERT INTO t VALUES (4, 'four');
DELETE FROM t WEHRE id = 1;
SELECT count(*) AS rows_left, sum(length(a)) AS characters FROM t;
INSERT INTO t VALUES (5, 'no semicolon')
