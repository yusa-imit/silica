CREATE TABLE w (id int);
CREATE TYPE pr AS (r regclass, n int);
CREATE TABLE ps (a pr, b regclass[], c pr[], d regtype, e regclass);
INSERT INTO ps (a) VALUES (ROW('w',1));
INSERT INTO ps (b) VALUES (ARRAY['w']);
INSERT INTO ps (c) VALUES (ARRAY[ROW('w',2)::pr]);
INSERT INTO ps VALUES ('(w,1)', '{w,ps}', '{"(w,2)"}', 'text', 'w');
INSERT INTO ps (a) VALUES ('(nothing,1)');
--> ERROR 42P01: relation "nothing" does not exist
INSERT INTO ps (b) VALUES ('{nothing}');
--> ERROR 42P01: relation "nothing" does not exist
INSERT INTO ps (b) VALUES ('{w');
--> ERROR 22P02: malformed array literal: "{w"
SELECT '(w,1)'::pr, ROW('w',1)::pr, '{"(w,2)"}'::pr[], ('(w,1)'::pr).r;
--> (w,1)|(w,1)|{"(w,2)"}|w
SELECT CAST('{w}' AS regclass[]), ('{w}'::regclass[])[1], '{{w,ps},{ps,w}}'::regclass[];
--> {w}|w|{{w,ps},{ps,w}}
SELECT unnest('{w,ps}'::regclass[]);
--> w
--> ps
SELECT ARRAY['w'::regclass], ARRAY['w']::regclass[], '{int4,text}'::regtype[];
--> {w}|{w}|{integer,text}
SELECT '{w}'::regclass[]::text, '{w}'::regclass[]::text[], '{int4,text}'::regtype[]::text[];
--> {w}|{w}|{integer,text}
SELECT '{w}'::regclass[] || 'ps', '{w}'::regclass[] || '{ps}';
--> ERROR 22P02: malformed array literal: "ps"
SELECT '{(0,1),(3,4)}'::tid[], '{(0,1)}'::tid[] = ARRAY['(0,1)'::tid];
--> ERROR 22P02: invalid input syntax for type tid: "(0"
SELECT '{nothing}'::regclass[];
--> ERROR 42P01: relation "nothing" does not exist
SELECT '{w'::regclass[];
--> ERROR 22P02: malformed array literal: "{w"
SELECT array_length('{w,ps}'::regclass[], 1), cardinality('{int4}'::regtype[]);
--> 2|1
SELECT relname FROM pg_class WHERE oid = ANY ('{w,ps}'::regclass[]) ORDER BY 1;
--> ps
--> w
SELECT coalesce(NULL::pr, '(w,9)');
--> (w,9)
UPDATE ps SET a = '(w,1)';
UPDATE ps SET a = ROW('w', 5);
UPDATE ps SET b = '{w,ps}';
UPDATE ps SET c = '{"(ps,3)"}';
UPDATE ps SET e = 'w', d = 'int4';
SELECT DISTINCT * FROM ps;
--> (w,5)|{w,ps}|{"(ps,3)"}|integer|w
SELECT count(*) FROM ps WHERE a = '(w,5)';
--> ERROR 0A000: input of anonymous composite types is not implemented
SELECT count(*) FROM ps WHERE c = '{"(ps,3)"}';
--> 4
SELECT count(*) FROM ps WHERE b = '{w,ps}';
--> 4
CREATE TYPE qr AS (r int, n int);
CREATE TYPE qx AS (z int, q text);
CREATE TABLE qs (a qr, c qr[]);
INSERT INTO qs VALUES ('(1,2)', '{"(1,3)"}');
SELECT count(*) FROM qs WHERE a = '(1,2)';
--> ERROR 0A000: input of anonymous composite types is not implemented
SELECT count(*) FROM qs WHERE c <> '{}';
--> 1
SELECT count(*) FROM qs WHERE '{"(1,3)"}' = c;
--> 1
SELECT count(*) FROM qs WHERE c = '{"(1,x)"}';
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT count(*) FROM qs WHERE c @> '{"(1,3)"}';
--> 1
SELECT count(*) FROM qs WHERE c IN ('{"(1,3)"}', '{}');
--> 1
SELECT c || '{"(5,6)"}', c || ROW(1,2)::qr, ROW(1,2)::qr || c, c || c FROM qs;
--> {"(1,3)","(5,6)"}|{"(1,3)","(1,2)"}|{"(1,2)","(1,3)"}|{"(1,3)","(1,3)"}
SELECT c || '(5,6)' FROM qs;
--> ERROR 22P02: malformed array literal: "(5,6)"
SELECT '(1,2)' || c FROM qs;
--> ERROR 22P02: malformed array literal: "(1,2)"
SELECT array_append(c, '(5,6)'), array_append(c, ROW(1,2)::qr), array_append(c, NULL) FROM qs;
--> {"(1,3)","(5,6)"}|{"(1,3)","(1,2)"}|{"(1,3)",NULL}
SELECT array_prepend('(3,4)', c), array_cat(c, '{"(3,4)"}'), array_remove(c, '(1,3)') FROM qs;
--> {"(3,4)","(1,3)"}|{"(1,3)","(3,4)"}|{}
SELECT array_replace(c, '(1,3)', '(9,9)'), array_positions(c, '(1,3)'), array_position(c, '(1,3)') FROM qs;
--> {"(9,9)"}|{1}|1
SELECT array_append(c, '(1,2') FROM qs;
--> ERROR 22P02: malformed record literal: "(1,2"
SELECT array_append(c, 5) FROM qs;
--> ERROR 42883: function array_append(qr[], integer) does not exist
SELECT coalesce(c, '{}'), CASE WHEN true THEN '{"(7,8)"}' ELSE c END FROM qs;
--> {"(1,3)"}|{"(7,8)"}
SELECT c FROM qs UNION SELECT '{"(8,9)"}' ORDER BY 1;
--> {"(1,3)"}
--> {"(8,9)"}
SELECT array_append(c, ROW(1,2)::qx) FROM qs;
--> ERROR 42883: function array_append(qr[], qx) does not exist
SELECT c = '{"(1,3)"}'::qx[] FROM qs;
--> ERROR 42883: operator does not exist: qr[] = qx[]
SELECT c || ARRAY[ROW(1,'2')::qx] FROM qs;
--> ERROR 42883: operator does not exist: qr[] || qx[]
SELECT c || ROW(1,'2')::qx FROM qs;
--> ERROR 42883: operator does not exist: qr[] || qx
