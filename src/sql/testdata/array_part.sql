SELECT (ARRAY[1,2,3,4])[2:3];
--> {2,3}
SELECT ('{1,2,3,4}'::int[])[2:3], ('{1,2,3,4}'::int[])[:2], ('{1,2,3,4}'::int[])[3:], ('{1,2,3,4}'::int[])[:];
--> {2,3}|{1,2}|{3,4}|{1,2,3,4}
SELECT ('{1,2,3,4}'::int[])[0:1], ('{1,2,3,4}'::int[])[3:2], ('{1,2,3,4}'::int[])[7:9], ('{1,2,3,4}'::int[])[NULL:2];
--> {1}|{}|{}|NULL
SELECT (array_agg(g ORDER BY g DESC))[1:3] FROM generate_series(1, 10) g;
--> {10,9,8}
SELECT (array_agg('x' || g ORDER BY g))[1:2] FROM generate_series(1, 10) g;
--> {x1,x2}
SELECT ARRAY[[1,2],[3,4]];
--> {{1,2},{3,4}}
SELECT ARRAY[ARRAY[1,2],ARRAY[3,4]];
--> {{1,2},{3,4}}
SELECT '{{1,2},{3,4}}'::int[];
--> {{1,2},{3,4}}
SELECT '{{1,2},{3,4}}'::int[][];
--> {{1,2},{3,4}}
SELECT ('{{1,2},{3,4}}'::int[])[1], ('{{1,2},{3,4}}'::int[])[1][2], ('{{1,2},{3,4}}'::int[])[2][1], ('{{1,2},{3,4}}'::int[])[3][1], ('{{1,2},{3,4}}'::int[])[1][2][1];
--> NULL|2|3|NULL|NULL
SELECT ('{{1,2},{3,4}}'::int[])[1:1], ('{{1,2},{3,4}}'::int[])[1:2][2:2], ('{{1,2},{3,4}}'::int[])[2:][:1], ('{{1,2},{3,4}}'::int[])[2][1:1], ('{{1,2},{3,4}}'::int[])[1:2][2];
--> {{1,2}}|{{2},{4}}|{{3}}|{{1},{3}}|{{1,2},{3,4}}
SELECT ('{1,2,3}'::int[])[1][1], ('{1,2,3}'::int[])[1:2][1], ('{1,2,3}'::int[])[2:3][1:1];
--> NULL|{}|{}
SELECT '{{1,2},{3}}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2},{3}}"
SELECT '{{1,2},3}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2},3}"
SELECT '{1,{2}}'::int[];
--> ERROR 22P02: malformed array literal: "{1,{2}}"
SELECT '{{},{}}'::int[];
--> ERROR 22P02: malformed array literal: "{{},{}}"
SELECT '{{}}'::int[], '{}'::int[];
--> ERROR 22P02: malformed array literal: "{{}}"
SELECT '{{{1},{2}},{{3},{4}}}'::int[];
--> {{{1},{2}},{{3},{4}}}
SELECT '{{a,"b c"},{NULL,"{x}"}}'::text[];
--> {{a,"b c"},{NULL,"{x}"}}
SELECT ARRAY[[1,2],[3]];
--> ERROR 2202E: multidimensional arrays must have array expressions with matching dimensions
SELECT ARRAY[[]]::int[];
--> {}
SELECT ARRAY[ARRAY[]::int[], ARRAY[]::int[]];
--> {}
SELECT ARRAY[NULL::int[], ARRAY[1]];
--> ERROR 2202E: multidimensional arrays must have array expressions with matching dimensions
SELECT ARRAY[ARRAY[1], NULL];
--> ERROR 2202E: multidimensional arrays must have array expressions with matching dimensions
SELECT ARRAY[[[1],[2]],[[3],[4]]];
--> {{{1},{2}},{{3},{4}}}
SELECT ARRAY[['a','b'],['c','d']];
--> {{a,b},{c,d}}
SELECT ARRAY[[1,2.5],[3,4]];
--> {{1,2.5},{3,4}}
SELECT pg_typeof(ARRAY[[1,2],[3,4]]), pg_typeof(('{1,2}'::int[])[1:1]);
--> integer[]|integer[]
SELECT array_dims('{{1,2},{3,4},{5,6}}'::int[]), array_ndims('{{1,2},{3,4}}'::int[]), cardinality('{{1,2},{3,4}}'::int[]);
--> [1:3][1:2]|2|4
SELECT array_length('{{1,2},{3,4},{5,6}}'::int[], 1), array_length('{{1,2},{3,4},{5,6}}'::int[], 2), array_length('{{1,2}}'::int[], 3);
--> 3|2|NULL
SELECT array_upper('{{1,2},{3,4},{5,6}}'::int[], 2), array_lower('{{1,2},{3,4},{5,6}}'::int[], 2);
--> 2|1
SELECT unnest('{{1,2},{3,4}}'::int[]);
--> 1
--> 2
--> 3
--> 4
SELECT * FROM unnest('{{1,2},{3,4}}'::int[]) WITH ORDINALITY;
--> 1|1
--> 2|2
--> 3|3
--> 4|4
SELECT 3 = ANY('{{1,2},{3,4}}'::int[]), 5 = ANY('{{1,2},{3,4}}'::int[]), 1 <> ALL('{{1,2},{3,4}}'::int[]);
--> t|f|f
SELECT '{{1,2},{3,4}}'::int[] || '{5,6}'::int[];
--> {{1,2},{3,4},{5,6}}
SELECT '{5,6}'::int[] || '{{1,2},{3,4}}'::int[];
--> {{5,6},{1,2},{3,4}}
SELECT '{{1,2},{3,4}}'::int[] || '{{5,6}}'::int[];
--> {{1,2},{3,4},{5,6}}
SELECT '{{1,2},{3,4}}'::int[] || '{5}'::int[];
--> ERROR 2202E: cannot concatenate incompatible arrays
SELECT '{{1,2},{3,4}}'::int[] || 5;
--> ERROR 22000: argument must be empty or one-dimensional array
SELECT '{{1,2}}'::int[] || '{}'::int[], '{}'::int[] || '{{1,2}}'::int[], '{{1,2}}'::int[] || NULL::int[];
--> {{1,2}}|{{1,2}}|{{1,2}}
SELECT array_append('{{1,2}}'::int[], 3);
--> ERROR 22000: argument must be empty or one-dimensional array
SELECT array_cat('{1,2}'::int[], '{{3,4}}'::int[]);
--> {{1,2},{3,4}}
SELECT '{{1,2},{3,4}}'::int[] @> '{1,4}'::int[], '{1,4}'::int[] <@ '{{1,2},{3,4}}'::int[], '{{1,2},{3,4}}'::int[] && '{4}'::int[];
--> t|t|t
SELECT '{{1,2},{3,4}}'::int[] = '{{1,2},{3,4}}'::int[], '{{1,2},{3,4}}'::int[] = '{1,2,3,4}'::int[], '{{1,2},{3,4}}'::int[] < '{{1,2},{3,5}}'::int[];
--> t|f|t
SELECT array_to_string('{{1,2},{3,4}}'::int[], ','), array_to_json('{{1,2},{3,4}}'::int[]), to_json('{{1,2},{3,4}}'::int[]), to_jsonb('{{1,2},{3,4}}'::int[]);
--> 1,2,3,4|[[1,2],[3,4]]|[[1,2],[3,4]]|[[1, 2], [3, 4]]
SELECT array_position('{{1,2},{3,4}}'::int[], 3);
--> ERROR 0A000: searching for elements in multidimensional arrays is not supported
SELECT array_positions('{{1,2},{3,4}}'::int[], 3);
--> ERROR 0A000: searching for elements in multidimensional arrays is not supported
SELECT array_remove('{{1,2},{3,4}}'::int[], 3);
--> ERROR 0A000: removing elements from multidimensional arrays is not supported
SELECT array_replace('{{1,2},{3,4}}'::int[], 3, 9);
--> {{1,2},{9,4}}
SELECT trim_array('{{1,2},{3,4}}'::int[], 1), trim_array('{1,2,3}'::int[], 1);
--> {{1,2}}|{1,2}
SELECT array_fill(7, ARRAY[2,3]), array_fill(7, ARRAY[2]), array_fill(NULL::int, ARRAY[2,2]);
--> {{7,7,7},{7,7,7}}|{7,7}|{{NULL,NULL},{NULL,NULL}}
SELECT array_agg(a) FROM (VALUES ('{1,2}'::int[]), ('{3,4}')) v(a);
--> {{1,2},{3,4}}
SELECT array_agg(a) FROM (VALUES ('{1,2}'::int[]), ('{3}')) v(a);
--> ERROR 2202E: cannot accumulate arrays of different dimensionality
SELECT array_agg(a) FROM (VALUES ('{1,2}'::int[]), (NULL)) v(a);
--> ERROR 22004: cannot accumulate null arrays
SELECT array_agg(a) FROM (VALUES ('{{1,2}}'::int[]), ('{{3,4}}')) v(a);
--> {{{1,2}},{{3,4}}}
SELECT ARRAY(SELECT ARRAY[g, g + 1] FROM generate_series(1, 2) g);
--> {{1,2},{2,3}}
SELECT ARRAY(SELECT a FROM (VALUES ('{1,2}'::int[]), ('{3}')) v(a));
--> ERROR 2202E: cannot accumulate arrays of different dimensionality
SELECT '{{1,2},{3,4}}'::int[]::text, '{{1,2},{3,4}}'::int[]::text[], '{{1,2},{3,4}}'::int[]::numeric[];
--> {{1,2},{3,4}}|{{1,2},{3,4}}|{{1,2},{3,4}}
CREATE TABLE t (id INT PRIMARY KEY, m INT[][], n INT[3][3], s TEXT[]);
INSERT INTO t VALUES (1, '{{1,2},{3,4}}', '{1}', '{a,b,c,d}'), (2, ARRAY[[5,6]], NULL, ARRAY['x', 'y']), (3, '{7}', ARRAY[[1],[2]], '{}');
SELECT * FROM t ORDER BY id;
--> 1|{{1,2},{3,4}}|{1}|{a,b,c,d}
--> 2|{{5,6}}|NULL|{x,y}
--> 3|{7}|{{1},{2}}|{}
SELECT id, m[1][1], m[2:2], s[2:3], (s)[1:1], t.s[2:] FROM t ORDER BY id;
--> 1|1|{{3,4}}|{b,c}|{a}|{b,c,d}
--> 2|5|{}|{y}|{x}|{y}
--> 3|NULL|{}|{}|{}|{}
SELECT id FROM t WHERE m = '{{1,2},{3,4}}';
--> 1
SELECT id FROM t WHERE m[1][2] = 6;
--> 2
UPDATE t SET s[2] = 'z' WHERE id = 1;
UPDATE t SET s[2:3] = '{p,q}' WHERE id = 1;
UPDATE t SET s[4] = 'w' WHERE id = 2;
UPDATE t SET m[1][2] = 100 WHERE id = 1;
SELECT * FROM t ORDER BY id;
--> 1|{{1,100},{3,4}}|{1}|{a,p,q,d}
--> 2|{{5,6}}|NULL|{x,y,NULL,w}
--> 3|{7}|{{1},{2}}|{}
SELECT json_agg(t ORDER BY id) FROM t;
--> [{"id":1,"m":[[1,100],[3,4]],"n":[1],"s":["a","p","q","d"]}, 
-->  {"id":2,"m":[[5,6]],"n":null,"s":["x","y",null,"w"]}, 
-->  {"id":3,"m":[7],"n":[[1],[2]],"s":[]}]
SELECT (SELECT ARRAY[1,2,3])[2:3];
--> {2,3}
SELECT (string_to_array('a,b,c', ','))[2:3], (regexp_matches('foobar', '(foo)(bar)'))[1:1];
--> {b,c}|{foo}
SELECT i, (ARRAY[1,2,3])[i:i+1] FROM generate_series(1, 3) i;
--> 1|{1,2}
--> 2|{2,3}
--> 3|{3}
SELECT generate_subscripts('{{1,2,3},{4,5,6}}'::int[], 2);
--> 1
--> 2
--> 3
SELECT ('{1,2,3}'::int[])['a':2];
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT (5)[1:2];
--> ERROR 42804: cannot subscript type integer because it does not support subscripting
DROP TABLE t;
SELECT ARRAY[[1,2.5],[3,4]], ARRAY[ARRAY[1],ARRAY[2.5]], pg_typeof(ARRAY[ARRAY[1],ARRAY[2.5]]);
--> {{1,2.5},{3,4}}|{{1},{2.5}}|numeric[]
SELECT ARRAY[1] UNION ALL SELECT ARRAY[2.5];
--> {1}
--> {2.5}
SELECT COALESCE(NULL, ARRAY[1], ARRAY[2.5]), CASE WHEN true THEN ARRAY[1] ELSE ARRAY[1.5] END;
--> {1}|{1}
SELECT ARRAY[ARRAY[1,2], '{3,4}'];
--> {{1,2},{3,4}}
CREATE TABLE t (id INT PRIMARY KEY, a INT[], m INT[][], s TEXT[] NOT NULL DEFAULT '{}', n NUMERIC(5,2)[], v VARCHAR(3)[], j JSONB[]);
INSERT INTO t (id, a, m) VALUES (1, '{1,2,3}', '{{1,2},{3,4}}'), (2, NULL, NULL), (3, '{}', '{}');
UPDATE t SET a[2] = 20, s[1] = 'x' WHERE id = 1 RETURNING *;
--> 1|{1,20,3}|{{1,2},{3,4}}|{x}|NULL|NULL|NULL
UPDATE t SET a[1] = 5, a[2] = a[1] + 100, s[1] = 'k', s[2] = 'l' WHERE id = 1 RETURNING id, a, s;
--> 1|{5,101,3}|{k,l}
UPDATE t SET a[1:2] = '{7,8}' WHERE id <> 2;
UPDATE t SET a[2:3] = ARRAY[9,10] WHERE id = 1 RETURNING a;
--> {7,9,10}
UPDATE t SET a[:2] = ARRAY[4,5] WHERE id = 1 RETURNING a;
--> {4,5,10}
UPDATE t SET a[2:] = ARRAY[6,7] WHERE id = 1 RETURNING a;
--> {4,6,7}
UPDATE t SET a[:] = ARRAY[1,1,1] WHERE id = 1 RETURNING a;
--> {1,1,1}
UPDATE t SET a[1:3] = ARRAY[1,1] WHERE id = 1 RETURNING a;
--> ERROR 2202E: source array too small
UPDATE t SET a[3:2] = ARRAY[1,1] WHERE id = 1 RETURNING a;
--> ERROR 2202E: upper bound cannot be less than lower bound
UPDATE t SET a[NULL] = 1 WHERE id = 1;
--> ERROR 22004: array subscript in assignment must not be null
UPDATE t SET a[1:2] = NULL WHERE id = 1 RETURNING a;
--> {1,1,1}
UPDATE t SET a[1] = NULL WHERE id = 1 RETURNING a;
--> {NULL,1,1}
UPDATE t SET m[1][2] = 50, m[2][1] = 60 WHERE id = 1 RETURNING m;
--> {{1,50},{60,4}}
UPDATE t SET m[3][1] = 50 WHERE id = 1 RETURNING m;
--> ERROR 2202E: array subscript out of range
UPDATE t SET m[1] = 50 WHERE id = 1 RETURNING m;
--> ERROR 2202E: wrong number of array subscripts
UPDATE t SET m[1][1][1] = 50 WHERE id = 1 RETURNING m;
--> ERROR 2202E: wrong number of array subscripts
UPDATE t SET m[1:2][1:1] = '{{8},{9}}' WHERE id = 1 RETURNING m;
--> {{8,50},{9,4}}
UPDATE t SET m[2:2] = '{5,5}' WHERE id = 1 RETURNING m;
--> {{8,50},{5,5}}
UPDATE t SET m[1][1] = 5 WHERE id = 2 RETURNING m;
--> {{5}}
UPDATE t SET m[1:2][1:2] = '{1,2,3,4}' WHERE id = 3 RETURNING m;
--> {{1,2},{3,4}}
UPDATE t SET a[1] = 'x' WHERE id = 1;
--> ERROR 22P02: invalid input syntax for type integer: "x"
UPDATE t SET a[1] = '12' WHERE id = 1 RETURNING a;
--> {12,1,1}
UPDATE t SET a[1] = 12.6 WHERE id = 1 RETURNING a;
--> {13,1,1}
UPDATE t SET a[1] = true WHERE id = 1 RETURNING a;
--> ERROR 42804: subscripted assignment to "a" requires type integer but expression is of type boolean
UPDATE t SET a[1] = ARRAY[1] WHERE id = 1 RETURNING a;
--> ERROR 42804: subscripted assignment to "a" requires type integer but expression is of type integer[]
UPDATE t SET a[1:2] = 5 WHERE id = 1 RETURNING a;
--> ERROR 42804: subscripted assignment to "a" requires type integer[] but expression is of type integer
UPDATE t SET id[1] = 5 WHERE id = 1;
--> ERROR 42804: cannot subscript type integer because it does not support subscripting
UPDATE t SET a[1] = 1, a = '{}' WHERE id = 1;
--> ERROR 42601: multiple assignments to same column "a"
UPDATE t SET a = '{}', a[1] = 1 WHERE id = 1;
--> ERROR 42601: multiple assignments to same column "a"
UPDATE t SET a[1] = DEFAULT WHERE id = 1;
--> ERROR 0A000: cannot set an array element to DEFAULT
UPDATE t SET a[0] = 1 WHERE id = 99;
UPDATE t SET v[2] = 'abcd' WHERE id = 1 RETURNING n, v;
--> ERROR 22001: value too long for type character varying(3)
UPDATE t SET j[1] = '{"a": 1}' WHERE id = 1 RETURNING j, j[1]->'a';
--> {"{\"a\": 1}"}|1
UPDATE t SET (a[1], a[2]) = (3, 4) WHERE id = 1 RETURNING a;
--> {3,4,1}
UPDATE t x SET a[1] = x.a[2] + q.v FROM (VALUES (1, 100), (3, 200)) q(id, v) WHERE x.id = q.id AND x.id = 3 RETURNING x.id, x.a;
--> 3|{208,8}
UPDATE t SET a[1] = a.id FROM t a WHERE a.id = t.id AND t.id = 1 RETURNING t.a;
--> {1,4,1}
INSERT INTO t (id, a) VALUES (1, '{9,9}') ON CONFLICT (id) DO UPDATE SET a[1] = excluded.a[1] RETURNING a;
--> {9,4,1}
MERGE INTO t USING (VALUES (1, 77)) q(id, v) ON t.id = q.id WHEN MATCHED THEN UPDATE SET a[2] = q.v;
SELECT a, a[1], a[1:1], a[array_length(a, 1)] FROM t ORDER BY id;
--> {9,77,1}|9|{9}|1
--> NULL|NULL|NULL|NULL
--> {208,8}|208|{208}|8
SELECT a[1] FROM t WHERE a[2] = 77;
--> 9
SELECT sum(a[1]), max(a[1:1]) FROM t;
--> 217|{208}
SELECT a[2:3] AS part, count(*) FROM t GROUP BY a[2:3] ORDER BY 2 DESC, 1;
--> {8}|1
--> {77,1}|1
--> NULL|1
CREATE INDEX t_first ON t ((a[1]));
CREATE INDEX t_m ON t USING gin (m);
SELECT id FROM t WHERE m @> '{5}' ORDER BY id;
--> 1
--> 2
SELECT id FROM t WHERE m @> '{{5,8}}' ORDER BY id;
--> 1
SELECT id FROM t WHERE a[1] = 9;
--> 1
CREATE VIEW v AS SELECT id, a[1:2] AS two, m[1][1] AS one FROM t;
SELECT * FROM v ORDER BY id;
--> 1|{9,77}|8
--> 2|NULL|5
--> 3|{208,8}|1
SELECT pg_get_viewdef('v'::regclass) IS NOT NULL;
--> t
SELECT id, x FROM t, unnest(m) x ORDER BY id, x;
--> 1|5
--> 1|5
--> 1|8
--> 1|50
--> 2|5
--> 3|1
--> 3|2
--> 3|3
--> 3|4
SELECT (SELECT a FROM t WHERE id = 1)[1], (ARRAY(SELECT id FROM t ORDER BY id))[2];
--> 9|2
SELECT array_agg(a ORDER BY id) FROM t WHERE id = 1;
--> {{9,77,1}}
SELECT array_agg(a ORDER BY id) FROM t;
--> ERROR 22004: cannot accumulate null arrays
SELECT array_agg(m) FROM t WHERE id = 3;
--> {{{1,2},{3,4}}}
SELECT array_agg(ARRAY[g, g * 2]) FROM generate_series(1, 3) g;
--> {{1,2},{2,4},{3,6}}
SELECT array_agg(ARRAY[g, g * 2]) OVER (ORDER BY g) FROM generate_series(1, 3) g;
--> {{1,2}}
--> {{1,2},{2,4}}
--> {{1,2},{2,4},{3,6}}
SELECT ARRAY(SELECT '{}'::int[]);
--> ERROR 2202E: cannot accumulate empty arrays
SELECT ARRAY(SELECT NULL::int[] UNION ALL SELECT '{1}');
--> ERROR 22004: cannot accumulate null arrays
SELECT string_to_array('a,b', ',') || ARRAY[['c','d']];
--> {{a,b},{c,d}}
SELECT ARRAY[1,2] || ARRAY[[3,4]], ARRAY[[1,2]] || ARRAY[3,4], ARRAY[[1,2]] || ARRAY[[3,4],[5,6]], ARRAY[[1],[2]] || ARRAY[[3,4]];
--> ERROR 2202E: cannot concatenate incompatible arrays
SELECT ARRAY[[[1,2]]] || ARRAY[[3,4]], ARRAY[[[1,2]]] || ARRAY[3,4];
--> ERROR 2202E: cannot concatenate incompatible arrays
SELECT array_prepend(1, '{{1,2}}'::int[]);
--> ERROR 22000: argument must be empty or one-dimensional array
SELECT array_replace('{{1,2},{3,1}}'::int[], 1, 9), array_replace('{1,2}'::int[], 1, NULL);
--> {{9,2},{3,9}}|{NULL,2}
SELECT array_positions('{{1,2}}'::int[], 1);
--> ERROR 0A000: searching for elements in multidimensional arrays is not supported
SELECT array_fill(1, '{2,0}'), array_fill(1, '{}'), array_fill('x'::text, '{2,2,2}');
--> {}|{}|{{{x,x},{x,x}},{{x,x},{x,x}}}
SELECT array_fill(1, '{1,1,1,1,1,1,1}');
--> ERROR 54000: number of array dimensions (7) exceeds the maximum allowed (6)
SELECT to_jsonb(m), row_to_json(t) FROM t WHERE id = 1;
--> [[8, 50], [5, 5]]|{"id":1,"a":[9,77,1],"m":[[8,50],[5,5]],"s":["k","l"],"n":null,"v":null,"j":[{"a": 1}]}
SELECT array_to_string('{{1,NULL},{3,4}}'::int[], '-', '*');
--> 1-*-3-4
SELECT m::text, m::text[], m::bigint[] FROM t WHERE id = 1;
--> {{8,50},{5,5}}|{{8,50},{5,5}}|{{8,50},{5,5}}
SELECT ('{{1,2},{3,4}}'::int[])[2][1:1], ('{{1,2},{3,4}}'::int[])[2:2][1];
--> {{1},{3}}|{{3}}
SELECT '{{1,2},{3,4}}'::int[] IS NOT NULL, '{{1}}'::int[] = ARRAY[[1]], ARRAY[[1,2]] <> ARRAY[[1,3]];
--> t|t|t
SELECT ARRAY[ROW(1,'a'), ROW(2,'b')];
--> {"(1,a)","(2,b)"}
DELETE FROM t WHERE a[1] = 9 RETURNING id, a[1];
--> 1|9
SELECT int4 '5', ('{1,2}'::int[])[int4 '1'];
--> 5|1
SELECT ('{1,2,3}'::int[])[1::int:2::int], ('{1,2,3}'::int[])[(1):(2)];
--> {1,2}|{1,2}
SELECT ('{a,b,c}'::text[])[2:]::text, ('{a,b,c}'::text[])[1:2] || 'z'::text;
--> {b,c}|{a,b,z}
DROP VIEW v;
DROP TABLE t;
DO $$ DECLARE a int[]; m int[][] := '{{1,2},{3,4}}'; s text[] := '{x,y,z}'; i int := 2; BEGIN
 a[3] := 5; a[1] := 1.6; RAISE NOTICE '%', a;
 m[1][2] := 9; m[i][i] := m[1][1] + 10; RAISE NOTICE '% % %', m, m[2][2], m[1:1];
 s[2:3] := ARRAY['p', 'q']; s[i] := s[i] || '!'; RAISE NOTICE '% %', s, s[:2];
 s[1:2] := '{k,l}'; RAISE NOTICE '%', s;
 a := '{}'; a[1:2] := '{7,8}'; RAISE NOTICE '%', a;
 FOR i IN 1..5 LOOP a[i] := i * i; END LOOP; RAISE NOTICE '% %', a, a[2:4];
 a := ARRAY[[1,2],[3,4]]; RAISE NOTICE '% %', a, array_ndims(a);
END $$;
--> NOTICE: {2,NULL,5}
--> NOTICE: {{1,9},{3,11}} 11 {{1,9}}
--> NOTICE: {x,p!,q} {x,p!}
--> NOTICE: {k,l,q}
--> NOTICE: {7,8}
--> NOTICE: {1,4,9,16,25} {4,9,16}
--> NOTICE: {{1,2},{3,4}} 2
DO $$ DECLARE m int[] := '{{1,2},{3,4}}'; BEGIN m[3][1] := 1; END $$;
--> ERROR 2202E: array subscript out of range
DO $$ DECLARE m int[] := '{{1,2},{3,4}}'; BEGIN m[1] := 1; END $$;
--> ERROR 2202E: wrong number of array subscripts
DO $$ DECLARE m int[] := '{1,2}'; BEGIN m[NULL] := 1; END $$;
--> ERROR 22004: array subscript in assignment must not be null
DO $$ DECLARE m int[] := '{1,2}'; BEGIN m[1] := 'x'; END $$;
--> ERROR 22P02: invalid input syntax for type integer: "x"
DO $$ DECLARE m int[] := '{1,2}'; BEGIN m[1:2] := '{1}'; END $$;
--> ERROR 2202E: source array too small
DO $$ DECLARE m int[] := '{1,2}'; x int; BEGIN FOREACH x IN ARRAY '{{1,2},{3,4}}'::int[] LOOP RAISE NOTICE '%', x; END LOOP; END $$;
--> NOTICE: 1
--> NOTICE: 2
--> NOTICE: 3
--> NOTICE: 4
DO $$ DECLARE r int[]; BEGIN FOREACH r SLICE 1 IN ARRAY '{{1,2},{3,4}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: {1,2}
--> NOTICE: {3,4}
CREATE TABLE t (id INT PRIMARY KEY, a INT[] CHECK (a[1] > 0), b INT GENERATED ALWAYS AS (a[2] * 2) STORED, m INT[]);
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.a[1] := NEW.a[1] + 100; NEW.m[1:1] := '{{5,5}}'; RETURN NEW; END $$;
CREATE TRIGGER g BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION f();
INSERT INTO t (id, a, m) VALUES (1, '{1,2}', '{{1,2},{3,4}}') RETURNING *;
--> 1|{101,2}|4|{{5,5},{3,4}}
UPDATE t SET a[1] = -5;
--> ERROR 23514: new row for relation "t" violates check constraint "t_a_check"
UPDATE t SET a[2] = 50 RETURNING *;
--> 1|{101,50}|100|{{5,5},{3,4}}
SELECT * FROM jsonb_to_recordset('[{"a": [[1,2],[3,4]]}, {"a": [1]}, {"a": []}]') AS x(a int[]);
--> {{1,2},{3,4}}
--> {1}
--> {}
SELECT * FROM json_to_record('{"a": [[1,2],[3]]}') AS x(a int[]);
--> ERROR 22P02: malformed JSON array
SELECT array_to_json(ARRAY[[1,2],[3,4]], true);
--> [[1,2],
-->  [3,4]]
SELECT unnest(ARRAY[['a','b'],['c',NULL]]);
--> a
--> b
--> c
--> NULL
SELECT * FROM generate_subscripts('{{1,2},{3,4}}'::int[], 1) i, generate_subscripts('{{1,2},{3,4}}'::int[], 2) j;
--> 1|1
--> 1|2
--> 2|1
--> 2|2
SELECT array_agg(x ORDER BY x) FROM unnest('{{3,1},{2,4}}'::int[]) x;
--> {1,2,3,4}
SELECT array_dims(m), m[1:2][1:1] FROM t;
--> [1:2][1:2]|{{5},{3}}
PREPARE p(int[], int) AS SELECT $1[$2], $1[:$2], $1[$2:];
EXECUTE p('{1,2,3}', 2);
--> 2|{1,2}|{2,3}
PREPARE q AS UPDATE t SET a[$1] = $2 WHERE id = $3 RETURNING a;
EXECUTE q(3, 7, 1);
--> {101,50,7}
CREATE TYPE mood AS ENUM ('sad', 'ok');
SELECT ARRAY[['sad','ok']]::mood[], ('{{sad},{ok}}'::mood[])[2][1];
--> {{sad,ok}}|ok
SELECT ('{1,2,3}'::int[])[1.6], ('{1,2,3}'::int[])['2'];
--> 2|2
SELECT x[1:2] FROM (VALUES ('{1,2,3}'::int[])) v(x) WHERE x[1:1] = '{1}';
--> {1,2}
SELECT conkey[1], conkey[1:1] FROM pg_constraint WHERE conrelid = 't'::regclass AND contype = 'p';
--> 1|{1}
SELECT indkey[0], indkey[0:0] FROM pg_index WHERE indrelid = 't'::regclass;
--> 1|{1}
SELECT array_upper('{{1,2,3}}'::int[], 2), array_length('{{1,2,3}}'::int[], 1);
--> 3|1
CREATE TABLE u (a int[3], b text array, c text array[4], d varchar(5)[][], e numeric(4,1)[]);
INSERT INTO u VALUES ('{1,2,3,4}', '{a}', '{{b}}', '{{abc,def}}', '{{1.25,2}}');
SELECT * FROM u;
--> {1,2,3,4}|{a}|{{b}}|{{abc,def}}|{{1.3,2.0}}
SELECT column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 'u' ORDER BY ordinal_position;
--> a|ARRAY|_int4
--> b|ARRAY|_text
--> c|ARRAY|_text
--> d|ARRAY|_varchar
--> e|ARRAY|_numeric
SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'u'::regclass AND attnum > 0 ORDER BY attnum;
--> a|integer[]
--> b|text[]
--> c|text[]
--> d|character varying(5)[]
--> e|numeric(4,1)[]
SELECT * FROM u WHERE d[1][2] LIKE 'd%';
--> {1,2,3,4}|{a}|{{b}}|{{abc,def}}|{{1.3,2.0}}
SELECT ARRAY[[1,2],[3,4]]::text[] || ARRAY['x','y'];
--> {{1,2},{3,4},{x,y}}
SELECT (('{1,2}'::int[]))[1], ARRAY[1,2]::int[];
--> 1|{1,2}
SELECT f.x[1:2] FROM (SELECT ARRAY[1,2,3] AS x) f;
--> {1,2}
SELECT a.b[1:1] AS q FROM (SELECT ARRAY[1,2,3] AS b) a GROUP BY a.b[1:1];
--> {1}
SELECT count(*) FILTER (WHERE x[1] = 1) FROM (VALUES (ARRAY[1,2])) v(x);
--> 1
SELECT * FROM json_to_record('{"a": [[1,2],3]}') AS x(a int[]);
--> ERROR 22P02: expected JSON array
SELECT * FROM json_to_record('{"a": [1,[2]]}') AS x(a int[]);
--> ERROR 22P02: invalid input syntax for type integer: "[2]"
SELECT * FROM json_to_record('{"a": [[],[]]}') AS x(a int[]);
--> {}
SELECT * FROM json_to_record('{"a": [[]]}') AS x(a int[]);
--> {}
SELECT * FROM json_to_record('{"a": [[1],[]]}') AS x(a int[]);
--> ERROR 22P02: malformed JSON array
SELECT * FROM json_to_record('{"a": [[1],null]}') AS x(a int[]);
--> ERROR 22P02: expected JSON array
SELECT * FROM json_to_record('{"a": [null,[1]]}') AS x(a int[]);
--> ERROR 22P02: invalid input syntax for type integer: "[1]"
SELECT * FROM json_to_record('{"a": [[[[[[[1]]]]]]]}') AS x(a int[]);
--> ERROR 54000: number of array dimensions (7) exceeds the maximum allowed (6)
SELECT * FROM json_to_record('{"a": "{{1,2},{3,4}}"}') AS x(a int[]);
--> {{1,2},{3,4}}
SELECT * FROM json_to_record('{"a": 5}') AS x(a int[]);
--> ERROR 22P02: expected JSON array
SELECT * FROM json_to_record('{"a": [[1,2],[3,4]]}') AS x(a json[]);
--> {{1,2},{3,4}}
SELECT * FROM jsonb_to_record('{"a": [[1,2],[3,4]]}') AS x(a jsonb[]);
--> {{1,2},{3,4}}
DO $$ DECLARE r int[]; BEGIN FOREACH r SLICE 0 IN ARRAY '{{1,2},{3,4}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 42804: FOREACH loop variable must not be of an array type
DO $$ DECLARE r int; BEGIN FOREACH r SLICE 1 IN ARRAY '{{1,2},{3,4}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 42804: FOREACH ... SLICE loop variable must be of an array type
DO $$ DECLARE r int[]; BEGIN FOREACH r SLICE 2 IN ARRAY '{{1,2},{3,4}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: {{1,2},{3,4}}
DO $$ DECLARE r int[]; BEGIN FOREACH r SLICE 3 IN ARRAY '{{1,2},{3,4}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 2202E: slice dimension (3) is out of the valid range 0..2
DO $$ DECLARE r int[]; BEGIN FOREACH r SLICE 1 IN ARRAY '{{{1,2},{3,4}},{{5,6},{7,8}}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: {1,2}
--> NOTICE: {3,4}
--> NOTICE: {5,6}
--> NOTICE: {7,8}
DO $$ DECLARE r int[]; BEGIN FOREACH r SLICE 1 IN ARRAY '{}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 2202E: slice dimension (1) is out of the valid range 0..0
DO $$ DECLARE r int; BEGIN FOREACH r IN ARRAY '{}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; RAISE NOTICE 'none %', FOUND; END $$;
--> NOTICE: none f
DO $$ DECLARE r int[]; BEGIN FOREACH r IN ARRAY '{{1,2}}'::int[] LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 42804: FOREACH loop variable must not be of an array type
SELECT '{{}}'::int[];
--> ERROR 22P02: malformed array literal: "{{}}"
SELECT '{{1,2},{}}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2},{}}"
SELECT '{{1},{2,3}}'::int[];
--> ERROR 22P02: malformed array literal: "{{1},{2,3}}"
SELECT ARRAY[ARRAY[1], ARRAY[2,3]];
--> ERROR 2202E: multidimensional arrays must have array expressions with matching dimensions
SELECT ARRAY[ARRAY[1,2],'{3,4}'];
--> {{1,2},{3,4}}
SELECT ARRAY[[],[]]::int[];
--> {}
SELECT ARRAY[[1,2],[NULL,4]];
--> {{1,2},{NULL,4}}
SELECT '{{{{{{{1}}}}}}}'::int[];
--> ERROR 54000: number of array dimensions (7) exceeds the maximum allowed (6)
SELECT '{{{{{{1}}}}}}'::int[];
--> {{{{{{1}}}}}}
SELECT ARRAY[[[[[[[1]]]]]]];
--> ERROR 54000: number of array dimensions (7) exceeds the maximum allowed (6)
SELECT ('{1}'::int[])[1][1][1][1][1][1][1];
--> ERROR 54000: number of array dimensions (7) exceeds the maximum allowed (6)
SELECT '{1,2'::int[];
--> ERROR 22P02: malformed array literal: "{1,2"
SELECT '{{1,2}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2}"
SELECT '{1,2}}'::int[];
--> ERROR 22P02: malformed array literal: "{1,2}}"
SELECT '{{1,2},}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2},}"
SELECT '{,}'::int[];
--> ERROR 22P02: malformed array literal: "{,}"
SELECT '{{1,2}{3,4}}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2}{3,4}}"
SELECT ' { { 1 , 2 } , {3,4 } } '::int[];
--> {{1,2},{3,4}}
SELECT '{{1,2} x}'::int[];
--> ERROR 22P02: malformed array literal: "{{1,2} x}"
SELECT '{a{b}}'::text[];
--> ERROR 22P02: malformed array literal: "{a{b}}"
SELECT '{{"a","b"},{c d,"NULL"}}'::text[];
--> {{a,b},{"c d","NULL"}}
SELECT array_append(ARRAY[1,2], ARRAY[]::int[]);
--> ERROR 42883: function array_append(integer[], integer[]) does not exist
SELECT array_append(ARRAY[1,2], ARRAY[3]);
--> ERROR 42883: function array_append(integer[], integer[]) does not exist
SELECT array_prepend(ARRAY[3], ARRAY[1,2]);
--> ERROR 42883: function array_prepend(integer[], integer[]) does not exist
SELECT array_append(ARRAY[[1,2]], ARRAY[3,4]);
--> ERROR 42883: function array_append(integer[], integer[]) does not exist
SELECT array_append(ARRAY['a'], ARRAY['b']);
--> ERROR 42883: function array_append(text[], text[]) does not exist
SELECT array_prepend(ARRAY[NULL], ARRAY['b']);
--> ERROR 42883: function array_prepend(text[], text[]) does not exist
SELECT array_replace(ARRAY[1,2], 2, ARRAY[2]);
--> ERROR 42883: function array_replace(integer[], integer, integer[]) does not exist
SELECT array_append('{lg}'::name[], ARRAY[]::int[]);
--> ERROR 42883: function array_append(name[], integer[]) does not exist
SELECT array_append('{lg}'::name[], 'ab');
--> {lg,ab}
SELECT array_fill(ARRAY[1], ARRAY[2]);
--> ERROR 42704: could not find array type for data type integer[]
SELECT array_fill(ARRAY[]::int[], ARRAY[2]);
--> ERROR 42704: could not find array type for data type integer[]
SELECT ARRAY[1,2] || ARRAY[]::int[], ARRAY[[1,2]] || ARRAY[3,4], ARRAY[]::int[] || 5;
--> {1,2}|{{1,2},{3,4}}|{5}
SELECT array_fill();
--> ERROR 42883: function array_fill() does not exist
