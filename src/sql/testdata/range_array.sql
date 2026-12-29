SELECT array_append(NULL::int4range[], '[1,2)');
--> {"[1,2)"}
SELECT array_prepend('[1,2)', '{}'::int4range[]);
--> {"[1,2)"}
SELECT array_remove('{"[1,2)","[3,4)"}'::int4range[], '[1,2)');
--> {"[3,4)"}
SELECT array_replace('{"[1,2)","[3,4)"}'::int4range[], '[1,2)', '[5,6)');
--> {"[5,6)","[3,4)"}
SELECT array_cat('{"[1,2)"}'::int4range[], '{"[3,4)"}');
--> {"[1,2)","[3,4)"}
SELECT array_positions('{"[1,2)","[1,2)"}'::int4range[], '[1,2)');
--> {1,2}
SELECT '{"[1,2)"}'::int4range[] || '[3,4)'::int4range, '[3,4)'::int4range || '{"[1,2)"}'::int4range[], '{"[1,2)"}'::int4range[] || '{"[3,4)"}';
--> {"[1,2)","[3,4)"}|{"[3,4)","[1,2)"}|{"[1,2)","[3,4)"}
SELECT array_append('{"[1,2)"}'::int4range[], int8range(1, 2));
--> ERROR 42883: function array_append(int4range[], int8range) does not exist
SELECT '{"[1,2)"}'::int4range[] || int8range(1, 2);
--> ERROR 42883: operator does not exist: int4range[] || int8range
SELECT array_fill('[1,2)'::int4range, ARRAY[2]), array_length('{"[1,2)","[1,2)"}'::int4range[], 1), cardinality('{"[1,2)"}'::int4range[]);
--> {"[1,2)","[1,2)"}|2|1
SELECT '{"[1,2)","[3,4)"}'::int4range[] @> '{"[1,2)"}', '{"[1,2)","[3,4)"}'::int4range[] && '{"[1,2)"}', '{"[1,2)"}'::int4range[] <@ '{"[1,2)"}', '{"[1,2)"}'::int4range[] = '{"[1,2)"}';
--> t|t|t|t
SELECT x FROM unnest('{"[1,2)","[3,4)"}'::int4range[]) x ORDER BY x DESC;
--> [3,4)
--> [1,2)
SELECT unnest(ARRAY['{[1,2)}', '{}']::int4multirange[]);
--> {[1,2)}
--> {}
SELECT unnest('{"[1,2)"}'::int4range[]) @> 1;
--> t
SELECT array_to_string('{"[1,2)","[3,4)"}'::int4range[], ';');
--> [1,2);[3,4)
SELECT ('{"[1,2)","[3,4)"}'::int4range[])[2], ('{"[1,2)","[3,4)"}'::int4range[])[1:1];
--> [3,4)|{"[1,2)"}
SELECT lower(('{"[1,2)","[3,4)"}'::int4range[])[2]);
--> 3
CREATE TABLE t (id int, a int4range[], m int4multirange);
INSERT INTO t VALUES (1, '{"[1,2)"}', '{[1,3)}'), (2, ARRAY[int4range(1, 2), '[5,6]'], int4multirange(int4range(1, 2), int4range(4, 5)));
UPDATE t SET a = a || '[7,8)'::int4range, m = m + '{[10,11)}' WHERE id = 1;
UPDATE t SET a[1] = '[0,1)' WHERE id = 1 RETURNING a;
--> {"[0,1)","[7,8)"}
SELECT * FROM t ORDER BY id;
--> 1|{"[0,1)","[7,8)"}|{[1,3),[10,11)}
--> 2|{"[1,2)","[5,7)"}|{[1,2),[4,5)}
SELECT id, r FROM t, unnest(t.a) AS r ORDER BY id, r;
--> 1|[0,1)
--> 1|[7,8)
--> 2|[1,2)
--> 2|[5,7)
SELECT id, r, n FROM t, unnest(t.m) WITH ORDINALITY AS u (r, n) ORDER BY id, r;
--> 1|[1,3)|1
--> 1|[10,11)|2
--> 2|[1,2)|1
--> 2|[4,5)|2
SELECT id FROM t WHERE '[5,6]' = ANY (a);
--> 2
SELECT id FROM t WHERE int4range(5, 7) = ANY (a);
--> 2
CREATE INDEX ON t USING gin (a);
CREATE INDEX ON t (m);
SELECT id FROM t WHERE a @> '{"[5,6]"}';
--> 2
SELECT id FROM t WHERE m = '{[1,2),[4,5)}';
--> 2
SELECT * FROM (VALUES (int4range(1, 2), 1)) a (r, x) JOIN (VALUES ('[1,1]'::int4range, 2)) b (r, y) USING (r);
--> [1,2)|1|2
SELECT DISTINCT ON (r) r, n FROM (VALUES (int4range(1, 2), 1), ('[1,2)', 2), ('(,)', 3)) v (r, n) ORDER BY r, n;
--> (,)|3
--> [1,2)|1
SELECT r, count(*) FROM (VALUES (int4range(1, 2)), ('[1,1]'), (NULL), ('empty'), ('(5,5]')) v (r) GROUP BY r ORDER BY r NULLS FIRST;
--> NULL|1
--> empty|2
--> [1,2)|2
SELECT int4range(1, 2) = '[1,1]', int4range(1, 2) <> '[1,1]', int4range(1, 2) < '[1,5)', '(,5)'::int4range < '[1,2)', '[1,)'::int4range > '[1,100)', 'empty'::int4range < '(,)';
--> t|f|t|t|t|t
SELECT min(r) FILTER (WHERE r <> 'empty'), max(r) FROM (VALUES (int4range(1, 2))) v (r);
--> ERROR 42883: function min(int4range) does not exist
SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY r) FROM (VALUES (int4range(1, 2)), ('[3,4)')) v (r);
--> [1,2)
SELECT mode() WITHIN GROUP (ORDER BY r) FROM (VALUES (int4range(1, 2)), ('[3,4)'), ('[3,4)')) v (r);
--> [3,4)
SELECT count(DISTINCT r) FROM (VALUES (int4range(1, 2)), ('[1,1]')) v (r);
--> 1
SELECT r FROM (VALUES (int4range(1, 2)), ('[3,4)')) v (r) WHERE r NOT IN ('[1,2)');
--> [3,4)
SELECT int4range(1, 2) IS NULL, NOT isempty(int4range(1, 2)), int4range(1, 2) IS NOT DISTINCT FROM NULL;
--> f|t|f
SELECT ROW(int4range(1, 2), 1) = ROW('[1,1]'::int4range, 1), (int4range(1, 2), 1) < ('[1,5)', 1);
--> t|t
SELECT nullif('[1,2)'::int4range, int4range(1, 2)) IS NULL;
--> t
SELECT jsonb_build_array(int4range(1, 2), '{[1,2)}'::int4multirange), to_json('{"[1,2)"}'::int4range[]), json_agg(int4range(1, 2));
--> ["[1,2)", "{[1,2)}"]|["[1,2)"]|["[1,2)"]
SELECT hashtext(int4range(1, 2)::text) = hashtext('[1,2)');
--> t
SELECT int4range(1, 2) || int4range(3, 4);
--> ERROR 42883: operator does not exist: int4range || int4range
SELECT int4range(1, 2) || 'x';
--> [1,2)x
SELECT 'x' || int4range(1, 2) || '';
--> x[1,2)
SELECT lower('[1,2)'), upper('abc'), lower(NULL::int4range), lower('ABC');
--> [1,2)|ABC|NULL|abc
SELECT isempty(5);
--> ERROR 42883: function isempty(integer) does not exist
SELECT range_merge('[1,2)'::int4range, '[5,6)'), range_merge(int4range(1, 2), 'empty'), range_merge(int4range(1, 2), int8range(1, 2));
--> ERROR 42883: function range_merge(int4range, int8range) does not exist
SELECT range_merge(int4range(1, 2), int4range(5, 6)), range_merge(int4range(1, 2), 'empty');
--> [1,6)|[1,2)
