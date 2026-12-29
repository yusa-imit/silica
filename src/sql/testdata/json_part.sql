SELECT ('{"a": {"b": [1,2,3]}}'::jsonb)['a']['b'][0] AS a, ('{"a": {"b": [1,2,3]}}'::jsonb)['a']['b'][-1] AS b, ('[1]'::jsonb)['a'] AS c, ('{"1": 5}'::jsonb)[1] AS d, ('"x"'::jsonb)[0] AS e, (NULL::jsonb)['a'] AS f;
--> 1|3|NULL|5|NULL|NULL
SELECT ('{"a": 1}'::jsonb)[NULL];
--> NULL
SELECT ('{"a": 1}'::jsonb)['a':'b'];
--> ERROR 42804: jsonb subscript does not support slices
SELECT ('{"a": 1}'::json)['a'];
--> ERROR 42804: cannot subscript type json because it does not support subscripting
SELECT ('{"a": 1}'::jsonb)[1.5];
--> ERROR 42804: subscript type numeric is not supported
SELECT ('{"a": 1}'::jsonb)[true];
--> ERROR 42804: subscript type boolean is not supported
SELECT ('{"a": 1}'::jsonb)['a'::text];
--> 1
SELECT ('{"a":{"b":{"c":{"d":{"e":{"f":{"g":1}}}}}}}'::jsonb)['a']['b']['c']['d']['e']['f']['g'];
--> 1
CREATE TABLE t (id int primary key, j jsonb, n text, k int);
INSERT INTO t VALUES (1, '{"a": 1}', 'x', 5), (2, NULL, 'a', 0), (3, '[1,2]', '{"q":1}', 1), (4, '5', NULL, NULL), (5, '{}', NULL, NULL);
UPDATE t SET j['b'] = '2' WHERE id = 1 RETURNING j;
--> {"a": 1, "b": 2}
UPDATE t SET j['b'] = '2' WHERE id = 2 RETURNING j;
--> {"b": 2}
UPDATE t SET j['x']['y'] = '3' WHERE id = 1 RETURNING j;
--> {"a": 1, "b": 2, "x": {"y": 3}}
UPDATE t SET j['x']['y'] = '3' WHERE id = 5 RETURNING j;
--> {"x": {"y": 3}}
UPDATE t SET j['z'][2] = '3' WHERE id = 5 RETURNING j;
--> {"x": {"y": 3}, "z": [null, null, 3]}
UPDATE t SET j['a']['q'] = '3' WHERE id = 1 RETURNING j;
--> ERROR 22023: cannot replace existing key
UPDATE t SET j[0] = '3' WHERE id = 3 RETURNING j;
--> [3, 2]
UPDATE t SET j[5] = '3' WHERE id = 3 RETURNING j;
--> [3, 2, null, null, null, 3]
UPDATE t SET j[-1] = '30' WHERE id = 3 RETURNING j;
--> [3, 2, null, null, null, 30]
UPDATE t SET j[-10] = '30' WHERE id = 3 RETURNING j;
--> ERROR 22023: path element at position 1 is out of range: -10
UPDATE t SET j['a'] = '30' WHERE id = 3 RETURNING j;
--> ERROR 22P02: path element at position 1 is not an integer: "a"
UPDATE t SET j['a'] = '30' WHERE id = 4 RETURNING j;
--> ERROR 22023: cannot replace existing key
UPDATE t SET j[0] = '30' WHERE id = 4 RETURNING j;
--> ERROR 22023: cannot replace existing key
UPDATE t SET j['n'] = NULL WHERE id = 5 RETURNING j;
--> {"n": null, "x": {"y": 3}, "z": [null, null, 3]}
UPDATE t SET j[NULL] = '1' WHERE id = 5 RETURNING j;
--> ERROR 22004: jsonb subscript in assignment must not be null
UPDATE t SET j['t'] = 'text' WHERE id = 5;
--> ERROR 22P02: invalid input syntax for type json
UPDATE t SET j['t'] = 5 WHERE id = 5;
--> ERROR 42804: subscripted assignment to "j" requires type jsonb but expression is of type integer
UPDATE t SET j['t'] = n WHERE id = 5;
--> ERROR 42804: subscripted assignment to "j" requires type jsonb but expression is of type text
UPDATE t SET j['t'] = to_jsonb('text'::text), j['u'] = '{"k": 1}' WHERE id = 5 RETURNING j;
--> {"n": null, "t": "text", "u": {"k": 1}, "x": {"y": 3}, "z": [null, null, 3]}
UPDATE t SET j[n] = to_jsonb(k), j['more'][k] = j['a'] WHERE id = 1 RETURNING j;
--> {"a": 1, "b": 2, "x": 5, "more": [null, null, null, null, null, 1]}
UPDATE t SET j = NULL WHERE id = 2;
UPDATE t SET j[2]['a'] = '1' WHERE id = 2 RETURNING j;
--> [null, null, {"a": 1}]
UPDATE t SET j = NULL WHERE id = 2;
UPDATE t SET j['a'][1]['b'] = '1' WHERE id = 2 RETURNING j;
--> {"a": [null, {"b": 1}]}
UPDATE t SET n[1] = 'a' WHERE id = 2;
--> ERROR 42804: cannot subscript type text because it does not support subscripting
UPDATE t SET j['a':'b'] = '1' WHERE id = 2;
--> ERROR 42804: jsonb subscript does not support slices
UPDATE t SET j[1.5] = '1' WHERE id = 2;
--> ERROR 42804: subscript type numeric is not supported
SELECT j['a'], j['more'][5] FROM t ORDER BY id;
--> 1|1
--> [null, {"b": 1}]|NULL
--> NULL|NULL
--> NULL|NULL
--> NULL|NULL
SELECT id FROM t WHERE j['a'] = '1' ORDER BY id;
--> 1
SELECT j['x']['y']::int + 1 FROM t WHERE id = 1;
--> NULL
SELECT j['b'] AS b, count(*) FROM t GROUP BY j['b'] ORDER BY 2, 1;
--> 2|1
--> NULL|4
CREATE INDEX i ON t ((j['a']));
SELECT id FROM t WHERE j['a'] = '1' ORDER BY id;
--> 1
INSERT INTO t (id, j) VALUES (1, '{"new": true}') ON CONFLICT (id) DO UPDATE SET j['got'] = excluded.j['new'] RETURNING j;
--> {"a": 1, "b": 2, "x": 5, "got": true, "more": [null, null, null, null, null, 1]}
DO $$ DECLARE d jsonb := '{"a": 1}'; k text := 'q'; e jsonb; BEGIN d['b'] := '[1]'; d['b'][2] := '5'; d[k] := to_jsonb(k); e['x']['y'] := '1'; RAISE NOTICE '% % %', d, d['b'][0], e; END $$;
--> NOTICE: {"a": 1, "b": [1, null, 5], "q": "q"} 1 {"x": {"y": 1}}
DO $$ DECLARE d jsonb := '{"a": 1}'; BEGIN d['a']['b'] := '[1]'; END $$;
--> ERROR 22023: cannot replace existing key
DO $$ DECLARE d jsonb := '{"a": 1}'; BEGIN d[NULL] := '[1]'; END $$;
--> ERROR 22004: jsonb subscript in assignment must not be null
DO $$ DECLARE d jsonb := '{"a": 1}'; BEGIN d['a':'b'] := '[1]'; END $$;
--> ERROR 42804: jsonb subscript does not support slices
PREPARE p AS UPDATE t SET j[$1] = $2 WHERE id = $3 RETURNING j;
EXECUTE p('pp', '{"z": 1}', 5);
--> {"n": null, "t": "text", "u": {"k": 1}, "x": {"y": 3}, "z": [null, null, 3], "pp": {"z": 1}}
PREPARE q AS SELECT ('{"a": 1}'::jsonb)[$1];
EXECUTE q('a');
--> 1
CREATE VIEW v AS SELECT id, j['a'] AS a FROM t;
SELECT * FROM v ORDER BY id;
--> 1|1
--> 2|[null, {"b": 1}]
--> 3|NULL
--> 4|NULL
--> 5|NULL
