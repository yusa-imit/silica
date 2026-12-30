SELECT JSON_OBJECT();
--> {}
SELECT JSON_OBJECT('a': 1);
--> {"a" : 1}
SELECT JSON_OBJECT('a' VALUE 1, 'b' VALUE NULL, 'c' VALUE 'x');
--> {"a" : 1, "b" : null, "c" : "x"}
SELECT JSON_OBJECT('a': 1, 'b': NULL ABSENT ON NULL);
--> {"a" : 1}
SELECT JSON_OBJECT('a': 1, 'b': NULL NULL ON NULL);
--> {"a" : 1, "b" : null}
SELECT JSON_OBJECT('a': 1, 'a': 2);
--> {"a" : 1, "a" : 2}
SELECT JSON_OBJECT('a': 1, 'a': 2 WITH UNIQUE);
--> ERROR 22030: duplicate JSON object key value: "a"
SELECT JSON_OBJECT('a': 1, 'a': 2 WITH UNIQUE KEYS);
--> ERROR 22030: duplicate JSON object key value: "a"
SELECT JSON_OBJECT('a': 1, 'a': NULL ABSENT ON NULL WITH UNIQUE KEYS);
--> ERROR 22030: duplicate JSON object key value: "a"
SELECT JSON_OBJECT('a': 1, 'a': NULL NULL ON NULL WITH UNIQUE KEYS);
--> ERROR 22030: duplicate JSON object key value: "a"
SELECT JSON_OBJECT('a': 1, 'a': 2 WITHOUT UNIQUE KEYS);
--> {"a" : 1, "a" : 2}
SELECT JSON_OBJECT('a': 1, 'a': 2 RETURNING jsonb);
--> {"a": 2}
SELECT JSON_OBJECT('a': 1, 'a': 2 WITH UNIQUE KEYS RETURNING jsonb);
--> ERROR 22030: duplicate JSON object key value
SELECT JSON_OBJECT('a': '[1]' FORMAT JSON);
--> {"a" : [1]}
SELECT JSON_OBJECT('a': '[1' FORMAT JSON);
--> ERROR 22P02: invalid input syntax for type json
SELECT JSON_OBJECT('a': '[1]'::json, 'b': '{"x":  1}'::jsonb);
--> {"a": [1], "b": {"x": 1}}
SELECT JSON_OBJECT('a': 1 RETURNING text);
--> {"a" : 1}
SELECT pg_typeof(JSON_OBJECT('a': 1 RETURNING text)), pg_typeof(JSON_OBJECT('a': 1)), pg_typeof(JSON_OBJECT('a': 1 RETURNING jsonb));
--> text|json|jsonb
SELECT JSON_OBJECT('a': 1 RETURNING int);
--> ERROR 42846: cannot cast type json to integer
SELECT JSON_OBJECT(NULL: 1);
--> ERROR 22004: null value not allowed for object key
SELECT JSON_OBJECT(1: 2, true: 3, 2.5: 4);
--> {"1" : 2, "true" : 3, "2.5" : 4}
SELECT JSON_OBJECT('a': DATE '2024-01-02', 'b': 1.50, 'c': true, 'd': ARRAY[1,2]);
--> {"a" : "2024-01-02", "b" : 1.50, "c" : true, "d" : [1,2]}
SELECT JSON_OBJECT('{a,1,b,2}');
--> {"a" : "1", "b" : "2"}
SELECT JSON_OBJECT('{a,b}', '{1,2}');
--> {"a" : "1", "b" : "2"}
SELECT JSON_OBJECT('{a,b}'::text[], '{1,2}'::text[]);
--> {"a" : "1", "b" : "2"}
SELECT JSON_ARRAY();
--> []
SELECT JSON_ARRAY(1, 'a', NULL, true);
--> [1, "a", true]
SELECT JSON_ARRAY(1, 'a', NULL, true NULL ON NULL);
--> [1, "a", null, true]
SELECT JSON_ARRAY(1, 'a', NULL ABSENT ON NULL);
--> [1, "a"]
SELECT JSON_ARRAY(1, '[2]' FORMAT JSON);
--> [1, [2]]
SELECT JSON_ARRAY(RETURNING jsonb);
--> []
SELECT JSON_OBJECT(RETURNING jsonb);
--> {}
SELECT JSON_ARRAY(1, 2 RETURNING jsonb);
--> [1, 2]
SELECT JSON_ARRAY(SELECT x FROM generate_series(1, 3) x);
--> [1, 2, 3]
SELECT JSON_ARRAY(SELECT x FROM (VALUES (3), (1), (NULL), (2)) t(x) ORDER BY x DESC);
--> [3, 2, 1]
SELECT JSON_ARRAY(SELECT x FROM (VALUES (1)) t(x) WHERE x > 5);
--> NULL
SELECT JSON_ARRAY(SELECT x FROM generate_series(1, 3) x RETURNING jsonb);
--> [1, 2, 3]
SELECT JSON_ARRAY(SELECT 1, 2);
--> ERROR 42601: subquery must return only one column
SELECT JSON_ARRAY(VALUES (1), (2));
--> [1, 2]
SELECT JSON_ARRAY(WITH w AS (SELECT 5 AS a) SELECT a FROM w);
--> [5]
CREATE TABLE t (id INTEGER, k TEXT, v INTEGER);
INSERT INTO t VALUES (1, 'a', 10), (2, 'b', NULL), (3, 'c', 30);
SELECT JSON_OBJECTAGG(k: v) FROM t;
--> { "a" : 10, "b" : null, "c" : 30 }
SELECT JSON_OBJECTAGG(k VALUE v) FROM t;
--> { "a" : 10, "b" : null, "c" : 30 }
SELECT JSON_OBJECTAGG(k: v ABSENT ON NULL) FROM t;
--> { "a" : 10, "c" : 30 }
SELECT JSON_OBJECTAGG(k: v RETURNING jsonb) FROM t;
--> {"a": 10, "b": null, "c": 30}
SELECT JSON_OBJECTAGG(k: v ABSENT ON NULL RETURNING jsonb) FROM t;
--> {"a": 10, "c": 30}
SELECT JSON_OBJECTAGG('a': v WITH UNIQUE KEYS) FROM t;
--> ERROR 22030: duplicate JSON object key value: "a"
SELECT JSON_OBJECTAGG('a': v WITH UNIQUE KEYS RETURNING jsonb) FROM t;
--> ERROR 22030: duplicate JSON object key value
SELECT JSON_OBJECTAGG(k: v) FROM t WHERE false;
--> NULL
SELECT JSON_OBJECTAGG(k: v) FILTER (WHERE id > 1) FROM t;
--> { "b" : null, "c" : 30 }
SELECT id, JSON_OBJECTAGG(k: v) OVER (ORDER BY id) FROM t;
--> 1|{ "a" : 10 }
--> 2|{ "a" : 10, "b" : null }
--> 3|{ "a" : 10, "b" : null, "c" : 30 }
SELECT JSON_ARRAYAGG(v) FROM t;
--> [10, 30]
SELECT JSON_ARRAYAGG(v NULL ON NULL) FROM t;
--> [10, null, 30]
SELECT JSON_ARRAYAGG(v ORDER BY id DESC) FROM t;
--> [30, 10]
SELECT JSON_ARRAYAGG(k ORDER BY id DESC RETURNING jsonb) FROM t;
--> ["c", "b", "a"]
SELECT JSON_ARRAYAGG(v ORDER BY id DESC NULL ON NULL RETURNING jsonb) FROM t;
--> [30, null, 10]
SELECT JSON_ARRAYAGG(k FORMAT JSON) FROM t;
--> ERROR 22P02: invalid input syntax for type json
SELECT JSON_ARRAYAGG(id) FILTER (WHERE id > 1) FROM t;
--> [2, 3]
SELECT JSON_ARRAYAGG(id) FROM t WHERE false;
--> NULL
SELECT id, JSON_ARRAYAGG(k) OVER (ORDER BY id) FROM t;
--> 1|["a"]
--> 2|["a", "b"]
--> 3|["a", "b", "c"]
SELECT JSON_OBJECT('id': id, 'k': k, 'rest': JSON_ARRAY(v, id NULL ON NULL)) FROM t ORDER BY id;
--> {"id" : 1, "k" : "a", "rest" : [10, 1]}
--> {"id" : 2, "k" : "b", "rest" : [null, 2]}
--> {"id" : 3, "k" : "c", "rest" : [30, 3]}
CREATE VIEW v AS SELECT JSON_OBJECT('id': id, 'v': v ABSENT ON NULL RETURNING jsonb) AS o, JSON_ARRAY(k, v) AS a FROM t;
SELECT * FROM v;
--> {"v": 10, "id": 1}|["a", 10]
--> {"id": 2}|["b"]
--> {"v": 30, "id": 3}|["c", 30]
SELECT '{"a":1,"a":2}' IS JSON WITH UNIQUE KEYS, '{"a":1,"b":{"c":1,"c":2}}' IS JSON WITH UNIQUE, '{"a":1}' IS JSON OBJECT WITH UNIQUE KEYS, '{"a":1,"a":2}' IS JSON WITHOUT UNIQUE KEYS;
--> f|f|t|t
SELECT '[{"a":1,"a":2}]' IS JSON ARRAY WITH UNIQUE KEYS, '1' IS JSON SCALAR WITH UNIQUE, '{"a":1,"\u0061":2}' IS JSON WITH UNIQUE, '{"a":1,"a":2}'::jsonb IS JSON WITH UNIQUE KEYS, '{"a":1,"a":2}'::json IS NOT JSON WITH UNIQUE KEYS;
--> f|t|f|t|t
SELECT NULL IS JSON, 1 IS JSON;
--> ERROR 42804: cannot use type integer in IS JSON predicate
SELECT JSON_OBJECT('a' VALUE v) FROM t ORDER BY id;
--> {"a" : 10}
--> {"a" : null}
--> {"a" : 30}
CREATE TABLE d (id INTEGER, doc JSONB, txt TEXT);
INSERT INTO d VALUES (1, '{"b": 1, "a": 2}', 'x'), (2, NULL, 'y');
SELECT JSON_OBJECT('id': id, 'doc': doc), pg_typeof(JSON_OBJECT('id': id, 'doc': doc)) FROM d ORDER BY id;
--> {"id": 1, "doc": {"a": 2, "b": 1}}|jsonb
--> {"id": 2, "doc": null}|jsonb
SELECT JSON_ARRAY(id, doc), pg_typeof(JSON_ARRAY(id, doc)) FROM d ORDER BY id;
--> [1, {"a": 2, "b": 1}]|jsonb
--> [2]|jsonb
SELECT JSON_ARRAY(id, doc RETURNING json), pg_typeof(JSON_ARRAY(id, doc RETURNING json)) FROM d ORDER BY id;
--> [1, {"a": 2, "b": 1}]|json
--> [2]|json
SELECT JSON_ARRAYAGG(doc), pg_typeof(JSON_ARRAYAGG(doc)), pg_typeof(JSON_OBJECTAGG(id: doc)), JSON_OBJECTAGG(id: doc) FROM d;
--> [{"a": 2, "b": 1}]|jsonb|jsonb|{"1": {"a": 2, "b": 1}, "2": null}
SELECT id, JSON_ARRAYAGG(doc NULL ON NULL) OVER (ORDER BY id), pg_typeof(JSON_ARRAYAGG(doc) OVER (ORDER BY id)) FROM d;
--> 1|[{"a": 2, "b": 1}]|jsonb
--> 2|[{"a": 2, "b": 1}, null]|jsonb
SELECT JSON_ARRAY(SELECT doc FROM d ORDER BY id), pg_typeof(JSON_ARRAY(SELECT doc FROM d));
--> [{"a": 2, "b": 1}]|jsonb
SELECT JSON_ARRAY(SELECT d FROM d ORDER BY id);
--> [{"id":1,"doc":{"a": 2, "b": 1},"txt":"x"}, 
-->  {"id":2,"doc":null,"txt":"y"}]
SELECT JSON_ARRAYAGG(d ORDER BY id) FROM d;
--> [{"id":1,"doc":{"a": 2, "b": 1},"txt":"x"}, 
-->  {"id":2,"doc":null,"txt":"y"}]
SELECT JSON_ARRAY(JSON_ARRAY(1, doc), JSON_OBJECT('a': JSON_ARRAY())) FROM d ORDER BY id;
--> [[1, {"a": 2, "b": 1}], {"a": []}]
--> [[1], {"a": []}]
SELECT json_agg_strict(doc), jsonb_agg_strict(txt), json_object_agg_strict(id, doc), jsonb_object_agg_strict(id, doc) FROM d;
--> [{"a": 2, "b": 1}]|["x", "y"]|{ "1" : {"a": 2, "b": 1} }|{"1": {"a": 2, "b": 1}}
SELECT json_object_agg_unique(id, doc), jsonb_object_agg_unique(id, doc), json_object_agg_unique_strict(id, doc), jsonb_object_agg_unique_strict(id, doc) FROM d;
--> { "1" : {"a": 2, "b": 1}, "2" : null }|{"1": {"a": 2, "b": 1}, "2": null}|{ "1" : {"a": 2, "b": 1} }|{"1": {"a": 2, "b": 1}}
SELECT json_object_agg_unique('k', id) FROM d;
--> ERROR 22030: duplicate JSON object key value: "k"
SELECT jsonb_object_agg_unique('k', id) FROM d;
--> ERROR 22030: duplicate JSON object key value
SELECT json_object_agg_unique_strict('k', doc) FROM d;
--> ERROR 22030: duplicate JSON object key value: "k"
SELECT json_object_agg_strict(NULL, NULL) FROM d;
--> ERROR 22004: null value not allowed for object key
SELECT json_agg_strict(NULL::int), json_object_agg_strict('a', NULL::int), jsonb_object_agg_strict('a', NULL::int) FROM d;
--> []|{  }|{}
SELECT json_agg_strict(id) FROM d WHERE false;
--> NULL
SELECT id::text IS JSON, txt IS JSON, doc IS JSON OBJECT, doc IS JSON FROM d ORDER BY id;
--> t|f|t|t
--> t|f|NULL|NULL
SELECT now() IS JSON;
--> ERROR 42804: cannot use type timestamp with time zone in IS JSON predicate
SELECT ARRAY[1] IS JSON;
--> ERROR 42804: cannot use type integer[] in IS JSON predicate
SELECT JSON_OBJECT('a': 1 RETURNING varchar(3));
--> {"a
CREATE VIEW w AS SELECT JSON_OBJECT('id': id, 'v': doc ABSENT ON NULL WITH UNIQUE KEYS RETURNING json) AS o, JSON_ARRAY(id, txt NULL ON NULL) AS a, txt IS JSON OBJECT WITH UNIQUE AS i FROM d;
CREATE VIEW w2 AS SELECT JSON_ARRAYAGG(txt ORDER BY id RETURNING jsonb) FILTER (WHERE id > 0) AS a, JSON_OBJECTAGG(id: txt) AS b FROM d;
SELECT * FROM w2;
--> ["x", "y"]|{ "1" : "x", "2" : "y" }
CREATE TABLE g (a INTEGER, b TEXT, j JSON GENERATED ALWAYS AS (JSON_OBJECT('a': a, 'b': b)) STORED);
INSERT INTO g VALUES (1, 'x');
SELECT * FROM g;
--> 1|x|{"a" : 1, "b" : "x"}
SELECT jsonb_object_agg_strict(NULL, NULL) FROM d;
--> ERROR 22023: field name must not be null
SELECT json_object_agg_unique_strict(NULL, NULL) FROM d;
--> ERROR 22004: null value not allowed for object key
SELECT jsonb_object_agg_unique_strict(NULL, NULL) FROM d;
--> ERROR 22023: field name must not be null
SELECT JSON_OBJECT(NULL: NULL ABSENT ON NULL);
--> {}
SELECT JSON_OBJECT(NULL: NULL ABSENT ON NULL RETURNING jsonb);
--> ERROR 22023: argument 1: key must not be null
SELECT JSON_OBJECT(NULL: NULL ABSENT ON NULL WITH UNIQUE KEYS);
--> ERROR 22004: null value not allowed for object key
SELECT JSON_OBJECT(NULL: NULL ABSENT ON NULL WITH UNIQUE KEYS RETURNING jsonb);
--> ERROR 22023: argument 1: key must not be null
SELECT JSON_OBJECT(ARRAY[1]: 1);
--> ERROR 22023: key value must be scalar, not array, composite, or json
SELECT JSON_OBJECTAGG(NULL: NULL ABSENT ON NULL) FROM d;
--> ERROR 22004: null value not allowed for object key
SELECT JSON_OBJECT('a': 1 RETURNING date);
--> ERROR 42846: cannot cast type json to date
SELECT encode(JSON_OBJECT('a': 1 RETURNING bytea FORMAT JSON), 'escape');
--> {"a" : 1}
SET search_path TO '';
SELECT JSON_ARRAY(1, NULL NULL ON NULL) AS a, JSON_OBJECT('a': 1) AS o, JSON_ARRAYAGG(1) AS g;
--> [1, null]|{"a" : 1}|[1]
RESET search_path;
