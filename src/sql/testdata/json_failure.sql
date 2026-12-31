SELECT json_object('{{a,1,2},{b,3,4}}');
--> ERROR 2202E: array must have two columns
SELECT json_object('{a,1,b}');
--> ERROR 2202E: array must have even number of elements
SELECT json_object('{{a,1},{b,3}}');
--> {"a" : "1", "b" : "3"}
SELECT json_object('{{{a,1},{b,3}}}');
--> ERROR 2202E: wrong number of array subscripts
SELECT json_object('{{a},{b}}');
--> ERROR 2202E: array must have two columns
SELECT json_object('{a,b}', '{{1,2}}');
--> ERROR 2202E: wrong number of array subscripts
SELECT json_object('{{a,b}}', '{1,2}');
--> ERROR 2202E: wrong number of array subscripts
SELECT json_object('{a,b}', '{1}');
--> ERROR 2202E: mismatched array dimensions
SELECT json_object('{a,NULL}', '{1,2}');
--> ERROR 22004: null value not allowed for object key
SELECT json_object('{NULL,1}');
--> ERROR 22004: null value not allowed for object key
SELECT json_object('{}');
--> {}
SELECT jsonb_object('{{a,1,2},{b,3,4}}');
--> ERROR 2202E: array must have two columns
SELECT jsonb_object('{a,b}', '{{1,2}}');
--> ERROR 2202E: wrong number of array subscripts
SELECT json_build_object(NULL, 1);
--> ERROR 22004: null value not allowed for object key
SELECT json_build_object('a', 1, NULL, 1);
--> ERROR 22004: null value not allowed for object key
SELECT json_build_object('a');
--> ERROR 22023: argument list must have even number of elements
SELECT jsonb_build_object(NULL, 1);
--> ERROR 22023: argument 1: key must not be null
SELECT jsonb_build_object('a');
--> ERROR 22023: argument list must have even number of elements
SELECT jsonb_build_object('a', 1, NULL, 1);
--> ERROR 22023: argument 3: key must not be null
SELECT json_object_agg(NULL, 1);
--> ERROR 22004: null value not allowed for object key
SELECT jsonb_object_agg(NULL, 1);
--> ERROR 22023: field name must not be null
SELECT json_build_object('{a,b}'::int[], 1);
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT json_build_object('{1,2}'::int[], 1);
--> ERROR 22023: key value must be scalar, not array, composite, or json
SELECT json_build_object('{"a":1}'::json, 1);
--> ERROR 22023: key value must be scalar, not array, composite, or json
SELECT jsonb_build_object('{"a":1}'::jsonb, 1);
--> ERROR 22023: key value must be scalar, not array, composite, or json
SELECT json_array_length('{"a":1}');
--> ERROR 22023: cannot get array length of a non-array
SELECT json_array_length('1');
--> ERROR 22023: cannot get array length of a scalar
SELECT jsonb_array_length('{"a":1}');
--> ERROR 22023: cannot get array length of a non-array
SELECT jsonb_array_length('1');
--> ERROR 22023: cannot get array length of a scalar
SELECT json_array_elements('{"a":1}');
--> ERROR 22023: cannot call json_array_elements on a non-array
SELECT json_array_elements('1');
--> ERROR 22023: cannot call json_array_elements on a scalar
SELECT jsonb_array_elements('{"a":1}');
--> ERROR 22023: cannot extract elements from an object
SELECT jsonb_array_elements('1');
--> ERROR 22023: cannot extract elements from a scalar
SELECT json_array_elements_text('1');
--> ERROR 22023: cannot call json_array_elements_text on a scalar
SELECT jsonb_array_elements_text('{}');
--> ERROR 22023: cannot extract elements from an object
SELECT json_object_keys('[1]');
--> ERROR 22023: cannot call json_object_keys on an array
SELECT json_object_keys('1');
--> ERROR 22023: cannot call json_object_keys on a scalar
SELECT jsonb_object_keys('[1]');
--> ERROR 22023: cannot call jsonb_object_keys on an array
SELECT jsonb_object_keys('1');
--> ERROR 22023: cannot call jsonb_object_keys on a scalar
SELECT json_each('[1]');
--> ERROR 22023: cannot deconstruct an array as an object
SELECT json_each('1');
--> ERROR 22023: cannot deconstruct a scalar
SELECT jsonb_each('[1]');
--> ERROR 22023: cannot call jsonb_each on a non-object
SELECT jsonb_each('1');
--> ERROR 22023: cannot call jsonb_each on a non-object
SELECT json_each_text('[1]');
--> ERROR 22023: cannot deconstruct an array as an object
SELECT jsonb_each_text('1');
--> ERROR 22023: cannot call jsonb_each_text on a non-object
SELECT jsonb_set('1', '{a}', '2');
--> ERROR 22023: cannot set path in scalar
SELECT jsonb_set('{"a":1}', '{a,NULL}', '2');
--> ERROR 22004: path element at position 2 is null
SELECT jsonb_set('[1]', '{a}', '2');
--> ERROR 22P02: path element at position 1 is not an integer: "a"
SELECT jsonb_set('{"a":[1]}', '{a,b}', '2');
--> ERROR 22P02: path element at position 2 is not an integer: "b"
SELECT jsonb_insert('1', '{a}', '2');
--> ERROR 22023: cannot set path in scalar
SELECT jsonb_insert('{"a":1}', '{a}', '2');
--> ERROR 22023: cannot replace existing key
SELECT jsonb_insert('[1]', '{a}', '2');
--> ERROR 22P02: path element at position 1 is not an integer: "a"
SELECT '1'::jsonb - 'a';
--> ERROR 22023: cannot delete from scalar
SELECT '1'::jsonb - 1;
--> ERROR 22023: cannot delete from scalar
SELECT '{"a":1}'::jsonb - 1;
--> ERROR 22023: cannot delete from object using integer index
SELECT '1'::jsonb - '{a}'::text[];
--> ERROR 22023: cannot delete from scalar
SELECT '1'::jsonb #- '{a}';
--> ERROR 22023: cannot delete path in scalar
SELECT '[1]'::jsonb #- '{a}';
--> ERROR 22P02: path element at position 1 is not an integer: "a"
SELECT jsonb_set_lax('{"a":1}', '{a}', NULL, true, 'x');
--> ERROR 22023: null_value_treatment must be "delete_key", "return_target", "use_json_null", or "raise_exception"
SELECT jsonb_set_lax('{"a":1}', '{a}', NULL, true, 'raise_exception');
--> ERROR 22004: JSON value must not be null
SELECT jsonb_set_lax('{"a":1}', '{a}', NULL, true, NULL);
--> ERROR 22023: null_value_treatment must be "delete_key", "return_target", "use_json_null", or "raise_exception"
SELECT ('1'::jsonb)::int, ('"a"'::jsonb)::int;
--> ERROR 22023: cannot cast jsonb string to type integer
SELECT ('"a"'::jsonb)::boolean;
--> ERROR 22023: cannot cast jsonb string to type boolean
SELECT ('[1]'::jsonb)::numeric;
--> ERROR 22023: cannot cast jsonb array to type numeric
SELECT ('{}'::jsonb)::float8;
--> ERROR 22023: cannot cast jsonb object to type double precision
SELECT ('null'::jsonb)::bigint;
--> ERROR 22023: cannot cast jsonb null to type bigint
SELECT json_build_object(ROW(1, 2), 1);
--> ERROR 22023: key value must be scalar, not array, composite, or json
SELECT json_object_agg(k, 1) FROM (VALUES ('a'), (NULL)) v (k);
--> ERROR 22004: null value not allowed for object key
SELECT jsonb_object_agg(k, 1) FROM (VALUES ('a'), (NULL)) v (k);
--> ERROR 22023: field name must not be null
SELECT jsonb_set('{"a": {"b": [1]}}', '{a,b,c}', '2');
--> ERROR 22P02: path element at position 3 is not an integer: "c"
SELECT jsonb_set('{"a": {"b": [1]}}', '{a,b,NULL}', '2');
--> ERROR 22004: path element at position 3 is null
SELECT jsonb_set('{"a": 1}', '{{a}}', '2');
--> ERROR 2202E: wrong number of array subscripts
SELECT '{"a": 1}'::jsonb #- '{{a}}';
--> ERROR 2202E: wrong number of array subscripts
SELECT jsonb_insert('{"a": {"b": [1]}}', '{a,b}', '2');
--> ERROR 22023: cannot replace existing key
SELECT jsonb_insert('{"a": {"b": [1]}}', '{a,b,0}', '2');
--> {"a": {"b": [2, 1]}}
SELECT jsonb_set_lax('{"a":1}', '{a}', NULL, true, 'delete_key');
--> {}
SELECT * FROM json_each('[1]');
--> ERROR 22023: cannot deconstruct an array as an object
SELECT * FROM jsonb_each_text('[1]');
--> ERROR 22023: cannot call jsonb_each_text on a non-object
SELECT * FROM json_array_elements_text('{"a": 1}');
--> ERROR 22023: cannot call json_array_elements_text on a non-array
SELECT * FROM jsonb_array_elements('1');
--> ERROR 22023: cannot extract elements from a scalar
SELECT 'INF'::numeric::json;
--> ERROR 42846: cannot cast type numeric to json
SELECT 'NaN'::float8::jsonb;
--> ERROR 42846: cannot cast type double precision to jsonb
SELECT 1::json, 1;
--> ERROR 42846: cannot cast type integer to json
SELECT CAST(1.5 AS jsonb);
--> ERROR 42846: cannot cast type numeric to jsonb
SELECT true::jsonb;
--> ERROR 42846: cannot cast type boolean to jsonb
SELECT n::json FROM (VALUES (1), (2)) v (n);
--> ERROR 42846: cannot cast type integer to json
SELECT to_json('INF'::numeric), to_json(1), '1'::json, '1.50'::varchar::jsonb, 'true'::text::json;
--> "Infinity"|1|1|1.50|true
