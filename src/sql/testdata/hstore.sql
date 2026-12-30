CREATE EXTENSION hstore;
SELECT ''::hstore, 'a=>1'::hstore, 'b=>2, a=>1'::hstore, 'aa=>1, b=>2'::hstore;
--> |"a"=>"1"|"a"=>"1", "b"=>"2"|"b"=>"2", "aa"=>"1"
SELECT 'a=>1, a=>2'::hstore;
--> "a"=>"1"
SELECT '"a b"=>"c\"d", x=>null, y=>"null", z=>NULL'::hstore;
--> "x"=>NULL, "y"=>"null", "z"=>NULL, "a b"=>"c\"d"
SELECT 'a=>1 b=>2'::hstore;
--> ERROR 42601: syntax error in hstore, near "b" at position 5
SELECT 'a'::hstore;
--> ERROR 42601: syntax error in hstore: unexpected end of string
SELECT 'a='::hstore;
--> ERROR 42601: syntax error in hstore: unexpected end of string
SELECT 'a=>'::hstore;
--> ERROR 42601: syntax error in hstore: unexpected end of string
SELECT '=>1'::hstore;
--> ERROR 42601: syntax error in hstore, near "=" at position 0
SELECT 'a = >1'::hstore;
--> ERROR 42601: syntax error in hstore, near " " at position 3
SELECT '"a=>1'::hstore;
--> ERROR 42601: syntax error in hstore: unexpected end of string
SELECT 'a=>1,'::hstore;
--> "a"=>"1"
SELECT 'a=>1,,b=>2'::hstore;
--> "a"=>"1", ",b"=>"2"
SELECT 'a=>,b=>2'::hstore;
--> "a"=>",b=>2"
SELECT '\a=>\1, b\=c=>d\,e'::hstore;
--> "a"=>"1", "b=c"=>"d,e"
SELECT ' a  =>  1  '::hstore;
--> "a"=>"1"
SELECT 'a=>1, 한글=>값'::hstore;
--> "a"=>"1", "한글"=>"값"
SELECT 'a=>1 한'::hstore;
--> ERROR 42601: syntax error in hstore, near "한" at position 5
SELECT 'a=>1'::hstore -> 'a', 'a=>1'::hstore -> 'b', 'a=>NULL'::hstore -> 'a';
--> 1|NULL|NULL
SELECT 'a=>1, b=>2'::hstore -> ARRAY['a','c','b'];
--> {1,NULL,2}
SELECT 'a=>1, b=>2'::hstore -> ARRAY['a',NULL];
--> {1,NULL}
SELECT 'a=>1, b=>2'::hstore -> ARRAY[]::text[];
--> {}
SELECT 'a=>1'::hstore ? 'a', 'a=>NULL'::hstore ? 'a', 'a=>1'::hstore ? 'b';
--> t|t|f
SELECT 'a=>1,b=>2'::hstore ?& ARRAY['a','b'], 'a=>1,b=>2'::hstore ?& ARRAY['a','c'], 'a=>1,b=>2'::hstore ?| ARRAY['a','c'], 'a=>1'::hstore ?| '{x,a}', 'a=>1'::hstore ?& '{}', 'a=>1'::hstore ?| '{}';
--> t|f|t|t|t|f
SELECT 'a=>1,b=>2'::hstore @> 'a=>1', 'a=>1,b=>2'::hstore @> 'a=>2', 'a=>NULL'::hstore @> 'a=>NULL', 'a=>1'::hstore <@ 'a=>1,b=>2', 'a=>1' <@ 'a=>1,b=>2'::hstore;
--> t|f|t|t|t
SELECT 'a=>1,b=>2'::hstore || 'b=>3,c=>4', 'a=>1' || 'a=>2'::hstore, 'a=>1'::hstore || NULL;
--> "a"=>"1", "b"=>"3", "c"=>"4"|"a"=>"2"|NULL
SELECT 'a=>1'::hstore || 'x'::text;
--> "a"=>"1"x
SELECT 'x'::text || 'a=>1'::hstore;
--> x"a"=>"1"
SELECT 'a=>1,b=>2'::hstore - 'a'::text, 'a=>1,b=>2'::hstore - ARRAY['a','b','c'], 'a=>1,b=>2'::hstore - 'a=>1,b=>3'::hstore, 'a=>1,b=>2'::hstore - 'a=>1';
--> "b"=>"2"||"b"=>"2"|"b"=>"2"
SELECT 'a=>1,b=>2'::hstore - 'a';
--> ERROR 42601: syntax error in hstore: unexpected end of string
SELECT 'a=>1'::hstore = 'a=>1', 'a=>1'::hstore <> 'a=>2', 'a=>1'::hstore = 'a=>1,b=>2';
--> t|t|f
SELECT 'a=>1'::hstore < 'a=>2'::hstore;
--> ERROR 42883: operator does not exist: hstore < hstore
SELECT 'a=>1'::hstore -> 1;
--> ERROR 42883: operator does not exist: hstore -> integer
SELECT 'a=>1'::hstore ->> 'a';
--> ERROR 42883: operator does not exist: hstore ->> unknown
SELECT 'a=>1'::hstore + 'a=>1'::hstore;
--> ERROR 42883: operator does not exist: hstore + hstore
SELECT 'a=>1'::hstore @> 5;
--> ERROR 42883: operator does not exist: hstore @> integer
SELECT 'a=>1'::hstore = 5;
--> ERROR 42883: operator does not exist: hstore = integer
SELECT 'a=>1'::hstore = 'a'::text;
--> ERROR 42883: operator does not exist: hstore = text
SELECT hstore('a','1'), hstore('a',NULL), hstore(NULL,'1'), hstore('a=>1');
--> "a"=>"1"|"a"=>NULL|NULL|"a"=>"1"
SELECT hstore(ARRAY['a','b'], ARRAY['1','2']), hstore(ARRAY['a','b'], NULL), hstore(ARRAY['a','b'], ARRAY['1',NULL]);
--> "a"=>"1", "b"=>"2"|"a"=>NULL, "b"=>NULL|"a"=>"1", "b"=>NULL
SELECT hstore(ARRAY['a','b'], ARRAY['1']);
--> ERROR 2202E: arrays must have same bounds
SELECT hstore(ARRAY['a',NULL], ARRAY['1','2']);
--> ERROR 22004: null value not allowed for hstore key
SELECT hstore(ARRAY['a','1','b','2']), hstore(ARRAY[['a','1'],['b','2']]), hstore(ARRAY[]::text[]), hstore('{}'::text[]);
--> "a"=>"1", "b"=>"2"|"a"=>"1", "b"=>"2"||
SELECT hstore(ARRAY['a','1','b']);
--> ERROR 2202E: array must have even number of elements
SELECT hstore(ARRAY[['a','1','b']]);
--> ERROR 2202E: array must have two columns
SELECT hstore(ARRAY[[['a','1']]]);
--> ERROR 2202E: wrong number of array subscripts
SELECT hstore(ARRAY[NULL,'1']);
--> ERROR 22004: null value not allowed for hstore key
SELECT ARRAY['a','1','b','2']::hstore, '{a,1}'::text[]::hstore;
--> "a"=>"1", "b"=>"2"|"a"=>"1"
SELECT ARRAY[1,2]::hstore;
--> ERROR 42846: cannot cast type integer[] to hstore
SELECT hstore('a', 1);
--> ERROR 42883: function hstore(unknown, integer) does not exist
SELECT hstore(1);
--> ERROR 42883: function hstore(integer) does not exist
SELECT hstore('a'::text, 'b'::text), tconvert('x', 'y'), tconvert(NULL, 'y');
--> "a"=>"b"|"x"=>"y"|NULL
SELECT fetchval('a=>1', 'a'), slice_array('a=>1,b=>2', ARRAY['b','c']), slice('a=>1,b=>2,c=>3', ARRAY['b','c','x']);
--> 1|{2,NULL}|"b"=>"2", "c"=>"3"
SELECT isexists('a=>1','a'), exist('a=>1','a'), exist('a=>1','b'), exists_any('a=>1',ARRAY['a','b']), exists_all('a=>1',ARRAY['a','b']), isdefined('a=>NULL','a'), defined('a=>1','a');
--> t|t|f|t|f|f|t
SELECT exists_any('a=>1', ARRAY[NULL]::text[]), exists_all('a=>1', ARRAY['a', NULL]);
--> f|t
SELECT delete('a=>1,b=>2', 'a'), delete('a=>1,b=>2', ARRAY['a','b']), delete('a=>1,b=>2', 'a=>1'::hstore), delete('a=>1,b=>2'::hstore, 'b=>2,a=>3'::hstore);
--> "b"=>"2"||"b"=>"2"|"a"=>"1"
SELECT hs_concat('a=>1','b=>2'), hs_contains('a=>1,b=>2','b=>2'), hs_contained('a=>1,b=>2','b=>2');
--> "a"=>"1", "b"=>"2"|t|f
SELECT akeys('aa=>1,b=>2,c=>NULL'), avals('aa=>1,b=>2,c=>NULL'), akeys(''), avals('');
--> {b,c,aa}|{2,NULL,1}|{}|{}
SELECT hstore_to_array('aa=>1,b=>2,c=>NULL'), hstore_to_matrix('aa=>1,b=>2,c=>NULL'), hstore_to_array(''), hstore_to_matrix('');
--> {b,2,c,NULL,aa,1}|{{b,2},{c,NULL},{aa,1}}|{}|{}
SELECT hstore_to_json('"a key"=>1, b=>t, c=>null, d=>12345, e=>012345, f=>1.234, g=>2.345e+4');
--> {"b": "t", "c": null, "d": "12345", "e": "012345", "f": "1.234", "g": "2.345e+4", "a key": "1"}
SELECT hstore_to_json_loose('"a key"=>1, b=>t, c=>null, d=>12345, e=>012345, f=>1.234, g=>2.345e+4, h=>"1 ", i=>-, j=>-5, k=>f, l=>"q\"r"');
--> {"b": true, "c": null, "d": 12345, "e": "012345", "f": 1.234, "g": 2.345e+4, "h": "1 ", "i": "-", "j": -5, "k": false, "l": "q\"r", "a key": 1}
SELECT hstore_to_jsonb('"a key"=>1, b=>t, c=>null, d=>12345, e=>012345, f=>1.234, g=>2.345e+4');
--> {"b": "t", "c": null, "d": "12345", "e": "012345", "f": "1.234", "g": "2.345e+4", "a key": "1"}
SELECT hstore_to_jsonb_loose('"a key"=>1, b=>t, c=>null, d=>12345, e=>012345, f=>1.234, g=>2.345e+4');
--> {"b": true, "c": null, "d": 12345, "e": "012345", "f": 1.234, "g": 23450, "a key": 1}
SELECT 'a=>1,b=>NULL'::hstore::json, 'a=>1,b=>NULL'::hstore::jsonb, ''::hstore::json;
--> {"a": "1", "b": null}|{"a": "1", "b": null}|{}
SELECT '{"a":1}'::json::hstore;
--> ERROR 42846: cannot cast type json to hstore
SELECT 'a=>1'::hstore::text, 'a=>1'::hstore::varchar, ('a=>1'::text)::hstore;
--> "a"=>"1"|"a"=>"1"|"a"=>"1"
SELECT hstore_cmp('a=>1','a=>2'), hstore_eq('a=>1','a=>1'), hstore_ne('a=>1','a=>1'), hstore_lt('a=>1','a=>2'), hstore_le('a=>1','a=>1'), hstore_gt('a=>1','a=>2'), hstore_ge('a=>1','a=>1');
--> -1|t|f|t|t|f|t
SELECT * FROM each('aa=>1,b=>2,c=>NULL');
--> b|2
--> c|NULL
--> aa|1
SELECT * FROM each('aa=>1,b=>2') AS t(k, v) WHERE v = '2';
--> b|2
SELECT * FROM each('aa=>1,b=>2') WITH ORDINALITY;
--> b|2|1
--> aa|1|2
SELECT e.key, e.value FROM each('aa=>1,b=>2'::hstore) e ORDER BY 1;
--> aa|1
--> b|2
SELECT each('aa=>1,b=>2');
--> (b,2)
--> (aa,1)
SELECT (each('aa=>1,b=>2')).*;
--> b|2
--> aa|1
SELECT (each('aa=>1,b=>2')).key;
--> b
--> aa
SELECT skeys('aa=>1,b=>2'), svals('aa=>1,b=>NULL');
--> b|NULL
--> aa|1
SELECT * FROM skeys('aa=>1,b=>2');
--> b
--> aa
SELECT * FROM svals('aa=>1,b=>2') v;
--> 2
--> 1
SELECT * FROM skeys('aa=>1,b=>2') WITH ORDINALITY AS t(k, n);
--> b|1
--> aa|2
SELECT count(*) FROM each(NULL);
--> 0
SELECT ('a=>1,b=>2'::hstore)['a'], ('a=>1,b=>2'::hstore)['z'], ('a=>1,b=>2'::hstore)[NULL];
--> 1|NULL|NULL
SELECT ('a=>1,b=>2'::hstore)['a']['b'];
--> ERROR 0A000: hstore allows only one subscript
SELECT ('a=>1,b=>2'::hstore)['a':'b'];
--> ERROR 0A000: hstore allows only one subscript
SELECT ('a=>1,b=>2'::hstore)[1];
--> NULL
SELECT akeys(5);
--> ERROR 42883: function akeys(integer) does not exist
SELECT akeys('a=>1','b');
--> ERROR 42883: function akeys(unknown, unknown) does not exist
SELECT nofunc('a=>1'::hstore);
--> ERROR 42883: function nofunc(hstore) does not exist
SELECT pg_typeof('a=>1'::hstore), pg_typeof('a=>1'::hstore -> 'a'), pg_typeof('a=>1'::hstore -> ARRAY['a']), pg_typeof('a=>1'::hstore || 'a=>1'), pg_typeof('a=>1'::hstore - 'a'::text), pg_typeof(hstore('a','b')), pg_typeof(ARRAY['a=>1'::hstore]);
--> hstore|text|text[]|hstore|hstore|hstore|hstore[]
SELECT 'a=>1'::hstore(5);
--> ERROR 42601: type modifier is not allowed for type "hstore"
SELECT hstore 'a=>1';
--> "a"=>"1"
