SELECT jsonb_to_tsvector('english', '{"a b": "cats dogs", "c": 123, "d": true, "e": ["fat", null, {"x y": "rats"}]}', '["string", "numeric"]');
--> '123':1 'cat':7 'dog':8 'fat':3 'rat':5
SELECT jsonb_to_tsvector('english', '{"a b": "cats dogs", "c": 123, "d": true, "e": ["fat", null, {"x y": "rats"}]}', '"all"');
--> '123':3 'b':19 'c':1 'cat':21 'd':5 'dog':22 'e':9 'fat':11 'rat':16 'true':7 'x':13 'y':14
SELECT json_to_tsvector('{"a b": "cats dogs", "c": 123.50, "d": true}'::json, '["key","boolean","numeric"]');
--> '123.50':6 'b':2 'c':4 'd':8 'true':10
SELECT jsonb_to_tsvector('{"a b": "cats dogs", "c": 123.50, "d": true}'::jsonb, '"key"');
--> 'b':6 'c':1 'd':3
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}', '["STRING", "Key"]'), jsonb_to_tsvector('{"a b": "cats dogs"}', '"ALL"');
--> 'b':2 'cat':4 'dog':5|'b':2 'cat':4 'dog':5
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}', '[]'), jsonb_to_tsvector('{"a b": "cats dogs"}', NULL), jsonb_to_tsvector('"cats"', '"string"');
--> |NULL|'cat':1
SELECT jsonb_to_tsvector('simple', '["The Cats", 1e3, false]', '"all"'), to_tsvector('{"a": "cats", "b": 1}'::jsonb);
--> '1000':4 'cats':2 'false':6 'the':1|'cat':1
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}', '{}');
--> ERROR 22023: wrong flag type, only arrays and scalars are allowed
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}', '[1]');
--> ERROR 22023: flag array element is not a string
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}', '["string", "keys"]');
--> ERROR 22023: wrong flag in flag array: "keys"
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}', '1');
--> ERROR 22023: flag array element is not a string
SELECT jsonb_to_tsvector('no', '{"a b": "cats dogs"}', '"all"');
--> ERROR 42704: text search configuration "no" does not exist
SELECT jsonb_to_tsvector('{"a b": "cats dogs"}'::jsonb);
--> ERROR 42883: function jsonb_to_tsvector(jsonb) does not exist
CREATE TABLE notes (id INTEGER, blocks JSONB, words TSVECTOR GENERATED ALWAYS AS (jsonb_to_tsvector('english', blocks, '["string"]')) STORED);
INSERT INTO notes VALUES (1, '[{"type": "md", "text": "Fat cats"}]'), (2, NULL);
SELECT * FROM notes ORDER BY id;
--> 1|[{"text": "Fat cats", "type": "md"}]|'cat':2 'fat':1 'md':4
--> 2|NULL|NULL
DROP TABLE notes;
