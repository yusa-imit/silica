SELECT array_append(ARRAY['a'::text], 'xy'::"char");
--> ERROR 42883: function array_append(text[], "char") does not exist
SELECT array_append(ARRAY['a'], 'xy'::"char");
--> ERROR 42883: function array_append(text[], "char") does not exist
SELECT array_append(ARRAY['xy'::"char"], 'abc');
--> {x,a}
SELECT array_append(ARRAY['xy'::"char"], 'abc'::text);
--> ERROR 42883: function array_append("char"[], text) does not exist
SELECT array_append('{ab,cd}', 'xy'::"char");
--> {a,c,x}
SELECT array_append(ARRAY['xy'::"char"], 'ab'::"char");
--> {x,a}
SELECT array_agg(c) FROM (VALUES ('a'::"char"), ('b')) v(c);
--> {a,b}
SELECT array_agg(c) || ARRAY['x','y'] FROM (VALUES ('a'::"char"), ('b')) v(c);
--> ERROR 42883: operator does not exist: "char"[] || text[]
SELECT array_remove(ARRAY['a'::"char"], 'abc');
--> {}
SELECT ARRAY['a'::"char"] || 'abc';
--> ERROR 22P02: malformed array literal: "abc"
SELECT ARRAY['a'::"char"] || '{abc,def}';
--> {a,a,d}
SELECT '{abc,def}' || ARRAY['a'::"char"];
--> {a,d,a}
SELECT ARRAY['a'::"char"] || NULL;
--> {a}
SELECT 'a'::"char" = ANY (ARRAY['a','b']);
--> t
SELECT 'a'::"char" = ANY ('{a,b}');
--> t
SELECT 'a'::"char" = ANY ('{abc,b}');
--> t
SELECT 'a'::"char" IN ('abc', 'b');
--> t
SELECT 'a'::"char" = 'abc';
--> t
SELECT 'a'::"char" = 'abc'::text;
--> f
SELECT ARRAY['a'::"char"] = ARRAY['a'];
--> ERROR 42883: operator does not exist: "char"[] = text[]
SELECT ARRAY['a'::"char"] = '{abc}';
--> t
SELECT ARRAY['a'::"char"] @> ARRAY['a'];
--> ERROR 42883: operator does not exist: "char"[] @> text[]
SELECT ARRAY['a'::"char"] && ARRAY['a'::"char"];
--> t
SELECT greatest('a'::"char", 'bcd'), least('a'::"char", 'Bcd');
--> b|B
SELECT CASE WHEN true THEN 'abc' ELSE 'x'::"char" END;
--> a
SELECT CASE 'a'::"char" WHEN 'abc' THEN 1 ELSE 2 END;
--> 1
SELECT CASE 'a'::"char" WHEN 'abc'::text THEN 1 ELSE 2 END;
--> 2
SELECT nullif('a'::"char", 'abc'), nullif('abc', 'a'::"char");
--> NULL|NULL
SELECT nullif('a'::"char", 'abc'::text);
--> a
SELECT 'a'::"char" BETWEEN 'aa' AND 'bb';
--> t
SELECT array_to_string(ARRAY['a'::"char", 'bc'], ',');
--> a,b
SELECT concat('a'::"char", 'bc'), length('a'::"char"), upper('a'::"char");
--> abc|1|A
SELECT 'a'::"char" LIKE 'a%';
--> t
SELECT 'a'::"char" ~ 'a';
--> t
SELECT string_agg(c, ',') FROM (VALUES ('a'::"char"), ('b')) v(c);
--> a,b
SELECT string_agg(c::text, ',') FROM (VALUES ('a'::"char"), ('b')) v(c);
--> a,b
SELECT 'x'::"char" INTERSECT SELECT 'xyz';
--> x
SELECT 'xyz' EXCEPT SELECT 'x'::"char";
SELECT * FROM (VALUES ('xy'::"char", 1), ('abc', 2), (NULL, 3)) v(a, b) ORDER BY 2;
--> x|1
--> a|2
--> NULL|3
CREATE TABLE cc (a "char", b "char"[], t text);
INSERT INTO cc VALUES ('abc', '{abc,def}', 'long'), ('x'::text, ARRAY['ab','cd'], 'c'::"char");
SELECT * FROM cc;
--> a|{a,d}|long
--> x|{a,c}|c
UPDATE cc SET a = t, t = a;
SELECT * FROM cc;
--> l|{a,d}|a
--> c|{a,c}|x
SELECT a = t FROM cc;
--> f
--> f
SELECT b || a, a || b FROM cc;
--> {a,d,l}|{l,a,d}
--> {a,c,c}|{c,a,c}
SELECT b || t FROM cc;
--> ERROR 42883: operator does not exist: "char"[] || text
SELECT a, count(*) FROM cc GROUP BY a ORDER BY a;
--> c|1
--> l|1
DROP TABLE cc;
CREATE TYPE mood AS ENUM ('sad', 'ok');
SELECT array_append('{sad}', 'ok'::mood), array_prepend('ok'::mood, '{sad}');
--> {sad,ok}|{ok,sad}
SELECT array_append('{bad}', 'ok'::mood);
--> ERROR 22P02: invalid input value for enum mood: "bad"
SELECT array_append(ARRAY['sad'], 'ok'::mood);
--> ERROR 42883: function array_append(text[], mood) does not exist
SELECT array_position('{sad,ok}', 'ok'::mood), array_remove('{sad,ok}', 'ok'::mood);
--> 2|{sad}
SELECT array_positions('{sad,ok}', 'ok'::mood), array_replace('{sad,ok}', 'ok'::mood, 'sad');
--> {2}|{sad,sad}
SELECT array_position(ARRAY['a','b'], 'b'::"char");
--> ERROR 42883: function array_position(text[], "char") does not exist
SELECT 'a'::"char" = ANY (ARRAY['a'::text]), 'a'::text = ANY (ARRAY['a'::"char"]), 'a' = ANY (ARRAY['a'::"char"]);
--> t|t|t
SELECT 'abc' = ANY (ARRAY['a'::"char"]);
--> t
SELECT 'a'::"char" <> ALL (ARRAY['a'::varchar]);
--> f
CREATE TYPE pr AS (x int, y int);
SELECT array_append('{"(1,2)"}', ROW(3,4)::pr);
--> {"(1,2)","(3,4)"}
SELECT array_append(NULL, 'ok'::mood), array_append(NULL, 'ab'::"char");
--> {ok}|{a}
SELECT array_append(NULL, int4range(1,2)), array_append('{empty}', int4range(1,2));
--> {"[1,2)"}|{empty,"[1,2)"}
DROP TYPE pr;
DROP TYPE mood;
SELECT show_trgm('')::"char" || show_trgm('a');
--> ERROR 42883: function show_trgm(unknown) does not exist
SELECT 'x'::"char" || ARRAY['  a',' a '];
--> ERROR 42883: operator does not exist: "char" || text[]
SELECT ARRAY['xy'::"char"] || ARRAY['  a',' a '];
--> ERROR 42883: operator does not exist: "char"[] || text[]
SELECT ARRAY['xy'::"char"] || 'abc'::text;
--> ERROR 42883: operator does not exist: "char"[] || text
SELECT 'sad'::"char" UNION ALL SELECT NULL;
--> s
--> NULL
SELECT x, pg_typeof(x) FROM (SELECT 'sad'::"char" UNION ALL SELECT 'bbb') q(x);
--> s|"char"
--> b|"char"
SELECT '한'::"char", ('한'::"char")::text, octet_length(('한'::"char")::text);
--> \355|\355|4
SELECT ARRAY['a'::"char", '한'];
--> {a,"\\355"}
SELECT '{a,한}'::"char"[];
--> {a,"\\355"}
SELECT 'a'::"char" = '한';
--> f
SELECT ascii('한'::"char");
--> 92
SELECT '\101'::"char", '\1'::"char", '\1014'::"char", '\400'::"char", '\377'::"char", '\177'::"char" = '\177', '\001'::"char" = '\001';
--> A|\|\||\377|t|t
SELECT '\000'::"char" = '', length('\000'::"char"), length(''::"char"), ''::"char" IS NULL;
--> t|0|0|f
SELECT '\'::"char", '\\'::"char", '\0'::"char", '\089'::"char", '\08'::"char";
--> \|\|\|\|\
SELECT 65::"char", (-19)::"char", 0::"char" = '', 200::"char";
--> ERROR 22003: "char" out of range
SELECT 'A'::"char"::int, '한'::"char"::int, ''::"char"::int, '\377'::"char"::int;
--> 65|-19|0|-1
SELECT 127::"char" = '\177', (-128)::"char", 128::"char";
--> ERROR 22003: "char" out of range
SELECT '한'::text::"char", '\101'::text::"char", '\101'::varchar::"char", '\101'::name::"char", '\101'::char(4)::"char";
--> \355|A|A|A|A
SELECT '한'::"char"::text::"char" = '한'::"char";
--> t
SELECT ARRAY['한'::"char"], ARRAY['\101'::"char", '\'], array_to_string(ARRAY['한'::"char"], ',');
--> {"\\355"}|{A,"\\"}|\355
SELECT '한'::"char" = '\355', '한'::"char" = '\355'::text, '한'::"char"::text = '\355';
--> t|t|t
SELECT '{\\101,\\355}'::"char"[];
--> {A,"\\355"}
SELECT '\101' = 'A'::"char", 'A'::"char" IN ('\101', 'b');
--> t|t
SELECT 65::"char", (-19)::"char", 0::"char" = '', 127::"char" = '\177', (-128)::"char";
--> A|\355|t|t|\200
SELECT 200::"char";
--> ERROR 22003: "char" out of range
SELECT 'A'::"char"::text::int;
--> ERROR 22P02: invalid input syntax for type integer: "A"
SELECT CAST(c AS int) FROM (VALUES ('a'::"char"), ('b')) v(c);
--> 97
--> 98
SELECT ('x'::"char")::varchar, ('x'::"char")::name;
--> x|x
