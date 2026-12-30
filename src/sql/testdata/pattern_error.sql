SELECT 1 = ANY (1);
--> ERROR 42809: op ANY/ALL (array) requires array on right side
SELECT 1 = ANY ('1');
--> ERROR 22P02: malformed array literal: "1"
SELECT 1 = ANY ('{1}');
--> t
SELECT 'a' = ANY ('a'::text);
--> ERROR 42809: op ANY/ALL (array) requires array on right side
SELECT 1 = ANY (ARRAY[ARRAY[1,2],ARRAY[3,4]]);
--> t
SELECT 1 = ANY (SELECT 1, 2);
--> ERROR 42601: subquery has too many columns
SELECT 1 = ANY (SELECT ARRAY[1]);
--> ERROR 42883: operator does not exist: integer = integer[]
SELECT 1 + ANY (ARRAY[1]);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
SELECT 'x' || ANY (ARRAY['a']);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
SELECT DATE '2024-01-01' - ANY (ARRAY[1]);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
SELECT DATE '2024-01-01' < ANY (ARRAY['2024-02-01']::date[]);
--> t
SELECT 'x' LIKE 'x\', '' LIKE '%\', 'a' LIKE 'a%\';
--> f|f|f
SELECT 'xy' LIKE 'x\';
--> ERROR 22025: LIKE pattern must not end with escape character
SELECT 'ab' LIKE 'a%\';
--> ERROR 22025: LIKE pattern must not end with escape character
SELECT 'ab' LIKE '%\';
--> ERROR 22025: LIKE pattern must not end with escape character
SELECT 'ab' ILIKE '%\';
--> ERROR 22025: LIKE pattern must not end with escape character
SELECT 'xy' LIKE 'x' ESCAPE 'ab';
--> ERROR 22025: invalid escape string
SELECT 'xy' LIKE 'x!' ESCAPE '!';
--> ERROR 22025: LIKE pattern must not end with escape character
SELECT 'xy' LIKE '';
--> f
SELECT 'a' ~ 'a(';
--> ERROR 2201B: invalid regular expression: parentheses () not balanced
SELECT 'a' ~ 'a[';
--> ERROR 2201B: invalid regular expression: brackets [] not balanced
SELECT 'a' ~ 'a{2';
--> ERROR 2201B: invalid regular expression: braces {} not balanced
SELECT 'a' ~ 'a{2,1}';
--> ERROR 2201B: invalid regular expression: invalid repetition count(s)
SELECT 'a' ~ '*a';
--> ERROR 2201B: invalid regular expression: quantifier operand invalid
SELECT 'a' ~ 'a**';
--> ERROR 2201B: invalid regular expression: quantifier operand invalid
SELECT 'a' ~ 'a\';
--> ERROR 2201B: invalid regular expression: invalid escape \ sequence
SELECT 'a' ~ '[b-a]';
--> ERROR 2201B: invalid regular expression: invalid character range
SELECT 'a' ~ '[[:foo:]]';
--> ERROR 2201B: invalid regular expression: invalid character class
SELECT 'a' ~ '(a)\2';
--> ERROR 2201B: invalid regular expression: invalid backreference number
SELECT 'a' ~ 'a)';
--> ERROR 2201B: invalid regular expression: parentheses () not balanced
SELECT 'a' ~ '***:';
--> t
SELECT 'a' ~ 'a{300}';
--> ERROR 2201B: invalid regular expression: invalid repetition count(s)
SELECT 'a' ~ '\xg';
--> ERROR 2201B: invalid regular expression: invalid escape \ sequence
SELECT 'a' ~ '(?z)a';
--> ERROR 2201B: invalid regular expression: invalid embedded option
SELECT 'a' ~ '(?<a';
--> ERROR 2201B: invalid regular expression: quantifier operand invalid
SELECT regexp_replace('a', 'a', 'b', 'q!');
--> ERROR 22023: invalid regular expression option: "!"
SELECT 'a' ~ 'a|*';
--> ERROR 2201B: invalid regular expression: quantifier operand invalid
SELECT 'a' ~ '\Z\A\y\m\M';
--> f
SELECT 'a' ~ '(?=a';
--> ERROR 2201B: invalid regular expression: parentheses () not balanced
SELECT 'a' ~ '[a-[:digit:]]';
--> ERROR 2201B: invalid regular expression: invalid character range
SELECT 'a' ~ '\u12';
--> ERROR 2201B: invalid regular expression: invalid escape \ sequence
SELECT 'a' ~ 'a{,3}';
--> f
SELECT 'a' ~ 'a{1,2,3}';
--> ERROR 2201B: invalid regular expression: invalid repetition count(s)
SELECT 'a' ~ 'a]';
--> f
SELECT 'a' ~ 'a}';
--> f
SELECT 'a' ~ '\';
--> ERROR 2201B: invalid regular expression: invalid escape \ sequence
SELECT 'a' ~ '\q';
--> ERROR 2201B: invalid regular expression: invalid escape \ sequence
SELECT regexp_replace('a', 'a', 'b', 'q!');
--> ERROR 22023: invalid regular expression option: "!"
SELECT regexp_like('a', 'a', 'g');
--> ERROR 22023: regexp_like() does not support the "global" option
SELECT regexp_match('a', 'a', 'g');
--> ERROR 22023: regexp_match() does not support the "global" option
SELECT regexp_count('a', 'a', 1, 'g');
--> ERROR 22023: regexp_count() does not support the "global" option
SELECT regexp_instr('a', 'a', 1, 1, 0, 'g');
--> ERROR 22023: regexp_instr() does not support the "global" option
SELECT regexp_substr('a', 'a', 1, 1, 'g');
--> ERROR 22023: regexp_substr() does not support the "global" option
SELECT regexp_split_to_array('a', 'a', 'g');
--> ERROR 22023: regexp_split_to_array() does not support the "global" option
SELECT regexp_matches('a', 'a', 'gg');
--> {a}
SELECT regexp_matches('a', 'a', 'z');
--> ERROR 22023: invalid regular expression option: "z"
SELECT regexp_like('a', 'a', '가');
--> ERROR 22023: invalid regular expression option: "가"
SELECT regexp_count('a', 'a', 0);
--> ERROR 22023: invalid value for parameter "start": 0
SELECT regexp_instr('a', 'a', 1, 0);
--> ERROR 22023: invalid value for parameter "n": 0
SELECT regexp_instr('a', 'a', 1, 1, 2);
--> ERROR 22023: invalid value for parameter "endoption": 2
SELECT regexp_instr('a', 'a', 1, 1, 0, '', -1);
--> ERROR 22023: invalid value for parameter "subexpr": -1
SELECT regexp_substr('a', 'a', 0);
--> ERROR 22023: invalid value for parameter "start": 0
SELECT regexp_substr('a', 'a', 1, 0);
--> ERROR 22023: invalid value for parameter "n": 0
SELECT regexp_substr('a', 'a', 1, 1, '', -1);
--> ERROR 22023: invalid value for parameter "subexpr": -1
SELECT regexp_replace('a', 'a', 'b', 0);
--> ERROR 22023: invalid value for parameter "start": 0
SELECT regexp_replace('a', 'a', 'b', 1, -1);
--> ERROR 22023: invalid value for parameter "n": -1
