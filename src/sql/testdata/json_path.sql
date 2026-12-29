SELECT '$.a b'::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '$.a.'::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '$.a['::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '$['::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT ''::jsonpath;
--> ERROR 22P02: invalid input syntax for type jsonpath: ""
SELECT '@'::jsonpath;
--> ERROR 42601: @ is not allowed in root expressions
SELECT 'last'::jsonpath;
--> ERROR 42601: LAST is allowed only in array subscripts
SELECT '$.a ? (@.b > )'::jsonpath;
--> ERROR 42601: syntax error at or near ")" of jsonpath input
SELECT '$.a ? (@.b)'::jsonpath;
--> ERROR 42601: syntax error at or near ")" of jsonpath input
SELECT '$.a ? (@.b = 1)'::jsonpath;
--> ERROR 42601: syntax error at or near "=" of jsonpath input
SELECT '$.a ? (@.b >> 1)'::jsonpath;
--> ERROR 42601: syntax error at or near ">" of jsonpath input
SELECT '"abc'::jsonpath;
--> ERROR 42601: unterminated quoted string at end of jsonpath input
SELECT '1a'::jsonpath;
--> ERROR 42601: trailing junk after numeric literal at or near "1a" of jsonpath input
SELECT '1e'::jsonpath;
--> ERROR 42601: trailing junk after numeric literal at or near "1e" of jsonpath input
SELECT '$.a /* x'::jsonpath;
--> ERROR 42601: unexpected end of comment at end of jsonpath input
SELECT '$.a like_regex "a" flag "z"'::jsonpath;
--> ERROR 42601: invalid input syntax for type jsonpath
SELECT '$.a like_regex "a" flag "x"'::jsonpath;
--> ERROR 0A000: XQuery "x" flag (expanded regular expressions) is not implemented
SELECT '$.a like_regex "a" flag "ismq"'::jsonpath;
--> ($."a" like_regex "a" flag "ismq")
SELECT '$.1a'::jsonpath;
--> ERROR 42601: trailing junk after numeric literal at or near ".1a" of jsonpath input
SELECT '$a b'::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '''a'''::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '$.foo()'::jsonpath;
--> ERROR 42601: syntax error at or near "(" of jsonpath input
SELECT '$.type'::jsonpath;
--> $."type"
SELECT '$.type()'::jsonpath;
--> $.type()
SELECT '!$.a'::jsonpath;
--> ERROR 42601: syntax error at or near "$" of jsonpath input
SELECT '!($.a == 1) is unknown'::jsonpath;
--> ERROR 42601: syntax error at or near " " of jsonpath input
SELECT '(!($.a == 1)) is unknown'::jsonpath;
--> (!($."a" == 1)) is unknown
SELECT '($.a == 1) == true'::jsonpath;
--> ERROR 42601: syntax error at or near "==" of jsonpath input
SELECT '1.type()'::jsonpath;
--> ERROR 42601: trailing junk after numeric literal at or near "1.t" of jsonpath input
SELECT '(1).type()'::jsonpath, '1.5.type()'::jsonpath, '1..type()'::jsonpath;
--> (1).type()|(1.5).type()|(1).type()
SELECT '$.a\u0041\x42\tb'::jsonpath, '"\u00e9\u{1F600}\/"'::jsonpath;
--> $."aAB\tb"|"é😀/"
SELECT '"\ud83d\ude00"'::jsonpath;
--> "😀"
SELECT '"\ud83d"'::jsonpath;
--> ERROR 22P02: invalid input syntax for type jsonpath
SELECT '"\u0000"'::jsonpath;
--> ERROR 22P05: unsupported Unicode escape sequence
SELECT '"\xZZ"'::jsonpath;
--> ERROR 42601: invalid hexadecimal character sequence at or near "\x" of jsonpath input
SELECT '"\uZZ"'::jsonpath;
--> ERROR 42601: invalid Unicode escape sequence at or near "\u" of jsonpath input
SELECT 'TRUE'::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT 'null'::jsonpath, 'true'::jsonpath, '$.NULL'::jsonpath, 'STRICT $.LAX'::jsonpath, 'lax $.TO'::jsonpath;
--> null|true|$."NULL"|strict $."LAX"|$."TO"
SELECT '$.a[1 TO last - 1, 5]'::jsonpath, '$.**{2 to last}.b'::jsonpath, '$.**{last}'::jsonpath, '$.**{3}'::jsonpath,'$.**{1 to 3}'::jsonpath,'$.**'::jsonpath,'$.*.**{0 to last}'::jsonpath,'$.**{last to 3}'::jsonpath;
--> $."a"[1 to last - 1,5]|$.**{2 to last}."b"|$.**{last}|$.**{3}|$.**{1 to 3}|$.**|$.*.**|$.**{last to 3}
SELECT '1 + 2 * 3 - 4 / -5'::jsonpath, '(1 + 2) * 3'::jsonpath, '1 - (2 - 3)'::jsonpath,'-1'::jsonpath,'-$.a'::jsonpath,'-(-1)'::jsonpath,'+1'::jsonpath,'- - 1'::jsonpath,'+$.a.b'::jsonpath, '-1.type()'::jsonpath,'-(1).type()'::jsonpath;
--> ERROR 42601: trailing junk after numeric literal at or near "1.t" of jsonpath input
SELECT '0x1F'::jsonpath,'0b101'::jsonpath,'0o17'::jsonpath,'1_000'::jsonpath,'1e3'::jsonpath,'1.50'::jsonpath,'.5'::jsonpath,'5.'::jsonpath,'1e-3'::jsonpath, '01'::jsonpath;
--> ERROR 42601: trailing junk after numeric literal at or near "01" of jsonpath input
SELECT '$.a ? (@ > 1 && @ < 2 || @ == 3 && !(@ == 4))'::jsonpath;
--> $."a"?(@ > 1 && @ < 2 || @ == 3 && !(@ == 4))
SELECT '$.a ? ((@ > 1 || @ < 2) && @ == 3)'::jsonpath, 'exists($.a) && $.b starts with "x"'::jsonpath, '$.a starts with $x'::jsonpath, '$.a starts with $.b'::jsonpath;
--> ERROR 42601: syntax error at or near "$" of jsonpath input
SELECT '$.a == 1 && ($.b == 2) is unknown'::jsonpath,'($.a == 1).type()'::jsonpath,'(1+2).abs()'::jsonpath;
--> ($."a" == 1 && ($."b" == 2) is unknown)|($."a" == 1).type()|(1 + 2).abs()
SELECT '$."a b"."c\"d"[*].*'::jsonpath, '$.a.datetime("HH24")'::jsonpath,'$.a.datetime()'::jsonpath,'$.a.keyvalue().key'::jsonpath, '$ ? (exists (@.x ? (@ > 1)))'::jsonpath;
--> $."a b"."c\"d"[*].*|$."a".datetime("HH24")|$."a".datetime()|$."a".keyvalue()."key"|$?(exists (@."x"?(@ > 1)))
SELECT '$.a <> 1'::jsonpath,'$.a != 1'::jsonpath, '$.a==1'::jsonpath;
--> ($."a" != 1)|($."a" != 1)|($."a" == 1)
SELECT '$"x y"'::jsonpath, '$.$a'::jsonpath;
--> ERROR 42601: syntax error at or near "$a" of jsonpath input
SELECT '$.가나'::jsonpath, '$[$i]'::jsonpath, '$["a"]'::jsonpath;
--> $."가나"|$[$"i"]|$["a"]
SELECT '$.a like_regex "^a.b" flag "ism"'::jsonpath, '$.a like_regex "a" flag "q"'::jsonpath, '$.a like_regex "a" flag ""'::jsonpath,'$.a like_regex "a" flag "iq"'::jsonpath;
--> ($."a" like_regex "^a.b" flag "ism")|($."a" like_regex "a" flag "q")|($."a" like_regex "a")|($."a" like_regex "a" flag "iq")
SELECT '$ ? (@.a == @.b).c'::jsonpath, '$ ? (last == 1)'::jsonpath;
--> ERROR 42601: LAST is allowed only in array subscripts
SELECT '$[last ? (@ > 1)]'::jsonpath, '$[@.a]'::jsonpath, '$ ? (@[@.b] == 1)'::jsonpath;
--> ERROR 42601: @ is not allowed in root expressions
SELECT '$.a+$.b'::jsonpath, '$.a-b'::jsonpath, '$.a\-b'::jsonpath, '$.isa'::jsonpath, '$.is'::jsonpath;
--> ERROR 42601: syntax error at end of jsonpath input
