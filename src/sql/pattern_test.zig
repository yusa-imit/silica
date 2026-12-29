//! LIKE, SIMILAR TO and the functions for regular expressions, checked against the answers of
//! PostgreSQL 16 in a database with the locale C.UTF-8.

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const expectCases = answer_test.expectCases;

test "WHERE finds and DELETE deletes the rows that a pattern means" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, name TEXT)",
        "INSERT INTO t VALUES (1, '가나'), (2, '가나다'), (3, '10%'), (4, '100'), " ++
            "(5, 'cat'), (6, 'catalog'), (7, NULL), (8, 'hotdog')",
    });
    defer session.deinit();

    const cases = [_]struct { []const u8, []const u8 }{
        .{ "name LIKE '__'", "1" },
        .{ "name LIKE '가%'", "1;2" },
        .{ "name LIKE '10\\%'", "3" },
        .{ "name NOT LIKE '___'", "1;6;8" },
        .{ "name SIMILAR TO 'cat|dog'", "5" },
        .{ "name SIMILAR TO '%(cat|dog)%'", "5;6;8" },
        .{ "regexp_like(name, '^(cat|dog)')", "5;6" },
        .{ "regexp_like(name, '^.{3}$')", "2;3;4;5" },
        .{ "regexp_count(name, '[^ -~]') > 1", "1;2" },
    };
    inline for (cases) |case| {
        try session.expect("SELECT id FROM t WHERE " ++ case[0] ++ " ORDER BY id", case[1]);
    }
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE id LIKE '1%'");
    try session.expectError(error.InvalidPattern, "DELETE FROM t WHERE name LIKE 'a\\'");
    try session.expectError(error.InvalidPattern, "DELETE FROM t WHERE regexp_like(name, '(')");
    try session.run("DELETE FROM t WHERE name SIMILAR TO 'cat|dog' OR name LIKE '10\\%'");
    try session.expect("SELECT count(*) FROM t", "6");
}

test "no expression takes a time that grows faster than the text" {
    // Programs that try one way after the other need longer than anybody waits for these.
    try expectCases(&.{
        .{ "regexp_like(repeat('a', 5000), '(a*)*(a|a)*(a*a*)*b')", "f" },
        .{ "regexp_match(repeat('a', 200), '^(a?){0,250}(a*)*$')", "{a,\"\"}" },
        .{ "repeat('ab', 5000) LIKE '%a%b%a%b%a%c'", "f" },
        .{ "length(regexp_replace(repeat('ab', 2000), '(a)(b)', '\\2\\1', 'g'))", "4000" },
    });
}

test "what is not supported is an error" {
    try expectCases(&.{
        .{ "regexp_like('aa', '(a)\\1')", error.UnsupportedPattern },
        .{ "regexp_like('a', 'a', 'b')", error.UnsupportedPattern },
        .{ "regexp_like('a', 'a', 'e')", error.UnsupportedPattern },
        .{ "regexp_like('a', '[[.hyphen.]]')", error.UnsupportedPattern },
        .{ "regexp_like('a', '[[=a=]]')", error.UnsupportedPattern },
        .{ "regexp_like('a', '((a{255}){255}){255}')", error.UnsupportedPattern },
        .{ "regexp_like('a', repeat('(', 100000))", error.UnsupportedPattern },
    });
}

test "a quantifier counts what is before it, and alone it is an error" {
    try expectCases(&.{
        .{ "regexp_like('a', '*a')", error.InvalidPattern },
        .{ "regexp_like('a', 'a**')", error.InvalidPattern },
        .{ "regexp_like('a', 'a*??')", error.InvalidPattern },
        .{ "regexp_like('a', 'a|*b')", error.InvalidPattern },
        .{ "regexp_like('a', '(*a)')", error.InvalidPattern },
        .{ "regexp_like('a', '^*')", error.InvalidPattern },
        .{ "regexp_like('a', '\\y*')", error.InvalidPattern },
        .{ "regexp_like('a', '(?=a)*')", error.InvalidPattern },
        .{ "regexp_like('a', '(^)*')", "t" },
        .{ "regexp_like('a', '(^a)*')", "t" },
        .{ "regexp_like('a)', 'a)')", error.InvalidPattern },
        .{ "regexp_like('a', '(a')", error.InvalidPattern },
        .{ "regexp_like('a', 'a(?:b')", error.InvalidPattern },
        .{ "regexp_like('a]', 'a]')", "t" },
        .{ "regexp_like('a}', 'a}')", "t" },
        .{ "regexp_like('a{', 'a{')", "t" },
        .{ "regexp_like('a{b', 'a{b')", "t" },
        .{ "regexp_like('a{,3}', 'a{,3}')", "t" },
        .{ "regexp_like('aaa', '^a{3}$')", "t" },
        .{ "regexp_like('aaa', '^a{2,}$')", "t" },
        .{ "regexp_like('aaa', '^a{2, }$')", error.InvalidPattern },
        .{ "regexp_like('aaa', '^a{ 2}$')", "f" },
        .{ "regexp_like('aaa', 'a{3,2}')", error.InvalidPattern },
        .{ "regexp_like('aaa', 'a{256}')", error.InvalidPattern },
        .{ "regexp_like('aaa', 'a{255}')", "f" },
        .{ "regexp_like('aaa', 'a{0,256}')", error.InvalidPattern },
        .{ "regexp_like('aaa', 'a{2')", error.InvalidPattern },
        .{ "regexp_like('aaa', 'a{2,')", error.InvalidPattern },
        .{ "regexp_like('aaa', 'a{2x}')", error.InvalidPattern },
        .{ "regexp_like('aaa', '{2}')", error.InvalidPattern },
    });
}

test "brackets hold characters, ranges and classes" {
    try expectCases(&.{
        .{ "regexp_like('a', '[a')", error.InvalidPattern },
        .{ "regexp_like('a', '[')", error.InvalidPattern },
        .{ "regexp_like('a', '[]')", error.InvalidPattern },
        .{ "regexp_like(']', '[]]')", "t" },
        .{ "regexp_like('b', '[^]a]')", "t" },
        .{ "regexp_like('-', '[a-]')", "t" },
        .{ "regexp_like('-', '[-a]')", "t" },
        .{ "regexp_like('-', '[^-a]')", "f" },
        .{ "regexp_like('b', '[a-c-e]')", error.InvalidPattern },
        .{ "regexp_like('b', '[c-a]')", error.InvalidPattern },
        .{ "regexp_like('b', '[a-\\d]')", error.InvalidPattern },
        .{ "regexp_like('b', '[\\d-z]')", error.InvalidPattern },
        .{ "regexp_like('-', '[+--]')", "t" },
        .{ "regexp_like('b', '[a-c\\d]')", "t" },
        .{ "regexp_like('5', '[a-c\\d]')", "t" },
        .{ "regexp_like('x', '[\\D]')", "t" },
        .{ "regexp_like('5', '[\\D]')", "f" },
        .{ "regexp_like('5', '[^\\D]')", "t" },
        .{ "regexp_like('5', '[\\D5]')", "t" },
        .{ "regexp_like('[', '[[]')", "t" },
        .{ "regexp_like('[', '[a[b]')", "t" },
        .{ "regexp_like('a', '[[:alpha:]]')", "t" },
        .{ "regexp_like('5', '[[:alpha:]]')", "f" },
        .{ "regexp_like('5', '[[:alnum:]]')", "t" },
        .{ "regexp_like('5', '[[:foo:]]')", error.InvalidPattern },
        .{ "regexp_like('5', '[[:alpha:')", error.InvalidPattern },
        .{ "regexp_like('5', '[[:alpha:]')", error.InvalidPattern },
        .{ "regexp_like('A', '[[:lower:]]')", "f" },
        .{ "regexp_like('A', '[[:lower:]]', 'i')", "t" },
        .{ "regexp_like('A', '[[:word:]]')", "t" },
        .{ "regexp_like('A', '[[:ascii:]]')", "t" },
        .{ "regexp_like('가', '[[:ascii:]]')", "f" },
        .{ "regexp_like('가', '[[:alpha:]]')", "t" },
        .{ "regexp_like('가', '\\w')", "t" },
        .{ "regexp_like('。', '\\w')", "f" },
        .{ "regexp_like('。', '[[:punct:]]')", "t" },
        .{ "regexp_like('　', '\\s')", "t" },
        .{ "regexp_like('a', '[[.a.]]')", "t" },
        .{ "regexp_like('b', '[[.a.]-c]')", "t" },
        .{ "regexp_like('b', '[a-[.c.]]')", "t" },
        .{ "regexp_like('b', '[[.foo.]]')", error.UnsupportedPattern },
    });
}

test "a backslash gives a letter a meaning, and one without a meaning is an error" {
    try expectCases(&.{
        .{ "regexp_like('a', '\\')", error.InvalidPattern },
        .{ "regexp_like('a', 'a\\')", error.InvalidPattern },
        .{ "regexp_like('a', '[\\')", error.InvalidPattern },
        .{ "regexp_like('.', '\\.')", "t" },
        .{ "regexp_like('a', '\\.')", "f" },
        .{ "regexp_like('가', '\\가')", "t" },
        .{ "regexp_like('q', '\\q')", error.InvalidPattern },
        .{ "regexp_like('a', '[\\q]')", error.InvalidPattern },
        .{ "regexp_like('a', '[\\y]')", error.InvalidPattern },
        .{ "regexp_like('a', '\\x61')", "t" },
        .{ "regexp_like('a', '\\x0000061')", "t" },
        .{ "regexp_like('a', '\\x')", error.InvalidPattern },
        .{ "regexp_like('a', '\\u0061')", "t" },
        .{ "regexp_like('a', '\\u061')", error.InvalidPattern },
        .{ "regexp_like('a', '\\U00000061')", "t" },
        .{ "regexp_like('가', '\\uac00')", "t" },
        .{ "regexp_like('가', '[\\uac00-\\ud7a3]')", "t" },
        .{ "regexp_like('나', '[가-힣]')", "t" },
        .{ "regexp_like('ㄱ', '[가-힣]')", "f" },
        .{ "regexp_like('a', '\\141')", "t" },
        .{ "regexp_like('a', '\\0141')", "f" },
        .{ "regexp_like('S', '\\123')", "t" },
        .{ "regexp_like('a', '\\1')", error.InvalidPattern },
        .{ "regexp_like('a', '\\8')", error.InvalidPattern },
        .{ "regexp_like('a', '\\89')", error.InvalidPattern },
        .{ "regexp_like('a', '(a)\\12')", "f" },
        .{ "regexp_like(chr(10), '\\12')", "t" },
        .{ "regexp_like('a', '[\\1]')", error.InvalidPattern },
        .{ "regexp_like('a', '[\\141]')", "t" },
        .{ "regexp_like('\\', '\\B')", "t" },
        .{ "regexp_like(chr(1), '\\cA')", "t" },
        .{ "regexp_like(chr(27), '\\e')", "t" },
        .{ "regexp_like(chr(9), '\\t')", "t" },
    });
}

test "options come in the call or in the expression" {
    try expectCases(&.{
        .{ "regexp_like('a', '(?i)A')", "t" },
        .{ "regexp_like('a', '(?ic)A')", "f" },
        .{ "regexp_like('a', '(?z)A')", error.InvalidPattern },
        .{ "regexp_like('a', '(?i')", error.InvalidPattern },
        .{ "regexp_like('a', 'b(?i)A')", error.InvalidPattern },
        .{ "regexp_like('a', '***=a')", "t" },
        .{ "regexp_like('a.c', '***=a.c')", "t" },
        .{ "regexp_like('abc', '***=a.c')", "f" },
        .{ "regexp_like('abc', '***:a.c')", "t" },
        .{ "regexp_like('abc', '***:(?i)A.c')", "t" },
        .{ "regexp_like('abc', '***a.c')", error.InvalidPattern },
        .{ "regexp_like('abc', '(?q)a.c')", "f" },
        .{ "regexp_like('a.c', '(?q)a.c')", "t" },
        .{ "regexp_like('A.C', '(?qi)a.c')", "t" },
        .{ "regexp_like('abc', 'a.c', 'q')", "f" },
        .{ "regexp_like('a.c', 'a.c', 'q')", "t" },
        .{ "regexp_like('A.C', 'a.c', 'qi')", "t" },
        .{ "regexp_like('a.c', 'a.c', 'qx')", error.InvalidPattern },
        .{ "regexp_like('a.c', 'a.c', 'qn')", error.InvalidPattern },
        .{ "regexp_like('abc', 'a b # x', 'x')", "t" },
        .{ "regexp_like('abc', '(?x) a b c # x')", "t" },
        .{ "regexp_like('a bc', '(?x) a \\  b c # x')", "t" },
        .{ "regexp_like('a bc', '(?x) a [ ] b c # x')", "t" },
        .{ "regexp_like('aab', '(?x) ^ a { 2 } b $')", "t" },
        .{ "regexp_like('aab', '(?x) ^ a {2} b $')", "t" },
        .{ "regexp_like('aab', '(?x) ^ a + b $')", "t" },
        .{ "regexp_like('aab', '(?x) ^ a + ? b $')", error.InvalidPattern },
        .{ "regexp_like('ab', 'a(?#comment)b')", "t" },
        .{ "regexp_like('aab', '^a(?#comment)*b')", "t" },
        .{ "regexp_like('ab', 'a(?#commentb')", "t" },
        .{ "regexp_like('a', 'a', 'g')", error.InvalidArgument },
        .{ "regexp_like('a', 'a', 'z')", error.InvalidArgument },
        .{ "regexp_like('a', 'A', 'ic')", "f" },
        .{ "regexp_like('a', 'A', 'ci')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a.b')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a.b', 'n')", "f" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a.b', 'p')", "f" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a.b', 'w')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a.b', 's')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a[^x]b', 'n')", "f" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a\\sb', 'n')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a\\Wb', 'n')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', '^b')", "f" },
        .{ "regexp_like('a' || chr(10) || 'b', '^b', 'n')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', '^b', 'p')", "f" },
        .{ "regexp_like('a' || chr(10) || 'b', '^b', 'w')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a$', 'm')", "t" },
        .{ "regexp_like('a' || chr(10) || 'b', 'a\\Z', 'm')", "f" },
        .{ "regexp_like('a' || chr(10) || 'b', '\\Ab', 'm')", "f" },
    });
}

test "places between characters, and expressions that match nothing" {
    try expectCases(&.{
        .{ "regexp_like('abc', '')", "t" },
        .{ "regexp_like('', '')", "t" },
        .{ "regexp_like('abc', 'a|')", "t" },
        .{ "regexp_like('abc', '()')", "t" },
        .{ "regexp_like('abc', '(?:)')", "t" },
        .{ "regexp_like('abc', '(?<n>a)')", error.InvalidPattern },
        .{ "regexp_like('abc', '(?P<n>a)')", error.InvalidPattern },
        .{ "regexp_like('abc', '(?>a)')", error.InvalidPattern },
        .{ "regexp_like('foo bar', '[[:<:]]bar[[:>:]]')", "t" },
        .{ "regexp_like('foobar', '[[:<:]]bar[[:>:]]')", "f" },
        .{ "regexp_like('foo bar', '\\mbar\\M')", "t" },
        .{ "regexp_like('abc', 'a.c', NULL)", "NULL" },
        .{ "regexp_like(NULL, 'a.c')", "NULL" },
        .{ "regexp_like('abc', NULL)", "NULL" },
    });
}

test "the first match is found, and what its groups matched" {
    try expectCases(&.{
        .{ "regexp_match('foobarbequebaz', 'ba.')", "{bar}" },
        .{ "regexp_match('foobarbequebaz', '(bar)(beque)')", "{bar,beque}" },
        .{ "regexp_match('foobarbequebaz', 'xyz')", "NULL" },
        .{ "regexp_match('abc01234xyz', '(?:(.*?)(\\d+)(.*)){1,1}')", "{abc,01234,xyz}" },
        .{ "regexp_match('abc01234xyz', '(.*)(\\d+)(.*)')", "{abc0123,4,xyz}" },
        .{ "regexp_match('abc01234xyz', '(.*?)(\\d+)(.*)')", "{abc,0,\"\"}" },
        .{ "regexp_match('XY1234Z', 'Y*([0-9]{1,3})')", "{123}" },
        .{ "regexp_match('XY1234Z', 'Y*?([0-9]{1,3})')", "{1}" },
        .{ "regexp_match('foobarbequebaz', 'ba.', 'g')", error.InvalidArgument },
        .{ "regexp_match('a,\"b', '.*')", "{\"a,\\\"b\"}" },
        .{ "regexp_match('NULL', '.*')", "{\"NULL\"}" },
        .{ "regexp_match('abc', '(a)|(b)')", "{a,NULL}" },
        .{ "regexp_match('bac', '(a)|(b)')", "{NULL,b}" },
        .{ "regexp_match('abcabc', '((a)(b)(c)){2}')", "{abc,a,b,c}" },
        .{ "regexp_match('ab', '((((a)(b))))')", "{ab,ab,ab,a,b}" },
        .{ "regexp_match('', '()*')", "{\"\"}" },
        .{ "regexp_match('', '(a*)*')", "{\"\"}" },
        .{ "regexp_match('', '(a*?)*')", "{NULL}" },
        .{ "regexp_match('', '(a|)*')", "{\"\"}" },
        .{ "regexp_match('', '(a|())*')", "{\"\",\"\"}" },
        .{ "regexp_match('', '(()|a)*')", "{\"\",\"\"}" },
        .{ "regexp_match('', '(a)*')", "{NULL}" },
        .{ "regexp_match('', '(a*)?')", "{\"\"}" },
        .{ "regexp_match('', '(a*)??')", "{\"\"}" },
        .{ "regexp_match('', '(a*){0,3}')", "{\"\"}" },
        .{ "regexp_match('', '(a*){0,3}?')", "{\"\"}" },
        .{ "regexp_match('b', '(a*)*b')", "{\"\"}" },
        .{ "regexp_match('b', '(a*)*?b')", "{\"\"}" },
        .{ "regexp_match('b', '(a*)??b')", "{\"\"}" },
        .{ "regexp_match('b', '(a*)?b')", "{\"\"}" },
        .{ "regexp_match('ab', '(a*)*b')", "{a}" },
        .{ "regexp_match('ab', '(a*?)*b')", "{a}" },
        .{ "regexp_match('ab', '(a|())*b')", "{a,NULL}" },
        .{ "regexp_match('ab', '(a|(c*))*b')", "{a,NULL}" },
        .{ "regexp_match('ab', '(a|(c*)){0,1}b')", "{a,NULL}" },
        .{ "regexp_match('ab', '(a|(c*)){0,2}b')", "{a,NULL}" },
        .{ "regexp_match('ab', '((a)|(c*)){1,2}b')", "{\"\",NULL,\"\"}" },
        .{ "regexp_match('ab', '((a)|(c*)){0,2}b')", "{a,a,NULL}" },
        .{ "regexp_match('aab', '((a)|(c*)){0,2}b')", "{a,a,NULL}" },
        .{ "regexp_match('aab', '((a)|(c*)){0,3}b')", "{a,a,NULL}" },
        .{ "regexp_match('ab', '((a)|(c*))*b')", "{a,a,NULL}" },
        .{ "regexp_match('ab', '((a)|(c*))*?b')", "{a,a,NULL}" },
        .{ "regexp_match('ab', '((a)|(c*))+b')", "{\"\",NULL,\"\"}" },
        .{ "regexp_match('xb', '(x*(a)*)*b')", "{x,NULL}" },
        .{ "regexp_match('a', 'a?()??')", "{\"\"}" },
        .{ "regexp_match('ab', 'a(\\y)*b*')", "{NULL}" },
        .{ "regexp_match('ab', 'a(\\Y)*b*')", "{\"\"}" },
        .{ "regexp_match('ab', 'a(\\Y)??b*')", "{\"\"}" },
    });
}

test "groups of random expressions match what they do in PostgreSQL" {
    try expectCases(&.{
        .{ "regexp_match('한aㅎ- ', '((\\w(b{0,1}))+())?')", "{한aㅎ,ㅎ,\"\",\"\"}" },
        .{ "regexp_match('cbabaaca', '(c+?)(([ab]){0,1}a)')", "{c,ba,b}" },
        .{ "regexp_match('abbcbcbb', '(a?((\\w*c+?){2}))*b.')", "{abbcbc,bbcbc,bc}" },
        .{ "regexp_match('baaca', '(b{0,2})(()a{0,2}c{0,3})')", "{b,aac,\"\"}" },
        .{ "regexp_match('caaaaabaa', '(ca(b|))[ab](.+?.()*)')", "{ca,\"\",aaabaa,\"\"}" },
        .{ "regexp_match('ccbbcbbc', '(||)+a|(|cc((.{2,3}b))b+?)*')", "{NULL,ccbbcbb,bbcb,bbcb}" },
        .{ "regexp_match('accabc', 'c{1}?(?:)+b*?(.(){0,3}(a)(?:)?)')", "{ca,\"\",a}" },
        .{ "regexp_match('abbba', '()+|ca?(?:)(?:|abb)|(a*)?[ab]((b))')", "{NULL,a,b,b}" },
        .{ "regexp_match('bacc', '((.\\w)).*(b*a?[^bc]{0,1}c){0,2}?(a*)')", "{ba,ba,NULL,\"\"}" },
        .{
            "regexp_match('a bc a bb', '((a(a){0,1}){1}?.{1,2}(){2,3})*')",
            "{\"a b\",a,NULL,\"\"}",
        },
        .{ "regexp_match('bbc', 'b(?:c??a{0,3})+(.{0,1}|a{1}?.)*(()?c)')", "{b,c,\"\"}" },
        .{
            "regexp_match('cabacbb', '((|){0,2}cb+){0,2}(([a-c]+))+?()?')",
            "{NULL,NULL,cabacbb,cabacbb,\"\"}",
        },
        .{ "regexp_match('baabaac', 'b?(a*(?:(a+)+(.{0,1}a{2}cb{1})*))*')", "{aa,a,NULL}" },
        .{ "regexp_match('cbba', '(a{0,3}a*|.)c*?([ab]+(|){1})a+?|c(b)*')", "{c,bb,\"\",NULL}" },
        .{ "regexp_match('acacacc', '([^bc]+)*?a.[bc]|(([a-c]()){1,1}?)')", "{NULL,a,a,\"\"}" },
        .{ "regexp_match('bbcabacba', '.{1,1}(b)((a.*|.{0,1}(a))+.){0,2}?')", "{b,acba,acb,NULL}" },
        .{ "regexp_match('aacaacb', '(a{0,3}?(?:(b{0}?c*|c+?)))|a(a{0}c\\w)')", "{aac,c,NULL}" },
        .{ "regexp_match('ccabca', 'b?(c{2}?(.{0,2}?(c{1}?||b+a)[bc]*)??.c)')", "{ccabc,a,\"\"}" },
        .{ "regexp_match('bca', '.?(?:()*|(b(a{0,3}|a?.a{1,1}b*){0,1})){0,1}')", "{NULL,bca,ca}" },
        .{ "regexp_match('accbbbab', '(?:c{2})[^a]|(ca?|([a-c]??)c|.)c{1}()*')", "{ac,a,\"\"}" },
        .{ "regexp_match('aabcc', 'a{1,2}|(((c{0}a){2}|a{1,1}?)b{0,3}){1,1}?')", "{aab,aa,a}" },
        .{ "regexp_match('bbacacacc', '..{0,2}?(b(a){0,3}){1,1}?|b(c{1,1}){2}c')", "{ba,a,NULL}" },
        .{
            "regexp_match('aaacbbc', 'b*(((?:[ab]*c*))b{0,1}(c{0,1}?(bba|)+a)+)')",
            "{aaa,aa,a,\"\"}",
        },
        .{
            "regexp_match('aacc', 'b{0,3}((b{0,3}?(ab{0}){0,3}(b|)){2}?)??[^a]+')",
            "{aa,aa,a,\"\"}",
        },
        .{
            "regexp_match('acaaca', '(a{2}[bc]((.{1,2}?)(){2,3}|b+(?:)b(?:c??))+)')",
            "{aaca,a,a,\"\"}",
        },
        .{
            "regexp_match('_ㅎ-_', '()+?(((?:c{0,1}?).{2})(c+a|\\M)|a{1,2}((aa*)*b))')",
            "{\"\",_ㅎ,_ㅎ,\"\",NULL,NULL}",
        },
        .{
            "regexp_match('accbcac', '(?:c(){1,2}?)*(b{0,2}(b*?.a?c{0,1})c{1}?)(|)?')",
            "{NULL,acc,ac,\"\"}",
        },
        .{
            "regexp_match('bbcbcbaba', 'b((c+)(.aa|(bb*|bc{0,2}?)+){1}(a){1,}?[bc])')",
            "{cbcbab,c,bcb,b,a}",
        },
        .{
            "regexp_match('ccaaa', 'a*(b?(c+?(a{2}?[^bc]{1}\\A|a{0}?c|c*)){0,2})\\w{1}')",
            "{cc,c,\"\"}",
        },
        .{
            "regexp_match('bba', '(((b)+(b{0,3}a+?c{1,1}){0,3}){0,3}(b+)b+|b)a+|[^bc]')",
            "{bb,NULL,NULL,NULL,b}",
        },
        .{
            "regexp_match('aaaaac', '(?:(|)b{0,3}){0,2}((\\w?|){0,3}|b{1,}){1,2}.{0,1}.')",
            "{\"\",aa,a}",
        },
        .{
            "regexp_match('cbbb', 'a{0,2}c{0,3}?((b{0,3}?c)(b{2}?|(){0,2}?)[a-c]{0,1})*')",
            "{cbbb,c,bb,NULL}",
        },
        .{
            "regexp_match('a   aa ', '([a-c]{0,1}(|.([bc]ca){0,2}){1,1}a+?)(a|(a.)*[ab])')",
            "{\" a\",\" \",NULL,a,NULL}",
        },
        .{
            "regexp_match('bbabbac', '(((a|b+?)(c*?b?|)b){1,}?)((a(a+a)*?){2,3}c(a{1})|)+')",
            "{bb,bb,b,\"\",\"\",NULL,NULL,NULL}",
        },
        .{
            "regexp_match('caa', 'b{2}?|(b(b*a.b){1}?|((?:a+?c{1,1}b*c){1,}b|.){0,2}?)|bb')",
            "{ca,NULL,a}",
        },
        .{
            "regexp_match('bbacb', 'b{1}(.a{0,3}a+|aa{0})((.a{0,1}){0,3}|(?:([ab])|)+.+)b')",
            "{ba,c,c,NULL}",
        },
        .{
            "regexp_match('bcccbaa', '(.??b|a(c{2}?a{1,2}(bb{0,2}b))b){0,3}?(c().{1,1}).?')",
            "{b,NULL,NULL,cc,\"\"}",
        },
        .{
            "regexp_match('bbabcccba', 'b|b{2,3}((|(a|a{1,})(.{1,}c.){1,1}){0,1}?(a{1}?)?)')",
            "{abcccba,abcccb,a,bcccb,a}",
        },
        .{
            "regexp_match('bcabcb', '(|b?|(.{0}?(){0}|[bc]{0,1}?a{0,1})(bb))(){0,3}(cb){1}')",
            "{b,NULL,NULL,NULL,\"\",cb}",
        },
    });
}

test "regexp_replace puts in the new text" {
    try expectCases(&.{
        .{ "regexp_replace('foobarbaz', 'b..', 'X')", "fooXbaz" },
        .{ "regexp_replace('foobarbaz', 'b..', 'X', 'g')", "fooXX" },
        .{ "regexp_replace('foobarbaz', 'b(..)', 'X\\1Y', 'g')", "fooXarYXazY" },
        .{ "regexp_replace('foobarbaz', 'b(..)', 'X\\2Y', 'g')", "fooXYXY" },
        .{ "regexp_replace('foobarbaz', 'b(..)', 'X\\\\1Y', 'g')", "fooX\\1YX\\1Y" },
        .{ "regexp_replace('foobarbaz', 'b(..)', 'X\\nY\\', 'g')", "fooX\\nY\\X\\nY\\" },
        .{ "regexp_replace('foobarbaz', 'b(..)', '[\\&]', 'g')", "foo[bar][baz]" },
        .{ "regexp_replace('foobarbaz', 'b(..)', '\\0', 'g')", "foo\\0\\0" },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 1, 0, 'i')",
            "X PXstgrXSQL fXnctXXn",
        },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 1, 3, 'i')",
            "A PostgrXSQL function",
        },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 8, 0, 'i')",
            "A PostgrXSQL fXnctXXn",
        },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 8)",
            "A PostgrXSQL function",
        },
        .{ "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 0)", error.InvalidArgument },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 1, -1)",
            error.InvalidArgument,
        },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', 1, 1, 'g')",
            "A PXstgreSQL function",
        },
        .{
            "regexp_replace('A PostgreSQL function', 'a|e|i|o|u', 'X', '3')",
            error.InvalidArgument,
        },
        .{ "regexp_replace('abc', '', '-', 'g')", "-a-b-c-" },
        .{ "regexp_replace('abc', '', '-')", "-abc" },
        .{ "regexp_replace('abc', 'x*', '-', 'g')", "-a-b-c-" },
        .{ "regexp_replace('abc', '$', '-', 'g')", "abc-" },
        .{ "regexp_replace('', 'x*', '-', 'g')", "-" },
        .{ "regexp_replace('abc', 'b', '-', 100)", "abc" },
        .{ "regexp_replace('한글abc', '[가-힣]', '-', 'g')", "--abc" },
        .{ "regexp_replace('한글abc', 'c', '글', 3)", "한글ab글" },
        .{ "regexp_replace(NULL, 'c', 'x')", "NULL" },
        .{ "regexp_replace('a', 'a', NULL)", "NULL" },
    });
}

test "matches are counted, and the one with a number is found" {
    try expectCases(&.{
        .{ "regexp_count('ABCABCAXYaxy', 'A.')", "3" },
        .{ "regexp_count('ABCABCAXYaxy', 'A.', 1, 'i')", "4" },
        .{ "regexp_count('ABCABCAXYaxy', 'A.', 4)", "2" },
        .{ "regexp_count('ABCABCAXYaxy', 'A.', 0)", error.InvalidArgument },
        .{ "regexp_count('ABCABCAXYaxy', '^A', 4)", "0" },
        .{ "regexp_count('ABCABCAXYaxy', 'A.', 100)", "0" },
        .{ "regexp_count('ABCABCAXYaxy', '', 1)", "13" },
        .{ "regexp_count('ABC', '', 4)", "1" },
        .{ "regexp_count('ABC', '', 5)", "0" },
        .{ "regexp_count('ABCABCAXYaxy', 'A.', 1, 'g')", error.InvalidArgument },
        .{ "regexp_instr('number of your street, town zip, FR', '[^,]+', 1, 2)", "23" },
        .{ "regexp_instr('ABCDEFGHI', '(c..)(...)', 1, 1, 0, 'i', 2)", "6" },
        .{ "regexp_instr('ABCDEFGHI', '(c..)(...)', 1, 1, 1, 'i', 2)", "9" },
        .{ "regexp_instr('ABCDEFGHI', '(c..)(...)', 1, 1, 0, 'i', 3)", "0" },
        .{ "regexp_instr('ABCDEFGHI', 'c..', 1, 1, 0, 'i', 1)", "3" },
        .{ "regexp_instr('ABCDEFGHI', 'c..', 1, 1, 0, 'i', 2)", "0" },
        .{ "regexp_instr('ABCDEFGHI', 'C', 1, 0)", error.InvalidArgument },
        .{ "regexp_instr('ABCDEFGHI', 'C', 1, 1, 2)", error.InvalidArgument },
        .{ "regexp_instr('ABCDEFGHI', 'C', 1, 1, 0, '', -1)", error.InvalidArgument },
        .{ "regexp_instr('한글ABC', 'A')", "3" },
        .{ "regexp_instr('한글ABC', 'x')", "0" },
        .{ "regexp_substr('number of your street, town zip, FR', '[^,]+', 1, 2)", " town zip" },
        .{ "regexp_substr('ABCDEFGHI', '(c..)(...)', 1, 1, 'i', 2)", "FGH" },
        .{ "regexp_substr('ABCDEFGHI', '(c..)(...)', 1, 1, 'i', 3)", "NULL" },
        .{ "regexp_substr('ABCDEFGHI', 'c..', 1, 1, 'i', 1)", "CDE" },
        .{ "regexp_substr('ABCDEFGHI', 'x')", "NULL" },
        .{ "regexp_substr('한글ABC', '글A')", "글A" },
    });
}

test "LIKE counts characters and knows the backslash" {
    try expectCases(&.{
        .{ "'가나' LIKE '__'", "t" },
        .{ "'가나' LIKE '_'", "f" },
        .{ "'가나' LIKE '%_나'", "t" },
        .{ "'가나다' LIKE '가_다'", "t" },
        .{ "'10%' LIKE '10\\%'", "t" },
        .{ "'100' LIKE '10\\%'", "f" },
        .{ "'a_b' LIKE 'a\\_b'", "t" },
        .{ "'axb' LIKE 'a\\_b'", "f" },
        .{ "'a\\b' LIKE 'a\\\\b'", "t" },
        .{ "'ab' LIKE 'a\\b'", "t" },
        .{ "'a\\b' LIKE 'a\\b'", "f" },
        .{ "'a%' LIKE '%\\%'", "t" },
        .{ "'ab' LIKE '%\\%'", "f" },
        .{ "'가%나' LIKE '_\\%_'", "t" },
        .{ "'HELLO' ILIKE 'h_l%'", "t" },
        .{ "'가A나' ILIKE '가a나'", "t" },
        .{ "'' LIKE ''", "t" },
        .{ "'' LIKE '%'", "t" },
        .{ "'' LIKE '_'", "f" },
        .{ "'abc' LIKE ''", "f" },
        .{ "'abc' LIKE '%%c'", "t" },
        .{ "'aXbXc' LIKE '%X%X%'", "t" },
        .{ "'mississippi' LIKE '%iss%ip%'", "t" },
        .{ "'mississippi' LIKE '%iss%ix%'", "f" },
        .{ "'mississippi' LIKE 'm%i_s%p_'", "t" },
        .{ "'abc' LIKE 'abc%_'", "f" },
        .{ "'abc' LIKE '%_%_%_%'", "t" },
        .{ "'ab' LIKE '%_%_%_%'", "f" },
        .{ "5 LIKE '5'", error.AnalysisError },
        .{ "'5' LIKE 5", error.AnalysisError },
        .{ "NULL LIKE 'a'", "NULL" },
        .{ "'a' LIKE NULL", "NULL" },
        .{ "'a' NOT LIKE 'b'", "t" },
    });
}

test "SIMILAR TO is for the whole text" {
    try expectCases(&.{
        .{ "'cat' SIMILAR TO 'cat|dog'", "t" },
        .{ "'catalog' SIMILAR TO 'cat|dog'", "f" },
        .{ "'hotdog' SIMILAR TO 'cat|dog'", "f" },
        .{ "'dog' SIMILAR TO 'cat|dog'", "t" },
        .{ "'abc' SIMILAR TO 'a%'", "t" },
        .{ "'abc' SIMILAR TO '%b'", "f" },
        .{ "'abc' SIMILAR TO '%(b|d)%'", "t" },
        .{ "'abc' SIMILAR TO '(b|c)%'", "f" },
        .{ "'가나' SIMILAR TO '__'", "t" },
        .{ "'가나' SIMILAR TO '_'", "f" },
        .{ "'a.c' SIMILAR TO 'a.c'", "t" },
        .{ "'abc' SIMILAR TO 'a.c'", "f" },
        .{ "'a^c' SIMILAR TO 'a^c'", "t" },
        .{ "'a$' SIMILAR TO 'a$'", "t" },
        .{ "'aaa' SIMILAR TO 'a{3}'", "t" },
        .{ "'aaa' SIMILAR TO 'a{2}'", "f" },
        .{ "'aaa' SIMILAR TO 'a{2,}'", "t" },
        .{ "'a%' SIMILAR TO 'a\\%'", "t" },
        .{ "'ab' SIMILAR TO 'a\\%'", "f" },
        .{ "'a5' SIMILAR TO 'a\\d'", "t" },
        .{ "'a%' SIMILAR TO 'a[%]'", "t" },
        .{ "'ab' SIMILAR TO 'a[%]'", "f" },
        .{ "'ab' SIMILAR TO 'a[[:alpha:]]'", "t" },
        .{ "'a5' SIMILAR TO 'a[[:alpha:]]'", "f" },
        .{ "'ab' SIMILAR TO 'a[^b]'", "f" },
        .{ "'ac' SIMILAR TO 'a[^b]'", "t" },
        .{ "'ab' SIMILAR TO '*'", error.InvalidPattern },
        .{ "'ab' SIMILAR TO '(ab'", error.InvalidPattern },
        .{ "'ab' SIMILAR TO '[ab'", error.InvalidPattern },
        .{ "'a' || chr(10) || 'b' SIMILAR TO 'a_b'", "t" },
        .{ "'a' || chr(10) || 'b' SIMILAR TO 'a%'", "t" },
        .{ "'a' || chr(10) || 'b' LIKE 'a_b'", "t" },
        .{ "'ab' NOT SIMILAR TO 'a_'", "f" },
        .{ "'' SIMILAR TO ''", "t" },
        .{ "'a' SIMILAR TO ''", "f" },
        .{ "5 SIMILAR TO '5'", error.TypeError },
        .{ "'a(b)' SIMILAR TO 'a\\(b\\)'", "t" },
    });
}

test "~ and its like bind as the other operators do" {
    try expectCases(&.{
        .{ "'abc' ~ 'b'", "t" },
        .{ "'abc' ~ 'B'", "f" },
        .{ "'abc' ~* 'B'", "t" },
        .{ "'abc' !~ 'b'", "f" },
        .{ "'abc' !~* 'B'", "f" },
        .{ "'abc' !~* 'x'", "t" },
        .{ "'abc' ~ 'a' || 'b'", "trueb" },
        .{ "'a' || 'b' ~ 'ab'", "t" },
        .{ "NOT 'abc' ~ 'b'", "f" },
        .{ "'abc' ~ 'b' AND 'abc' ~ 'x'", "f" },
        .{ "'abc' ~ 'b' OR 'abc' ~ 'x'", "t" },
        .{ "'abc' ~ 'b' = true", "t" },
        .{ "'가나' ~ '^..$'", "t" },
        .{ "NULL ~ 'b'", "NULL" },
        .{ "'abc' ~ NULL", "NULL" },
        .{ "'abc' !~ NULL", "NULL" },
        .{ "'abc' ~ '('", error.InvalidPattern },
        .{ "'abc' ~* '(?c)B'", "f" },
        .{ "5 ~ '5'", error.TypeError },
        .{ "~5", "-6" },
        .{ "5 - ~5", "11" },
        .{ "~5 & 7", "2" },
        .{ "2 * ~5", "-12" },
        .{ "('abc' ~ 'b') IS NULL", "f" },
        .{ "'abc'~'b'", "t" },
        .{ "'5' ~ '^\\d+$' AND CAST('5' AS INTEGER) > 4", "t" },
    });
}
