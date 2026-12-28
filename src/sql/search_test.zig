//! Full-text search in statements, checked against the answers of PostgreSQL 16.

const std = @import("std");

const Session = @import("answer_test.zig").Session;
const Value = @import("executor.zig").Value;

test "documents and queries out of texts" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT to_tsvector('The Fat Rats ran over 1.5 foo-bar'), to_tsvector('simple', " ++
            "'The Rats')",
        "'1.5':6 'bar':9 'fat':2 'foo':8 'foo-bar':7 'ran':4 'rat':3|'rats':2 'the':1",
    );
    try session.expect(
        "SELECT to_tsvector('english'::regconfig, 'Cats'), " ++
            "to_tsvector('pg_catalog.english', 'Cats')",
        "'cat':1|'cat':1",
    );
    try session.expect(
        "SELECT to_tsvector('안녕하세요 검색 엔진, Éclairs'), to_tsvector('the'), " ++
            "to_tsvector('')",
        "'éclair':4 '검색':2 '안녕하세요':1 '엔진':3||",
    );
    try session.expect(
        "SELECT to_tsvector(NULL), to_tsvector('english', NULL), to_tsvector(NULL, 'cat')",
        "NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT to_tsvector('{\"a\": \"Fat Rats\", \"b\": [\"dog\", 5, true, null], " ++
            "\"cats\": {\"x\": \"cats\"}}'::json)",
        "'cat':6 'dog':4 'fat':1 'rat':2",
    );
    try session.expect(
        "SELECT to_tsvector('simple', '{\"bb\": \"Fat Rats\", \"a\": \"x\", \"c\": 1}'::jsonb)",
        "'fat':3 'rats':4 'x':1",
    );
    try session.expect(
        "SELECT to_tsquery('fat | !rats:AB <-> cats:*'), to_tsquery('simple', 'The & Rats')",
        "'fat' | !'rat':AB <-> 'cat':*|'the' & 'rats'",
    );
    try session.expect(
        "SELECT to_tsquery('cat <-> the <-> dog'), to_tsquery('the'), to_tsquery('')",
        "'cat' <2> 'dog'||",
    );
    try session.expect(
        "SELECT plainto_tsquery('the fat rats & cats'), plainto_tsquery('simple', 'the fat')",
        "'fat' & 'rat' & 'cat'|'the' & 'fat'",
    );
    try session.expect(
        "SELECT phraseto_tsquery('the fat and the rats'), phraseto_tsquery('simple', 'a b')",
        "'fat' <3> 'rat'|'a' <-> 'b'",
    );
    try session.expect(
        "SELECT websearch_to_tsquery('\"fat rats\" or -cat dog'), " ++
            "websearch_to_tsquery('simple', '-the \"')",
        "'fat' <-> 'rat' | !'cat' & 'dog'|!'the'",
    );
    try session.expect(
        "SELECT 'b a:3,1B,2D ''x '''' y'''::TSVECTOR, 'a&(b|!c)<2>d:*Ca'::TSQUERY",
        "'a':1B,2,3 'b' 'x '' y'|'a' & ( 'b' | !'c' ) <2> 'd':*AC",
    );
    try session.expect(
        "SELECT CAST(' b  a ' AS TSVECTOR), 'a & b'::TSQUERY::TEXT || 1, get_current_ts_config()",
        "'a' 'b'|'a' & 'b'1|english",
    );
    try session.expect("SHOW default_text_search_config", "pg_catalog.english");
    try session.expectError(error.UnknownSearchConfig, "SELECT to_tsvector('nope', 'cat')");
    try session.expectError(error.InvalidSearchText, "SELECT to_tsquery('fat rats')");
    try session.expectError(error.InvalidSearchText, "SELECT 'a:'::TSVECTOR");
    try session.expectError(error.InvalidSearchText, "SELECT 'a &'::TSQUERY");
    try session.expectError(error.TypeError, "SELECT to_tsvector(5)");
    try session.expectError(error.AnalysisError, "SELECT to_tsvector('english', 'a', 'b')");
}

test "a document matches a query" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT to_tsvector('fat cats') @@ to_tsquery('cat'), to_tsvector('fat cats') @@ " ++
            "to_tsquery('dog')",
        "t|f",
    );
    try session.expect(
        "SELECT to_tsvector('fat cats') @@ 'cat | dog', to_tsvector('fat cats') @@ 'cats'",
        "t|f",
    );
    try session.expect(
        "SELECT to_tsvector('fat cats') @@ to_tsquery('fat & !dog'), to_tsvector('fat') " ++
            "@@ to_tsquery('!fat')",
        "t|f",
    );
    try session.expect(
        "SELECT to_tsvector('fat cats') @@ to_tsquery('fat <-> cat'), to_tsvector('fat " ++
            "cats') @@ to_tsquery('cat <-> fat')",
        "t|f",
    );
    try session.expect(
        "SELECT to_tsvector('fat old cats') @@ to_tsquery('fat <2> cat'), " ++
            "to_tsvector('fat cats') @@ to_tsquery('ca:*')",
        "t|t",
    );
    try session.expect(
        "SELECT 'fat cats' @@ to_tsquery('cat'), 'fat cats' @@ 'cats fat', 'fat cats' @@ " ++
            "'cats | dog'",
        "t|t|f",
    );
    try session.expect(
        "SELECT 'fat cats'::TEXT @@ to_tsquery('cat'), 'fat cats'::TEXT @@ 'the cat'::TEXT",
        "t|t",
    );
    try session.expect(
        "SELECT to_tsquery('cat') @@ to_tsvector('fat cats'), to_tsquery('cat') @@ 'fat " ++
            "cats', 'cat' @@ to_tsvector('fat cats')",
        "t|f|t",
    );
    try session.expect(
        "SELECT NULL @@ to_tsquery('cat'), to_tsvector('cat') @@ NULL, " ++
            "to_tsvector('cat') @@ to_tsquery('the')",
        "NULL|NULL|f",
    );
    try session.expect(
        "SELECT to_tsvector('검색 엔진을 만듭니다') @@ to_tsquery('검색 & 엔진:*')",
        "t",
    );
    try session.expectError(error.TypeError, "SELECT to_tsvector('cat') @@ 'cat'::TEXT");
    try session.expectError(error.TypeError, "SELECT to_tsvector('cat') @@ to_tsvector('cat')");
    try session.expectError(error.TypeError, "SELECT to_tsquery('cat') @@ to_tsquery('cat')");
    try session.expectError(error.TypeError, "SELECT 5 @@ to_tsquery('cat')");
}

test "parts of documents" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT 'a:1 b:2'::TSVECTOR || 'b:1 c:2A'::TSVECTOR, 'a:1'::TSVECTOR || 'b:1', " ++
            "'a' || 'b:1'::TSVECTOR",
        "'a':1 'b':2,3 'c':4A|'a':1 'b':2|'a' 'b':1",
    );
    try session.expect(
        "SELECT 'a:1'::TSVECTOR || 'text'::TEXT, 'a b:16382'::TSVECTOR || 'c:1,2,3'",
        "'a':1text|'a' 'b':16382 'c':16383",
    );
    try session.expect(
        "SELECT setweight('a:1 b:2 c'::TSVECTOR, 'a'), setweight('a:1 b:2'::TSVECTOR, " ++
            "'B', '{a,x}')",
        "'a':1A 'b':2A 'c'|'a':1B 'b':2",
    );
    try session.expect(
        "SELECT setweight('a:1,2B b:2A'::TSVECTOR, 'D', ARRAY['a'])",
        "'a':1,2 'b':2A",
    );
    try session.expect(
        "SELECT strip('a:1 b:2A'::TSVECTOR), length('a:1 b:2A'::TSVECTOR), " ++
            "length('abc'), length('abc'::TEXT)",
        "'a' 'b'|2|3|3",
    );
    try session.expect(
        "SELECT ts_delete('a:1 b:2 c'::TSVECTOR, 'b'), ts_delete('a:1 b:2 c'::TSVECTOR, " ++
            "ARRAY['a','c'])",
        "'a':1 'c'|'b':2",
    );
    try session.expect(
        "SELECT ts_filter('a:1A b:2 c d:3B,4'::TSVECTOR, '{a,b}'), " ++
            "tsvector_to_array('b:1 a:2'::TSVECTOR)",
        "'a':1A 'd':3B|{a,b}",
    );
    try session.expect(
        "SELECT array_to_tsvector(ARRAY['b','a','b']), array_to_tsvector('{x,\"a b\"}'), " ++
            "array_to_tsvector('{}'::TEXT[])",
        "'a' 'b'|'a b' 'x'|",
    );
    try session.expectError(error.InvalidArgument, "SELECT setweight('a:1'::TSVECTOR, 'x')");
    try session.expectError(error.InvalidArgument, "SELECT array_to_tsvector(ARRAY['a',NULL])");
    try session.expectError(error.InvalidArgument, "SELECT array_to_tsvector(ARRAY[''])");
    try session.expectError(error.InvalidArgument, "SELECT ts_filter('a:1'::TSVECTOR, '{e}')");
    try session.expectError(error.TypeError, "SELECT strip('a'::TEXT)");
}

test "queries out of queries" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT 'a & b'::TSQUERY && 'c | d'::TSQUERY, 'a & b'::TSQUERY || 'c | d', 'c | " ++
            "d' && 'a'::TSQUERY",
        "'a' & 'b' & ( 'c' | 'd' )|'a' & 'b' | 'c' | 'd'|( 'c' | 'd' ) & 'a'",
    );
    try session.expect(
        "SELECT !!'a & b'::TSQUERY, !! !! 'a'::TSQUERY, 'a'::TSQUERY <-> 'b <-> c'::TSQUERY",
        "!( 'a' & 'b' )|!!'a'|'a' <-> ( 'b' <-> 'c' )",
    );
    try session.expect(
        "SELECT 'a | b'::TSQUERY <-> 'c', tsquery_phrase('a', 'b'), " ++
            "tsquery_phrase('a'::TSQUERY, 'b', 5)",
        "( 'a' | 'b' ) <-> 'c'|'a' <-> 'b'|'a' <5> 'b'",
    );
    try session.expect(
        "SELECT ''::TSQUERY && 'a', 'a'::TSQUERY || '', !!''::TSQUERY, 'a'::TSQUERY <-> ''",
        "'a'|'a'||'a'",
    );
    try session.expect(
        "SELECT numnode('a & b | !c'::TSQUERY), numnode(''::TSQUERY), querytree('(a | c) " ++
            "& !b <-> d'::TSQUERY)",
        "6|0|( 'a' | 'c' ) & 'd'",
    );
    try session.expect(
        "SELECT querytree('!b'::TSQUERY), querytree('a | !b'::TSQUERY), querytree(''::TSQUERY)",
        "T|T|",
    );
    try session.expect("SELECT ARRAY[1,2] && ARRAY[2,3], ARRAY[1,2] && '{3}'", "t|f");
    try session.expectError(
        error.InvalidArgument,
        "SELECT tsquery_phrase('a'::TSQUERY, 'b'::TSQUERY, -1)",
    );
    try session.expectError(error.TypeError, "SELECT 'a'::TSQUERY && ARRAY['a']");
    try session.expectError(error.TypeError, "SELECT to_tsvector('a') && to_tsvector('b')");
}

test "ranks and headlines" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT ts_rank(to_tsvector('fat cats ate fat rats'), to_tsquery('fat & rat')), " ++
            "ts_rank_cd(to_tsvector('fat cats ate fat rats'), to_tsquery('fat & rat'))",
        "0.18490733|0.1",
    );
    try session.expect(
        "SELECT ts_rank(to_tsvector('fat cats ate fat rats'), to_tsquery('fat | rat'), " ++
            "1), ts_rank_cd(to_tsvector('fat cats ate fat rats'), to_tsquery('fat & rat'), " ++
            "32)",
        "0.02645756|0.09090909",
    );
    try session.expect(
        "SELECT ts_rank('{0.1, 0.2, 0.4, 0.9}', to_tsvector('fat cats'), " ++
            "to_tsquery('fat')), ts_rank(ARRAY[-1, 0.2, 0.4, 0.5], 'fat:1,2A " ++
            "cat:3'::TSVECTOR, to_tsquery('fat & cat'), 2)",
        "0.06079271|0.09942482",
    );
    try session.expect(
        "SELECT ts_rank('fat:1 rat:3', 'fat & rat'), ts_rank(to_tsvector('x'), " ++
            "to_tsquery('y')), ts_rank(NULL, to_tsquery('y'))",
        "0.098500855|0|NULL",
    );
    try session.expect(
        "SELECT ts_headline('The fat cats ate fat rats', to_tsquery('fat & rat'))",
        "The <b>fat</b> cats ate <b>fat</b> <b>rats</b>",
    );
    try session.expect(
        "SELECT ts_headline('simple', 'The fat cats', to_tsquery('simple', 'the | " ++
            "cats'), 'StartSel=<, StopSel=>')",
        "<The> fat <cats>",
    );
    try session.expect(
        "SELECT ts_headline('The fat cats ate some old rats'::TEXT, to_tsquery('cat'), " ++
            "'MaxWords=3, MinWords=1')",
        "<b>cats</b>",
    );
    try session.expectError(
        error.InvalidArgument,
        "SELECT ts_rank('{0.1, 0.2, 0.4}', to_tsvector('fat'), to_tsquery('fat'))",
    );
    try session.expectError(
        error.InvalidArgument,
        "SELECT ts_rank('{0.1, 0.2, 0.4, 1.5}', to_tsvector('fat'), to_tsquery('fat'))",
    );
    try session.expectError(
        error.InvalidArgument,
        "SELECT ts_headline('The fat cats'::TEXT, to_tsquery('cat'), 'MaxWords=3, MinWords=5')",
    );
    try session.expectError(
        error.InvalidArgument,
        "SELECT ts_headline('The fat cats'::TEXT, to_tsquery('cat'), 'Nope=3')",
    );
}

test "columns with documents" {
    var session = try Session.init(&.{
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, title TEXT, body TEXT, doc TSVECTOR " ++
            "GENERATED ALWAYS AS (setweight(to_tsvector('english', coalesce(title, '')), " ++
            "'A') || setweight(to_tsvector('english', coalesce(body, '')), 'B')) STORED, own " ++
            "TSVECTOR)",
        "INSERT INTO posts (id, title, body, own) VALUES (1, 'Cats', 'about dogs', 'x:1 " ++
            "y'), (2, 'Dogs', 'about cats', to_tsvector('dogs run')), (3, NULL, 'nothing " ++
            "here', NULL)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id, doc, own FROM posts ORDER BY id",
        "1|'cat':1A 'dog':3B|'x':1 'y';2|'cat':3B 'dog':1A|'dog':1 'run':2;3|'noth':1B|NULL",
    );
    try session.expect(
        "SELECT id, ts_rank(doc, to_tsquery('cat')) FROM posts WHERE doc @@ " ++
            "to_tsquery('cat:A | noth:*') ORDER BY id",
        "1|0.6079271;3|0",
    );
    try session.expect(
        "SELECT id FROM posts WHERE doc @@ to_tsquery('cat | dog') ORDER BY ts_rank(doc, " ++
            "to_tsquery('cat')) DESC",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM posts WHERE body @@ 'cats' OR own @@ 'x & y' ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id, ts_headline(body, q) FROM posts, to_tsquery('cat | dog') AS q WHERE " ++
            "doc @@ q ORDER BY id",
        "1|about <b>dogs</b>;2|about <b>cats</b>",
    );
    try session.expect(
        "SELECT id FROM posts WHERE to_tsvector('english', body) @@ " ++
            "websearch_to_tsquery('english', '-dogs') ORDER BY id",
        "2;3",
    );
    try session.expect("SELECT count(*) FROM posts WHERE title @@ body", "0");
    try session.run("UPDATE posts SET body = 'running', own = ' b  a ' WHERE id = 3");
    try session.expect("SELECT doc, own FROM posts WHERE doc @@ 'run'", "'run':1B|'a' 'b'");
    try session.expectError(
        error.InvalidSearchText,
        "INSERT INTO posts (id, own) VALUES (4, 'a:')",
    );
    try session.expectError(error.AnalysisError, "SELECT id FROM posts WHERE doc @@ title");
    try session.expectError(error.AnalysisError, "SELECT id FROM posts WHERE doc @@ doc");
}

test "an index finds the documents that the whole table has" {
    var session = try Session.init(&.{
        "CREATE TABLE plain (id INTEGER PRIMARY KEY, body TEXT, doc TSVECTOR)",
        "INSERT INTO plain SELECT i, b, to_tsvector('english', b) FROM (SELECT i, " ++
            "concat_ws(' ', CASE WHEN i % 2 = 0 THEN 'cats' END, CASE WHEN i % 3 = 0 THEN " ++
            "'running dogs' END, CASE WHEN i % 5 = 0 THEN 'catalog 검색을' END) AS b " ++
            "FROM generate_series(1, 60) AS i) x",
        "INSERT INTO plain VALUES (61, NULL, NULL)",
        "CREATE TABLE found AS SELECT * FROM plain",
        "CREATE INDEX found_doc ON found USING gin (doc)",
        "CREATE INDEX found_body ON found USING gin (to_tsvector('english', body))",
    });
    defer session.deinit();
    const queries = [_]struct { []const u8, []const u8 }{
        .{ "cat", "30" },        .{ "cat & dog", "10" },   .{ "cat | dog", "40" },
        .{ "cat & !dog", "20" }, .{ "!cat", "30" },        .{ "cat | !dog", "50" },
        .{ "cat:*", "36" },      .{ "cat <-> run", "10" }, .{ "run <-> cat", "0" },
        .{ "cat:A", "0" },
        .{ "검색:*", "12" },
        .{ "검색", "0" },
        .{ "", "0" },
        .{ "(cat | 검색:*) & run", "12" },
        .{ "nothing", "0" },     .{ "!cat & !dog", "20" },
    };
    for (queries) |case| {
        const query, const count = case;
        for ([_][]const u8{
            "SELECT count(*) FROM plain WHERE doc @@ '{s}'::TSQUERY",
            "SELECT count(*) FROM found WHERE doc @@ '{s}'::TSQUERY",
            "SELECT count(*) FROM found WHERE to_tsvector('english', body) @@ '{s}'::TSQUERY",
        }) |form| {
            var buffer: [128]u8 = undefined;
            const at = std.mem.find(u8, form, "{s}").?;
            const sql = try std.fmt.bufPrint(&buffer, "{s}{s}{s}", .{
                form[0..at], query, form[at + "{s}".len ..],
            });
            try session.expect(sql, count);
        }
    }
}

test "parameters beside documents and queries" {
    var session = try Session.init(&.{
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, body TEXT, doc TSVECTOR)",
        "CREATE INDEX posts_doc ON posts USING gin (doc)",
        "INSERT INTO posts VALUES (1, 'fat cats', to_tsvector('fat cats')), (2, 'a dog', " ++
            "to_tsvector('a dog'))",
    });
    defer session.deinit();
    const cats: Value = .{ .text = "cats | mice" };
    try session.expectBound(
        "SELECT id FROM posts WHERE doc @@ to_tsquery('english', $1)",
        &.{cats},
        "1",
    );
    try session.expectBound("SELECT id FROM posts WHERE doc @@ to_tsquery($1)", &.{cats}, "1");
    try session.expectBound(
        "SELECT id, ts_headline(body, plainto_tsquery($1)) FROM posts WHERE to_tsvector(body) " ++
            "@@ plainto_tsquery($1)",
        &.{.{ .text = "dogs" }},
        "2|a <b>dog</b>",
    );
    try session.expectBound(
        "UPDATE posts SET doc = to_tsvector('simple', $1) WHERE id = 2 RETURNING doc",
        &.{.{ .text = "The mouse" }},
        "'mouse':2 'the':1",
    );
}
