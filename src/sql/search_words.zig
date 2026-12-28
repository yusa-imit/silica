//! Which words of a text full-text search looks at, and in which form: `running` and `runs` are
//! both `run` in English. That is what a text search configuration says. There are two of them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const english_stem = @import("english_stem.zig");
const letters = @import("../util/letters.zig");
const search_query = @import("search_query.zig");
const search_token = @import("search_token.zig");
const search_vector = @import("search_vector.zig");
const Error = search_vector.Error;
const Node = search_query.Node;
const Place = search_vector.Place;
const Query = search_query.Query;
const Vector = search_vector.Vector;

pub const Config = enum {
    /// All words in small letters.
    simple,
    /// The stems of the words, without the most frequent ones.
    english,

    /// What `default_text_search_config` says.
    pub const default: Config = .english;

    pub fn find(name: []const u8) ?Config {
        const schema = "pg_catalog.";
        const has_schema = std.ascii.startsWithIgnoreCase(name, schema);
        const own = if (has_schema) name[schema.len..] else name;
        inline for (.{ Config.simple, Config.english }) |config| {
            if (std.ascii.eqlIgnoreCase(own, @tagName(config))) return config;
        }
        return null;
    }

    /// The form of a token that is no blank, or null if search leaves it out.
    pub fn form(
        config: Config,
        arena: Allocator,
        token: search_token.Token,
    ) Allocator.Error!?[]const u8 {
        var small: std.ArrayList(u8) = .empty;
        try letters.appendSmall(arena, &small, token.text);
        if (config == .simple or !token.kind.isWord()) return small.items;
        if (english_stop_words.has(small.items)) return null;
        var buffer: english_stem.Buffer = undefined;
        const stem = english_stem.stem(&buffer, small.items);
        return try arena.dupe(u8, stem);
    }
};

/// A word of a text, and which one it is.
const Found = struct { text: []const u8, number: usize };

/// The words of a text in their order. A word that is left out still counts.
const Words = struct {
    arena: Allocator,
    config: Config,
    tokens: search_token.Tokens,
    number: usize = 0,

    fn next(self: *Words) Allocator.Error!?Found {
        while (self.tokens.next()) |token| {
            if (token.kind.isSkipped() or token.text.len > search_vector.word_length_max) continue;
            self.number += 1;
            const text = try self.config.form(self.arena, token) orelse continue;
            if (text.len == 0 or text.len > search_vector.word_length_max) continue;
            return .{ .text = text, .number = self.number };
        }
        return null;
    }
};

/// The words of a document, which has one text or more. Lives as long as the arena.
pub fn vectorOf(arena: Allocator, config: Config, texts: []const []const u8) !Vector {
    var found: std.ArrayList(search_vector.Word) = .empty;
    var words: Words = .{ .arena = arena, .config = config, .tokens = .{ .text = "" } };
    for (texts) |text| {
        words.tokens = .{ .text = text };
        const count_before = found.items.len;
        while (try words.next()) |word| {
            const places = try arena.alloc(Place, 1);
            places[0] = .of(word.number);
            try found.append(arena, .{ .text = word.text, .places = places });
        }
        // No phrase goes from one text to the next.
        if (found.items.len > count_before) words.number += 1;
    }
    return .of(arena, found.items);
}

pub const QueryForm = enum {
    /// With operators, as in `to_tsquery`.
    operators,
    /// All words of the text: `plainto_tsquery`.
    plain,
    /// The words one behind the other: `phraseto_tsquery`.
    phrase,
    /// What people write into the field of a search engine: `websearch_to_tsquery`.
    web,
};

pub fn queryOf(
    arena: Allocator,
    config: Config,
    form: QueryForm,
    text: []const u8,
) Error!Query {
    const link: search_query.Link = switch (form) {
        .operators, .web => {
            const reader_form: search_vector.Reader.Form = if (form == .web) .web else .query;
            const words: search_query.Words = .{ .context = &config, .operand = operand };
            return .ofWords(arena, text, reader_form, words);
        },
        .plain => .all,
        .phrase => .phrase,
    };
    const root = try operand(&config, arena, .{ .text = text }, link);
    return .{ .root = if (root == .gone) null else root };
}

/// The words of an operand, with its weights.
fn operand(
    context: *const anyopaque,
    arena: Allocator,
    given: search_query.Operand,
    link: search_query.Link,
) Error!Node {
    const config: *const Config = @ptrCast(@alignCast(context));
    var words: Words = .{
        .arena = arena,
        .config = config.*,
        .tokens = .{ .text = given.text },
    };
    var nodes: std.ArrayList(Node.Follower) = .empty;
    var before: usize = 0;
    while (try words.next()) |found| {
        var word = given;
        word.text = found.text;
        try nodes.append(arena, .{
            .distance = std.math.cast(u16, found.number - before) orelse std.math.maxInt(u16),
            .node = .{ .word = word },
        });
        before = found.number;
    }
    if (nodes.items.len == 0) return .gone;
    if (nodes.items.len == 1) return nodes.items[0].node;
    if (link == .phrase) return .{ .phrase = .{
        .first = &nodes.items[0].node,
        .others = nodes.items[1..],
    } };
    const all = try arena.alloc(Node, nodes.items.len);
    for (all, nodes.items) |*node, follower| node.* = follower.node;
    return .{ .all = all };
}

const english_stop_words = std.StaticStringMap(void).initComptime(.{
    .{"i"},          .{"me"},        .{"my"},      .{"myself"}, .{"we"},         .{"our"},
    .{"ours"},       .{"ourselves"}, .{"you"},     .{"your"},   .{"yours"},      .{"yourself"},
    .{"yourselves"}, .{"he"},        .{"him"},     .{"his"},    .{"himself"},    .{"she"},
    .{"her"},        .{"hers"},      .{"herself"}, .{"it"},     .{"its"},        .{"itself"},
    .{"they"},       .{"them"},      .{"their"},   .{"theirs"}, .{"themselves"}, .{"what"},
    .{"which"},      .{"who"},       .{"whom"},    .{"this"},   .{"that"},       .{"these"},
    .{"those"},      .{"am"},        .{"is"},      .{"are"},    .{"was"},        .{"were"},
    .{"be"},         .{"been"},      .{"being"},   .{"have"},   .{"has"},        .{"had"},
    .{"having"},     .{"do"},        .{"does"},    .{"did"},    .{"doing"},      .{"a"},
    .{"an"},         .{"the"},       .{"and"},     .{"but"},    .{"if"},         .{"or"},
    .{"because"},    .{"as"},        .{"until"},   .{"while"},  .{"of"},         .{"at"},
    .{"by"},         .{"for"},       .{"with"},    .{"about"},  .{"against"},    .{"between"},
    .{"into"},       .{"through"},   .{"during"},  .{"before"}, .{"after"},      .{"above"},
    .{"below"},      .{"to"},        .{"from"},    .{"up"},     .{"down"},       .{"in"},
    .{"out"},        .{"on"},        .{"off"},     .{"over"},   .{"under"},      .{"again"},
    .{"further"},    .{"then"},      .{"once"},    .{"here"},   .{"there"},      .{"when"},
    .{"where"},      .{"why"},       .{"how"},     .{"all"},    .{"any"},        .{"both"},
    .{"each"},       .{"few"},       .{"more"},    .{"most"},   .{"other"},      .{"some"},
    .{"such"},       .{"no"},        .{"nor"},     .{"not"},    .{"only"},       .{"own"},
    .{"same"},       .{"so"},        .{"than"},    .{"too"},    .{"very"},       .{"s"},
    .{"t"},          .{"can"},       .{"will"},    .{"just"},   .{"don"},        .{"should"},
    .{"now"},
});

// ── Tests ──

const testing = std.testing;

fn expectVectorOf(expected: []const u8, config: Config, texts: []const []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const vector = try vectorOf(arena.allocator(), config, texts);
    try testing.expectEqualStrings(expected, try vector.toText(arena.allocator()));
}

test "the words of a document" {
    try expectVectorOf("'cat':3 'fat':2,5", .english, &.{"The FAT cats, a fat"});
    try expectVectorOf("'cats':3 'fat':2 'the':1", .simple, &.{"The fat cats"});
    try expectVectorOf("'검색':1 '엔진을':2", .english, &.{"검색 엔진을"});
    try expectVectorOf("'a':1 'b':3 'c':4", .simple, &.{ "a", "", "b c" });
    try expectVectorOf("", .english, &.{ "the", "" });
}

fn expectQueryOf(expected: []const u8, form: QueryForm, text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const query = try queryOf(arena.allocator(), .english, form, text);
    try testing.expectEqualStrings(expected, try query.toText(arena.allocator()));
}

test "the queries that a text stands for" {
    try expectQueryOf("'cat' & !'dog':A", .operators, "Cats & !dogs:a & the");
    try expectQueryOf("'cat' <3> 'dog'", .operators, "cat <-> the <-> the <-> dog");
    try expectQueryOf("'foo-bar' <-> 'foo' <-> 'bar'", .operators, "foo-bar");
    try expectQueryOf("'cat' & 'dog'", .plain, "the cats | dogs!");
    try expectQueryOf("'cat' <2> 'dog'", .phrase, "cats and dogs");
    try expectQueryOf("'cat' <2> 'dog' | !'rat'", .web, "\"cats and dogs\" OR -rats");
    try expectQueryOf("'cat'", .web, "cats ( & \"");
    for (std.enums.values(QueryForm)) |form| try expectQueryOf("", form, "the");
    try testing.expectError(error.InvalidSearchText, expectQueryOf("", .operators, "a b"));
}

test "names of configurations" {
    try testing.expectEqual(.english, Config.find("english"));
    try testing.expectEqual(.simple, Config.find("pg_catalog.Simple"));
    try testing.expectEqual(null, Config.find("korean"));
    try testing.expectEqual(null, Config.find(""));
}
