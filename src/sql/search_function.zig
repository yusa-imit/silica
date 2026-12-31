//! The functions and operators of full-text search, as PostgreSQL has them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;

const function_mod = @import("function.zig");
const cast = @import("cast.zig");
const json = @import("json.zig");
const search_headline = @import("search_headline.zig");
const reason = @import("reason.zig");
const search_query = @import("search_query.zig");
const search_rank = @import("search_rank.zig");
const search_vector = @import("search_vector.zig");
const search_words = @import("search_words.zig");
const Argument = function_mod.Argument;
const Config = search_words.Config;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Node = search_query.Node;
const Query = search_query.Query;
const Value = @import("executor.zig").Value;
const Vector = search_vector.Vector;
const Weight = search_vector.Weight;
const Word = search_vector.Word;

pub const functions = [_]Entry{
    .{ "array_to_tsvector", strict(&.{.texts}, 1, ofArray) },
    .{ "get_current_ts_config", strict(&.{}, 0, currentConfig) },
    .{ "json_to_tsvector", inConfig(&.{ .json, .jsonb }, 2, partsToVector) },
    .{ "jsonb_to_tsvector", inConfig(&.{ .jsonb, .jsonb }, 2, partsToVector) },
    .{ "numnode", strict(&.{.search_query}, 1, countNodes) },
    .{ "phraseto_tsquery", inConfig(&.{.text}, 1, toQuery(.phrase)) },
    .{ "plainto_tsquery", inConfig(&.{.text}, 1, toQuery(.plain)) },
    .{ "querytree", strict(&.{.search_query}, 1, indexedPart) },
    .{ "setweight", strict(&.{ .search_vector, .text, .texts }, 2, setWeight) },
    .{ "strip", strict(&.{.search_vector}, 1, withoutPlaces) },
    .{ "to_tsquery", inConfig(&.{.text}, 1, toQuery(.operators)) },
    .{ "to_tsvector", inConfig(&.{.document}, 1, toVector) },
    .{ "ts_delete", deletion },
    .{ "ts_filter", strict(&.{ .search_vector, .texts }, 2, withWeights) },
    .{ "ts_headline", inConfig(&.{ .document, .search_query, .text }, 2, headline) },
    .{ "ts_rank", ranking(search_rank.rank) },
    .{ "ts_rank_cd", ranking(search_rank.rankByCovers) },
    .{ "tsquery_and", strict(&.{ .search_query, .search_query }, 2, bothOf) },
    .{ "tsquery_not", strict(&.{.search_query}, 1, noneOf) },
    .{ "tsquery_phrase", strict(&.{ .search_query, .search_query, .integer }, 2, phraseOf) },
    .{ "tsvector_to_array", strict(&.{.search_vector}, 1, toArray) },
    .{ "websearch_to_tsquery", inConfig(&.{.text}, 1, toQuery(.web)) },
};

/// The form of `length` for a vector: how many words it has.
pub const length: Function = strict(&.{.search_vector}, 1, countWords);

/// The form of `&&` for two queries.
pub const both: Function = strict(&.{ .search_query, .search_query }, 2, bothOf);

const deletion: Function = function: {
    var function = strict(&.{ .search_vector, .text }, 2, withoutWord);
    function.others = &.{strict(&.{ .search_vector, .texts }, 2, withoutWords)};
    break :function function;
};

/// `run` gets an arena, and its result can be there too.
fn strict(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime run: fn (Allocator, []const Value) Error!Value,
) Function {
    const calls = struct {
        fn call(gpa: Allocator, values: []const Value) Error!Value {
            var arena: ArenaAllocator = .init(gpa);
            defer arena.deinit();
            return (try run(arena.allocator(), values)).dupe(gpa);
        }
    };
    return .{ .arguments = arguments, .required = required, .call = calls.call };
}

/// A function that can have the name of a configuration in front of its arguments.
fn inConfig(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime run: Configured,
) Function {
    const calls = struct {
        fn withDefault(arena: Allocator, values: []const Value) Error!Value {
            return run(arena, .default, values);
        }

        fn withName(arena: Allocator, values: []const Value) Error!Value {
            const config = Config.find(values[0].text) orelse return unknownConfig(values[0].text);
            return run(arena, config, values[1..]);
        }

        const others = [_]Function{
            strict([_]Argument{.search_config} ++ arguments, required + 1, withName),
        };
    };
    var function = strict(arguments, required, calls.withDefault);
    function.others = &calls.others;
    return function;
}

fn unknownConfig(name: []const u8) Error {
    const text = "text search configuration \"{s}\" does not exist";
    const refused = reason.give(error.UnknownSearchConfig, "42704", text, .{name});
    reason.suggest("There are simple and english.", .{});
    return refused;
}

fn currentConfig(_: Allocator, _: []const Value) Error!Value {
    return .{ .text = @tagName(Config.default) };
}

// ── Documents ──

fn toVector(arena: Allocator, config: Config, values: []const Value) Error!Value {
    return ofVector(arena, try vectorOf(arena, config, values[0]));
}

fn vectorOf(arena: Allocator, config: Config, document: Value) Error!Vector {
    var texts: std.ArrayList([]const u8) = .empty;
    switch (document) {
        .text => |text| try texts.append(arena, text),
        .json, .jsonb => |text| try listTexts(arena, text, .{ .string = true }, &texts),
        else => return error.TypeError,
    }
    return search_words.vectorOf(arena, config, texts.items);
}

/// Which parts of a JSON a document has the words of.
const Parts = packed struct {
    string: bool = false,
    numeric: bool = false,
    boolean: bool = false,
    key: bool = false,

    const all: Parts = .{ .string = true, .numeric = true, .boolean = true, .key = true };

    /// `"all"` or `["string", "key"]`
    fn read(arena: Allocator, wanted: []const u8) Error!Parts {
        var parts: Parts = .{};
        if (json.kindOf(wanted) == .object) {
            const text = "wrong flag type, only arrays and scalars are allowed";
            return reason.give(error.InvalidValue, "22023", text, .{});
        }
        if (json.kindOf(wanted) != .array) {
            try parts.add(arena, wanted);
            return parts;
        }
        var items: json.Items = .init(wanted);
        while (items.next()) |item| try parts.add(arena, item);
        return parts;
    }

    fn add(parts: *Parts, arena: Allocator, item: []const u8) Error!void {
        const names = "Possible values are: \"string\", \"numeric\", \"boolean\", " ++
            "\"key\", and \"all\".";
        if (json.kindOf(item) != .string) {
            const text = "flag array element is not a string";
            const refused = reason.give(error.InvalidValue, "22023", text, .{});
            reason.suggest(names, .{});
            return refused;
        }
        const name = try json.stringBytes(arena, item);
        if (std.ascii.eqlIgnoreCase(name, "all")) {
            parts.* = .all;
            return;
        }
        inline for (comptime std.meta.fieldNames(Parts)) |own| {
            if (std.ascii.eqlIgnoreCase(name, own)) {
                @field(parts, own) = true;
                return;
            }
        }
        const refused = reason.give(
            error.InvalidValue,
            "22023",
            "wrong flag in flag array: \"{s}\"",
            .{name},
        );
        reason.suggest(names, .{});
        return refused;
    }
};

fn partsToVector(arena: Allocator, config: Config, values: []const Value) Error!Value {
    const document = switch (values[0]) {
        .json, .jsonb => |text| text,
        else => return error.TypeError,
    };
    const parts: Parts = try .read(arena, values[1].jsonb);
    var texts: std.ArrayList([]const u8) = .empty;
    try listTexts(arena, document, parts, &texts);
    return ofVector(arena, try search_words.vectorOf(arena, config, texts.items));
}

/// Appends the values of a JSON, and its keys, that a document has.
fn listTexts(
    arena: Allocator,
    text: []const u8,
    parts: Parts,
    texts: *std.ArrayList([]const u8),
) Error!void {
    switch (json.kindOf(text)) {
        .null => {},
        .number => if (parts.numeric) try texts.append(arena, text),
        .boolean => if (parts.boolean) try texts.append(arena, text),
        .string => if (parts.string) try texts.append(arena, try json.stringBytes(arena, text)),
        .array => {
            var items: json.Items = .init(text);
            while (items.next()) |item| try listTexts(arena, item, parts, texts);
        },
        .object => {
            var members: json.Members = .init(text);
            while (members.next()) |member| {
                if (parts.key) try texts.append(arena, try json.stringBytes(arena, member.key));
                try listTexts(arena, member.value, parts, texts);
            }
        },
    }
}

fn ofVector(arena: Allocator, vector: Vector) Error!Value {
    return .{ .tsvector = try vector.toText(arena) };
}

fn countWords(arena: Allocator, values: []const Value) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    return .{ .integer = @intCast(vector.words.len) };
}

fn withoutPlaces(arena: Allocator, values: []const Value) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    const words = try arena.dupe(Word, vector.words);
    for (words) |*word| word.places = &.{};
    return ofVector(arena, .{ .words = words });
}

/// `setweight(vector, weight)`, or only for some words.
fn setWeight(arena: Allocator, values: []const Value) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    const weight = try weightOf(values[1]);
    if (values.len > 2) try checkTexts(values[2].array);
    const words = try arena.dupe(Word, vector.words);
    for (words) |*word| {
        if (values.len > 2 and !hasText(values[2].array, word.text)) continue;
        const places = try arena.dupe(search_vector.Place, word.places);
        for (places) |*place| place.weight = weight;
        word.places = places;
    }
    return ofVector(arena, .{ .words = words });
}

fn weightOf(name: Value) Error!Weight {
    if (name != .text or name.text.len == 0) return error.InvalidArgument;
    return Weight.of(name.text[0]) orelse {
        const text = "unrecognized weight: \"{s}\"";
        return reason.give(@as(Error, error.InvalidArgument), "22023", text, .{name.text[0..1]});
    };
}

fn checkTexts(texts: []const Value) Error!void {
    for (texts) |text| if (text != .text) return error.InvalidArgument;
}

fn hasText(texts: []const Value, wanted: []const u8) bool {
    return for (texts) |text| {
        if (std.mem.eql(u8, text.text, wanted)) break true;
    } else false;
}

/// `ts_delete(vector, word)`
fn withoutWord(arena: Allocator, values: []const Value) Error!Value {
    return withoutWords(arena, &.{ values[0], .{ .array = &.{values[1]} } });
}

/// `ts_delete(vector, words)`
fn withoutWords(arena: Allocator, values: []const Value) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    try checkTexts(values[1].array);
    var kept: std.ArrayList(Word) = .empty;
    for (vector.words) |word| {
        if (!hasText(values[1].array, word.text)) try kept.append(arena, word);
    }
    return ofVector(arena, .{ .words = kept.items });
}

/// `ts_filter(vector, weights)`: only the places with one of the weights.
fn withWeights(arena: Allocator, values: []const Value) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    var weights: search_query.Weights = .empty;
    for (values[1].array) |name| {
        if (name == .null_value) {
            const text = "weight array may not contain nulls";
            return reason.give(@as(Error, error.InvalidArgument), "22004", text, .{});
        }
        weights.insert(try weightOf(name));
    }
    var kept: std.ArrayList(Word) = .empty;
    for (vector.words) |word| {
        var places: std.ArrayList(search_vector.Place) = .empty;
        for (word.places) |place| {
            if (weights.contains(place.weight)) try places.append(arena, place);
        }
        if (places.items.len == 0) continue;
        try kept.append(arena, .{ .text = word.text, .places = places.items });
    }
    return ofVector(arena, .{ .words = kept.items });
}

fn ofArray(arena: Allocator, values: []const Value) Error!Value {
    try checkTexts(values[0].array);
    const words = try arena.alloc(Word, values[0].array.len);
    for (words, values[0].array) |*word, text| {
        if (text.text.len == 0) return error.InvalidArgument;
        if (text.text.len > search_vector.word_length_max) return error.ValueOutOfRange;
        word.* = .{ .text = text.text };
    }
    return ofVector(arena, try .of(arena, words));
}

fn toArray(arena: Allocator, values: []const Value) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    const texts = try arena.alloc(Value, vector.words.len);
    for (texts, vector.words) |*text, word| text.* = .{ .text = word.text };
    return .{ .array = texts };
}

// ── Queries ──

const Configured = fn (Allocator, Config, []const Value) Error!Value;

fn toQuery(comptime form: search_words.QueryForm) Configured {
    return struct {
        fn run(arena: Allocator, config: Config, values: []const Value) Error!Value {
            return ofQuery(arena, try search_words.queryOf(arena, config, form, values[0].text));
        }
    }.run;
}

fn ofQuery(arena: Allocator, query: Query) Error!Value {
    return .{ .tsquery = try query.toText(arena) };
}

fn countNodes(arena: Allocator, values: []const Value) Error!Value {
    const query: Query = try .parse(arena, values[0].tsquery);
    return .{ .integer = @intCast(query.size()) };
}

/// The part of a query that an index can answer. `T` if there is none.
fn indexedPart(arena: Allocator, values: []const Value) Error!Value {
    const query: Query = try .parse(arena, values[0].tsquery);
    const root = query.root orelse return .{ .text = "" };
    const part = try search_query.indexed(arena, root) orelse return .{ .text = "T" };
    return .{ .text = try (Query{ .root = part }).toText(arena) };
}

fn bothOf(arena: Allocator, values: []const Value) Error!Value {
    return joined(arena, values, .both);
}

fn noneOf(arena: Allocator, values: []const Value) Error!Value {
    const query: Query = try .parse(arena, values[0].tsquery);
    const root = query.root orelse return ofQuery(arena, query);
    return ofQuery(arena, .{ .root = .{ .not = &root } });
}

/// `tsquery_phrase(a, b)` and `a <-> b`: `b` behind `a`, or so many words behind it.
fn phraseOf(arena: Allocator, values: []const Value) Error!Value {
    const distance = if (values.len > 2) values[2].integer else 1;
    if (distance < 0 or distance > search_query.distance_max) return error.InvalidArgument;
    return joined(arena, values[0..2], .{ .distance = @intCast(distance) });
}

const Link = union(enum) { both, either, distance: u16 };

/// One query of two. If one of them is empty, it is the other one.
fn joined(arena: Allocator, values: []const Value, link: Link) Error!Value {
    const left: Query = try .parse(arena, values[0].tsquery);
    const right: Query = try .parse(arena, values[1].tsquery);
    const first = left.root orelse return ofQuery(arena, right);
    const second = right.root orelse return ofQuery(arena, left);
    const node: Node = switch (link) {
        .both => .{ .all = &.{ first, second } },
        .either => .{ .any = &.{ first, second } },
        .distance => |distance| .{ .phrase = .{
            .first = &first,
            .others = &.{.{ .distance = distance, .node = second }},
        } },
    };
    return ofQuery(arena, .{ .root = node });
}

// ── Search ──

/// `document @@ query`, or the other way round for a vector. A document that is a text has its
/// words, and a query that is one asks for all of them.
pub fn matches(gpa: Allocator, given_left: Value, given_right: Value) Error!bool {
    const left, const right = .{ given_left.plain(), given_right.plain() };
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    if (left == .tsquery and right == .tsvector) {
        const query: Query = try .parse(arena, left.tsquery);
        return query.matches(arena, try .parse(arena, right.tsvector));
    }
    const query: Query = switch (right) {
        .tsquery => |text| try .parse(arena, text),
        .text => |text| try search_words.queryOf(arena, .default, .plain, text),
        else => return error.TypeError,
    };
    const vector: Vector = switch (left) {
        .tsvector => |text| if (right == .tsquery)
            try .parse(arena, text)
        else
            return error.TypeError,
        .text => try vectorOf(arena, .default, left),
        else => return error.TypeError,
    };
    return query.matches(arena, vector);
}

/// `left || right` for two vectors or two queries. The caller owns the result.
pub fn join(gpa: Allocator, left: Value, right: Value) Error!Value {
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const result = try if (left == .tsquery)
        joined(arena.allocator(), &.{ left, right }, .either)
    else
        joinVectors(arena.allocator(), left.tsvector, right.tsvector);
    return result.dupe(gpa);
}

/// The words of the second document come behind those of the first one.
fn joinVectors(arena: Allocator, left: []const u8, right: []const u8) Error!Value {
    const first: Vector = try .parse(arena, left);
    const second: Vector = try .parse(arena, right);
    var last: usize = 0;
    for (first.words) |word| {
        if (word.places.len > 0) last = @max(last, word.places[word.places.len - 1].number);
    }
    const words = try std.mem.concat(arena, Word, &.{ first.words, second.words });
    for (words[first.words.len..]) |*word| {
        const places = try arena.dupe(search_vector.Place, word.places);
        for (places) |*place| {
            const weight = place.weight;
            place.* = .of(place.number + last);
            place.weight = weight;
        }
        word.places = places;
    }
    return ofVector(arena, try .of(arena, words));
}

// ── What a search found ──

const Rank = fn (
    Allocator,
    search_rank.Values,
    Vector,
    Query,
    search_rank.Norm,
) Allocator.Error!f32;

/// `ts_rank(vector, query, norm)`, or with a list of weights in front.
fn ranking(comptime rank: Rank) Function {
    const calls = struct {
        fn plain(arena: Allocator, values: []const Value) Error!Value {
            return rankOf(arena, rank, search_rank.values_default, values);
        }

        fn weighted(arena: Allocator, values: []const Value) Error!Value {
            return rankOf(arena, rank, try weightsOf(values[0].array), values[1..]);
        }

        const arguments = [_]Argument{ .search_vector, .search_query, .integer };
        const others = [_]Function{strict(&([_]Argument{.reals} ++ arguments), 3, weighted)};
    };
    var function = strict(&calls.arguments, 2, calls.plain);
    function.others = &calls.others;
    return function;
}

fn rankOf(
    arena: Allocator,
    comptime rank: Rank,
    weights: search_rank.Values,
    values: []const Value,
) Error!Value {
    const vector: Vector = try .parse(arena, values[0].tsvector);
    const query: Query = try .parse(arena, values[1].tsquery);
    const bits: u6 = if (values.len > 2) @truncate(@as(u64, @bitCast(values[2].integer))) else 0;
    const result = try rank(arena, weights, vector, query, @bitCast(bits));
    return .{ .real = cast.ofShortReal(result) };
}

/// The weights of D, C, B and A. One below 0 stands for the usual one.
fn weightsOf(array: []const Value) Error!search_rank.Values {
    var weights = search_rank.values_default;
    if (array.len < weights.len) return error.InvalidArgument;
    for (array) |value| if (value != .real) return error.InvalidArgument;
    for (&weights, array[0..weights.len]) |*weight, value| {
        if (value.real >= 0) weight.* = @floatCast(value.real);
        if (weight.* > 1) return error.InvalidArgument;
    }
    return weights;
}

fn headline(arena: Allocator, config: Config, values: []const Value) Error!Value {
    const query: Query = try .parse(arena, values[1].tsquery);
    const options: search_headline.Options = if (values.len > 2)
        try .parse(arena, values[2].text)
    else
        .{};
    const Marked = struct {
        arena: Allocator,
        config: Config,
        query: Query,
        options: search_headline.Options,

        fn of(self: *const @This(), text: []const u8) Error![]const u8 {
            return search_headline.headline(
                self.arena,
                self.config,
                text,
                self.query,
                self.options,
            );
        }

        /// The strings that are values, as in `listStrings`.
        fn node(self: *const @This(), from: json.Node) Error!json.Node {
            switch (from) {
                .null, .number, .boolean => return from,
                .string => |text| return .{ .string = try self.of(text) },
                .array => |items| {
                    const own = try self.arena.dupe(json.Node, items);
                    for (own) |*item| item.* = try self.node(item.*);
                    return .{ .array = own };
                },
                .object => |pairs| {
                    const own = try self.arena.dupe(json.Node.Pair, pairs);
                    for (own) |*pair| pair.value = try self.node(pair.value);
                    return .{ .object = own };
                },
            }
        }
    };
    const marked: Marked = .{
        .arena = arena,
        .config = config,
        .query = query,
        .options = options,
    };
    switch (values[0]) {
        .text => |text| return .{ .text = try marked.of(text) },
        .json => |text| {
            const node = try marked.node(try json.parse(arena, text));
            return .{ .json = try json.print(arena, node, .compact) };
        },
        .jsonb => |text| {
            const node = try marked.node(try json.parse(arena, text));
            return .{ .jsonb = try json.print(arena, node, .jsonb) };
        },
        else => return error.TypeError,
    }
}
