//! The functions and operators of the extension `pg_trgm`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const schema = @import("schema.zig");
const trigram = @import("trigram.zig");

// ── Functions ────────────────────────

pub fn show(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const trigrams = try trigram.setOf(arena, values[0].text);
    const texts = try arena.alloc(Value, trigrams.len);
    for (texts, trigrams) |*text, own| text.* = .{ .text = try trigram.textOf(arena, own) };
    return .{ .array = texts };
}

pub const Measure = enum {
    similarity,
    word_similarity,
    strict_word_similarity,

    fn of(self: Measure, arena: Allocator, a: []const u8, b: []const u8) Allocator.Error!f32 {
        return switch (self) {
            .similarity => trigram.similarity(arena, a, b),
            .word_similarity => trigram.wordSimilarity(arena, a, b, .any),
            .strict_word_similarity => trigram.wordSimilarity(arena, a, b, .whole_words),
        };
    }

    /// The setting that says how similar texts are that an operator finds.
    fn setting(self: Measure) []const u8 {
        return switch (self) {
            .similarity => "pg_trgm.similarity_threshold",
            .word_similarity => "pg_trgm.word_similarity_threshold",
            .strict_word_similarity => "pg_trgm.strict_word_similarity_threshold",
        };
    }
};

/// Which argument has the words that are looked for in the other one.
pub const Words = enum { left, right };

fn measured(
    comptime measure: Measure,
    comptime words: Words,
    arena: Allocator,
    values: []const Value,
) EvalError!f32 {
    const left, const right = .{ values[0].text, values[1].text };
    return switch (words) {
        .left => measure.of(arena, left, right),
        .right => measure.of(arena, right, left),
    };
}

pub fn similarity(comptime measure: Measure) *const fn (
    *Database,
    Allocator,
    []const Value,
) EvalError!Value {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            return .{ .real = cast.ofShortReal(try measured(measure, .left, arena, values)) };
        }
    }.run;
}

pub fn distance(comptime measure: Measure, comptime words: Words) *const fn (
    *Database,
    Allocator,
    []const Value,
) EvalError!Value {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            const near = try measured(measure, words, arena, values);
            return .{ .real = cast.ofShortReal(1 - near) };
        }
    }.run;
}

pub fn isSimilar(comptime measure: Measure, comptime words: Words) *const fn (
    *Database,
    Allocator,
    []const Value,
) EvalError!Value {
    return struct {
        fn run(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            const limit: f32 = @floatCast(db.config.real(measure.setting()));
            return .{ .boolean = try measured(measure, words, arena, values) >= limit };
        }
    }.run;
}

pub fn setLimit(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const text = try std.fmt.allocPrint(arena, "{d}", .{@as(f32, @floatCast(values[0].real))});
    db.setSetting(Measure.similarity.setting(), text, false) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidParameterValue;
    return showLimit(db, arena, &.{});
}

pub fn showLimit(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    const limit: f32 = @floatCast(db.config.real(Measure.similarity.setting()));
    return .{ .real = cast.ofShortReal(limit) };
}

// ── Operators ────────────────────────

/// How a statement writes them, and the functions. A sign that begins with another one comes before
/// that. `%` and `<->` have other meanings beside other types.
pub const signs = [_]struct { []const u8, []const u8 }{
    .{ "<<<->", "strict_word_similarity_dist_op" },
    .{ "<<->", "word_similarity_dist_op" },
    .{ "<<%", "strict_word_similarity_op" },
    .{ "<->>>", "strict_word_similarity_dist_commutator_op" },
    .{ "<->>", "word_similarity_dist_commutator_op" },
    .{ "<%", "word_similarity_op" },
    .{ "%>>", "strict_word_similarity_commutator_op" },
    .{ "%>", "word_similarity_commutator_op" },
    .{ "<->", "similarity_dist" },
    .{ "%", "similarity_op" },
};

/// The sign that a text begins with, if it has no other meaning.
pub fn signAt(text: []const u8) ?[]const u8 {
    if (text.len < 2 or (text[1] != '%' and text[1] != '<' and text[1] != '-' and text[1] != '>')) {
        return null;
    }
    return for (signs[0 .. signs.len - 2]) |sign| {
        if (std.mem.startsWith(u8, text, sign[0])) break sign[0];
    } else null;
}

pub fn functionOf(sign: []const u8) []const u8 {
    return for (&signs) |*own| {
        if (std.mem.eql(u8, own[0], sign)) break own[1];
    } else unreachable; // SAFETY: the tokenizer has it from the list.
}

/// The sign of an operator with this function, or null.
pub fn signOf(function: []const u8) ?[]const u8 {
    return for (&signs) |*own| {
        if (std.mem.eql(u8, own[1], function)) break own[0];
    } else null;
}

/// One that compares the similarity of two texts with a setting.
const Operator = struct {
    measure: Measure,
    /// Where a column stands whose index can help.
    column: enum { left, right, any },

    pub fn limitIn(self: Operator, db: *const Database) f32 {
        return @floatCast(db.config.real(self.measure.setting()));
    }
};

const operators = std.StaticStringMap(Operator).initComptime(.{
    .{ "similarity_op", Operator{ .measure = .similarity, .column = .any } },
    .{ "strict_word_similarity_commutator_op", Operator{
        .measure = .strict_word_similarity,
        .column = .left,
    } },
    .{ "strict_word_similarity_op", Operator{
        .measure = .strict_word_similarity,
        .column = .right,
    } },
    .{ "word_similarity_commutator_op", Operator{
        .measure = .word_similarity,
        .column = .left,
    } },
    .{ "word_similarity_op", Operator{ .measure = .word_similarity, .column = .right } },
});

/// The type of what an operator with this function gives.
pub fn resultOf(function: []const u8) cast.Target {
    if (operators.has(function)) return .{ .column_type = .boolean };
    return .{ .column_type = .real, .modifier = .{ .precision = 4 } };
}

/// The operator that a call is, if it is one of these.
pub fn operatorOf(call: *const @FieldType(ast.Expr, "function_call")) ?Operator {
    if (!call.is_operator or call.args.len != 2) return null;
    return operators.get(schema.split(call.name).own);
}
