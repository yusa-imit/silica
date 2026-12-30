//! `random()`, `random_normal()` and `setseed()`. After the same seed, a session gets the same
//! numbers as one of PostgreSQL. `array_shuffle` and `array_sample` do not follow the seed.
//!
//! Reference: pg_prng.c and float.c of PostgreSQL 16.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Error = @import("function.zig").Error;
const interrupt = @import("interrupt.zig");
const reason = @import("reason.zig");
const Value = executor.Value;

/// xoroshiro128**
pub const Generator = struct {
    state: [2]u64,

    pub fn ofBits(seed: u64) Generator {
        var splitter: std.Random.SplitMix64 = .init(seed);
        const first = splitter.next();
        return .{ .state = .{ first, splitter.next() } };
    }

    /// `seed` is one from -1 to 1.
    fn ofSeed(seed: f64) Generator {
        assert(@abs(seed) <= 1);
        const mantissa_max: f64 = @floatFromInt((@as(u64, 1) << 52) - 1);
        const bits: i64 = @intFromFloat(mantissa_max * seed);
        return .ofBits(@bitCast(bits));
    }

    fn next(self: *Generator) u64 {
        const first, const second = self.state;
        const mixed = second ^ first;
        self.state = .{
            std.math.rotl(u64, first, 24) ^ mixed ^ (mixed << 16),
            std.math.rotl(u64, mixed, 37),
        };
        return std.math.rotl(u64, first *% 5, 7) *% 9;
    }

    /// A number from 0 to 1, but not 1 itself.
    fn real(self: *Generator) f64 {
        return @as(f64, @floatFromInt(self.next() >> 12)) * 0x1p-52;
    }

    /// Box-Muller.
    fn normal(self: *Generator) f64 {
        const first = 1 - self.real();
        const second = 1 - self.real();
        return @sqrt(-2 * @log(first)) * @sin(2 * std.math.pi * second);
    }
};

fn generatorOf(db: *Database) *Generator {
    if (db.random == null) {
        const source: std.Random.IoSource = .{ .io = db.io };
        db.random = .ofBits(source.interface().int(u64));
    }
    return &db.random.?;
}

pub fn random(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    return .{ .real = generatorOf(db).real() };
}

/// `random_normal(mean, stddev)`
pub fn randomNormal(db: *Database, _: Allocator, values: []const Value) EvalError!Value {
    const mean = if (values.len > 0) values[0].real else 0;
    const deviation = if (values.len > 1) values[1].real else 1;
    return .{ .real = mean + deviation * generatorOf(db).normal() };
}

pub fn setSeed(db: *Database, _: Allocator, values: []const Value) EvalError!Value {
    const seed = values[0].real;
    if (!(@abs(seed) <= 1)) {
        const text = "setseed parameter {d} is out of allowed range [-1,1]";
        return reason.give(error.InvalidArgument, "22023", text, .{seed});
    }
    db.random = .ofSeed(seed);
    return .{ .text = "" }; // What PostgreSQL gives as a `void`.
}

/// `array_shuffle(array)`
pub fn shuffle(gpa: Allocator, values: []const Value) Error!Value {
    return shuffled(gpa, values[0].array, values[0].array.len);
}

/// `array_sample(array, count)`
pub fn sample(gpa: Allocator, values: []const Value) Error!Value {
    const array = values[0].array;
    const count = values[1].integer;
    if (count < 0 or count > array.len) {
        const text = "sample size must be between 0 and {d}";
        return reason.give(error.InvalidArgument, "22023", text, .{array.len});
    }
    return shuffled(gpa, array, @intCast(count));
}

/// Some elements of an array in any order.
fn shuffled(gpa: Allocator, array: []const Value, count: usize) Error!Value {
    // A function of this kind does not know the session whose statement this thread runs.
    const db = interrupt.current() orelse return error.InvalidArgument;
    const source: std.Random.IoSource = .{ .io = db.io };
    const elements = try gpa.dupe(Value, array);
    defer gpa.free(elements);
    source.interface().shuffle(Value, elements);
    return (Value{ .array = elements[0..count] }).dupe(gpa);
}

const testing = std.testing;

test "the numbers behind a seed are those of PostgreSQL" {
    var generator: Generator = .ofSeed(0.5);
    // SELECT setseed(0.5); SELECT random();
    for ([_]f64{ 0.9851677175347999, 0.825301858027981, 0.12974610012450416 }) |expected| {
        try testing.expectEqual(expected, generator.real());
    }
}
