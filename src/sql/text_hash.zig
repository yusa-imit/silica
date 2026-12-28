//! The hash of a text that PostgreSQL has as `hashtext` and `hashtextextended`. It is `lookup3` of
//! Bob Jenkins, which he gave to the public domain.

const std = @import("std");

/// The lower half is the hash of 32 bits if the seed is 0.
pub fn hash(text: []const u8, seed: u64) u64 {
    const start = 0x9e3779b9 +% @as(u32, @truncate(text.len)) +% 3923095;
    var state: State = .{ .a = start, .b = start, .c = start };
    if (seed != 0) {
        state.a +%= @truncate(seed >> 32);
        state.b +%= @truncate(seed);
        state.mix();
    }
    var rest = text;
    while (rest.len >= 12) : (rest = rest[12..]) {
        state.a +%= std.mem.readInt(u32, rest[0..4], .little);
        state.b +%= std.mem.readInt(u32, rest[4..8], .little);
        state.c +%= std.mem.readInt(u32, rest[8..12], .little);
        state.mix();
    }
    // The lowest byte of `c` is left out, as if the length were there.
    var last: [13]u8 = @splat(0);
    const head = @min(rest.len, 8);
    @memcpy(last[0..head], rest[0..head]);
    @memcpy(last[9..][0 .. rest.len - head], rest[head..]);
    state.a +%= std.mem.readInt(u32, last[0..4], .little);
    state.b +%= std.mem.readInt(u32, last[4..8], .little);
    state.c +%= std.mem.readInt(u32, last[8..12], .little);
    state.finish();
    return @as(u64, state.b) << 32 | state.c;
}

const State = struct {
    a: u32,
    b: u32,
    c: u32,

    fn mix(self: *State) void {
        const x, const y, const z = .{ &self.a, &self.b, &self.c };
        step(x, y, z, 4);
        step(y, z, x, 6);
        step(z, x, y, 8);
        step(x, y, z, 16);
        step(y, z, x, 19);
        step(z, x, y, 4);
    }

    fn step(x: *u32, y: *u32, z: *u32, distance: u5) void {
        x.* -%= z.*;
        x.* ^= std.math.rotl(u32, z.*, distance);
        z.* +%= y.*;
    }

    fn finish(self: *State) void {
        const x, const y, const z = .{ &self.a, &self.b, &self.c };
        end(z, y, 14);
        end(x, z, 11);
        end(y, x, 25);
        end(z, y, 16);
        end(x, z, 4);
        end(y, x, 14);
        end(z, y, 24);
    }

    fn end(x: *u32, y: *const u32, distance: u5) void {
        x.* ^= y.*;
        x.* -%= std.math.rotl(u32, y.*, distance);
    }
};

test "the hashes are those of PostgreSQL" {
    for ([_]struct { []const u8, i32, i64, i64 }{
        .{ "", -1477818771, -6939563903564495251, -1884138743108186319 },
        .{ "a", 1075015857, 3591986179850072241, 1001817444981943461 },
        .{ "ab", 1718550461, 2833316173711343549, 4315914138090516446 },
        .{ "abc", -785388649, -6747756470228489321, 9043376112488204555 },
        .{ "abcd", -393934804, -1038429303365892052, 6776160967468881478 },
        .{ "abcde", -445659580, 3076356108696143428, 2239637730869434218 },
        .{ "abcdefg", 501636814, -6158032784613548338, -9204117977422103196 },
        .{ "abcdefgh", -1960928205, -8882191227074733005, 8109945553963719208 },
        .{ "abcdefghi", -92131489, -3278210106038014113, 8736087992694231559 },
        .{ "abcdefghij", 1948051852, -3183301415634409076, -4619664286583970338 },
        .{ "abcdefghijk", -1483803693, 3112909444737856467, -1667165655800126120 },
        .{ "abcdefghijkl", -1586087212, -7556637188122330412, 5127426427500391550 },
        .{ "abcdefghijklm", 405849808, 8871624171452417744, 8360777247366763634 },
        .{ "한글 migration lock name", 56758598, 6282234490523881798, -8479861057049905977 },
    }) |case| {
        const text, const short, const long, const seeded = case;
        const low: u32 = @truncate(hash(text, 0));
        try std.testing.expectEqual(short, @as(i32, @bitCast(low)));
        try std.testing.expectEqual(long, @as(i64, @bitCast(hash(text, 0))));
        const other: i64 = @bitCast(hash(text, @bitCast(@as(i64, -12345678901))));
        try std.testing.expectEqual(seeded, other);
    }
}
