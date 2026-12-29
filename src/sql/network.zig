//! INET and CIDR: the address of a host or a network, for IPv4 and IPv6, and how many of its bits
//! are those of the network. A CIDR has no bits behind them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;

pub const Error = error{
    /// The text is no address.
    InvalidValue,
    /// A CIDR has bits behind those of the network.
    BitsBehindMask,
};

pub const Network = struct {
    /// Of IPv4, the first four bytes. The others are 0.
    address: [16]u8 = @splat(0),
    is_v6: bool,
    /// The bits of the network.
    prefix: u8,

    pub const bytes_max = 16;

    pub fn width(self: *const Network) u8 {
        return if (self.is_v6) 128 else 32;
    }

    pub fn bytes(self: *const Network) []const u8 {
        return self.address[0 .. self.width() / 8];
    }

    /// `10.0.0.1`, `10.0.0.1/8`, `::1` or `2001:db8::/32`.
    pub fn parseInet(text: []const u8) Error!Network {
        return parse(text, false);
    }

    /// As for an INET. The parts of an IPv4 address behind the network can be missing: `10.1`.
    pub fn parseCidr(text: []const u8) Error!Network {
        const network = try parse(text, true);
        return if (network.eql(network.masked())) network else error.BitsBehindMask;
    }

    fn parse(text: []const u8, is_cidr: bool) Error!Network {
        const slash = std.mem.findScalar(u8, text, '/') orelse text.len;
        const is_v6 = std.mem.findScalar(u8, text, ':') != null;
        const bits: ?u8 = if (slash == text.len)
            null
        else
            try parsePrefix(text[slash + 1 ..], if (is_v6) 128 else 32);
        const address = text[0..slash];
        if (is_v6) return .{
            .address = try parseV6(address),
            .is_v6 = true,
            .prefix = bits orelse 128,
        };
        var result: Network = .{ .is_v6 = false, .prefix = 0 };
        const count = try parseV4(address, &result.address);
        if (bits == null and !is_cidr and count < 4) return error.InvalidValue;
        if (bits != null and !is_cidr and bits.? / 8 > count) return error.InvalidValue;
        result.prefix = bits orelse if (is_cidr) classPrefix(result.address[0], count) else 32;
        return result;
    }

    fn parsePrefix(text: []const u8, max: u8) Error!u8 {
        if (text.len == 0 or text.len > 4) return error.InvalidValue;
        for (text) |digit| if (!std.ascii.isDigit(digit)) return error.InvalidValue;
        if (max == 128 and text.len > 1 and text[0] == '0') return error.InvalidValue;
        const number = std.fmt.parseInt(u16, text, 10) catch return error.InvalidValue;
        return if (number <= max) @intCast(number) else error.InvalidValue;
    }

    /// Returns how many of the four numbers there are.
    fn parseV4(text: []const u8, address: *[16]u8) Error!u8 {
        var parts = std.mem.splitScalar(u8, text, '.');
        var count: u8 = 0;
        while (parts.next()) |part| : (count += 1) {
            if (count == 4 or part.len == 0) return error.InvalidValue;
            for (part) |digit| if (!std.ascii.isDigit(digit)) return error.InvalidValue;
            address[count] = std.fmt.parseInt(u8, part, 10) catch return error.InvalidValue;
        }
        return count;
    }

    /// The bits of a network that does not say them, by the classes that networks had once.
    fn classPrefix(first: u8, parts_count: u8) u8 {
        const own: u8 = switch (first) {
            0...127 => 8,
            128...191 => 16,
            192...223 => 24,
            224...239 => 8,
            240...255 => 32,
        };
        const prefix = @max(own, parts_count * 8);
        return if (first == 224 and prefix == 8) 4 else prefix;
    }

    fn parseV6(text: []const u8) Error![16]u8 {
        var result: [16]u8 = @splat(0);
        const gap = std.mem.find(u8, text, "::") orelse {
            if (try parseWords(text, &result) != 16) return error.InvalidValue;
            return result;
        };
        const front = try parseWords(text[0..gap], &result);
        var back: [16]u8 = @splat(0);
        const back_length = try parseWords(text[gap + 2 ..], &back);
        if (front + back_length > 14) return error.InvalidValue;
        @memcpy(result[16 - back_length ..], back[0..back_length]);
        return result;
    }

    /// Reads numbers with colons between them, and at the end maybe an IPv4 address. Returns how
    /// many bytes they are.
    fn parseWords(text: []const u8, out: *[16]u8) Error!usize {
        if (text.len == 0) return 0;
        var length: usize = 0;
        var words = std.mem.splitScalar(u8, text, ':');
        while (words.next()) |word| {
            if (words.rest().len == 0 and words.index == null and
                std.mem.findScalar(u8, word, '.') != null)
            {
                if (length > 12) return error.InvalidValue;
                var address: [16]u8 = @splat(0);
                if (try parseV4(word, &address) != 4) return error.InvalidValue;
                @memcpy(out[length..][0..4], address[0..4]);
                return length + 4;
            }
            if (length == 16 or word.len == 0 or word.len > 4) return error.InvalidValue;
            for (word) |digit| if (!std.ascii.isHex(digit)) return error.InvalidValue;
            const number = std.fmt.parseInt(u16, word, 16) catch return error.InvalidValue;
            std.mem.writeInt(u16, out[length..][0..2], number, .big);
            length += 2;
        }
        return length;
    }

    /// The address alone.
    pub fn writeAddress(self: *const Network, writer: *Writer) Writer.Error!void {
        if (self.is_v6) return writeV6(writer, &self.address);
        return writer.print("{d}.{d}.{d}.{d}", .{
            self.address[0], self.address[1], self.address[2], self.address[3],
        });
    }

    pub fn write(self: *const Network, writer: *Writer) Writer.Error!void {
        try self.writeAddress(writer);
        try writer.print("/{d}", .{self.prefix});
    }

    /// As `write`, without the bits of the network if all are.
    pub fn writeInet(self: *const Network, writer: *Writer) Writer.Error!void {
        try self.writeAddress(writer);
        if (self.prefix < self.width()) try writer.print("/{d}", .{self.prefix});
    }

    fn wordsOf(address: *const [16]u8) [8]u16 {
        var words: [8]u16 = undefined;
        for (&words, 0..) |*word, i| word.* = std.mem.readInt(u16, address[i * 2 ..][0..2], .big);
        return words;
    }

    /// The zeros that two colons stand for: the longest row of them, the first one of several.
    const Gap = struct {
        start: usize,
        length: usize = 0,

        fn find(words: []const u16) Gap {
            var gap: Gap = .{ .start = words.len };
            var start: usize = 0;
            for (words, 0..) |word, i| {
                if (word != 0) start = i + 1 else if (i + 1 - start > gap.length) {
                    gap = .{ .start = start, .length = i + 1 - start };
                }
            }
            return gap;
        }

        /// Whether an IPv4 address is behind the zeros.
        fn hasV4(gap: Gap, words: []const u16) bool {
            if (gap.start != 0) return false;
            return switch (gap.length) {
                5 => words[5] == 0xffff,
                6 => true,
                7 => words[7] != 1,
                else => false,
            };
        }
    };

    fn writeV6(writer: *Writer, address: *const [16]u8) Writer.Error!void {
        const words = wordsOf(address);
        var gap: Gap = .find(&words);
        if (gap.length == 1) gap = .{ .start = words.len }; // One zero is written.
        const has_v4 = gap.hasV4(&words);
        var i: usize = 0;
        while (i < words.len) {
            if (i == gap.start) {
                try writer.writeAll("::");
                i += gap.length;
                continue;
            }
            if (i > 0 and i != gap.start + gap.length) try writer.writeByte(':');
            if (i == 6 and has_v4) {
                return writer.print("{d}.{d}.{d}.{d}", .{
                    address[12], address[13], address[14], address[15],
                });
            }
            try writer.print("{x}", .{words[i]});
            i += 1;
        }
    }

    /// The network without the numbers behind its bits: `10.1/16`, `2001:db8/32`.
    pub fn writeShort(self: *const Network, writer: *Writer) Writer.Error!void {
        const cut = self.masked();
        if (self.is_v6) {
            try cut.writeShortV6(writer);
        } else for (cut.address[0..@max(1, partsOf(self.prefix, 8))], 0..) |byte, i| {
            try writer.print("{s}{d}", .{ if (i > 0) "." else "", byte });
        }
        try writer.print("/{d}", .{self.prefix});
    }

    fn writeShortV6(self: *const Network, writer: *Writer) Writer.Error!void {
        if (self.prefix == 0) return writer.writeAll("::");
        const all = wordsOf(&self.address);
        const words = all[0..@max(2, partsOf(self.prefix, 16))];
        const gap: Gap = .find(words);
        const has_v4 = words.len > 6 and gap.length < words.len and gap.hasV4(words) and
            (gap.length != 7 or words[7] > 0xff);
        for (words, 0..) |word, i| {
            if (i >= gap.start and i < gap.start + gap.length) {
                if (i == gap.start) try writer.writeByte(':');
                if (i == words.len - 1) try writer.writeByte(':');
            } else if (has_v4 and i > 5) {
                const separator: u8 = if (i == 6) ':' else '.';
                try writer.print("{c}{d}", .{ separator, word >> 8 });
                const has_last = i == 6 or self.prefix > 120;
                if (has_last) try writer.print(".{d}", .{word & 0xff});
            } else {
                if (i > 0) try writer.writeByte(':');
                try writer.print("{x}", .{word});
            }
        }
    }

    /// How many parts of a size it takes to hold some bits.
    fn partsOf(bits: u8, size: u8) usize {
        return (@as(usize, bits) + size - 1) / size;
    }

    /// The network with no bits behind the mask.
    pub fn masked(self: *const Network) Network {
        var result = self.*;
        const mask = self.maskBytes();
        for (&result.address, mask) |*byte, own| byte.* &= own;
        return result;
    }

    /// The bits of the network are 1, those of the hosts 0.
    pub fn maskBytes(self: *const Network) [16]u8 {
        var result: [16]u8 = @splat(0);
        const whole = self.prefix / 8;
        @memset(result[0..whole], 0xff);
        const rest: u3 = @intCast(self.prefix % 8);
        if (rest > 0) result[whole] = ~(@as(u8, 0xff) >> rest);
        return result;
    }

    /// IPv4 comes before IPv6. Then the bits that both networks have decide, then the larger
    /// network, and at last all bits.
    pub fn order(a: Network, b: Network) Order {
        if (a.is_v6 != b.is_v6) return if (b.is_v6) .lt else .gt;
        var a_key: [key_length]u8 = undefined;
        var b_key: [key_length]u8 = undefined;
        a.writeKey(&a_key);
        b.writeKey(&b_key);
        return std.mem.order(u8, &a_key, &b_key);
    }

    pub const key_length = 1 + 16 + 1 + 16;

    /// Bytes in the order of the values. The host bits of a larger network are 0 in it, so it comes
    /// before those in it.
    pub fn writeKey(self: *const Network, key: *[key_length]u8) void {
        key[0] = @intFromBool(self.is_v6);
        key[1..17].* = self.masked().address;
        key[17] = self.prefix;
        key[18..34].* = self.address;
    }

    pub fn eql(a: Network, b: Network) bool {
        return a.is_v6 == b.is_v6 and a.prefix == b.prefix and
            std.mem.eql(u8, &a.address, &b.address);
    }

    /// Whether all addresses of `inner` are in `outer`.
    pub fn contains(outer: Network, inner: Network) bool {
        if (outer.is_v6 != inner.is_v6 or outer.prefix > inner.prefix) return false;
        var cut = inner;
        cut.prefix = outer.prefix;
        return std.mem.eql(u8, &outer.masked().address, &cut.masked().address);
    }

    /// The smallest network that both are in.
    pub fn merged(a: Network, b: Network) Network {
        var result = a;
        result.prefix = @min(a.prefix, b.prefix);
        while (!result.contains(b)) result.prefix -= 1;
        return result.masked();
    }

    /// The address as a number.
    pub fn toInt(self: *const Network) u128 {
        const number = std.mem.readInt(u128, &self.address, .big);
        return if (self.is_v6) number else number >> 96;
    }

    /// The same network with another address, or null if there is none with this number.
    pub fn withInt(self: *const Network, number: u128) ?Network {
        if (!self.is_v6 and number > std.math.maxInt(u32)) return null;
        var result = self.*;
        std.mem.writeInt(u128, &result.address, if (self.is_v6) number else number << 96, .big);
        return result;
    }

    /// The bytes in a file.
    pub const stored_length = 1 + 1 + 16;

    pub fn store(self: *const Network, out: *[stored_length]u8) void {
        out[0] = @intFromBool(self.is_v6);
        out[1] = self.prefix;
        out[2..].* = self.address;
    }

    /// Null if the bytes are none that `store` has written.
    pub fn load(stored: *const [stored_length]u8) ?Network {
        if (stored[0] > 1) return null;
        const result: Network = .{
            .is_v6 = stored[0] == 1,
            .prefix = stored[1],
            .address = stored[2..].*,
        };
        return if (result.prefix <= result.width()) result else null;
    }
};

/// Whether the text has the bits of the network. An address without them has all.
pub const ShowsPrefix = enum { always, if_needed };

pub fn format(gpa: Allocator, network: Network, shows: ShowsPrefix) Allocator.Error![]u8 {
    var buffer: [64]u8 = undefined;
    var writer: Writer = .fixed(&buffer);
    const result = if (shows == .always) network.write(&writer) else network.writeInet(&writer);
    result catch unreachable; // SAFETY: the longest one has 49 characters.
    return gpa.dupe(u8, writer.buffered());
}

// ── Tests ──

const testing = std.testing;

fn expectText(expected: ?[]const u8, text: []const u8, is_cidr: bool) !void {
    errdefer std.log.err("{s}", .{text});
    const network = (if (is_cidr)
        Network.parseCidr(text)
    else
        Network.parseInet(text)) catch return testing.expectEqual(null, expected);
    const written = try format(testing.allocator, network, if (is_cidr) .always else .if_needed);
    defer testing.allocator.free(written);
    try testing.expectEqualStrings(expected orelse "an error", written);
}

test "addresses as text" {
    for ([_]struct { []const u8, ?[]const u8 }{
        .{ "10.0.0.1", "10.0.0.1" },
        .{ "10.0.0.1/32", "10.0.0.1" },
        .{ "10.0.0.1/8", "10.0.0.1/8" },
        .{ "10.1/16", "10.1.0.0/16" },
        .{ "10.1", null },
        .{ "10/16", null },
        .{ "10.0.0.256", null },
        .{ "10.0.0.1/33", null },
        .{ "10.0.0.1/", null },
        .{ "10.0.0.1.2", null },
        .{ "", null },
        .{ "::", "::" },
        .{ "::1", "::1" },
        .{ "1::", "1::" },
        .{ "2001:DB8::8:800:200C:417A/64", "2001:db8::8:800:200c:417a/64" },
        .{ "1:0:0:2:0:0:0:3", "1:0:0:2::3" },
        .{ "1:0:2:3:4:5:6:7", "1:0:2:3:4:5:6:7" },
        .{ "::ffff:1.2.3.4", "::ffff:1.2.3.4" },
        .{ "::1.2.3.4/120", "::1.2.3.4/120" },
        .{ "1:2:3:4:5:6:1.2.3.4", "1:2:3:4:5:6:102:304" },
        .{ "1:2:3", null },
        .{ "1::2::3", null },
        .{ ":1:2:3:4:5:6:7", null },
        .{ "1:2:3:4:5:6:7:8:9", null },
        .{ "12345::", null },
        .{ "::1/129", null },
        .{ "::1.2.3", null },
    }) |case| try expectText(case[1], case[0], false);
    for ([_]struct { []const u8, ?[]const u8 }{
        .{ "10", "10.0.0.0/8" },
        .{ "172.16", "172.16.0.0/16" },
        .{ "192.168.1", "192.168.1.0/24" },
        .{ "224", "224.0.0.0/4" },
        .{ "10.1.2.3", "10.1.2.3/32" },
        .{ "10/16", "10.0.0.0/16" },
        .{ "10.1.2.3/8", null },
        .{ "2001:db8::/32", "2001:db8::/32" },
        .{ "2001:db8::1/32", null },
        .{ "::1", "::1/128" },
    }) |case| try expectText(case[1], case[0], true);
}

test "the order of addresses, and which are in which" {
    const texts = [_][]const u8{
        "0.0.0.0/0", "10.0.0.0/7",    "10.0.0.0/8",  "10.1.2.3/8", "10.0.0.0/16",
        "10.0.0.0",  "10.0.0.1",      "10.255.0.0",  "11.0.0.0/8", "192.168.0.0/16",
        "::/0",      "2001:db8::/32", "2001:db8::1", "ffff::",
    };
    for (texts, 0..) |left, i| for (texts, 0..) |right, j| {
        const a: Network = try .parseInet(left);
        const b: Network = try .parseInet(right);
        try testing.expectEqual(std.math.order(i, j), a.order(b));
        try testing.expectEqual(i == j, a.eql(b));
        var stored: [Network.stored_length]u8 = undefined;
        a.store(&stored);
        try testing.expect(a.eql(Network.load(&stored).?));
    };
    const outer: Network = try .parseInet("10.1.2.3/8");
    try testing.expect(outer.contains(try .parseInet("10.200.0.0/16")));
    try testing.expect(outer.contains(outer));
    try testing.expect(!outer.contains(try .parseInet("10.0.0.0/7")));
    try testing.expect(!outer.contains(try .parseInet("::1")));
}
