//! The functions of the extension `pgcrypto`: digests, hashes of passwords, random bytes and AES.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const crypto = std.crypto;
const hash = crypto.hash;

const Block = crypto.core.aes.Block;
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const interrupt = @import("interrupt.zig");
const refuse = @import("system_function.zig").refuse;
const Value = @import("executor.zig").Value;

// ── Digests ──────────────────────────

const Hash = union(enum) {
    md5: hash.Md5,
    sha1: hash.Sha1,
    sha224: hash.sha2.Sha224,
    sha256: hash.sha2.Sha256,
    sha384: hash.sha2.Sha384,
    sha512: hash.sha2.Sha512,
    @"sha3-224": hash.sha3.Sha3_224,
    @"sha3-256": hash.sha3.Sha3_256,
    @"sha3-384": hash.sha3.Sha3_384,
    @"sha3-512": hash.sha3.Sha3_512,
    blake2b512: hash.blake2.Blake2b512,
    blake2s256: hash.blake2.Blake2s256,

    const Kind = std.meta.Tag(Hash);
    const length_max = 64;

    fn named(db: *Database, name: []const u8) EvalError!Kind {
        return for (std.enums.values(Kind)) |kind| {
            if (std.ascii.eqlIgnoreCase(@tagName(kind), name)) break kind;
        } else refuse(db, "22023", "Cannot use \"{s}\": No such hash algorithm", .{name});
    }
};

pub fn digest(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    var buffer: [Hash.length_max]u8 = undefined;
    const data = try bytesOf(arguments[0]);
    switch (try Hash.named(db, arguments[1].text)) {
        inline else => |kind| {
            const Own = @FieldType(Hash, @tagName(kind));
            const result = buffer[0..Own.digest_length];
            Own.hash(data, result, .{});
            return .{ .blob = try gpa.dupe(u8, result) };
        },
    }
}

pub fn hmac(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    var buffer: [Hash.length_max]u8 = undefined;
    const data, const key = .{ try bytesOf(arguments[0]), try bytesOf(arguments[1]) };
    switch (try Hash.named(db, arguments[2].text)) {
        inline else => |kind| {
            const Own = crypto.auth.hmac.Hmac(@FieldType(Hash, @tagName(kind)));
            const result = buffer[0..Own.mac_length];
            Own.create(result, data, key);
            return .{ .blob = try gpa.dupe(u8, result) };
        },
    }
}

fn bytesOf(value: Value) error{TypeError}![]const u8 {
    return switch (value) {
        .text, .blob => |bytes| bytes,
        else => error.TypeError,
    };
}

pub fn randomBytes(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    const count = arguments[0].integer;
    if (count < 1 or count > 1024) return refuse(db, "39000", "Length not in range", .{});
    const bytes = try gpa.alloc(u8, @intCast(count));
    db.io.random(bytes);
    return .{ .blob = bytes };
}

// ── Passwords ────────────────────────

/// `$2b$` and `$2y$` are the same as `$2a$`. PostgreSQL knows only the last one, but other programs
/// write the others.
const blowfish_prefixes = [_][]const u8{ "$2a$", "$2b$", "$2y$" };
const md5_prefix = "$1$";
const no_des = "passwords with DES are not supported, only those with bf and md5";

pub fn crypt(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    const password, const salt = .{ arguments[0].text, arguments[1].text };
    if (std.mem.startsWith(u8, salt, md5_prefix)) return md5Crypt(gpa, password, salt);
    for (blowfish_prefixes) |prefix| {
        if (!std.mem.startsWith(u8, salt, prefix)) continue;
        const setting = Blowfish.read(salt) orelse break;
        return .{ .text = try gpa.dupe(u8, &try setting.hash(password)) };
    } else if (salt.len >= 2) return refuse(db, "0A000", no_des, .{});
    return refuse(db, "22023", "invalid salt", .{});
}

pub fn genSalt(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    const kind = arguments[0].text;
    const rounds = if (arguments.len > 1) arguments[1].integer else 0;
    const wrong_rounds = "gen_salt: Incorrect number of rounds";
    if (std.ascii.eqlIgnoreCase(kind, "bf")) {
        const log = if (rounds == 0) 6 else rounds;
        if (log < 4 or log > 31) return refuse(db, "22023", wrong_rounds, .{});
        var setting: Blowfish = .{
            .prefix = "$2a$".*,
            .rounds_log = @intCast(log),
            .salt = undefined,
        };
        db.io.random(&setting.salt);
        return .{ .text = try gpa.dupe(u8, &setting.text()) };
    }
    if (std.ascii.eqlIgnoreCase(kind, "md5")) {
        if (rounds != 0 and rounds != 1000) return refuse(db, "22023", wrong_rounds, .{});
        var salt: [md5_prefix.len + 8]u8 = (md5_prefix ++ "........").*;
        db.io.random(salt[md5_prefix.len..]);
        for (salt[md5_prefix.len..]) |*byte| byte.* = unix_letters[byte.* % 64];
        return .{ .text = try gpa.dupe(u8, &salt) };
    }
    const is_des = std.ascii.eqlIgnoreCase(kind, "des") or std.ascii.eqlIgnoreCase(kind, "xdes");
    if (is_des) return refuse(db, "0A000", no_des, .{});
    return refuse(db, "22023", "gen_salt: Unknown salt algorithm", .{});
}

/// What comes before the hash in a password with bcrypt: `$2a$06$` and 22 letters.
const Blowfish = struct {
    prefix: [4]u8,
    rounds_log: u5,
    salt: [crypto.pwhash.bcrypt.salt_length]u8,

    const letters = "./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    const salt_letters = lettersFor(crypto.pwhash.bcrypt.salt_length);
    const text_length = 7 + salt_letters;
    const hash_bytes = 23;

    fn lettersFor(bytes: usize) usize {
        return (8 * bytes + 5) / 6;
    }

    /// Reads the beginning of a hash too. Null if it is none.
    fn read(given: []const u8) ?Blowfish {
        if (given.len < text_length or given[6] != '$') return null;
        const log = std.fmt.parseInt(u8, given[4..6], 10) catch return null;
        if (log < 4 or log > 31 or !std.ascii.isDigit(given[4])) return null;
        var self: Blowfish = .{
            .prefix = given[0..4].*,
            .rounds_log = @intCast(log),
            .salt = undefined,
        };
        var bits: u32 = 0;
        var count: u5 = 0;
        var length: usize = 0;
        for (given[7..text_length]) |letter| {
            const number = std.mem.findScalar(u8, letters, letter) orelse return null;
            bits = bits << 6 | @as(u32, @intCast(number));
            count += 6;
            if (count < 8 or length == self.salt.len) continue;
            count -= 8;
            self.salt[length] = @truncate(bits >> count);
            length += 1;
        }
        assert(length == self.salt.len);
        return self;
    }

    fn text(self: *const Blowfish) [text_length]u8 {
        var buffer: [text_length]u8 = undefined;
        @memcpy(buffer[0..4], &self.prefix);
        const log: u8 = self.rounds_log;
        buffer[4..7].* = .{ '0' + log / 10, '0' + log % 10, '$' };
        writeLetters(buffer[7..], &self.salt);
        return buffer;
    }

    fn writeLetters(out: []u8, bytes: []const u8) void {
        assert(out.len == lettersFor(bytes.len));
        for (out, 0..) |*letter, i| {
            const first = 6 * i / 8;
            const next: u16 = if (first + 1 < bytes.len) bytes[first + 1] else 0;
            const pair = @as(u16, bytes[first]) << 8 | next;
            const shift: u4 = @intCast(10 - 6 * i % 8);
            letter.* = letters[pair >> shift & 63];
        }
    }

    /// `bcrypt` of the standard library cannot stop, and with 31 it takes some days.
    fn hash(
        self: *const Blowfish,
        password: []const u8,
    ) EvalError![text_length + lettersFor(hash_bytes)]u8 {
        var key: [73]u8 = undefined;
        const length = @min(password.len, key.len - 1);
        @memcpy(key[0..length], password[0..length]);
        key[length] = 0;
        var state: State = .{};
        const zeros: [16]u8 = @splat(0);
        state.mix(key[0 .. length + 1], &self.salt);
        for (0..@as(u32, 1) << self.rounds_log) |_| {
            try interrupt.goOn();
            state.mix(key[0 .. length + 1], &zeros);
            state.mix(&self.salt, &zeros);
        }
        var words: [6]u32 = undefined;
        for (&words, 0..) |*word, i| {
            word.* = std.mem.readInt(u32, "OrpheanBeholderScryDoubt"[4 * i ..][0..4], .big);
        }
        for (0..64) |_| {
            for (0..3) |i| words[2 * i ..][0..2].* = state.encrypted(words[2 * i ..][0..2].*);
        }
        var bytes: [24]u8 = undefined;
        for (words, 0..) |word, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], word, .big);

        var result: [text_length + lettersFor(hash_bytes)]u8 = undefined;
        result[0..text_length].* = self.text();
        writeLetters(result[text_length..], bytes[0..hash_bytes]);
        return result;
    }
};

/// The tables of the cipher Blowfish.
const State = struct {
    /// They begin with the digits of pi.
    tables: crypto.pwhash.bcrypt.State = .{},

    /// Puts a key into the tables. `salt` goes into the blocks that become the new tables.
    fn mix(self: *State, key: []const u8, salt: *const [16]u8) void {
        var place: usize = 0;
        for (&self.tables.subkeys) |*subkey| for (0..4) |i| {
            subkey.* ^= @as(u32, key[place]) << @intCast(24 - 8 * i);
            place = (place + 1) % key.len;
        };
        var block: [2]u32 = @splat(0);
        var turn: usize = 0;
        self.replace(&self.tables.subkeys, salt, &block, &turn);
        for (&self.tables.sboxes) |*box| self.replace(box, salt, &block, &turn);
    }

    fn replace(
        self: *const State,
        words: []u32,
        salt: *const [16]u8,
        block: *[2]u32,
        turn: *usize,
    ) void {
        assert(words.len % 2 == 0);
        var i: usize = 0;
        while (i < words.len) : (i += 2) {
            for (block, 0..) |*half, side| {
                half.* ^= std.mem.readInt(u32, salt[8 * turn.* + 4 * side ..][0..4], .big);
            }
            turn.* = 1 - turn.*;
            block.* = self.encrypted(block.*);
            words[i..][0..2].* = block.*;
        }
    }

    fn encrypted(self: *const State, block: [2]u32) [2]u32 {
        const subkeys, const boxes = .{ &self.tables.subkeys, &self.tables.sboxes };
        var left, var right = block;
        for (subkeys[0..16]) |subkey| {
            left ^= subkey;
            const bytes: [4]u8 = @bitCast(std.mem.nativeToBig(u32, left));
            const sum = boxes[0][bytes[0]] +% boxes[1][bytes[1]];
            right ^= (sum ^ boxes[2][bytes[2]]) +% boxes[3][bytes[3]];
            std.mem.swap(u32, &left, &right);
        }
        return .{ right ^ subkeys[17], left ^ subkeys[16] };
    }
};

const unix_letters = "./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The hash of the password files of Unix that begins with `$1$`.
fn md5Crypt(gpa: Allocator, password: []const u8, setting: []const u8) Allocator.Error!Value {
    const rest = setting[md5_prefix.len..];
    const end = std.mem.findScalar(u8, rest, '$') orelse rest.len;
    const salt = rest[0..@min(8, end)];

    var inner: [16]u8 = undefined;
    var md5: hash.Md5 = .init(.{});
    for ([_][]const u8{ password, salt, password }) |part| md5.update(part);
    md5.final(&inner);

    md5 = .init(.{});
    for ([_][]const u8{ password, md5_prefix, salt }) |part| md5.update(part);
    var left = password.len;
    while (left > 0) {
        const count = @min(left, inner.len);
        md5.update(inner[0..count]);
        left -= count;
    }
    var bits = password.len;
    while (bits > 0) : (bits >>= 1) md5.update(if (bits & 1 == 1) "\x00" else password[0..1]);
    md5.final(&inner);

    for (0..1000) |round| {
        md5 = .init(.{});
        md5.update(if (round % 2 == 1) password else &inner);
        if (round % 3 != 0) md5.update(salt);
        if (round % 7 != 0) md5.update(password);
        md5.update(if (round % 2 == 1) &inner else password);
        md5.final(&inner);
    }

    var letters: [22]u8 = undefined;
    for (0..5) |i| {
        const third = if (i == 4) 5 else 12 + i;
        writeUnixLetters(letters[4 * i ..][0..4], .{ inner[i], inner[6 + i], inner[third] });
    }
    writeUnixLetters(letters[20..], .{ 0, 0, inner[11] });
    return .{ .text = try std.mem.concat(gpa, u8, &.{ md5_prefix, salt, "$", &letters }) };
}

fn writeUnixLetters(out: []u8, bytes: [3]u8) void {
    var bits: u24 = @bitCast([3]u8{ bytes[2], bytes[1], bytes[0] });
    for (out) |*letter| {
        letter.* = unix_letters[bits & 63];
        bits >>= 6;
    }
}

// ── AES ──────────────────────

const Direction = enum { encrypt, decrypt };

pub const encrypt = cipherFunction(.encrypt, false);
pub const decrypt = cipherFunction(.decrypt, false);
pub const encryptWithStart = cipherFunction(.encrypt, true);
pub const decryptWithStart = cipherFunction(.decrypt, true);

fn cipherFunction(
    comptime direction: Direction,
    comptime has_start: bool,
) fn (*Database, Allocator, []const Value) EvalError!Value {
    return struct {
        fn call(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
            const cipher = try Cipher.named(db, arguments[arguments.len - 1].text);
            const aes: Aes = .init(arguments[1].blob);
            var start: [16]u8 = @splat(0);
            if (has_start) {
                const given = arguments[2].blob;
                const length = @min(given.len, start.len);
                @memcpy(start[0..length], given[0..length]);
            }
            const data = arguments[0].blob;
            const result = try switch (direction) {
                .encrypt => cipher.encrypt(gpa, &aes, start, data),
                .decrypt => cipher.decrypt(gpa, &aes, start, data),
            } orelse {
                const text = if (direction == .encrypt)
                    "encrypt error: Encryption failed"
                else
                    "decrypt error: Decryption failed";
                return refuse(db, "39000", text, .{});
            };
            return .{ .blob = result };
        }
    }.call;
}

/// `aes`, `aes-cbc/pad:pkcs` and the like.
const Cipher = struct {
    /// Each block goes into the next one. If not, equal blocks stay equal.
    is_chained: bool = true,
    /// The last block says how many of its bytes are none of the data.
    is_padded: bool = true,

    fn named(db: *Database, name: []const u8) EvalError!Cipher {
        var self: Cipher = .{};
        var parts = std.mem.splitScalar(u8, name, '/');
        const algorithm = parts.first();
        const own, const mode = std.mem.cutScalar(u8, algorithm, '-') orelse
            .{ algorithm, "cbc" };
        const is_aes = std.ascii.eqlIgnoreCase(own, "aes") or
            std.ascii.eqlIgnoreCase(own, "rijndael");
        self.is_chained = std.ascii.eqlIgnoreCase(mode, "cbc");
        const is_known = self.is_chained or std.ascii.eqlIgnoreCase(mode, "ecb");
        const no_cipher = "Cannot use \"{s}\": No such cipher algorithm";
        if (!is_aes or !is_known) return refuse(db, "22023", no_cipher, .{name});
        while (parts.next()) |part| {
            const key, const value = std.mem.cutScalar(u8, part, ':') orelse .{ part, "" };
            if (!std.ascii.eqlIgnoreCase(key, "pad")) {
                return refuse(db, "22023", "Cannot use \"{s}\": Badly formatted type", .{name});
            }
            self.is_padded = std.ascii.eqlIgnoreCase(value, "pkcs");
            if (self.is_padded or std.ascii.eqlIgnoreCase(value, "none")) continue;
            return refuse(db, "22023", no_cipher, .{name});
        }
        return self;
    }

    /// Null if the data has no whole number of blocks and there is no padding.
    fn encrypt(
        self: Cipher,
        gpa: Allocator,
        aes: *const Aes,
        start: [16]u8,
        data: []const u8,
    ) Allocator.Error!?[]u8 {
        const padding: usize = if (self.is_padded) 16 - data.len % 16 else 0;
        if ((data.len + padding) % 16 != 0) return null;
        const result = try gpa.alloc(u8, data.len + padding);
        @memcpy(result[0..data.len], data);
        @memset(result[data.len..], @intCast(padding));
        var last: Block = .fromBytes(&start);
        var place: usize = 0;
        while (place < result.len) : (place += 16) {
            const bytes = result[place..][0..16];
            const own: Block = .fromBytes(bytes);
            last = aes.encrypt(if (self.is_chained) own.xorBlocks(last) else own);
            bytes.* = last.toBytes();
        }
        return result;
    }

    /// Null if these are no encrypted data, or another key was used.
    fn decrypt(
        self: Cipher,
        gpa: Allocator,
        aes: *const Aes,
        start: [16]u8,
        data: []const u8,
    ) Allocator.Error!?[]u8 {
        if (data.len % 16 != 0 or (self.is_padded and data.len == 0)) return null;
        const result = try gpa.dupe(u8, data);
        defer gpa.free(result);
        var last: Block = .fromBytes(&start);
        var place: usize = 0;
        while (place < result.len) : (place += 16) {
            const bytes = result[place..][0..16];
            const own: Block = .fromBytes(bytes);
            const plain = aes.decrypt(own);
            bytes.* = if (self.is_chained) plain.xorBlocks(last).toBytes() else plain.toBytes();
            last = own;
        }
        if (!self.is_padded) return try gpa.dupe(u8, result);
        const padding = result[result.len - 1];
        if (padding == 0 or padding > 16) return null;
        const length = result.len - padding;
        for (result[length..]) |byte| if (byte != padding) return null;
        return try gpa.dupe(u8, result[0..length]);
    }
};

/// AES for keys of 128, 192 and 256 bits. The one of the standard library has no 192.
const Aes = struct {
    keys: [rounds_max + 1]Block,
    rounds: usize,

    const rounds_max = 14;

    /// A shorter key gets zeros at its end, and what is longer than 32 bytes does not count.
    fn init(given: []const u8) Aes {
        var key: [32]u8 = @splat(0);
        const length = @min(given.len, key.len);
        @memcpy(key[0..length], given[0..length]);
        const key_words: usize = if (length <= 16) 4 else if (length <= 24) 6 else 8;
        var self: Aes = .{ .keys = undefined, .rounds = key_words + 6 };

        var words: [4 * (rounds_max + 1)][4]u8 = undefined;
        for (words[0..key_words], 0..) |*word, i| word.* = key[4 * i ..][0..4].*;
        var constant: u8 = 1;
        for (key_words..4 * (self.rounds + 1)) |i| {
            var word = words[i - 1];
            if (i % key_words == 0) {
                word = substitute(.{ word[1], word[2], word[3], word[0] });
                word[0] ^= constant;
                const carry: u8 = if (constant & 0x80 != 0) 0x1b else 0;
                constant = constant << 1 ^ carry;
            } else if (key_words == 8 and i % key_words == 4) {
                word = substitute(word);
            }
            for (&words[i], words[i - key_words], word) |*to, a, b| to.* = a ^ b;
        }
        for (self.keys[0 .. self.rounds + 1], 0..) |*own, i| {
            own.* = .fromBytes(std.mem.asBytes(words[4 * i ..][0..4]));
        }
        return self;
    }

    /// The last round also moves the bytes between the columns, but here they are all the same.
    fn substitute(word: [4]u8) [4]u8 {
        const zeros: Block = .fromBytes(&@splat(0));
        const four: Block = .fromBytes(&(word ++ word ++ word ++ word));
        return four.encryptLast(zeros).toBytes()[0..4].*;
    }

    fn encrypt(self: *const Aes, plain: Block) Block {
        var block = plain.xorBlocks(self.keys[0]);
        for (self.keys[1..self.rounds]) |key| block = block.encrypt(key);
        return block.encryptLast(self.keys[self.rounds]);
    }

    fn decrypt(self: *const Aes, encrypted: Block) Block {
        var block = encrypted.xorBlocks(self.keys[self.rounds]);
        var round = self.rounds - 1;
        while (round > 0) : (round -= 1) {
            block = block.decrypt(self.keys[round].invMixColumns());
        }
        return block.decryptLast(self.keys[0]);
    }
};

test "AES with keys of all lengths, from FIPS 197" {
    const plain = "00112233445566778899aabbccddeeff";
    const key = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    for (
        [_]usize{ 16, 24, 32 },
        [_][]const u8{
            "69c4e0d86a7b0430d8cdb78070b4c55a",
            "dda97ca4864cdfe06eaf70a0ec0d7191",
            "8ea2b7ca516745bfeafc49904b496089",
        },
    ) |length, expected| {
        var bytes: [32]u8 = undefined;
        const aes: Aes = .init((try std.fmt.hexToBytes(&bytes, key))[0..length]);
        var block: [16]u8 = undefined;
        _ = try std.fmt.hexToBytes(&block, plain);
        const encrypted = aes.encrypt(.fromBytes(&block));
        const hex = std.fmt.bytesToHex(encrypted.toBytes(), .lower);
        try std.testing.expectEqualStrings(expected, &hex);
        try std.testing.expectEqualSlices(u8, &block, &aes.decrypt(encrypted).toBytes());
    }
}
