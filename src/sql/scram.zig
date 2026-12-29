//! Passwords of roles, as SCRAM-SHA-256 keeps them (RFC 5802 and 7677, and what PostgreSQL makes of
//! them). The file has a secret in the place of a password. It is enough to find out whether
//! somebody knows the password, but not to log in, and nobody can tell the password from it other
//! than by trying many.
//!
//! `server/login.zig` has the messages between the client and the server.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Key = [Sha256.digest_length]u8;

/// How long a password takes to try, as in PostgreSQL.
pub const default_iterations = 4096;
pub const salt_size = 16;

/// Longer ones are not from PostgreSQL.
const salt_size_max = 1024;
const iterations_max = 10_000_000;

const encoder = std.base64.standard.Encoder;
const decoder = std.base64.standard.Decoder;

pub const Secret = struct {
    iterations: u32,
    salt: []const u8,
    stored_key: Key,
    server_key: Key,

    const prefix = "SCRAM-SHA-256$";

    pub fn of(password: []const u8, salt: []const u8, iterations: u32) Secret {
        assert(iterations > 0);
        const salted = saltedPassword(password, salt, iterations);
        const client_key = keyFor(&salted, "Client Key");
        return .{
            .iterations = iterations,
            .salt = salt,
            .stored_key = hash(&client_key),
            .server_key = keyFor(&salted, "Server Key"),
        };
    }

    /// Null if the text is something else, such as a password. `arena` owns the salt.
    pub fn parse(arena: Allocator, text: []const u8) Allocator.Error!?Secret {
        const rest = std.mem.cutPrefix(u8, text, prefix) orelse return null;
        const how, const keys = std.mem.cutScalar(u8, rest, '$') orelse return null;
        const count, const salt = std.mem.cutScalar(u8, how, ':') orelse return null;
        const stored_key, const server_key = std.mem.cutScalar(u8, keys, ':') orelse return null;
        const iterations = std.fmt.parseInt(u32, count, 10) catch return null;
        if (iterations == 0 or iterations > iterations_max) return null;
        const size = decoder.calcSizeForSlice(salt) catch return null;
        if (size == 0 or size > salt_size_max) return null;
        const own_salt = try arena.alloc(u8, size);
        decoder.decode(own_salt, salt) catch return null;
        return .{
            .iterations = iterations,
            .salt = own_salt,
            .stored_key = keyIn(stored_key) orelse return null,
            .server_key = keyIn(server_key) orelse return null,
        };
    }

    fn keyIn(text: []const u8) ?Key {
        var key: Key = undefined;
        const size = decoder.calcSizeForSlice(text) catch return null;
        if (size != key.len) return null;
        decoder.decode(&key, text) catch return null;
        return key;
    }

    /// As PostgreSQL has it in `pg_authid`, and takes it behind PASSWORD.
    pub fn format(self: *const Secret, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(prefix ++ "{d}:", .{self.iterations});
        try encoder.encodeWriter(out, self.salt);
        try out.writeByte('$');
        try encoder.encodeWriter(out, &self.stored_key);
        try out.writeByte(':');
        try encoder.encodeWriter(out, &self.server_key);
    }

    /// Whether `proof` is from somebody who knows the password. `message` is what the two have
    /// said to each other.
    pub fn accepts(self: *const Secret, proof: *const Key, message: []const u8) bool {
        const mask = keyFor(&self.stored_key, message);
        var client_key: Key = undefined;
        for (&client_key, proof, mask) |*to, a, b| to.* = a ^ b;
        return std.crypto.timing_safe.eql(Key, hash(&client_key), self.stored_key);
    }

    /// What shows the client that the server knows the secret.
    pub fn signature(self: *const Secret, message: []const u8) Key {
        return keyFor(&self.server_key, message);
    }
};

/// What a client sends that knows the password.
pub fn proofOf(password: []const u8, secret: *const Secret, message: []const u8) Key {
    const salted = saltedPassword(password, secret.salt, secret.iterations);
    const client_key = keyFor(&salted, "Client Key");
    const mask = keyFor(&hash(&client_key), message);
    var proof: Key = undefined;
    for (&proof, client_key, mask) |*to, a, b| to.* = a ^ b;
    return proof;
}

fn saltedPassword(password: []const u8, salt: []const u8, iterations: u32) Key {
    var salted: Key = undefined;
    // SAFETY: the only errors are for no iterations, and for a result that is far longer.
    std.crypto.pwhash.pbkdf2(&salted, password, salt, iterations, Hmac) catch unreachable;
    return salted;
}

pub fn keyFor(key: []const u8, message: []const u8) Key {
    var result: Key = undefined;
    Hmac.create(&result, message, key);
    return result;
}

fn hash(bytes: []const u8) Key {
    var result: Key = undefined;
    Sha256.hash(bytes, &result, .{});
    return result;
}

/// The hash of a password that an old PostgreSQL has made: `md5` and 32 digits. It is no secret
/// for SCRAM, so nobody can log in with it.
pub fn isMd5(text: []const u8) bool {
    const digits = std.mem.cutPrefix(u8, text, "md5") orelse return false;
    return digits.len == 32 and std.mem.findNone(u8, digits, "0123456789abcdef") == null;
}

/// The first character of a password that clients turn into others before they use it: SASLprep
/// puts composed letters in the place of others, for example. Silica would need the whole table
/// for that. Without the change, nobody could log in.
pub fn changedCharacter(password: []const u8) ?u21 {
    // Clients take a password that is no UTF-8 as it is.
    const view = std.unicode.Utf8View.init(password) catch return null;
    var characters = view.iterator();
    while (characters.nextCodepoint()) |character| {
        const range = std.sort.binarySearch([2]u21, &changed, character, order) orelse continue;
        assert(changed[range][0] <= character and character <= changed[range][1]);
        return character;
    }
    return null;
}

fn order(character: u21, range: [2]u21) std.math.Order {
    if (character < range[0]) return .lt;
    return if (character > range[1]) .gt else .eq;
}

/// Characters that SASLprep changes, alone or behind another one: those that NFKC of Unicode 15.1
/// does not keep, combining ones, blanks other than U+0020, and those of table B.1 of RFC 3454.
const changed = [_][2]u21{
    .{ 0xA0, 0xA0 },       .{ 0xA8, 0xA8 },       .{ 0xAA, 0xAA },       .{ 0xAD, 0xAD },
    .{ 0xAF, 0xAF },       .{ 0xB2, 0xB5 },       .{ 0xB8, 0xBA },       .{ 0xBC, 0xBE },
    .{ 0x132, 0x133 },     .{ 0x13F, 0x140 },     .{ 0x149, 0x149 },     .{ 0x17F, 0x17F },
    .{ 0x1C4, 0x1CC },     .{ 0x1F1, 0x1F3 },     .{ 0x2B0, 0x2B8 },     .{ 0x2D8, 0x2DD },
    .{ 0x2E0, 0x2E4 },     .{ 0x300, 0x36F },     .{ 0x374, 0x374 },     .{ 0x37A, 0x37A },
    .{ 0x37E, 0x37E },     .{ 0x384, 0x385 },     .{ 0x387, 0x387 },     .{ 0x3D0, 0x3D6 },
    .{ 0x3F0, 0x3F2 },     .{ 0x3F4, 0x3F5 },     .{ 0x3F9, 0x3F9 },     .{ 0x483, 0x487 },
    .{ 0x587, 0x587 },     .{ 0x591, 0x5BD },     .{ 0x5BF, 0x5BF },     .{ 0x5C1, 0x5C2 },
    .{ 0x5C4, 0x5C5 },     .{ 0x5C7, 0x5C7 },     .{ 0x610, 0x61A },     .{ 0x64B, 0x65F },
    .{ 0x670, 0x670 },     .{ 0x675, 0x678 },     .{ 0x6D6, 0x6DC },     .{ 0x6DF, 0x6E4 },
    .{ 0x6E7, 0x6E8 },     .{ 0x6EA, 0x6ED },     .{ 0x711, 0x711 },     .{ 0x730, 0x74A },
    .{ 0x7EB, 0x7F3 },     .{ 0x7FD, 0x7FD },     .{ 0x816, 0x819 },     .{ 0x81B, 0x823 },
    .{ 0x825, 0x827 },     .{ 0x829, 0x82D },     .{ 0x859, 0x85B },     .{ 0x898, 0x89F },
    .{ 0x8CA, 0x8E1 },     .{ 0x8E3, 0x8FF },     .{ 0x93C, 0x93C },     .{ 0x94D, 0x94D },
    .{ 0x951, 0x954 },     .{ 0x958, 0x95F },     .{ 0x9BC, 0x9BC },     .{ 0x9BE, 0x9BE },
    .{ 0x9CD, 0x9CD },     .{ 0x9D7, 0x9DF },     .{ 0x9FE, 0x9FE },     .{ 0xA33, 0xA33 },
    .{ 0xA36, 0xA36 },     .{ 0xA3C, 0xA3C },     .{ 0xA4D, 0xA4D },     .{ 0xA59, 0xA5B },
    .{ 0xA5E, 0xA5E },     .{ 0xABC, 0xABC },     .{ 0xACD, 0xACD },     .{ 0xB3C, 0xB3C },
    .{ 0xB3E, 0xB3E },     .{ 0xB4D, 0xB4D },     .{ 0xB56, 0xB5D },     .{ 0xBBE, 0xBBE },
    .{ 0xBCD, 0xBCD },     .{ 0xBD7, 0xBD7 },     .{ 0xC3C, 0xC3C },     .{ 0xC4D, 0xC56 },
    .{ 0xCBC, 0xCBC },     .{ 0xCC2, 0xCC2 },     .{ 0xCCD, 0xCD6 },     .{ 0xD3B, 0xD3C },
    .{ 0xD3E, 0xD3E },     .{ 0xD4D, 0xD4D },     .{ 0xD57, 0xD57 },     .{ 0xDCA, 0xDCF },
    .{ 0xDDF, 0xDDF },     .{ 0xE33, 0xE33 },     .{ 0xE38, 0xE3A },     .{ 0xE48, 0xE4B },
    .{ 0xEB3, 0xEB3 },     .{ 0xEB8, 0xEBA },     .{ 0xEC8, 0xECB },     .{ 0xEDC, 0xEDD },
    .{ 0xF0C, 0xF0C },     .{ 0xF18, 0xF19 },     .{ 0xF35, 0xF35 },     .{ 0xF37, 0xF37 },
    .{ 0xF39, 0xF39 },     .{ 0xF43, 0xF43 },     .{ 0xF4D, 0xF4D },     .{ 0xF52, 0xF52 },
    .{ 0xF57, 0xF57 },     .{ 0xF5C, 0xF5C },     .{ 0xF69, 0xF69 },     .{ 0xF71, 0xF7D },
    .{ 0xF80, 0xF84 },     .{ 0xF86, 0xF87 },     .{ 0xF93, 0xF93 },     .{ 0xF9D, 0xF9D },
    .{ 0xFA2, 0xFA2 },     .{ 0xFA7, 0xFA7 },     .{ 0xFAC, 0xFAC },     .{ 0xFB9, 0xFB9 },
    .{ 0xFC6, 0xFC6 },     .{ 0x102E, 0x102E },   .{ 0x1037, 0x1037 },   .{ 0x1039, 0x103A },
    .{ 0x108D, 0x108D },   .{ 0x10FC, 0x10FC },   .{ 0x1161, 0x1175 },   .{ 0x11A8, 0x11C2 },
    .{ 0x135D, 0x135F },   .{ 0x1680, 0x1680 },   .{ 0x1714, 0x1715 },   .{ 0x1734, 0x1734 },
    .{ 0x17D2, 0x17D2 },   .{ 0x17DD, 0x17DD },   .{ 0x1806, 0x1806 },   .{ 0x180B, 0x180D },
    .{ 0x18A9, 0x18A9 },   .{ 0x1939, 0x193B },   .{ 0x1A17, 0x1A18 },   .{ 0x1A60, 0x1A60 },
    .{ 0x1A75, 0x1A7F },   .{ 0x1AB0, 0x1ABD },   .{ 0x1ABF, 0x1ACE },   .{ 0x1B34, 0x1B35 },
    .{ 0x1B44, 0x1B44 },   .{ 0x1B6B, 0x1B73 },   .{ 0x1BAA, 0x1BAB },   .{ 0x1BE6, 0x1BE6 },
    .{ 0x1BF2, 0x1BF3 },   .{ 0x1C37, 0x1C37 },   .{ 0x1CD0, 0x1CD2 },   .{ 0x1CD4, 0x1CE0 },
    .{ 0x1CE2, 0x1CE8 },   .{ 0x1CED, 0x1CED },   .{ 0x1CF4, 0x1CF4 },   .{ 0x1CF8, 0x1CF9 },
    .{ 0x1D2C, 0x1D2E },   .{ 0x1D30, 0x1D3A },   .{ 0x1D3C, 0x1D4D },   .{ 0x1D4F, 0x1D6A },
    .{ 0x1D78, 0x1D78 },   .{ 0x1D9B, 0x1DFF },   .{ 0x1E9A, 0x1E9B },   .{ 0x1F71, 0x1F71 },
    .{ 0x1F73, 0x1F73 },   .{ 0x1F75, 0x1F75 },   .{ 0x1F77, 0x1F77 },   .{ 0x1F79, 0x1F79 },
    .{ 0x1F7B, 0x1F7B },   .{ 0x1F7D, 0x1F7D },   .{ 0x1FBB, 0x1FBB },   .{ 0x1FBD, 0x1FC1 },
    .{ 0x1FC9, 0x1FC9 },   .{ 0x1FCB, 0x1FCB },   .{ 0x1FCD, 0x1FCF },   .{ 0x1FD3, 0x1FD3 },
    .{ 0x1FDB, 0x1FDF },   .{ 0x1FE3, 0x1FE3 },   .{ 0x1FEB, 0x1FEB },   .{ 0x1FED, 0x1FEF },
    .{ 0x1FF9, 0x1FF9 },   .{ 0x1FFB, 0x1FFB },   .{ 0x1FFD, 0x200D },   .{ 0x2011, 0x2011 },
    .{ 0x2017, 0x2017 },   .{ 0x2024, 0x2026 },   .{ 0x202F, 0x202F },   .{ 0x2033, 0x2034 },
    .{ 0x2036, 0x2037 },   .{ 0x203C, 0x203C },   .{ 0x203E, 0x203E },   .{ 0x2047, 0x2049 },
    .{ 0x2057, 0x2057 },   .{ 0x205F, 0x2060 },   .{ 0x2070, 0x209C },   .{ 0x20A8, 0x20A8 },
    .{ 0x20D0, 0x20DC },   .{ 0x20E1, 0x20E1 },   .{ 0x20E5, 0x2103 },   .{ 0x2105, 0x2107 },
    .{ 0x2109, 0x2113 },   .{ 0x2115, 0x2116 },   .{ 0x2119, 0x211D },   .{ 0x2120, 0x2122 },
    .{ 0x2124, 0x2124 },   .{ 0x2126, 0x2126 },   .{ 0x2128, 0x2128 },   .{ 0x212A, 0x212D },
    .{ 0x212F, 0x2131 },   .{ 0x2133, 0x2139 },   .{ 0x213B, 0x2140 },   .{ 0x2145, 0x2149 },
    .{ 0x2150, 0x217F },   .{ 0x2189, 0x2189 },   .{ 0x222C, 0x222D },   .{ 0x222F, 0x2230 },
    .{ 0x2329, 0x232A },   .{ 0x2460, 0x24EA },   .{ 0x2A0C, 0x2A0C },   .{ 0x2A74, 0x2A76 },
    .{ 0x2ADC, 0x2ADC },   .{ 0x2C7C, 0x2C7D },   .{ 0x2CEF, 0x2CF1 },   .{ 0x2D6F, 0x2D6F },
    .{ 0x2D7F, 0x2D7F },   .{ 0x2DE0, 0x2DFF },   .{ 0x2E9F, 0x2E9F },   .{ 0x2EF3, 0x2FD5 },
    .{ 0x3000, 0x3000 },   .{ 0x302A, 0x302F },   .{ 0x3036, 0x3036 },   .{ 0x3038, 0x303A },
    .{ 0x3099, 0x309C },   .{ 0x309F, 0x309F },   .{ 0x30FF, 0x30FF },   .{ 0x3131, 0x318E },
    .{ 0x3192, 0x319F },   .{ 0x3200, 0x3247 },   .{ 0x3250, 0x327E },   .{ 0x3280, 0x33FF },
    .{ 0xA66F, 0xA66F },   .{ 0xA674, 0xA67D },   .{ 0xA69C, 0xA69F },   .{ 0xA6F0, 0xA6F1 },
    .{ 0xA770, 0xA770 },   .{ 0xA7F2, 0xA7F4 },   .{ 0xA7F8, 0xA7F9 },   .{ 0xA806, 0xA806 },
    .{ 0xA82C, 0xA82C },   .{ 0xA8C4, 0xA8C4 },   .{ 0xA8E0, 0xA8F1 },   .{ 0xA92B, 0xA92D },
    .{ 0xA953, 0xA953 },   .{ 0xA9B3, 0xA9B3 },   .{ 0xA9C0, 0xA9C0 },   .{ 0xAAB0, 0xAAB0 },
    .{ 0xAAB2, 0xAAB4 },   .{ 0xAAB7, 0xAAB8 },   .{ 0xAABE, 0xAABF },   .{ 0xAAC1, 0xAAC1 },
    .{ 0xAAF6, 0xAAF6 },   .{ 0xAB5C, 0xAB5F },   .{ 0xAB69, 0xAB69 },   .{ 0xABED, 0xABED },
    .{ 0xF900, 0xFA0D },   .{ 0xFA10, 0xFA10 },   .{ 0xFA12, 0xFA12 },   .{ 0xFA15, 0xFA1E },
    .{ 0xFA20, 0xFA20 },   .{ 0xFA22, 0xFA22 },   .{ 0xFA25, 0xFA26 },   .{ 0xFA2A, 0xFBB1 },
    .{ 0xFBD3, 0xFD3D },   .{ 0xFD50, 0xFDC7 },   .{ 0xFDF0, 0xFDFC },   .{ 0xFE00, 0xFE44 },
    .{ 0xFE47, 0xFE72 },   .{ 0xFE74, 0xFFEE },   .{ 0x101FD, 0x101FD }, .{ 0x102E0, 0x102E0 },
    .{ 0x10376, 0x1037A }, .{ 0x10781, 0x107BA }, .{ 0x10A0D, 0x10A0D }, .{ 0x10A0F, 0x10A0F },
    .{ 0x10A38, 0x10A3F }, .{ 0x10AE5, 0x10AE6 }, .{ 0x10D24, 0x10D27 }, .{ 0x10EAB, 0x10EAC },
    .{ 0x10EFD, 0x10EFF }, .{ 0x10F46, 0x10F50 }, .{ 0x10F82, 0x10F85 }, .{ 0x11046, 0x11046 },
    .{ 0x11070, 0x11070 }, .{ 0x1107F, 0x1107F }, .{ 0x110B9, 0x110BA }, .{ 0x11100, 0x11102 },
    .{ 0x11127, 0x11127 }, .{ 0x11133, 0x11134 }, .{ 0x11173, 0x11173 }, .{ 0x111C0, 0x111C0 },
    .{ 0x111CA, 0x111CA }, .{ 0x11235, 0x11236 }, .{ 0x112E9, 0x112EA }, .{ 0x1133B, 0x1133C },
    .{ 0x1133E, 0x1133E }, .{ 0x1134D, 0x1134D }, .{ 0x11357, 0x11357 }, .{ 0x11366, 0x11374 },
    .{ 0x11442, 0x11442 }, .{ 0x11446, 0x11446 }, .{ 0x1145E, 0x1145E }, .{ 0x114B0, 0x114B0 },
    .{ 0x114BA, 0x114BA }, .{ 0x114BD, 0x114BD }, .{ 0x114C2, 0x114C3 }, .{ 0x115AF, 0x115AF },
    .{ 0x115BF, 0x115C0 }, .{ 0x1163F, 0x1163F }, .{ 0x116B6, 0x116B7 }, .{ 0x1172B, 0x1172B },
    .{ 0x11839, 0x1183A }, .{ 0x11930, 0x11930 }, .{ 0x1193D, 0x1193E }, .{ 0x11943, 0x11943 },
    .{ 0x119E0, 0x119E0 }, .{ 0x11A34, 0x11A34 }, .{ 0x11A47, 0x11A47 }, .{ 0x11A99, 0x11A99 },
    .{ 0x11C3F, 0x11C3F }, .{ 0x11D42, 0x11D42 }, .{ 0x11D44, 0x11D45 }, .{ 0x11D97, 0x11D97 },
    .{ 0x11F41, 0x11F42 }, .{ 0x16AF0, 0x16AF4 }, .{ 0x16B30, 0x16B36 }, .{ 0x16FF0, 0x16FF1 },
    .{ 0x1BC9E, 0x1BC9E }, .{ 0x1D15E, 0x1D169 }, .{ 0x1D16D, 0x1D172 }, .{ 0x1D17B, 0x1D182 },
    .{ 0x1D185, 0x1D18B }, .{ 0x1D1AA, 0x1D1AD }, .{ 0x1D1BB, 0x1D1C0 }, .{ 0x1D242, 0x1D244 },
    .{ 0x1D400, 0x1D7FF }, .{ 0x1E000, 0x1E08F }, .{ 0x1E130, 0x1E136 }, .{ 0x1E2AE, 0x1E2AE },
    .{ 0x1E2EC, 0x1E2EF }, .{ 0x1E4EC, 0x1E4EF }, .{ 0x1E8D0, 0x1E8D6 }, .{ 0x1E944, 0x1E94A },
    .{ 0x1EE00, 0x1EEBB }, .{ 0x1F100, 0x1F10A }, .{ 0x1F110, 0x1F12E }, .{ 0x1F130, 0x1F14F },
    .{ 0x1F16A, 0x1F16C }, .{ 0x1F190, 0x1F190 }, .{ 0x1F200, 0x1F251 }, .{ 0x1FBF0, 0x1FBF9 },
    .{ 0x2F800, 0x2FA1D },
};

// ── Tests ──

const testing = std.testing;

fn expectText(expected: []const u8, secret: *const Secret) !void {
    var buffer: [256]u8 = undefined;
    try testing.expectEqualStrings(expected, try std.fmt.bufPrint(&buffer, "{f}", .{secret}));
}

test "the secret of RFC 7677" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const text = "SCRAM-SHA-256$4096:W22ZaJ0SNY7soEsUEjb6gQ==$" ++
        "WG5d8oPm3OtcPnkdi4Uo7BkeZkBFzpcXkuLmtbsT4qY=:wfPLwcE6nTWhTAmQ7tl2KeoiWGPlZqQxSrmfPwDl2dU=";
    const secret = (try Secret.parse(arena.allocator(), text)).?;
    try expectText(text, &secret);
    const own: Secret = .of("pencil", secret.salt, 4096);
    try expectText(text, &own);

    const message = "n=user,r=rOprNGfwEbeRWgbNEkqO," ++
        "r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0," ++
        "s=W22ZaJ0SNY7soEsUEjb6gQ==,i=4096," ++
        "c=biws,r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0";
    var proof: Key = undefined;
    try decoder.decode(&proof, "dHzbZapWIk4jUhN+Ute9ytag9zjfMHgsqmmiz7AndVQ=");
    try testing.expectEqual(proof, proofOf("pencil", &secret, message));
    try testing.expect(secret.accepts(&proof, message));
    try testing.expect(!secret.accepts(&proof, message ++ "."));
    try testing.expect(!secret.accepts(&proofOf("Pencil", &secret, message), message));
    var signature: Key = undefined;
    try decoder.decode(&signature, "6rriTRBi23WpRR/wtup+mMhUZUn/dB5nLTJRsjl95G4=");
    try testing.expectEqual(signature, secret.signature(message));
}

test "texts that are no secret" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const key = "WG5d8oPm3OtcPnkdi4Uo7BkeZkBFzpcXkuLmtbsT4qY=";
    const keys = "$" ++ key ++ ":" ++ key;
    const rests = [_][]const u8{
        "",
        "4096:AAAA$" ++ key,
        "0:AAAA" ++ keys,
        "x:AAAA" ++ keys,
        "1:" ++ keys,
        "1:A" ++ keys,
        "1:AAAA" ++ keys ++ "=",
        "1:AAAA$" ++ key ++ ":AAAA",
        "1:AAAA:" ++ key ++ "$" ++ key,
        "99999999999:AAAA" ++ keys,
    };
    for (rests) |rest| {
        const text = try std.mem.concat(arena.allocator(), u8, &.{ Secret.prefix, rest });
        try testing.expectEqual(null, try Secret.parse(arena.allocator(), text));
    }
    for ([_][]const u8{ "", "secret", "SCRAM-SHA-256" }) |text| {
        try testing.expectEqual(null, try Secret.parse(arena.allocator(), text));
    }
    const good = Secret.prefix ++ "1:AAAA" ++ keys;
    try testing.expect(try Secret.parse(arena.allocator(), good) != null);
    try testing.expect(isMd5("md50123456789abcdef0123456789abcdef"));
    try testing.expect(!isMd5("md50123456789abcdef0123456789abcdeF") and !isMd5("md5"));
}

test "characters that clients change in a password" {
    const kept = [_][]const u8{ "", "p@ss w0rd~", "비밀번호", "é, ß, Я", "🔑", "\xff²" };
    for (kept) |password| try testing.expectEqual(null, changedCharacter(password));
    try testing.expectEqual('²', changedCharacter("m²"));
    try testing.expectEqual(0x301, changedCharacter("cafe\u{301}"));
    try testing.expectEqual(0xA0, changedCharacter("a\u{A0}b"));
    try testing.expectEqual('ﬁ', changedCharacter("éﬁ"));
    try testing.expectEqual(0x2FA1D, changedCharacter("\u{2FA1D}"));
}
