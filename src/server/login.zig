//! How a client shows that it knows the password of its role: SCRAM-SHA-256, as in RFC 5802 and
//! 7677, and as PostgreSQL has it. The password itself never goes over the network, and what does
//! is of no use for another login:
//!
//!     server  the names of the ways to log in, here one
//!     client  n,,n=,r=<something random>
//!     server  r=<the same, and more of it>,s=<salt>,i=<iterations>
//!     client  c=biws,r=<all of it>,p=<proof that it knows the password>
//!     server  v=<proof that it knows the secret>
//!
//! A role that is not there, or has no password, gets the same questions as another one, and fails
//! at the end. So nobody can find out here which roles there are.

const std = @import("std");
const silica = @import("silica");
const connection_mod = @import("connection.zig");
const wire = @import("wire.zig");
const log = std.log.scoped(.server);

const Allocator = std.mem.Allocator;
const Database = silica.engine.Database;
const Io = std.Io;
const scram = silica.scram;
const Login = silica.role.Login;
const Secret = scram.Secret;

/// What the server wants to know of a client. The names are those of PostgreSQL.
pub const Method = enum { trust, @"scram-sha-256" };

const mechanism = "SCRAM-SHA-256";

const encoder = std.base64.standard.Encoder;
const decoder = std.base64.standard.Decoder;

/// Asks a client for the password of its role, and returns when it has shown that it knows it. If
/// not, it hears why, and this is `Refused`. `key` is a secret of the server.
pub fn ask(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    key: *const scram.Key,
    in: *Io.Reader,
    out: *Io.Writer,
) !Login {
    const known = db.loginOf(arena, name) catch |err| {
        const failure = db.failure(err);
        try refuse(out, failure.sqlstate, failure.message);
        return err;
    };
    const secret = if (known) |login| login.secret else null;
    var exchange: Exchange = try .init(db.io, arena, name, secret, key);
    talk(&exchange, arena, in, out) catch |err| {
        if (err != error.Refused) return err;
        if (exchange.refusal) |why| {
            try refuse(out, why.sqlstate, why.message);
            return err;
        }
        // Only the log hears more.
        if (known == null)
            log.warn("there is no role {f}", .{legible(name)})
        else if (secret == null)
            log.warn("the role {f} has no password, or none that is still good", .{legible(name)});
        const text = "password authentication failed for user \"{s}\"";
        try refuse(out, "28P01", try std.fmt.allocPrint(arena, text, .{name}));
        return err;
    };
    if (!known.?.is_allowed) {
        const text = "role \"{s}\" is not permitted to log in";
        try refuse(out, "28000", try std.fmt.allocPrint(arena, text, .{name}));
        return error.Refused;
    }
    if (!known.?.can_connect) {
        try refuse(out, "42501", "permission denied for database \"silica\"");
        return error.Refused;
    }
    return known.?;
}

/// Ends the connection, and tells the client and the log why.
pub fn refuse(out: *Io.Writer, sqlstate: *const [5:0]u8, message: []const u8) !void {
    log.warn("{f}", .{legible(message)});
    try connection_mod.writeFatal(out, sqlstate, message);
    try out.flush();
}

/// For the log. Somebody who has shown nothing yet has chosen the name, and could write lines of
/// their own with it.
fn legible(text: []const u8) std.fmt.Alt([]const u8, writeLegibly) {
    return .{ .data = text };
}

fn writeLegibly(text: []const u8, out: *Io.Writer) Io.Writer.Error!void {
    for (text) |byte| try out.writeByte(if (std.ascii.isControl(byte)) '?' else byte);
}

fn talk(exchange: *Exchange, arena: Allocator, in: *Io.Reader, out: *Io.Writer) !void {
    // The list of the ways to log in ends with an empty name.
    try (wire.Authentication{ .kind = .sasl, .data = mechanism ++ "\x00\x00" }).write(out);
    try out.flush();
    const question = try exchange.begin(try wire.readPassword(in, arena));
    try (wire.Authentication{ .kind = .sasl_continue, .data = question }).write(out);
    try out.flush();
    const last = try exchange.finish(try wire.readPassword(in, arena));
    try (wire.Authentication{ .kind = .sasl_final, .data = last }).write(out);
}

const Refusal = struct { sqlstate: *const [5:0]u8, message: []const u8 };

const Error = error{Refused} || Allocator.Error;

const Exchange = struct {
    /// It lives as long as the exchange.
    arena: Allocator,
    secret: Secret,
    /// There is no password to know.
    is_hopeless: bool,
    /// Random characters of the server.
    own_nonce: [encoder.calcSize(nonce_size)]u8,
    /// `n,,` or `y,,`, which the client repeats at the end.
    header: []const u8 = "",
    first_bare: []const u8 = "",
    question: []const u8 = "",
    nonce: []const u8 = "",
    /// What was wrong with the messages, or null for the password.
    refusal: ?Refusal = null,

    const nonce_size = 18;

    fn init(
        io: Io,
        arena: Allocator,
        name: []const u8,
        secret: ?Secret,
        key: *const scram.Key,
    ) Allocator.Error!Exchange {
        var bytes: [nonce_size]u8 = undefined;
        io.random(&bytes);
        var self: Exchange = .{
            .arena = arena,
            .secret = secret orelse try hopeless(arena, name, key),
            .is_hopeless = secret == null,
            .own_nonce = undefined,
        };
        _ = encoder.encode(&self.own_nonce, &bytes);
        return self;
    }

    /// The same salt each time that somebody asks, as for a role that is there.
    fn hopeless(arena: Allocator, name: []const u8, key: *const scram.Key) Allocator.Error!Secret {
        const salt = scram.keyFor(key, name);
        return .{
            .iterations = scram.default_iterations,
            .salt = try arena.dupe(u8, salt[0..scram.salt_size]),
            .stored_key = key.*,
            .server_key = key.*,
        };
    }

    fn fail(self: *Exchange, sqlstate: *const [5:0]u8, message: []const u8) error{Refused} {
        self.refusal = .{ .sqlstate = sqlstate, .message = message };
        return error.Refused;
    }

    /// Takes the message with the chosen mechanism and the first words of the client. Gives the
    /// question. The payload has to stay until the end.
    fn begin(self: *Exchange, payload: []const u8) Error![]const u8 {
        const name, const rest = std.mem.cutScalar(u8, payload, 0) orelse return self.malformed();
        if (!std.mem.eql(u8, name, mechanism)) {
            return self.fail("08P01", "client selected an invalid SASL authentication mechanism");
        }
        if (rest.len < 4) return self.malformed();
        const size = std.mem.readInt(i32, rest[0..4], .big);
        const first = rest[4..];
        if (size != first.len) return self.malformed();

        // The server has no TLS that a client could tie the login to.
        if (!std.mem.startsWith(u8, first, "n,") and !std.mem.startsWith(u8, first, "y,")) {
            return self.malformed();
        }
        if (std.mem.startsWith(u8, first[2..], "a")) return self.fail(
            "0A000",
            "client uses authorization identity, but it is not supported",
        );
        if (first.len < 3 or first[2] != ',') return self.malformed();
        self.header = first[0..3];
        self.first_bare = first[3..];
        if (std.mem.startsWith(u8, self.first_bare, "m")) {
            return self.fail("0A000", "client requires an unsupported SCRAM extension");
        }
        var fields: Fields = .{ .rest = self.first_bare };
        _ = fields.next('n') orelse return self.malformed(); // The startup message has the name.
        const nonce = fields.next('r') orelse return self.malformed();
        for (nonce) |byte| if (!std.ascii.isPrint(byte) or byte == ' ') {
            return self.fail("08P01", "non-printable characters in SCRAM nonce");
        };
        self.nonce = try std.mem.concat(self.arena, u8, &.{ nonce, &self.own_nonce });
        const salt = try self.arena.alloc(u8, encoder.calcSize(self.secret.salt.len));
        self.question = try std.fmt.allocPrint(self.arena, "r={s},s={s},i={d}", .{
            self.nonce,
            encoder.encode(salt, self.secret.salt),
            self.secret.iterations,
        });
        return self.question;
    }

    /// Takes the answer of the client, and gives the last word of the server.
    fn finish(self: *Exchange, answer: []const u8) Error![]const u8 {
        const without_proof, const encoded = std.mem.cutLast(u8, answer, ",p=") orelse
            return self.malformed();
        var fields: Fields = .{ .rest = without_proof };
        const header = fields.next('c') orelse return self.malformed();
        const nonce = fields.next('r') orelse return self.malformed();
        var proof: scram.Key = undefined;
        const size = decoder.calcSizeForSlice(encoded) catch return self.malformed();
        if (size != proof.len) return self.malformed();
        decoder.decode(&proof, encoded) catch return self.malformed();
        var buffer: [encoder.calcSize(3)]u8 = undefined;
        if (!std.mem.eql(u8, header, encoder.encode(&buffer, self.header))) return self.fail(
            "08P01",
            "unexpected SCRAM channel-binding attribute in client-final-message",
        );
        if (!std.mem.eql(u8, nonce, self.nonce)) {
            return self.fail("08P01", "invalid SCRAM response");
        }
        const parts = [_][]const u8{ self.first_bare, self.question, without_proof };
        const all = try std.mem.join(self.arena, ",", &parts);
        if (!self.secret.accepts(&proof, all) or self.is_hopeless) return error.Refused;
        const signature = self.secret.signature(all);
        var text: [encoder.calcSize(signature.len)]u8 = undefined;
        return std.fmt.allocPrint(self.arena, "v={s}", .{encoder.encode(&text, &signature)});
    }

    fn malformed(self: *Exchange) error{Refused} {
        return self.fail("08P01", "malformed SCRAM message");
    }
};

/// `a=...,b=...`
const Fields = struct {
    rest: []const u8,

    /// Null if the next one has another name.
    fn next(self: *Fields, name: u8) ?[]const u8 {
        if (self.rest.len < 2 or self.rest[0] != name or self.rest[1] != '=') return null;
        const text = self.rest[2..];
        const end = std.mem.findScalar(u8, text, ',') orelse text.len;
        self.rest = text[@min(end + 1, text.len)..];
        return text[0..end];
    }
};

// ── Tests ──

const testing = std.testing;

/// What a client does in its part.
const TestClient = struct {
    arena: Allocator,
    header: []const u8 = "n,,",
    first_bare: []const u8 = "n=,r=abc",

    fn first(self: *const TestClient) ![]const u8 {
        const text = try std.mem.concat(self.arena, u8, &.{ self.header, self.first_bare });
        var out: Io.Writer.Allocating = .init(self.arena);
        try out.writer.writeAll(mechanism ++ "\x00");
        try out.writer.writeInt(i32, @intCast(text.len), .big);
        try out.writer.writeAll(text);
        return out.written();
    }

    const Answer = struct { text: []const u8, signature: []const u8 };

    fn answer(self: *const TestClient, password: []const u8, question: []const u8) !Answer {
        var fields: Fields = .{ .rest = question };
        const nonce = fields.next('r').?;
        const salt_text = fields.next('s').?;
        const salt = try self.arena.alloc(u8, try decoder.calcSizeForSlice(salt_text));
        try decoder.decode(salt, salt_text);
        const iterations = try std.fmt.parseInt(u32, fields.next('i').?, 10);
        const secret: Secret = .of(password, salt, iterations);
        const without_proof = try std.fmt.allocPrint(self.arena, "c={s},r={s}", .{
            try self.encoded(self.header),
            nonce,
        });
        const parts = [_][]const u8{ self.first_bare, question, without_proof };
        const all = try std.mem.join(self.arena, ",", &parts);
        const proof = try self.encoded(&scram.proofOf(password, &secret, all));
        return .{
            .text = try std.mem.join(self.arena, ",p=", &.{ without_proof, proof }),
            .signature = try self.encoded(&secret.signature(all)),
        };
    }

    fn encoded(self: *const TestClient, bytes: []const u8) ![]const u8 {
        return encoder.encode(try self.arena.alloc(u8, encoder.calcSize(bytes.len)), bytes);
    }
};

const test_key: scram.Key = @splat(7);

test "a client that knows the password, and one that does not" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const secret: Secret = .of("secret", "a salt", 5);
    for ([_][]const u8{ "n,,", "y,," }) |header| for ([_]bool{ true, false }) |is_right| {
        const client: TestClient = .{ .arena = arena.allocator(), .header = header };
        var exchange: Exchange =
            try .init(testing.io, client.arena, "kim", secret, &test_key);
        const question = try exchange.begin(try client.first());
        try testing.expect(std.mem.startsWith(u8, question, "r=abc"));
        const answer = try client.answer(if (is_right) "secret" else "Secret", question);
        const last = exchange.finish(answer.text);
        if (is_right) {
            try testing.expectEqualStrings(answer.signature, (try last)["v=".len..]);
        } else {
            try testing.expectError(error.Refused, last);
            try testing.expectEqual(null, exchange.refusal);
        }
    };
}

test "a role without a password gets the same questions as another one" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const client: TestClient = .{ .arena = arena.allocator() };
    var ends: [3][]const u8 = undefined;
    for (&ends, [_][]const u8{ "kim", "kim", "lee" }) |*end, name| {
        var exchange: Exchange = try .init(testing.io, client.arena, name, null, &test_key);
        const question = try exchange.begin(try client.first());
        end.* = question[std.mem.find(u8, question, ",s=").?..];
        try testing.expect(std.mem.endsWith(u8, end.*, "==,i=4096"));
        const answer = try client.answer("secret", question);
        try testing.expectError(error.Refused, exchange.finish(answer.text));
        try testing.expectEqual(null, exchange.refusal);
    }
    try testing.expectEqualStrings(ends[0], ends[1]);
    try testing.expect(!std.mem.eql(u8, ends[0], ends[2]));
}

test "first messages that a client must not send" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "", "", "08P01" },
        .{ "n", "", "08P01" },
        .{ "n,", "", "08P01" },
        .{ "n,,", "", "08P01" },
        .{ "n,,", "n=", "08P01" },
        .{ "n,,", "r=abc", "08P01" },
        .{ "n,,", "n=,r=a c", "08P01" },
        .{ "x,,", "n=,r=abc", "08P01" },
        .{ "p=tls-unique,,", "n=,r=abc", "08P01" },
        .{ "n,a=kim,", "n=,r=abc", "0A000" },
        .{ "n,,", "m=x,n=,r=abc", "0A000" },
    };
    for (cases) |case| {
        const client: TestClient =
            .{ .arena = arena.allocator(), .header = case[0], .first_bare = case[1] };
        var exchange: Exchange = try .init(testing.io, client.arena, "kim", null, &test_key);
        try testing.expectError(error.Refused, exchange.begin(try client.first()));
        try testing.expectEqualStrings(case[2], exchange.refusal.?.sqlstate);
    }
    const payloads = [_][]const u8{
        "",                            "SCRAM-SHA-256",
        "SCRAM-SHA-256\x00",           "SCRAM-SHA-256\x00\xff\xff\xff\xff",
        "SCRAM-SHA-1\x00\x00\x00\x00", "SCRAM-SHA-256\x00\x00\x00\x00\x09n,,n=",
    };
    for (payloads) |payload| {
        var exchange: Exchange = try .init(testing.io, arena.allocator(), "kim", null, &test_key);
        try testing.expectError(error.Refused, exchange.begin(payload));
        try testing.expectEqualStrings("08P01", exchange.refusal.?.sqlstate);
    }
}

test "last messages that a client must not send" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const client: TestClient = .{ .arena = arena.allocator() };
    const secret: Secret = .of("secret", "a salt", 5);
    const proof = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
    const answers = [_][]const u8{
        "",
        "c=biws",
        "c=biws,r={}",
        "c=biws,r={},p=",
        "c=biws,r={},p=AAAA",
        "c=biws,r={},p=" ++ proof ++ ",x=y",
        "r={},p=" ++ proof,
        "c=biws,p=" ++ proof,
        "c=eSws,r={},p=" ++ proof,
        "c=biws,r=abc,p=" ++ proof,
        "c=biws,r={}x,p=" ++ proof,
    };
    for (answers) |answer| {
        var exchange: Exchange = try .init(testing.io, client.arena, "kim", secret, &test_key);
        _ = try exchange.begin(try client.first());
        const text = try std.mem.replaceOwned(u8, client.arena, answer, "{}", exchange.nonce);
        try testing.expectError(error.Refused, exchange.finish(text));
        try testing.expectEqualStrings("08P01", exchange.refusal.?.sqlstate);
    }
}
