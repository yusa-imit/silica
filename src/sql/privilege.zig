//! What GRANT gives and REVOKE takes: the list of an object that says who may do what with it.
//! Silica keeps the lists and shows them as PostgreSQL does, but nothing here refuses a statement
//! because of one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Writer = std.Io.Writer;

/// In the order of PostgreSQL. The bits stand in the file.
pub const Privilege = enum(u4) {
    insert,
    select,
    update,
    delete,
    truncate,
    references,
    trigger,
    execute,
    usage,
    create,
    temporary,
    connect,

    const letters = "arwdDxtXUCTc";

    pub fn letter(self: Privilege) u8 {
        return letters[@backingInt(self)];
    }

    /// As in a statement and in a message.
    pub fn word(self: Privilege) []const u8 {
        return switch (self) {
            .insert => "INSERT",
            .select => "SELECT",
            .update => "UPDATE",
            .delete => "DELETE",
            .truncate => "TRUNCATE",
            .references => "REFERENCES",
            .trigger => "TRIGGER",
            .execute => "EXECUTE",
            .usage => "USAGE",
            .create => "CREATE",
            .temporary => "TEMP",
            .connect => "CONNECT",
        };
    }

    /// Null for a word that is no privilege.
    pub fn named(name: []const u8) ?Privilege {
        if (std.ascii.eqlIgnoreCase(name, "temporary")) return .temporary;
        return for (std.enums.values(Privilege)) |privilege| {
            if (std.ascii.eqlIgnoreCase(name, privilege.word())) break privilege;
        } else null;
    }
};

pub const Set = std.EnumSet(Privilege);

/// What can have a list. A sequence has other privileges than a table, but its list stands where
/// that of a table does, because they share their names.
pub const Kind = enum {
    table,
    sequence,
    column,
    function,
    /// Domains too.
    type,
    schema,
    database,
    language,
    tablespace,

    /// The letter of `pg_default_acl` and of `acldefault`. It stands in the file.
    pub fn letter(self: Kind) u8 {
        return switch (self) {
            .table => 'r',
            .sequence => 's',
            .column => 'c',
            .function => 'f',
            .type => 'T',
            .schema => 'n',
            .database => 'd',
            .language => 'l',
            .tablespace => 't',
        };
    }

    pub fn ofLetter(char: u8) ?Kind {
        return for (std.enums.values(Kind)) |kind| {
            if (kind.letter() == char) break kind;
        } else null;
    }

    /// What ALL gives.
    pub fn all(self: Kind) Set {
        return switch (self) {
            .table => .initMany(&.{
                .insert, .select, .update, .delete, .truncate, .references, .trigger,
            }),
            .sequence => .initMany(&.{ .select, .update, .usage }),
            .column => .initMany(&.{ .insert, .select, .update, .references }),
            .function => .initOne(.execute),
            .type, .language => .initOne(.usage),
            .schema => .initMany(&.{ .usage, .create }),
            .database => .initMany(&.{ .create, .temporary, .connect }),
            .tablespace => .initOne(.create),
        };
    }

    /// What everybody may do without a GRANT.
    fn forEverybody(self: Kind) Set {
        return switch (self) {
            .function, .type, .language => self.all(),
            .database => .initMany(&.{ .temporary, .connect }),
            .table, .sequence, .column, .schema, .tablespace => .empty,
        };
    }
};

/// Something that has a list in the catalog.
pub const Place = struct {
    kind: Kind,
    /// The table of a column.
    owner: []const u8 = "",
    name: []const u8,

    /// The name of its entry. No name of an object has a zero byte.
    pub fn text(self: *const Place, gpa: Allocator) Allocator.Error![]u8 {
        const kind: Kind = if (self.kind == .sequence) .table else self.kind;
        const parts = .{ kind.letter(), self.owner, self.name };
        return std.fmt.allocPrint(gpa, "\x00{c}{s}\x00{s}", parts);
    }

    /// Null for an entry of another kind.
    pub fn ofText(entry: []const u8) ?Place {
        if (entry.len < 2 or entry[0] != 0) return null;
        const kind = Kind.ofLetter(entry[1]) orelse return null;
        const owner, const name = std.mem.cutScalar(u8, entry[2..], 0) orelse return null;
        return .{ .kind = kind, .owner = owner, .name = name };
    }
};

/// Whose privileges stand under an empty name.
pub const everybody = "";

/// The user that every database has, who can do everything. Without a login it is the one of every
/// session.
pub const own_name = "silica";

/// Who runs the statements of a session.
pub const User = struct {
    /// Who has logged in, or the one of SET SESSION AUTHORIZATION.
    session: []const u8 = own_name,
    /// Whose privileges count: the same one, unless SET ROLE or a function that runs with those of
    /// its owner says otherwise.
    current: []const u8 = own_name,
    /// The way in which the client has shown who it is, and as whom: `scram-sha-256:ann`. Null if
    /// nobody has asked.
    login: ?[]const u8 = null,
};

pub const Item = struct {
    grantee: []const u8,
    privileges: Set,
    /// Those that the grantee may give to others.
    options: Set = .empty,
};

pub const List = struct {
    /// Everything comes from the owner of the object.
    owner: []const u8,
    items: std.ArrayList(Item) = .empty,
    /// The kind of an object for which there was no GRANT and no REVOKE, so that the list only
    /// tells the owner. PostgreSQL shows no list then.
    untouched: ?Kind = null,

    /// The list of an object for which there was no GRANT and no REVOKE.
    pub fn initial(arena: Allocator, kind: Kind, owner: []const u8) Allocator.Error!List {
        assert(owner.len > 0);
        var self: List = .{ .owner = owner };
        try self.give(arena, everybody, kind.forEverybody(), false);
        // The owner of a table has all of its columns.
        if (kind != .column) try self.give(arena, owner, kind.all(), false);
        return self;
    }

    /// As `initial`, for an object that is there.
    pub fn initialOf(
        arena: Allocator,
        place: *const Place,
        owner: []const u8,
    ) Allocator.Error!List {
        var self: List = try .initial(arena, place.kind, owner);
        if (openTo(place)) |privileges| {
            try self.give(arena, everybody, privileges, false);
        } else self.untouched = place.kind;
        return self;
    }

    /// What everybody may do with a schema that is there from the start.
    fn openTo(place: *const Place) ?Set {
        if (place.kind != .schema) return null;
        const is_open = for ([_][]const u8{ "public", "pg_catalog", "information_schema" }) |name| {
            if (std.mem.eql(u8, place.name, name)) break true;
        } else false;
        return if (is_open) .initOne(.usage) else null;
    }

    /// Whether an object shows a list though there was no GRANT and no REVOKE.
    pub fn isShown(place: *const Place) bool {
        return openTo(place) != null;
    }

    pub fn find(self: *const List, grantee: []const u8) ?*Item {
        return for (self.items.items) |*item| {
            if (std.mem.eql(u8, item.grantee, grantee)) break item;
        } else null;
    }

    pub fn give(
        self: *List,
        arena: Allocator,
        grantee: []const u8,
        privileges: Set,
        with_option: bool,
    ) Allocator.Error!void {
        if (privileges.count() == 0) return;
        const options: Set = if (with_option) privileges else .empty;
        if (self.find(grantee)) |item| {
            item.privileges.setUnion(privileges);
            item.options.setUnion(options);
        } else try self.items.append(arena, .{
            .grantee = grantee,
            .privileges = privileges,
            .options = options,
        });
    }

    /// Gives the object another owner, who gets what the old one had.
    pub fn moveTo(self: *List, arena: Allocator, owner: []const u8) Allocator.Error!void {
        const old: ?Item = if (self.find(self.owner)) |item| item.* else null;
        self.owner = owner;
        const had = old orelse return;
        if (self.find(owner) == null) {
            self.find(had.grantee).?.grantee = owner;
            return;
        }
        self.take(had.grantee, .full, false);
        try self.give(arena, owner, had.privileges, false);
        self.find(owner).?.options.setUnion(had.options);
    }

    /// `only_options` leaves the privileges and takes the right to give them.
    pub fn take(self: *List, grantee: []const u8, privileges: Set, only_options: bool) void {
        const item = self.find(grantee) orelse return;
        item.options = item.options.differenceWith(privileges);
        if (!only_options) item.privileges = item.privileges.differenceWith(privileges);
        if (item.privileges.count() > 0) return;
        const place = item - self.items.items.ptr;
        _ = self.items.orderedRemove(place);
    }

    pub fn addAll(self: *List, arena: Allocator, other: *const List) Allocator.Error!void {
        for (other.items.items) |*item| {
            try self.give(arena, item.grantee, item.privileges, false);
            if (self.find(item.grantee)) |own| own.options.setUnion(item.options);
        }
    }

    /// Whether both say the same, in whatever order.
    pub fn isSame(self: *const List, other: *const List) bool {
        if (self.items.items.len != other.items.items.len) return false;
        return for (self.items.items) |*item| {
            const same = other.find(item.grantee) orelse break false;
            if (!same.privileges.eql(item.privileges)) break false;
            if (!same.options.eql(item.options)) break false;
        } else true;
    }

    // ── In the file ──

    const format: u8 = 1;
    /// Of one that is `untouched`: only the letter of the kind, and the owner.
    const format_untouched: u8 = 2;

    pub fn write(self: *const List, arena: Allocator) Allocator.Error![]const u8 {
        var out: Writer.Allocating = .init(arena);
        self.writeTo(&out.writer) catch return error.OutOfMemory;
        return out.written();
    }

    fn writeTo(self: *const List, out: *Writer) Writer.Error!void {
        if (self.untouched) |kind| {
            try out.writeAll(&.{ format_untouched, kind.letter() });
            return writeName(out, self.owner);
        }
        try out.writeByte(format);
        try writeName(out, self.owner);
        for (self.items.items) |*item| {
            try writeName(out, item.grantee);
            try out.writeInt(u16, item.privileges.bits.mask, .little);
            try out.writeInt(u16, item.options.bits.mask, .little);
        }
    }

    fn writeName(out: *Writer, name: []const u8) Writer.Error!void {
        // A name in a key of the catalog is far shorter.
        try out.writeInt(u16, @intCast(name.len), .little);
        try out.writeAll(name);
    }

    pub const ReadError = Allocator.Error || error{InvalidSchemaData};

    /// The names point into `record`.
    pub fn read(arena: Allocator, record: []const u8) ReadError!List {
        var in: std.Io.Reader = .fixed(record);
        return readFrom(arena, &in) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.EndOfStream, error.ReadFailed, error.InvalidSchemaData => {
                return error.InvalidSchemaData;
            },
        };
    }

    fn readFrom(arena: Allocator, in: *std.Io.Reader) !List {
        const own_format = try in.takeByte();
        if (own_format == format_untouched) {
            const kind = Kind.ofLetter(try in.takeByte()) orelse return error.InvalidSchemaData;
            const owner = try readName(in);
            if (owner.len == 0) return error.InvalidSchemaData;
            var untouched: List = try .initial(arena, kind, owner);
            untouched.untouched = kind;
            return untouched;
        }
        if (own_format != format) return error.InvalidSchemaData;
        var self: List = .{ .owner = try readName(in) };
        while (in.bufferedLen() > 0) try self.items.append(arena, .{
            .grantee = try readName(in),
            .privileges = try readSet(in),
            .options = try readSet(in),
        });
        return self;
    }

    fn readName(in: *std.Io.Reader) ![]const u8 {
        return in.take(try in.takeInt(u16, .little));
    }

    fn readSet(in: *std.Io.Reader) !Set {
        const bits = try in.takeInt(u16, .little);
        if (bits & ~Set.full.bits.mask != 0) return error.InvalidSchemaData;
        return .{ .bits = .{ .mask = @intCast(bits) } };
    }

    // ── As PostgreSQL shows it ──

    /// One text for each grantee, such as `reader=r/owner`.
    pub fn texts(self: *const List, arena: Allocator) Allocator.Error![]const []const u8 {
        const result = try arena.alloc([]const u8, self.items.items.len);
        for (result, self.items.items) |*text, *item| {
            var out: Writer.Allocating = .init(arena);
            self.writeText(&out.writer, item) catch return error.OutOfMemory;
            text.* = out.written();
        }
        return result;
    }

    fn writeText(self: *const List, out: *Writer, item: *const Item) Writer.Error!void {
        try writeRole(out, item.grantee);
        try out.writeByte('=');
        for (std.enums.values(Privilege)) |privilege| {
            if (!item.privileges.contains(privilege)) continue;
            try out.writeByte(privilege.letter());
            if (item.options.contains(privilege)) try out.writeByte('*');
        }
        try out.writeByte('/');
        try writeRole(out, self.owner);
    }

    /// Reads one of these texts into a list that is empty yet.
    pub fn readText(self: *List, arena: Allocator, text: []const u8) !void {
        assert(self.items.items.len == 0);
        const grantee, const rest = try cutRole(arena, text);
        var letters = std.mem.cutPrefix(u8, rest, "=") orelse return error.InvalidText;
        var item: Item = .{ .grantee = grantee, .privileges = .empty };
        while (letters.len > 0 and letters[0] != '/') {
            const privilege = for (std.enums.values(Privilege)) |known| {
                if (known.letter() == letters[0]) break known;
            } else return error.InvalidText;
            letters = letters[1..];
            item.privileges.insert(privilege);
            if (std.mem.cutPrefix(u8, letters, "*")) |others| {
                item.options.insert(privilege);
                letters = others;
            }
        }
        const from = std.mem.cutPrefix(u8, letters, "/") orelse return error.InvalidText;
        self.owner, const end = try cutRole(arena, from);
        if (end.len > 0) return error.InvalidText;
        try self.items.append(arena, item);
    }

    /// The name at the start of a text, and what comes behind it.
    fn cutRole(
        arena: Allocator,
        text: []const u8,
    ) Allocator.Error!struct { []const u8, []const u8 } {
        if (text.len == 0 or text[0] != '"') {
            const end = std.mem.findAny(u8, text, "=/") orelse text.len;
            return .{ text[0..end], text[end..] };
        }
        var name: std.ArrayList(u8) = .empty;
        var place: usize = 1;
        while (place < text.len) : (place += 1) {
            if (text[place] == '"') {
                place += 1;
                if (place == text.len or text[place] != '"') break;
            }
            try name.append(arena, text[place]);
        }
        return .{ name.items, text[@min(place, text.len)..] };
    }

    fn writeRole(out: *Writer, name: []const u8) Writer.Error!void {
        const is_plain = for (name) |char| {
            if (!std.ascii.isAlphanumeric(char) and char != '_') break false;
        } else true;
        if (is_plain) return out.writeAll(name);
        try out.writeByte('"');
        for (name) |char| {
            if (char == '"') try out.writeByte('"');
            try out.writeByte(char);
        }
        try out.writeByte('"');
    }
};

// ── Tests ──

const testing = std.testing;

fn expectTexts(expected: []const []const u8, list: *const List) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const texts = try list.texts(arena.allocator());
    try testing.expectEqual(expected.len, texts.len);
    for (expected, texts) |wanted, text| try testing.expectEqualStrings(wanted, text);
}

test "what an object has without a GRANT" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    try expectTexts(&.{"me=arwdDxt/me"}, &try .initial(gpa, .table, "me"));
    try expectTexts(&.{"me=rwU/me"}, &try .initial(gpa, .sequence, "me"));
    try expectTexts(&.{}, &try .initial(gpa, .column, "me"));
    try expectTexts(&.{ "=X/me", "me=X/me" }, &try .initial(gpa, .function, "me"));
    try expectTexts(&.{ "=Tc/me", "me=CTc/me" }, &try .initial(gpa, .database, "me"));
}

test "give and take" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var list: List = try .initial(gpa, .table, "me");
    try list.give(gpa, "reader", .initOne(.select), false);
    try list.give(gpa, "The \"boss\"", Kind.table.all(), true);
    try list.give(gpa, "reader", .initOne(.insert), true);
    try list.give(gpa, "nobody", .empty, false);
    const given = [_][]const u8{
        "me=arwdDxt/me",
        "reader=a*r/me",
        "\"The \"\"boss\"\"\"=a*r*w*d*D*x*t*/me",
    };
    try expectTexts(&given, &list);

    list.take("reader", .initMany(&.{ .insert, .select }), true);
    list.take("The \"boss\"", Kind.table.all(), false);
    list.take("nobody", Kind.table.all(), false);
    try expectTexts(&.{ "me=arwdDxt/me", "reader=ar/me" }, &list);
    list.take("me", Kind.table.all(), false);
    try expectTexts(&.{"reader=ar/me"}, &list);
}

test "a list keeps everything in the file" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var list: List = try .initial(gpa, .schema, "me");
    try list.give(gpa, "x", .initOne(.usage), true);
    try list.give(gpa, everybody, .initOne(.create), false);
    const record = try list.write(gpa);
    const again: List = try .read(gpa, record);
    try testing.expect(again.isSame(&list));
    try testing.expectEqualStrings("me", again.owner);
    try expectTexts(&.{ "me=UC/me", "x=U*/me", "=C/me" }, &again);
    for (1..record.len) |len| {
        const part = List.read(gpa, record[0..len]) catch continue;
        try testing.expect(part.items.items.len < list.items.items.len);
    }
    try testing.expectError(error.InvalidSchemaData, List.read(gpa, ""));
    try testing.expectError(error.InvalidSchemaData, List.read(gpa, "\x02"));
}

test "a list that only tells the owner" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const list: List = try .initialOf(gpa, &.{ .kind = .sequence, .name = "s" }, "ann");
    const record = try list.write(gpa);
    try testing.expectEqualStrings("\x02s\x03\x00ann", record);
    const again: List = try .read(gpa, record);
    try testing.expectEqual(Kind.sequence, again.untouched);
    try expectTexts(&.{"ann=rwU/ann"}, &again);
    for (0..record.len) |len| {
        try testing.expectError(error.InvalidSchemaData, List.read(gpa, record[0..len]));
    }
}

test "the place of a list" {
    const gpa = testing.allocator;
    const column: Place = .{ .kind = .column, .owner = "t", .name = "id" };
    const text = try column.text(gpa);
    defer gpa.free(text);
    try testing.expectEqualStrings("\x00ct\x00id", text);
    const again = Place.ofText(text).?;
    try testing.expectEqual(Kind.column, again.kind);
    try testing.expectEqualStrings("t", again.owner);
    try testing.expectEqualStrings("id", again.name);
    try testing.expectEqual(null, Place.ofText("t:users:reader"));

    const sequence: Place = .{ .kind = .sequence, .name = "s" };
    const other = try sequence.text(gpa);
    defer gpa.free(other);
    try testing.expectEqual(Kind.table, Place.ofText(other).?.kind);
}

test "the words of the privileges" {
    try testing.expectEqual(Privilege.temporary, Privilege.named("temp"));
    try testing.expectEqual(Privilege.temporary, Privilege.named("Temporary"));
    try testing.expectEqual(Privilege.select, Privilege.named("select"));
    try testing.expectEqual(null, Privilege.named("maintain"));
    var letters: [12]u8 = undefined;
    for (&letters, std.enums.values(Privilege)) |*own, privilege| own.* = privilege.letter();
    try testing.expectEqualStrings(Privilege.letters, &letters);
}
