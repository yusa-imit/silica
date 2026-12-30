//! The `options` with which a client connects, such as `-c search_path=app -c TimeZone=UTC`. They
//! are the words of a command line of PostgreSQL, of which only the settings mean something here.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Setting = struct { name: []const u8, value: []const u8 };

/// `arena` owns the texts of the settings.
pub const Iterator = struct {
    arena: Allocator,
    rest: []const u8,

    pub fn next(self: *Iterator) Allocator.Error!?Setting {
        while (try self.nextWord()) |word| {
            const text = if (std.mem.eql(u8, word, "-c"))
                try self.nextWord() orelse return null
            else
                std.mem.cutPrefix(u8, word, "-c") orelse
                    std.mem.cutPrefix(u8, word, "--") orelse continue;
            const name, const value = std.mem.cutScalar(u8, text, '=') orelse continue;
            const known_name = try self.arena.dupe(u8, name);
            std.mem.replaceScalar(u8, known_name, '-', '_');
            return .{ .name = known_name, .value = value };
        }
        return null;
    }

    /// A backslash takes the character behind it as it is, also a blank.
    fn nextWord(self: *Iterator) Allocator.Error!?[]const u8 {
        self.rest = std.mem.trimStart(u8, self.rest, &std.ascii.whitespace);
        if (self.rest.len == 0) return null;
        var word: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < self.rest.len and !std.ascii.isWhitespace(self.rest[i])) : (i += 1) {
            if (self.rest[i] == '\\' and i + 1 < self.rest.len) i += 1;
            try word.append(self.arena, self.rest[i]);
        }
        self.rest = self.rest[i..];
        return word.items;
    }
};

test "the settings in the options of a client" {
    const testing = std.testing;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const text = " -c search_path=app,public  -csearch_path=\\ a\\\\b --statement-timeout=5s " ++
        "-B 7 -c nothing -c app.user= --x=y=z\t-c";
    const wanted = [_]Setting{
        .{ .name = "search_path", .value = "app,public" },
        .{ .name = "search_path", .value = " a\\b" },
        .{ .name = "statement_timeout", .value = "5s" },
        .{ .name = "app.user", .value = "" },
        .{ .name = "x", .value = "y=z" },
    };
    var options: Iterator = .{ .arena = arena.allocator(), .rest = text };
    for (&wanted) |*setting| {
        const found = (try options.next()).?;
        try testing.expectEqualStrings(setting.name, found.name);
        try testing.expectEqualStrings(setting.value, found.value);
    }
    try testing.expectEqual(null, try options.next());
    var none: Iterator = .{ .arena = arena.allocator(), .rest = "" };
    try testing.expectEqual(null, try none.next());
}
