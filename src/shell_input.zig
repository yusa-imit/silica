//! Where the shell gets its lines: from somebody who types, from a file or from another program.
//! Who types can edit a text of several lines, and get back what was typed before.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

const sailor = @import("sailor");
const Database = @import("silica").Database;

const stop_key = @import("stop_key.zig");
const typing = @import("typing.zig");

pub const Prompts = struct {
    first: []const u8,
    /// For the lines behind the first one of a text.
    next: []const u8,
};

pub const Input = struct {
    gpa: Allocator,
    is_typed: bool,
    buffer: [8192]u8,
    stdin: Io.File.Reader,
    line: Io.Writer.Allocating,
    /// Null without a terminal that can move its cursor.
    editor: ?sailor.repl.Repl = null,
    /// What came from the editor last, and the place of the next line in it.
    text: []const u8 = "",
    place: usize = 0,

    /// `db` and `self` have to stay where they are up to `close`.
    pub fn open(self: *Input, init: std.process.Init, db: *Database, is_typed: bool) !void {
        self.* = .{
            .gpa = init.gpa,
            .is_typed = is_typed,
            .buffer = undefined, // SAFETY: the reader fills what it gives.
            .stdin = Io.File.stdin().reader(init.io, &self.buffer),
            .line = .init(init.gpa),
        };
        if (!is_typed or !try canEdit(init)) return;
        typing.database = db;
        self.editor = try .init(init.gpa, init.environ_map, init.io, .{
            .history_file = try historyPath(init),
            .is_secret = typing.isForgotten,
            .completer = typing.complete,
        });
    }

    pub fn close(self: *Input) void {
        if (self.editor) |*editor| editor.deinit();
        self.gpa.free(self.text);
        self.line.deinit();
        typing.database = null;
    }

    /// The next line without its end, up to the next call. Null at the end of the input. `is_whole`
    /// says that a text begins with the line, which can have several and goes up to the end of a
    /// statement.
    pub fn next(self: *Input, out: *Io.Writer, prompts: Prompts, is_whole: bool) !?[]const u8 {
        stop_key.forget();
        if (self.editor) |*editor| {
            if (!self.hasMore()) {
                editor.config.prompt = if (is_whole) prompts.first else prompts.next;
                editor.config.continuation_prompt = prompts.next;
                editor.config.validator = if (is_whole) typing.isComplete else null;
                const text = try editor.readLine(out) orelse return null;
                self.gpa.free(self.text);
                self.text = text;
                self.place = 0;
            }
            return self.nextOfText();
        }
        if (self.is_typed) {
            try out.writeAll(if (is_whole) prompts.first else prompts.next);
            try out.flush();
        }
        return if (try readLine(&self.stdin.interface, &self.line)) self.line.written() else null;
    }

    /// Whether there are lines that were typed already, or pasted.
    pub fn hasMore(self: *const Input) bool {
        return self.place < self.text.len;
    }

    fn nextOfText(self: *Input) []const u8 {
        const rest = self.text[self.place..];
        const end = std.mem.findScalar(u8, rest, '\n') orelse rest.len;
        self.place = @min(self.place + end + 1, self.text.len);
        return rest[0..end];
    }
};

fn canEdit(init: std.process.Init) !bool {
    if (!try Io.File.stdout().isTty(init.io)) return false;
    if (builtin.os.tag == .windows) return true;
    const terminal = init.environ_map.get("TERM") orelse return false;
    return terminal.len > 0 and !std.mem.eql(u8, terminal, "dumb");
}

/// Null if nothing is to be kept.
fn historyPath(init: std.process.Init) !?[]const u8 {
    if (init.environ_map.get("SILICA_HISTORY")) |path| return if (path.len > 0) path else null;
    const variable = if (builtin.os.tag == .windows) "USERPROFILE" else "HOME";
    const home = init.environ_map.get(variable) orelse return null;
    return try std.fs.path.join(init.arena.allocator(), &.{ home, ".silica_history" });
}

/// Reads the next line, of any length, without its '\n'. False at the end of the input.
pub fn readLine(reader: *Io.Reader, line: *Io.Writer.Allocating) !bool {
    line.clearRetainingCapacity();
    const length = try reader.streamDelimiterEnding(&line.writer, '\n');
    const has_end = reader.bufferedLen() > 0;
    if (has_end) reader.toss(1);
    return has_end or length > 0;
}

test "a line that is longer than the buffer of the reader" {
    const testing = std.testing;
    var line: Io.Writer.Allocating = .init(testing.allocator);
    defer line.deinit();
    var reader: Io.Reader = .fixed("a b \n\nlast");
    try testing.expect(try readLine(&reader, &line));
    try testing.expectEqualStrings("a b ", line.written());
    try testing.expect(try readLine(&reader, &line));
    try testing.expectEqualStrings("", line.written());
    try testing.expect(try readLine(&reader, &line));
    try testing.expectEqualStrings("last", line.written());
    try testing.expect(!try readLine(&reader, &line));
}
