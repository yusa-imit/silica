//! What a database contains after it was closed and opened again, with each session in a new
//! process. See `session.zig` for why.

const std = @import("std");
const session_exe = @import("options").session_exe;
const Io = std.Io;
const allocator = std.testing.allocator;
const io = std.testing.io;

const Fixture = struct {
    tmp: std.testing.TmpDir,
    dir_path: [:0]u8,

    fn init() !Fixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        return .{ .tmp = tmp, .dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator) };
    }

    fn deinit(self: *Fixture) void {
        allocator.free(self.dir_path);
        self.tmp.cleanup();
    }

    /// Run a script in a new process and expect its output: one line per statement.
    fn session(
        self: *Fixture,
        options: []const []const u8,
        script: []const u8,
        expected: []const u8,
    ) !void {
        const output = try self.run(options, script);
        defer allocator.free(output);
        try std.testing.expectEqualStrings(expected, std.mem.trimEnd(u8, output, "\n"));
    }

    /// Run a script of which only the last line of the output matters.
    fn sessionLast(
        self: *Fixture,
        options: []const []const u8,
        script: []const u8,
        expected: []const u8,
    ) !void {
        const output = try self.run(options, script);
        defer allocator.free(output);
        const lines = std.mem.trimEnd(u8, output, "\n");
        const last = if (std.mem.findScalarLast(u8, lines, '\n')) |i| lines[i + 1 ..] else lines;
        try std.testing.expectEqualStrings(expected, last);
    }

    /// Caller owns the returned output.
    fn run(self: *Fixture, options: []const []const u8, script: []const u8) ![]u8 {
        try self.tmp.dir.writeFile(io, .{ .sub_path = "script.sql", .data = script });
        const script_path = try std.fs.path.join(allocator, &.{ self.dir_path, "script.sql" });
        defer allocator.free(script_path);
        const database_path = try std.fs.path.join(allocator, &.{ self.dir_path, "test.db" });
        defer allocator.free(database_path);

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(allocator);
        try argv.appendSlice(allocator, &.{ session_exe, database_path, script_path });
        try argv.appendSlice(allocator, options);

        const result = try std.process.run(allocator, io, .{
            .argv = argv.items,
            .timeout = .{ .duration = .{ .raw = .fromSeconds(120), .clock = .awake } },
        });
        defer allocator.free(result.stderr);
        errdefer allocator.free(result.stdout);
        if (!std.meta.eql(result.term, .{ .exited = 0 })) {
            std.debug.print("{any}\n{s}\n{s}\n", .{ result.term, result.stdout, result.stderr });
            return error.SessionFailed;
        }
        return result.stdout;
    }
};

/// A script with one line per number, for tests that need many statements.
const Script = struct {
    text: std.ArrayList(u8) = .empty,

    fn deinit(self: *Script) void {
        self.text.deinit(allocator);
    }

    fn add(self: *Script, comptime format: []const u8, args: anytype) !void {
        try self.text.print(allocator, format ++ "\n", args);
    }

    /// `{d}` in the format is the number.
    fn addForEach(self: *Script, comptime format: []const u8, first: usize, last: usize) !void {
        for (first..last + 1) |i| try self.add(format, .{i});
    }
};

// ── Transaction IDs ─────────────────────────────

test "DELETE and UPDATE change rows that another process has written" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var setup: Script = .{};
    defer setup.deinit();
    try setup.add("CREATE TABLE t (id INTEGER, v TEXT)", .{});
    try setup.addForEach("INSERT INTO t VALUES ({d}, 'old')", 1, 5);
    try setup.add("SELECT count(*) FROM t", .{});
    try fixture.sessionLast(&.{}, setup.text.items, "rows 5");

    try fixture.session(&.{},
        \\DELETE FROM t WHERE id = 5
        \\UPDATE t SET v = 'new' WHERE id = 4
        \\BEGIN
        \\SELECT id, v FROM t
        \\COMMIT
    ,
        \\ok 1
        \\ok 1
        \\ok 0
        \\rows 1|old;2|old;3|old;4|new
        \\ok 0
    );
    try fixture.session(&.{}, "SELECT id, v FROM t", "rows 1|old;2|old;3|old;4|new");
}

test "DELETE and UPDATE change rows in a file of v1.0.x, which has no transaction ID in it" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    var setup: Script = .{};
    defer setup.deinit();
    try setup.add("CREATE TABLE a (id INTEGER)", .{});
    try setup.add("CREATE TABLE b (id INTEGER)", .{});
    try setup.add("INSERT INTO a VALUES (1)", .{});
    try setup.addForEach("INSERT INTO b VALUES ({d})", 1, 100);
    try setup.add("SELECT count(*) FROM b", .{});
    try fixture.sessionLast(&.{}, setup.text.items, "rows 100");

    // v1.0.x writes zeros to this part of the header.
    {
        const file = try fixture.tmp.dir.openFile(io, "test.db", .{ .mode = .read_write });
        defer file.close(io);
        try file.writePositionalAll(io, &.{ 0, 0, 0, 0 }, 56);
    }
    try fixture.session(&.{},
        \\DELETE FROM b WHERE id > 2
        \\UPDATE a SET id = 7
        \\SELECT id FROM b
    ,
        \\ok 98
        \\ok 1
        \\rows 1;2
    );
    try fixture.session(&.{},
        \\DELETE FROM b
        \\SELECT id FROM a
    ,
        \\ok 2
        \\rows 7
    );
}

test "transaction IDs go on after a process that was killed" {
    var fixture = try Fixture.init();
    defer fixture.deinit();

    try fixture.session(&.{ "wal", "kill" },
        \\CREATE TABLE t (id INTEGER)
        \\INSERT INTO t VALUES (1), (2), (3)
    ,
        \\ok 0
        \\ok 3
    );
    for (0..3) |_| {
        try fixture.session(&.{ "wal", "kill" },
            \\UPDATE t SET id = id + 1
            \\DELETE FROM t WHERE id = 100
        ,
            \\ok 3
            \\ok 0
        );
    }
    try fixture.session(&.{"wal"}, "SELECT id FROM t", "rows 4;5;6");
}
