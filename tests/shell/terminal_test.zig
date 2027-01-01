//! The shell on a terminal, where somebody types.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const testing = std.testing;
const io = testing.io;

const shell_exe = @import("options").shell_exe;

/// The program has one end of it, and the test the other.
const Terminal = struct {
    master: std.Io.File,
    slave: std.Io.File,

    fn open() !Terminal {
        const dir = std.Io.Dir.cwd();
        const master = try dir.openFile(io, "/dev/ptmx", .{ .mode = .read_write });
        errdefer master.close(io);
        var is_locked: c_int = 0;
        try control(master, linux.T.IOCSPTLCK, @intFromPtr(&is_locked));
        var number: c_uint = 0;
        try control(master, linux.T.IOCGPTN, @intFromPtr(&number));
        var size: std.posix.winsize = .{ .row = 24, .col = 80, .xpixel = 0, .ypixel = 0 };
        try control(master, linux.T.IOCSWINSZ, @intFromPtr(&size));
        var buffer: [32]u8 = undefined; // SAFETY: `bufPrint` fills what it returns.
        const path = try std.fmt.bufPrint(&buffer, "/dev/pts/{d}", .{number});
        return .{
            .master = master,
            .slave = try dir.openFile(io, path, .{ .mode = .read_write }),
        };
    }

    fn control(file: std.Io.File, request: u32, argument: usize) !void {
        const result = linux.ioctl(file.handle, request, argument);
        if (linux.errno(result) != .SUCCESS) return error.SkipZigTest;
    }
};

/// Types `keys` when the shell asks for something, one after the other. Returns what the terminal
/// has got up to the end.
fn typeInto(gpa: std.mem.Allocator, history: []const u8, keys: []const []const u8) ![]u8 {
    const terminal: Terminal = try .open();
    defer terminal.master.close(io);
    var environ: std.process.Environ.Map = .init(gpa);
    defer environ.deinit();
    try environ.put("TERM", "xterm");
    try environ.put("SILICA_HISTORY", history);
    var shell = try std.process.spawn(io, .{
        .argv = &.{ shell_exe, ":memory:" },
        .environ_map = &environ,
        .stdin = .{ .file = terminal.slave },
        .stdout = .{ .file = terminal.slave },
        .stderr = .{ .file = terminal.slave },
    });
    // Then a read gets an error when the shell has ended.
    terminal.slave.close(io);
    var shown: std.ArrayList(u8) = .empty;
    errdefer shown.deinit(gpa);
    var typed: usize = 0;
    var seen: usize = 0;
    var buffer: [4096]u8 = undefined; // SAFETY: `readStreaming` fills what is read of it.
    while (readSoon(terminal.master, &buffer)) |length| {
        try shown.appendSlice(gpa, buffer[0..length]);
        // The editor writes the prompt again with each key, and turns this on once for each text.
        const place = std.mem.findPos(u8, shown.items, seen, "\x1b[?2004h") orelse continue;
        seen = place + 1;
        if (typed == keys.len) continue;
        try terminal.master.writeStreamingAll(io, keys[typed]);
        typed += 1;
    } else |err| if (err == error.Timeout) {
        std.debug.print("no more after {d} texts: {s}\n", .{ typed, shown.items });
        shell.kill(io);
        return err;
    }
    const term = try shell.wait(io);
    try testing.expectEqual(0, term.exited);
    try testing.expectEqual(keys.len, typed);
    return shown.toOwnedSlice(gpa);
}

fn readSoon(file: std.Io.File, buffer: []u8) !usize {
    var files = [_]std.posix.pollfd{.{
        .fd = file.handle,
        .events = std.posix.POLL.IN,
        .revents = 0,
    }};
    if (try std.posix.poll(&files, 60_000) == 0) return error.Timeout;
    return file.readStreaming(io, &.{buffer});
}

fn expectShown(shown: []const u8, text: []const u8) !void {
    if (std.mem.find(u8, shown, text) != null) return;
    std.debug.print("not there: {s}\n{s}\n", .{ text, shown });
    return error.TestExpectedShown;
}

test "a statement can be edited, repeated and completed" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const history = try std.fs.path.join(gpa, &.{ root, "history" });
    defer gpa.free(history);

    const first = try typeInto(gpa, history, &.{
        // Enter goes to the next line up to the end of the statement.
        "CREATE TABLE cities (id INTEGER,\r  title TEXT);\r",
        "INSERT INTO cit\t VALUES (1, '서울');\r",
        // Up, and left before the semicolon.
        "\x1b[A\x1b[D, (2, 'Bern')\r",
        "SEL\t id, tit\t || '!' AS loud FROM cities;\r",
        "CREATE ROLE ann PASSWORD 'secret';\r",
        // A paste: the rows of COPY come behind it.
        "\x1b[200~COPY cities FROM STDIN;\n3\tOslo\n\\.\nSELECT count(*) AS n FROM cities;\x1b[201~\r",
        ".quit\r",
    });
    defer gpa.free(first);
    try expectShown(first, "서울!");
    try expectShown(first, "Bern!");
    try expectShown(first, "CREATE ROLE");
    try expectShown(first, "\xe2\x94\x82 4 \xe2\x94\x82");
    try expectShown(first, "Bye!");

    // The next shell has them too, but no password.
    const second = try typeInto(gpa, history, &.{"\x1b[A\x1b[A\x1b[A\x03\x04"});
    defer gpa.free(second);
    try expectShown(second, "SELECT id, title || '!' AS loud FROM cities;");
    const kept = try tmp.dir.readFileAlloc(io, "history", gpa, .unlimited);
    defer gpa.free(kept);
    try testing.expect(std.mem.find(u8, kept, "secret") == null);
    try testing.expect(std.mem.find(u8, kept, "Bern") != null);
}
