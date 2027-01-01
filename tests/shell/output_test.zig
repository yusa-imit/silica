//! What the shell writes to a file that others write to as well.

const std = @import("std");
const allocator = std.testing.allocator;
const io = std.testing.io;

const shell_exe = @import("options").shell_exe;

test "answers and errors in one file come after each other" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "input",
        .data = "SELECT 1 AS a;\nSELECT 1 / 0;\nSELECT 2 AS b;\n",
    });
    const input = try tmp.dir.openFile(io, "input", .{});
    defer input.close(io);
    const output = try tmp.dir.createFile(io, "output", .{ .read = true });
    defer output.close(io);
    // As in `{ date; silica ...; } > output 2>&1`.
    try output.writeStreamingAll(io, "before\n");

    var shell = try std.process.spawn(io, .{
        .argv = &.{ shell_exe, ":memory:", "--csv" },
        .stdin = .{ .file = input },
        .stdout = .{ .file = output },
        .stderr = .{ .file = output },
    });
    const term = try shell.wait(io);
    try std.testing.expectEqual(1, term.exited);

    const text = try tmp.dir.readFileAlloc(io, "output", allocator, .unlimited);
    defer allocator.free(text);
    try std.testing.expectEqualStrings("before\na\n1\nerror: division by zero\nb\n2\n", text);
}

test "a command of .system can write much, to stdout and to stderr" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "input",
        .data =
        \\SELECT 1 AS a;
        \\.system yes | head -c 3000000; yes n | head -c 300000 >&2; echo end
        \\SELECT 2 AS b;
        \\
        ,
    });
    const input = try tmp.dir.openFile(io, "input", .{});
    defer input.close(io);
    const output = try tmp.dir.createFile(io, "output", .{});
    defer output.close(io);
    const errors = try tmp.dir.createFile(io, "errors", .{});
    defer errors.close(io);
    var shell = try std.process.spawn(io, .{
        .argv = &.{ shell_exe, ":memory:", "--csv" },
        .stdin = .{ .file = input },
        .stdout = .{ .file = output },
        .stderr = .{ .file = errors },
    });
    const term = try shell.wait(io);
    try std.testing.expectEqual(0, term.exited);

    const text = try tmp.dir.readFileAlloc(io, "output", allocator, .unlimited);
    defer allocator.free(text);
    try std.testing.expectEqual("a\n1\nend\nb\n2\n".len + 3_000_000, text.len);
    try std.testing.expectStringStartsWith(text, "a\n1\ny\ny\n");
    try std.testing.expectStringEndsWith(text, "y\ny\nend\nb\n2\n");
    const complaints = try tmp.dir.statFile(io, "errors", .{});
    try std.testing.expectEqual(300_000, complaints.size);
}

test "a separator, a text for NULL and the prompts stay until they are changed" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "input",
        .data =
        \\.separator ;
        \\.nullvalue none
        \\.prompt first> next>
        \\SELECT 1 AS a, NULL AS b;
        \\.show
        \\SELECT 'a longer text than the lines before this one' AS a, NULL AS b;
        \\
        ,
    });
    const input = try tmp.dir.openFile(io, "input", .{});
    defer input.close(io);
    const output = try tmp.dir.createFile(io, "output", .{});
    defer output.close(io);
    var shell = try std.process.spawn(io, .{
        .argv = &.{ shell_exe, ":memory:", "--csv" },
        .stdin = .{ .file = input },
        .stdout = .{ .file = output },
        .stderr = .{ .file = output },
    });
    const term = try shell.wait(io);
    try std.testing.expectEqual(0, term.exited);

    const text = try tmp.dir.readFileAlloc(io, "output", allocator, .unlimited);
    defer allocator.free(text);
    errdefer std.log.err("the output is {s}", .{text});
    try std.testing.expect(std.mem.find(u8, text, "a;b\n1;none\n") != null);
    try std.testing.expect(std.mem.find(u8, text, "prompt: \"first>\" \"next>\"\n") != null);
    try std.testing.expectStringEndsWith(
        text,
        "a;b\na longer text than the lines before this one;none\n",
    );
}
