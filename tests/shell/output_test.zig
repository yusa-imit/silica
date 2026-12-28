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
