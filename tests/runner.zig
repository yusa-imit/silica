//! Runs a part of the tests of a program, so that several processes can share them.
//!
//! `--shard=1/4` takes the tests 1, 5, 9 and so on. For the rest, it does what the test runner of
//! Zig does: the build system asks it for the names of its tests, and for one test after the other.

const builtin = @import("builtin");

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const testing = std.testing;

pub const std_options: std.Options = .{ .logFn = log };

var errors_logged: u32 = 0;

fn log(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    if (level == .err) errors_logged += 1;
    if (@backingInt(level) > @backingInt(testing.log_level)) return;
    const prefix = "[" ++ @tagName(scope) ++ "] (" ++ @tagName(level) ++ "): ";
    std.debug.print(prefix ++ format ++ "\n", args);
}

const Shard = struct {
    number: u32 = 0,
    count: u32 = 1,

    fn parse(text: []const u8) !Shard {
        const number, const count = std.mem.cutScalar(u8, text, '/') orelse
            return error.InvalidShard;
        const shard: Shard = .{
            .number = try std.fmt.parseInt(u32, number, 10),
            .count = try std.fmt.parseInt(u32, count, 10),
        };
        return if (shard.number < shard.count) shard else error.InvalidShard;
    }

    fn testCount(shard: Shard) usize {
        return (builtin.test_functions.len + shard.count - 1 - shard.number) / shard.count;
    }

    fn testAt(shard: Shard, index: usize) std.builtin.TestFn {
        return builtin.test_functions[index * shard.count + shard.number];
    }
};

pub fn main(init: std.process.Init.Minimal) !void {
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    var shard: Shard = .{};
    for ((try init.args.toSlice(arena.allocator()))[1..]) |arg| {
        if (std.mem.cutPrefix(u8, arg, "--shard=")) |text| shard = try .parse(text);
        if (std.mem.cutPrefix(u8, arg, "--seed=")) |text| {
            testing.random_seed = try std.fmt.parseInt(u32, text, 0);
        }
    }

    const io = Io.Threaded.global_single_threaded.io();
    var input_buffer: [4096]u8 = undefined;
    var output_buffer: [4096]u8 = undefined;
    var input: Io.File.Reader = .initStreaming(.stdin(), io, &input_buffer);
    var output: Io.File.Writer = .initStreaming(.stdout(), io, &output_buffer);
    var server: std.zig.Server = .{ .in = &input.interface, .out = &output.interface };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);
    while (true) {
        const header = try server.receiveMessage();
        switch (header.tag) {
            .exit => return,
            .query_test_metadata => try tellNames(&server, arena.allocator(), shard),
            .run_test => {
                const index = try server.receiveBody_u32();
                try server.serveStringMessage(.test_started, "");
                try server.serveTestResults(run(init, shard.testAt(index), index));
            },
            else => return error.UnknownMessage,
        }
    }
}

fn tellNames(server: *std.zig.Server, arena: Allocator, shard: Shard) !void {
    var text: std.ArrayList(u8) = .empty;
    try text.append(arena, 0); // The place 0 is for no name.
    const names = try arena.alloc(u32, shard.testCount());
    for (names, 0..) |*name, i| {
        name.* = @intCast(text.items.len);
        try text.appendSlice(arena, shard.testAt(i).name);
        try text.append(arena, 0);
    }
    const no_panics = try arena.alloc(u32, names.len);
    @memset(no_panics, 0);
    try server.serveTestMetadata(.{
        .names = names,
        .expected_panic_msgs = no_panics,
        .string_bytes = text.items,
    });
}

fn run(
    init: std.process.Init.Minimal,
    own: std.builtin.TestFn,
    index: u32,
) std.zig.Server.Message.TestResults {
    testing.environ = init.environ;
    testing.allocator_instance = .init(std.heap.page_allocator, .{
        .canary = 0xc3a701ba,
        .check_write_after_free = true,
    });
    testing.io_instance = .init(testing.allocator, .{
        .argv0 = .init(init.args),
        .environ = init.environ,
    });
    errors_logged = 0;
    const Status = std.zig.Server.Message.TestResults.Status;
    const status: Status = if (own.func()) |_| .pass else |err| status: {
        if (err == error.SkipZigTest) break :status .skip;
        if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
        break :status .fail;
    };
    testing.io_instance.deinit();
    const leaks = testing.allocator_instance.deinit();
    return .{ .index = index, .flags = .{
        .status = status,
        .fuzz = false,
        .log_err_count = std.math.lossyCast(@FieldType(Flags, "log_err_count"), errors_logged),
        .leak_count = std.math.lossyCast(@FieldType(Flags, "leak_count"), leaks),
    } };
}

const Flags = @FieldType(std.zig.Server.Message.TestResults, "flags");
