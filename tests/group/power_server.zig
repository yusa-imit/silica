//! The server on a disk that is a model, so that its power can go off (`synod_failures.power`).
//!
//!     power-server server OPTIONS... DIR/data/DATABASE

const std = @import("std");
const cli = @import("silica-cli");
const failures = @import("synod_failures");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const path = std.fs.path.dirname(args[args.len - 1]) orelse return error.Usage;
    return failures.power.run(cli.main, init, path);
}
