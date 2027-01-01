//! The statements for whoever looks after a group of servers (`group.zig`). PostgreSQL has nothing
//! like them, so they are named as in zoltraak:
//!
//!     RAFT STATUS                       The servers, as the one that is asked sees them
//!     RAFT ADD 4=10.0.0.4:5433          Take a server in, or tell where it is now
//!     RAFT REMOVE 2                     Go on without a server
//!
//! What comes after ADD or REMOVE can be in quotes. `RAFT ADD` and `RAFT REMOVE` are for the
//! server that leads. A new server gets a vote when it has all the data, and one that goes stays
//! in the list until the others do without it.

const std = @import("std");
const silica = @import("silica");
const synod = @import("synod");
const group_mod = @import("group.zig");

const Allocator = std.mem.Allocator;
const Column = silica.typing.Column;
const Group = group_mod.Group;
const Node = synod.group.Node;
const Value = silica.executor.Value;

pub const Statement = union(enum) {
    status,
    add: Node,
    remove: u32,

    /// Precondition: `sql` begins with RAFT. The result borrows from it.
    pub fn parse(sql: []const u8) error{ ParseError, InvalidNodes }!Statement {
        const trimmed = std.mem.trim(u8, sql, " \t\r\n;");
        var words = std.mem.tokenizeAny(u8, trimmed, " \t\r\n");
        _ = words.next();
        const verb = words.next() orelse return error.ParseError;
        const argument = std.mem.trim(u8, words.next() orelse "", "'");
        if (words.next() != null) return error.ParseError;
        if (std.ascii.eqlIgnoreCase(verb, "STATUS")) {
            return if (argument.len == 0) .status else error.ParseError;
        }
        if (argument.len == 0) return error.ParseError;
        if (std.ascii.eqlIgnoreCase(verb, "REMOVE")) {
            const id = std.fmt.parseInt(u32, argument, 10) catch return error.ParseError;
            return .{ .remove = id };
        }
        if (!std.ascii.eqlIgnoreCase(verb, "ADD")) return error.ParseError;
        const node: Node = try .parse(argument);
        return if (node.state == .member) .{ .add = node } else error.InvalidNodes;
    }

    /// What the rows have, or null if there are none.
    pub fn columnsOf(self: *const Statement) ?[]const Column {
        return if (self.* == .status) &status_columns else null;
    }
};

const status_columns = [_]Column{
    .{ .name = "id", .type = .{ .column_type = .integer } },
    .{ .name = "address", .type = .{ .column_type = .text } },
    .{ .name = "role", .type = .{ .column_type = .text } },
    .{ .name = "membership", .type = .{ .column_type = .text } },
    .{ .name = "is_this", .type = .{ .column_type = .boolean } },
    .{ .name = "is_there", .type = .{ .column_type = .boolean } },
    .{ .name = "log_index", .type = .{ .column_type = .integer } },
};

/// Does it, and returns the rows of `RAFT STATUS`.
pub fn run(arena: Allocator, group: *Group, statement: *const Statement) ![]const []const Value {
    switch (statement.*) {
        .status => return status(arena, group),
        .add => |*node| try group.addServer(node),
        .remove => |id| try group.removeServer(id),
    }
    return &.{};
}

fn status(arena: Allocator, group: *Group) ![]const []const Value {
    const servers = try group.viewServers(arena);
    const rows = try arena.alloc([]const Value, servers.len);
    for (rows, servers) |*row, *server| {
        row.* = try arena.dupe(Value, &.{
            .{ .integer = server.id },
            .{ .text = try std.fmt.allocPrint(arena, "{s}:{d}", .{ server.host, server.port }) },
            .{ .text = if (server.is_leader) "leader" else "follower" },
            .{ .text = @tagName(server.membership) },
            .{ .boolean = server.is_this },
            if (server.is_there) |is_there| .{ .boolean = is_there } else .null_value,
            if (server.log_index) |index| .{ .integer = @intCast(index) } else .null_value,
        });
    }
    return rows;
}

test "the statements for a group of servers" {
    const testing = std.testing;
    try testing.expectEqual(Statement.status, try Statement.parse("raft status;"));
    try testing.expectEqual(Statement{ .remove = 3 }, try Statement.parse("RAFT REMOVE 3"));
    const added = try Statement.parse(" RAFT  ADD '4=db-4:5433' ;\n");
    try testing.expectEqual(4, added.add.id);
    try testing.expectEqualStrings("db-4", added.add.host);
    try testing.expectEqual(15433, added.add.group_port);
    for ([_][]const u8{
        "RAFT", "RAFT STATUS 1", "RAFT ADD", "RAFT REMOVE x", "RAFT DROP 1", "RAFT REMOVE 1 2",
    }) |wrong| {
        try testing.expectError(error.ParseError, Statement.parse(wrong));
    }
    for ([_][]const u8{ "RAFT ADD 4", "RAFT ADD +4=a:1", "RAFT ADD 4=a" }) |wrong| {
        try testing.expectError(error.InvalidNodes, Statement.parse(wrong));
    }
}
