//! What Parse has made of the text of a statement.
//!
//! Most drivers send the text each time that they run a statement, as an unnamed one, and few have
//! more than some dozens of them. So a connection keeps the last ones (`Recent`): as long as the
//! tables that a statement names are the same, neither its types nor its plan have to be found
//! again.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const silica = @import("silica");

const AstArena = silica.ast.AstArena;
const Column = silica.typing.Column;
const Footprint = silica.catalog.Footprint;
const PreparedStatement = silica.engine.PreparedStatement;

pub const Statement = struct {
    /// Owns everything else.
    arena: AstArena,
    query: []const u8 = "",
    /// Whether the text has no statement at all, which the protocol allows.
    is_empty: bool = false,
    /// What the client has said about the types of the parameters.
    given_oids: []const i32 = &.{},
    parameter_oids: []const i32 = &.{},
    /// Null if the statement gives no rows.
    columns: ?[]const Column = null,
    basis: ?*Basis = null,

    pub fn deinit(self: *Statement) void {
        if (self.basis) |basis| basis.release();
        self.arena.deinit();
    }

    /// Whether a plan is there that the statement can use again.
    fn hasPlan(self: *const Statement) bool {
        const basis = self.basis orelse return false;
        return basis.prepared != null;
    }

    fn memory(self: *const Statement) usize {
        var total = self.arena.memory();
        const basis = self.basis orelse return total;
        total += basis.arena.queryCapacity();
        if (basis.prepared) |*prepared| total += prepared.memory();
        return total;
    }
};

/// What the columns of a statement rest on, and its plan. The statement and its portals share it.
pub const Basis = struct {
    gpa: Allocator,
    user_count: u32 = 1,
    /// Owns the footprint.
    arena: std.heap.ArenaAllocator,
    footprint: Footprint,
    /// Of the last portal with a plan.
    prepared: ?PreparedStatement = null,

    pub fn create(gpa: Allocator) error{OutOfMemory}!*Basis {
        const self = try gpa.create(Basis);
        self.* = .{ .gpa = gpa, .arena = .init(gpa), .footprint = undefined };
        self.footprint = .{ .arena = self.arena.allocator() };
        return self;
    }

    pub fn share(self: *Basis) *Basis {
        self.user_count += 1;
        return self;
    }

    pub fn release(self: *Basis) void {
        self.user_count -= 1;
        if (self.user_count > 0) return;
        if (self.prepared) |*prepared| prepared.close();
        self.arena.deinit();
        self.gpa.destroy(self);
    }
};

/// The unnamed statements that a client has run last, and can send again.
pub const Recent = struct {
    /// The last one is the one that was used last.
    entries: std.ArrayList(Entry) = .empty,
    memory: usize = 0,

    const Entry = struct { statement: Statement, memory: usize };

    /// More of them take longer to look through than the plan of a short one.
    const max_count = 64;
    const max_memory = 1024 * 1024;

    pub fn deinit(self: *Recent, gpa: Allocator) void {
        self.clear();
        self.entries.deinit(gpa);
    }

    pub fn clear(self: *Recent) void {
        for (self.entries.items) |*entry| entry.statement.deinit();
        self.entries.clearRetainingCapacity();
        self.memory = 0;
    }

    /// Takes over the statement.
    pub fn keep(self: *Recent, gpa: Allocator, given: Statement) void {
        var statement = given;
        const memory = statement.memory();
        if (!statement.hasPlan() or memory > max_memory) return statement.deinit();
        while (self.entries.items.len >= max_count or self.memory + memory > max_memory) {
            var oldest = self.remove(0);
            oldest.deinit();
        }
        self.entries.append(gpa, .{ .statement = statement, .memory = memory }) catch
            return statement.deinit();
        self.memory += memory;
    }

    /// The caller owns the statement, and has to look whether it still holds.
    pub fn take(self: *Recent, query: []const u8, given_oids: []const i32) ?Statement {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const known = &self.entries.items[i].statement;
            if (!std.mem.eql(u8, known.query, query)) continue;
            if (std.mem.eql(i32, known.given_oids, given_oids)) return self.remove(i);
        }
        return null;
    }

    fn remove(self: *Recent, index: usize) Statement {
        const entry = self.entries.orderedRemove(index);
        assert(self.memory >= entry.memory);
        self.memory -= entry.memory;
        return entry.statement;
    }
};

const testing = std.testing;
const Database = silica.engine.Database;

fn testStatement(db: *Database, query: []const u8) !Statement {
    var statement: Statement = .{ .arena = .init(testing.allocator) };
    errdefer statement.deinit();
    statement.query = try statement.arena.allocator().dupe(u8, query);
    statement.basis = try .create(testing.allocator);
    statement.basis.?.prepared = try db.prepareFor(testing.allocator, query, &.{});
    return statement;
}

test "the statements that a client has not run for the longest time go first" {
    const gpa = testing.allocator;
    var db: Database = try .open(testing.io, gpa, ":memory:", .{});
    defer db.close();
    var recent: Recent = .{};
    defer recent.deinit(gpa);

    var buffer: [32]u8 = undefined;
    for (0..Recent.max_count + 2) |i| {
        const query = try std.fmt.bufPrint(&buffer, "SELECT {d}", .{i});
        recent.keep(gpa, try testStatement(&db, query));
        // The first one is in use all the time.
        recent.keep(gpa, recent.take("SELECT 0", &.{}).?);
    }
    try testing.expectEqual(Recent.max_count, recent.entries.items.len);
    try testing.expectEqual(null, recent.take("SELECT 1", &.{}));
    try testing.expectEqual(null, recent.take("SELECT 2", &.{}));
    for ([_][]const u8{ "SELECT 0", "SELECT 3" }) |query| {
        var statement = recent.take(query, &.{}).?;
        defer statement.deinit();
        try testing.expectEqualStrings(query, statement.query);
        try testing.expectEqual(null, recent.take(query, &.{}));
    }
}

test "long statements leave room for few others" {
    const gpa = testing.allocator;
    var db: Database = try .open(testing.io, gpa, ":memory:", .{});
    defer db.close();
    var recent: Recent = .{};
    defer recent.deinit(gpa);

    const buffer = try gpa.alloc(u8, Recent.max_memory);
    defer gpa.free(buffer);
    for (1..20) |i| {
        // Each is there more than once: in the statement and in its plan.
        const query = try std.fmt.bufPrint(buffer, "SELECT {d} {s: >[2]}", .{ i, "", 50_000 });
        recent.keep(gpa, try testStatement(&db, query));
        try testing.expect(recent.entries.items.len > 0);
        try testing.expect(recent.memory <= Recent.max_memory);
    }
    try testing.expect(recent.entries.items.len < 12);
    const query = try std.fmt.bufPrint(buffer, "SELECT 1 {s: >[1]}", .{ "", 800_000 });
    recent.keep(gpa, try testStatement(&db, query));
    try testing.expectEqual(null, recent.take(query, &.{}));

    recent.clear();
    try testing.expectEqual(0, recent.memory);
}

test "a statement without a plan is not kept" {
    const gpa = testing.allocator;
    var recent: Recent = .{};
    defer recent.deinit(gpa);
    recent.keep(gpa, .{ .arena = .init(gpa), .query = "BEGIN" });
    try testing.expectEqual(null, recent.take("BEGIN", &.{}));
}
