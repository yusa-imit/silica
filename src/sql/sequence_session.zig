//! What a session knows of the numbers that it has taken from sequences: the last ones, for
//! `currval` and `lastval`, and those of its transaction, which stay taken if that is taken back.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const SchemaVersion = @import("../storage/pages.zig").SchemaVersion;

pub const Session = struct {
    /// The last number from each sequence, by its ID.
    numbers: std.AutoHashMapUnmanaged(u64, i64) = .empty,
    /// The sequence that the last number came from.
    newest_id: ?u64 = null,
    /// The sequence that a text named the last time.
    known: ?Known = null,
    /// Somebody only wants to know whether an expression makes sense, so no number is taken.
    is_trial: bool = false,
    /// The table that is being made, whose columns have no sequences yet, but can name them.
    new_table: []const u8 = "",
    new_columns: []const ast.ColumnDef = &.{},
    /// Where the current transaction has moved sequences to, in the order in which it began to.
    moved: std.ArrayList(Moved) = .empty,
    /// The number of the newest savepoint, or 0 if there is none.
    savepoint: u32 = 0,

    pub const Moved = struct {
        id: u64,
        name: []const u8,
        last: i64,
        is_called: bool,
        /// The savepoint before the change that has made or altered the sequence. These numbers go
        /// with that change. Null for a sequence as it was before the transaction.
        since: ?u32,
    };

    /// What a text such as `'app.numbers'` stands for.
    const Known = struct {
        text: []const u8,
        /// The name in the catalog.
        name: []const u8,
        /// The same path and the same schema give the same name.
        path: u64,
        version: SchemaVersion,
    };

    pub fn deinit(self: *Session, gpa: Allocator) void {
        self.forgetKnown(gpa);
        self.numbers.deinit(gpa);
        self.forgetMoved(gpa);
        self.moved.deinit(gpa);
    }

    /// The name of the sequence that `text` stands for, if that is known.
    pub fn nameFor(
        self: *const Session,
        text: []const u8,
        path: u64,
        version: SchemaVersion,
    ) ?[]const u8 {
        const known = &(self.known orelse return null);
        const is_it = known.path == path and known.version.isSame(version) and
            std.mem.eql(u8, known.text, text);
        return if (is_it) known.name else null;
    }

    pub fn keepName(
        self: *Session,
        gpa: Allocator,
        text: []const u8,
        path: u64,
        version: SchemaVersion,
        name: []const u8,
    ) Allocator.Error!void {
        self.forgetKnown(gpa);
        const own_text = try gpa.dupe(u8, text);
        errdefer gpa.free(own_text);
        const own_name = try gpa.dupe(u8, name);
        self.known = .{ .text = own_text, .name = own_name, .path = path, .version = version };
    }

    fn forgetKnown(self: *Session, gpa: Allocator) void {
        const known = self.known orelse return;
        gpa.free(known.text);
        gpa.free(known.name);
        self.known = null;
    }

    /// `currval` and `lastval` have no number any more.
    pub fn forgetNumbers(self: *Session) void {
        self.numbers.clearRetainingCapacity();
        self.newest_id = null;
    }

    /// The sequence has given a number, or been set to one.
    pub fn noteMoved(self: *Session, gpa: Allocator, now: Moved) Allocator.Error!void {
        assert(now.since == null);
        const moved = self.newestOf(now.id) orelse return self.add(gpa, now);
        moved.last = now.last;
        moved.is_called = now.is_called;
    }

    pub fn noteAltered(self: *Session, gpa: Allocator, now: Moved) Allocator.Error!void {
        var altered = now;
        altered.since = self.savepoint;
        if (self.newestOf(now.id)) |moved| if (moved.since == self.savepoint) {
            altered.name = try gpa.dupe(u8, now.name);
            gpa.free(moved.name);
            moved.* = altered;
            return;
        };
        try self.add(gpa, altered);
    }

    fn newestOf(self: *Session, id: u64) ?*Moved {
        for (0..self.moved.items.len) |i| {
            const moved = &self.moved.items[self.moved.items.len - 1 - i];
            if (moved.id == id) return moved;
        }
        return null;
    }

    fn add(self: *Session, gpa: Allocator, now: Moved) Allocator.Error!void {
        try self.moved.ensureUnusedCapacity(gpa, 1);
        var own = now;
        own.name = try gpa.dupe(u8, now.name);
        self.moved.appendAssumeCapacity(own);
    }

    /// Whether the sequence has been altered after `self.moved.items[index]`.
    pub fn isOver(self: *const Session, index: usize) bool {
        const id = self.moved.items[index].id;
        for (self.moved.items[index + 1 ..]) |later| if (later.id == id) return true;
        return false;
    }

    /// What has changed since the savepoint is taken back, or all if it is 0.
    pub fn takenBackTo(self: *Session, gpa: Allocator, savepoint: u32) void {
        self.savepoint = savepoint;
        var kept: usize = 0;
        for (self.moved.items) |moved| {
            if (moved.since) |since| if (since >= savepoint) {
                gpa.free(moved.name);
                continue;
            };
            self.moved.items[kept] = moved;
            kept += 1;
        }
        self.moved.shrinkRetainingCapacity(kept);
    }

    /// The savepoint is gone, and what has changed since then belongs to the one before.
    pub fn savepointEnds(self: *Session, savepoint: u32) void {
        assert(savepoint > 0);
        self.savepoint = savepoint - 1;
        for (self.moved.items) |*moved| {
            if (moved.since) |since| moved.since = @min(since, savepoint - 1);
        }
    }

    pub fn forgetMoved(self: *Session, gpa: Allocator) void {
        for (self.moved.items) |moved| gpa.free(moved.name);
        self.moved.clearRetainingCapacity();
        self.savepoint = 0;
    }

    /// `setval` does not count for `lastval`.
    pub fn keep(
        self: *Session,
        gpa: Allocator,
        id: u64,
        number: i64,
        age: enum { newest, older },
    ) Allocator.Error!void {
        try self.numbers.put(gpa, id, number);
        if (age == .newest) self.newest_id = id;
    }

    pub fn last(self: *const Session, id: u64) ?i64 {
        return self.numbers.get(id);
    }

    pub fn newest(self: *const Session) ?i64 {
        return self.last(self.newest_id orelse return null);
    }

    pub fn forget(self: *Session, id: u64) void {
        _ = self.numbers.remove(id);
        if (self.newest_id == id) self.newest_id = null;
    }

    pub fn isReserved(self: *const Session, name: []const u8) bool {
        for (self.new_columns) |*column| {
            const identity = &(column.identity orelse continue);
            if (std.mem.eql(u8, identity.options.name orelse continue, name)) return true;
        }
        return false;
    }
};
