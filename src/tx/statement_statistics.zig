//! How often the statements of all sessions have run and how long they took, for
//! `pg_stat_statements`.
//!
//! Only in memory: the numbers begin again when the last session has closed the database.
//!
//! Thread-safety: all functions can be called from any thread.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

/// What the numbers of a statement belong to.
pub const Key = struct {
    /// The hash of the name of the role that has run the statement.
    role: u64,
    /// See `statement_shape.numberOf`.
    statement: i64,

    pub fn of(role: []const u8, statement: i64) Key {
        return .{ .role = std.hash.Wyhash.hash(0, role), .statement = statement };
    }
};

/// The times are in milliseconds.
pub const Counts = struct {
    calls: u64 = 0,
    rows: u64 = 0,
    total: f64 = 0,
    shortest: f64 = 0,
    longest: f64 = 0,
    mean: f64 = 0,
    /// The sum of the squares of the distances from the mean.
    squares: f64 = 0,

    fn add(self: *Counts, time: f64, rows: u64) void {
        self.calls += 1;
        self.rows +|= rows;
        self.total += time;
        self.shortest = if (self.calls == 1) time else @min(self.shortest, time);
        self.longest = @max(self.longest, time);
        // The algorithm of Welford.
        const distance = time - self.mean;
        self.mean += distance / @as(f64, @floatFromInt(self.calls));
        self.squares += distance * (time - self.mean);
    }

    pub fn deviation(self: *const Counts) f64 {
        if (self.calls < 2) return 0;
        return @sqrt(self.squares / @as(f64, @floatFromInt(self.calls)));
    }
};

pub const Entry = struct {
    role: []const u8,
    text: []const u8,
    counts: Counts = .{},
    /// How much of it is left when others need the room. It gets less with the time.
    use: f64 = 1,

    fn deinit(self: *const Entry, gpa: Allocator) void {
        gpa.free(self.role);
        gpa.free(self.text);
    }

    fn size(self: *const Entry) usize {
        return self.role.len + self.text.len;
    }
};

pub const Shown = struct { key: Key, entry: Entry };

pub const Statistics = struct {
    mutex: Io.Mutex = .init,
    entries: std.AutoArrayHashMapUnmanaged(Key, Entry) = .empty,
    /// The bytes of all texts.
    size: usize = 0,
    /// How often there was no room for all.
    forgotten_count: u64 = 0,
    /// In microseconds since 1970. Null if nobody has used it.
    began_at: ?i64 = null,
    limits: Limits = .{},

    const Limits = struct {
        /// The same as `pg_stat_statements.max` in PostgreSQL.
        entries: usize = 5_000,
        bytes: usize = 16 << 20,
    };

    /// So much of a statement is kept.
    pub const text_size_max = 64 << 10;

    pub fn deinit(self: *Statistics, gpa: Allocator) void {
        for (self.entries.values()) |*entry| entry.deinit(gpa);
        self.entries.deinit(gpa);
        self.* = undefined;
    }

    pub fn has(self: *Statistics, io: Io, key: Key) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.contains(key);
    }

    /// Makes room for the numbers of a statement that is new. Nobody sees it before its first
    /// `count`.
    pub fn add(
        self: *Statistics,
        io: Io,
        gpa: Allocator,
        key: Key,
        role: []const u8,
        text: []const u8,
    ) Allocator.Error!void {
        const kept = cut(text);
        const own_role = try gpa.dupe(u8, role);
        errdefer gpa.free(own_role);
        const own_text = try gpa.dupe(u8, kept);
        errdefer gpa.free(own_text);

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.begin(io);
        const place = try self.entries.getOrPut(gpa, key);
        const entry: Entry = .{ .role = own_role, .text = own_text };
        // Another session can have been faster.
        if (place.found_existing) return entry.deinit(gpa);
        place.value_ptr.* = entry;
        self.size += entry.size();
        const is_full = self.entries.count() > self.limits.entries or
            self.size > self.limits.bytes;
        if (is_full) self.forgetSome(gpa, key);
    }

    /// The statement has ended. Does nothing if others have needed the room in the meantime.
    pub fn count(self: *Statistics, io: Io, key: Key, time: Io.Duration, rows: u64) void {
        const nanoseconds: f64 = @floatFromInt(time.toNanoseconds());
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const entry = self.entries.getPtr(key) orelse return;
        entry.counts.add(nanoseconds / 1_000_000, rows);
        entry.use += 1;
    }

    /// All that have run, with texts of the arena.
    pub fn read(self: *Statistics, io: Io, arena: Allocator) Allocator.Error![]const Shown {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var shown: std.ArrayList(Shown) = try .initCapacity(arena, self.entries.count());
        for (self.entries.keys(), self.entries.values()) |key, entry| {
            if (entry.counts.calls == 0) continue;
            var own = entry;
            own.role = try arena.dupe(u8, entry.role);
            own.text = try arena.dupe(u8, entry.text);
            shown.appendAssumeCapacity(.{ .key = key, .entry = own });
        }
        return shown.items;
    }

    pub const Facts = struct { forgotten_count: u64, began_at: i64 };

    pub fn facts(self: *Statistics, io: Io) Facts {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.begin(io);
        return .{ .forgotten_count = self.forgotten_count, .began_at = self.began_at.? };
    }

    /// Forgets the numbers of a role and of a statement, or of all with null.
    pub fn reset(self: *Statistics, io: Io, gpa: Allocator, role: ?u64, statement: ?i64) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var i = self.entries.count();
        while (i > 0) {
            i -= 1;
            const key = self.entries.keys()[i];
            if (role) |own| if (key.role != own) continue;
            if (statement) |own| if (key.statement != own) continue;
            self.remove(gpa, i);
        }
        if (role != null or statement != null) return;
        assert(self.size == 0);
        self.forgotten_count = 0;
        self.began_at = null;
        self.begin(io);
    }

    fn begin(self: *Statistics, io: Io) void {
        if (self.began_at == null) self.began_at = Io.Clock.real.now(io).toMicroseconds();
    }

    fn remove(self: *Statistics, gpa: Allocator, i: usize) void {
        const entry = self.entries.values()[i];
        self.size -= entry.size();
        self.entries.swapRemoveAt(i);
        entry.deinit(gpa);
    }

    /// Takes away the least used ones, a twentieth of all or more, but never `newest`.
    fn forgetSome(self: *Statistics, gpa: Allocator, newest: Key) void {
        for (self.entries.values()) |*entry| entry.use *= 0.99;
        self.entries.getPtr(newest).?.use = std.math.inf(f64);
        self.entries.sort(MostUsedFirst{ .entries = self.entries.values() });
        const least = @max(10, self.entries.count() / 20);
        var removed_count: usize = 0;
        while (self.entries.count() > 1) : (removed_count += 1) {
            if (removed_count >= least and self.size <= self.limits.bytes) break;
            self.remove(gpa, self.entries.count() - 1);
        }
        self.entries.getPtr(newest).?.use = 1;
        self.forgotten_count += 1;
    }

    const MostUsedFirst = struct {
        entries: []const Entry,

        pub fn lessThan(self: MostUsedFirst, a: usize, b: usize) bool {
            return self.entries[a].use > self.entries[b].use;
        }
    };
};

fn cut(text: []const u8) []const u8 {
    if (text.len <= Statistics.text_size_max) return text;
    var len: usize = Statistics.text_size_max;
    // Half of a character is none.
    while (len > 0 and text[len] & 0xc0 == 0x80) len -= 1;
    return text[0..len];
}

const testing = std.testing;

fn milliseconds(count: i64) Io.Duration {
    return .fromMilliseconds(count);
}

test "the numbers of a statement are those of all its calls" {
    const io, const gpa = .{ testing.io, testing.allocator };
    var statistics: Statistics = .{};
    defer statistics.deinit(gpa);
    const key: Key = .of("app", 7);
    const other: Key = .of("other", 7);
    try statistics.add(io, gpa, key, "app", "SELECT $1");
    try statistics.add(io, gpa, key, "app", "SELECT  $1");
    try statistics.add(io, gpa, other, "other", "SELECT $1");
    for ([_]i64{ 2, 4, 9 }) |time| statistics.count(io, key, milliseconds(time), 2);
    statistics.count(io, .of("nobody", 7), milliseconds(1), 1);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const shown = try statistics.read(io, arena.allocator());
    try testing.expectEqual(1, shown.len);
    try testing.expectEqualStrings("SELECT $1", shown[0].entry.text);
    const counts = shown[0].entry.counts;
    try testing.expectEqual(3, counts.calls);
    try testing.expectEqual(6, counts.rows);
    try testing.expectApproxEqAbs(15, counts.total, 1e-9);
    try testing.expectApproxEqAbs(2, counts.shortest, 1e-9);
    try testing.expectApproxEqAbs(9, counts.longest, 1e-9);
    try testing.expectApproxEqAbs(5, counts.mean, 1e-9);
    try testing.expectApproxEqAbs(@sqrt(26.0 / 3.0), counts.deviation(), 1e-9);

    statistics.count(io, other, milliseconds(1), 1);
    statistics.reset(io, gpa, key.role, null);
    try testing.expect(!statistics.has(io, key));
    try testing.expect(statistics.has(io, other));
    statistics.reset(io, gpa, null, null);
    try testing.expectEqual(0, statistics.size);
}

test "the least used ones go when there are too many" {
    const io, const gpa = .{ testing.io, testing.allocator };
    var statistics: Statistics = .{ .limits = .{ .entries = 100, .bytes = 1_000 } };
    defer statistics.deinit(gpa);
    for (0..150) |i| {
        const key: Key = .of("a", @intCast(i + 1));
        try statistics.add(io, gpa, key, "a", "SELECT");
        const calls: usize = if (i < 20) 50 else 1;
        for (0..calls) |_| statistics.count(io, key, milliseconds(1), 0);
    }
    try testing.expect(statistics.entries.count() <= 100);
    try testing.expect(statistics.facts(io).forgotten_count > 0);
    for (0..20) |i| try testing.expect(statistics.has(io, .of("a", @intCast(i + 1))));
    try testing.expect(statistics.has(io, .of("a", 150)));

    // One that is larger than all together stays alone.
    const large: [2_000]u8 = @splat('x');
    try statistics.add(io, gpa, .of("a", 500), "a", &large);
    try testing.expectEqual(1, statistics.entries.count());
}

test "a long text is cut between two characters" {
    const io, const gpa = .{ testing.io, testing.allocator };
    var statistics: Statistics = .{};
    defer statistics.deinit(gpa);
    const long = try gpa.alloc(u8, 3 * (Statistics.text_size_max / 3 + 10));
    defer gpa.free(long);
    for (0..long.len / 3) |i| @memcpy(long[i * 3 ..][0..3], "가");
    try statistics.add(io, gpa, .of("a", 1), "a", long);
    const text = statistics.entries.values()[0].text;
    try testing.expect(text.len <= Statistics.text_size_max);
    try testing.expect(std.unicode.utf8ValidateSlice(text));
}
