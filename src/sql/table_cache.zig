//! What a session has read of the definitions of tables, for its next statements.
//!
//! To read a table takes a walk down the tree of the catalog and a copy of each name in it. One
//! statement asks for a table several times, and a subquery that runs for each row of another
//! table asks each time. Most commits only change rows, so what was read stays right for long, see
//! `Pages.schemaVersion`.
//!
//! Whoever uses a table holds it, because a function can change the tables while the statement
//! that calls it goes on with those that it began with.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const catalog_mod = @import("catalog.zig");
const Catalog = catalog_mod.Catalog;
const ColumnStats = catalog_mod.ColumnStats;
const TableInfo = catalog_mod.TableInfo;
const SchemaVersion = @import("../storage/pages.zig").SchemaVersion;
const transition = @import("transition.zig");

pub const HeldTable = struct {
    gpa: Allocator,
    user_count: u32,
    table: TableInfo,
    /// What ANALYZE has found out about each column, once somebody has asked. ANALYZE changes the
    /// version of the definitions too.
    facts: []?Facts = &.{},
    /// Owns `facts` and what is in them.
    facts_arena: std.heap.ArenaAllocator,

    const Facts = struct { stats: ?ColumnStats };

    fn read(catalog: *Catalog, name: []const u8) !*HeldTable {
        const gpa = catalog.allocator;
        const self = try gpa.create(HeldTable);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .user_count = 1,
            .table = try catalog.getTable(name),
            .facts_arena = .init(gpa),
        };
        return self;
    }

    /// Null if nobody has analyzed the column.
    pub fn statsOf(self: *HeldTable, catalog: *Catalog, place: usize) !?*const ColumnStats {
        const arena = self.facts_arena.allocator();
        const columns = self.table.columns;
        if (self.facts.len == 0) {
            const facts = try arena.alloc(?Facts, columns.len);
            @memset(facts, null);
            self.facts = facts;
        }
        const own = &self.facts[place];
        if (own.* == null) {
            const name = columns[place].name;
            own.* = .{ .stats = try catalog.getColumnStats(arena, self.table.name, name) };
        }
        return if (own.*.?.stats) |*stats| stats else null;
    }

    pub fn release(self: *HeldTable) void {
        assert(self.user_count > 0);
        self.user_count -= 1;
        if (self.user_count > 0) return;
        self.facts_arena.deinit();
        self.table.deinit(self.gpa);
        self.gpa.destroy(self);
    }
};

pub const TableCache = struct {
    version: SchemaVersion = .unknown,
    /// By the names that the tables have themselves.
    tables: std.StringHashMapUnmanaged(*HeldTable) = .empty,
    /// Whether a table has row level security. Owns the names, which can be of something else.
    protected: std.StringHashMapUnmanaged(bool) = .empty,

    /// A program with thousands of tables uses some of them at a time.
    const names_max = 512;

    pub fn deinit(self: *TableCache, gpa: Allocator) void {
        self.forget(gpa);
        self.tables.deinit(gpa);
        self.protected.deinit(gpa);
    }

    /// The table, or the error of `Catalog.getTable`. The caller has to `release` it.
    pub fn hold(self: *TableCache, catalog: *Catalog, name: []const u8) !*HeldTable {
        return try self.holdKnown(catalog, name) orelse HeldTable.read(catalog, name);
    }

    /// Null if nothing can be kept now, or not this table.
    pub fn holdKnown(self: *TableCache, catalog: *Catalog, name: []const u8) !?*HeldTable {
        if (!self.isUsable(catalog) or transition.isOne(name)) return null;
        if (self.tables.get(name)) |held| {
            held.user_count += 1;
            return held;
        }
        const held: *HeldTable = try .read(catalog, name);
        errdefer held.release();
        const gpa = catalog.allocator;
        if (self.tables.count() >= names_max) self.forget(gpa);
        try self.tables.putNoClobber(gpa, held.table.name, held);
        held.user_count += 1;
        return held;
    }

    pub fn hasRowSecurity(self: *TableCache, catalog: *Catalog, name: []const u8) !bool {
        if (!self.isUsable(catalog)) return catalog.isRLSEnabled(name);
        if (self.protected.get(name)) |is_protected| return is_protected;
        const is_protected = try catalog.isRLSEnabled(name);
        const gpa = catalog.allocator;
        if (self.protected.count() >= names_max) self.forget(gpa);
        const own = try gpa.dupe(u8, name);
        errdefer gpa.free(own);
        try self.protected.putNoClobber(gpa, own, is_protected);
        return is_protected;
    }

    /// Forgets what is not so any more.
    fn isUsable(self: *TableCache, catalog: *Catalog) bool {
        // It wants to know each entry that is read.
        if (catalog.footprint != null) return false;
        const version = catalog.pages.schemaVersion();
        if (version == .unknown) return false;
        if (!version.isSame(self.version)) self.forget(catalog.allocator);
        self.version = version;
        return true;
    }

    fn forget(self: *TableCache, gpa: Allocator) void {
        var tables = self.tables.valueIterator();
        while (tables.next()) |held| held.*.release();
        self.tables.clearRetainingCapacity();
        var names = self.protected.keyIterator();
        while (names.next()) |name| gpa.free(name.*);
        self.protected.clearRetainingCapacity();
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;
const Session = @import("answer_test.zig").Session;

test "a session goes on with the tables that it knows, until somebody changes one" {
    var a: Session = try .init(&.{
        "CREATE TABLE t (id SERIAL PRIMARY KEY, v TEXT)",
        "INSERT INTO t (v) VALUES ('one')",
    });
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(testing.allocator, .{}) };
    defer b.deinit();
    const row = "SELECT * FROM t WHERE id = 1";
    try b.expect(row, "1|one");
    const known = b.db.table_cache.version;
    try testing.expect(known == .time);
    try testing.expect(b.db.table_cache.tables.contains("t"));

    // A row and the next number of a sequence do not change a table.
    try a.run("INSERT INTO t (v) VALUES ('two')");
    try b.expect("SELECT * FROM t WHERE id = 2", "2|two");
    try testing.expect(known.isSame(b.db.table_cache.version));

    // Nobody else sees a change before the commit, or after a rollback.
    for ([_][]const u8{ "ROLLBACK", "COMMIT" }) |end| {
        try a.run("BEGIN");
        try a.expect(row, "1|one");
        try a.run("ALTER TABLE t ADD COLUMN w INTEGER DEFAULT 7");
        try a.expect(row, "1|one|7");
        try b.expect(row, "1|one");
        try testing.expect(known.isSame(b.db.table_cache.version));
        try a.run(end);
        try a.expect(row, if (std.mem.eql(u8, end, "COMMIT")) "1|one|7" else "1|one");
    }
    try b.expect(row, "1|one|7");
    try testing.expect(!known.isSame(b.db.table_cache.version));
}

test "a statement keeps its tables when a function changes them" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
        "CREATE FUNCTION add_column(name TEXT) RETURNS TEXT LANGUAGE plpgsql AS " ++
            "$$ BEGIN EXECUTE 'CREATE TABLE ' || name || ' (id INTEGER)'; RETURN name; END $$",
    });
    defer session.deinit();
    try session.expect(
        "SELECT add_column('u' || id), (SELECT s.id FROM t s WHERE s.id = t.id) FROM t ORDER BY id",
        "u1|1;u2|2;u3|3",
    );
    try session.expect("SELECT count(*) FROM u3", "0");
}

test "a policy is seen at once, and a table that comes back is another one" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
    });
    defer session.deinit();
    try session.expect("SELECT count(*) FROM t", "2");
    try session.run("ALTER TABLE t ENABLE ROW LEVEL SECURITY");
    try session.run("CREATE POLICY p ON t USING (id = 1)");
    try session.expect("SELECT count(*) FROM t", "1");
    try session.run("ALTER TABLE t DISABLE ROW LEVEL SECURITY");
    try session.expect("SELECT count(*) FROM t", "2");
    try session.run("DROP TABLE t");
    try session.run("CREATE TABLE t (name TEXT)");
    try session.expect("SELECT count(name) FROM t", "0");
}
