//! Whether a query inside an expression reads the row that the expression is for. The operators
//! find that out while they run (`query_once.zig`). EXPLAIN has to tell it before.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Database = @import("engine.zig").Database;
const rewrite = @import("rewrite.zig");
const select_plan = @import("select_plan.zig");

pub fn readsOuter(db: *Database, query: *const ast.SelectStmt) Allocator.Error!bool {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    var own: Names = .{ .arena = arena.allocator() };
    var failure: ?Allocator.Error = null;
    _ = rewrite.any(Tables{ .db = db, .own = &own, .failure = &failure }, Query, query);
    if (failure) |err| return err;
    return rewrite.any(Reads{ .own = &own }, Query, query);
}

const Query = *const ast.SelectStmt;

/// What the query can name itself.
const Names = struct {
    arena: Allocator,
    tables: std.StringHashMapUnmanaged(void) = .empty,
    columns: std.StringHashMapUnmanaged(void) = .empty,
    /// Whether there can be more columns than those.
    has_others: bool = false,
};

/// Collects the names, and holds for nothing.
const Tables = struct {
    db: *Database,
    own: *Names,
    failure: *?Allocator.Error,

    pub const enters_queries = true;

    pub fn holds(_: Tables, _: *const ast.Expr) ?bool {
        return null;
    }

    pub fn holdsForQuery(self: Tables, query: Query) bool {
        for (query.columns) |*column| if (column.* == .expr) {
            if (column.expr.alias) |alias| self.addColumn(alias);
        };
        return rewrite.any(self, ast.SelectStmt, query.*);
    }

    pub fn holdsForTable(self: Tables, table: *const ast.TableRef) ?bool {
        self.add(table) catch |err| {
            self.failure.* = err;
        };
        return null;
    }

    fn add(self: Tables, table: *const ast.TableRef) Allocator.Error!void {
        const own = self.own;
        const name = switch (table.*) {
            .table_name => |named| name: {
                const arena = own.arena;
                if (self.db.schemaProvider().getTable(arena, named.name)) |info| {
                    for (info.columns) |*column| self.addColumn(column.name);
                } else own.has_others = true;
                break :name named.alias orelse named.name;
            },
            .subquery => |sub| sub.alias,
            .values_table => |values| values.alias,
            .table_function => |function| function.alias orelse function.name,
            .match_recognize => |match| match.alias orelse "",
            .joined => return,
        };
        if (table.* != .table_name) own.has_others = true;
        try own.tables.put(own.arena, name, {});
    }

    fn addColumn(self: Tables, name: []const u8) void {
        self.own.columns.put(self.own.arena, name, {}) catch |err| {
            self.failure.* = err;
        };
    }
};

const Reads = struct {
    own: *const Names,

    pub const enters_queries = true;

    pub fn holds(self: Reads, expr: *const ast.Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const column = expr.column_ref;
        if (select_plan.isSlot(column.name)) return false;
        if (std.mem.eql(u8, column.name, "*") and column.prefix == null) return false;
        if (column.prefix) |prefix| return !self.own.tables.contains(prefix);
        if (self.own.has_others) return false;
        return !self.own.columns.contains(column.name) and !self.own.tables.contains(column.name);
    }
};

// ── Tests ──

const testing = std.testing;
const Session = @import("answer_test.zig").Session;
const Parser = @import("parser.zig").Parser;

test "which queries read the row around them" {
    var session: Session = try .init(&.{
        "CREATE TABLE a (id int, x int)",
        "CREATE TABLE b (n int)",
    });
    defer session.deinit();
    const queries = [_]struct { bool, []const u8 }{
        .{ false, "SELECT 1" },
        .{ false, "SELECT count(*) FROM b" },
        .{ false, "SELECT *, b.* FROM b" },
        .{ false, "SELECT n + 1 AS m FROM b ORDER BY m" },
        .{ false, "SELECT n FROM b WHERE n IN (SELECT id FROM a WHERE a.id = b.n)" },
        .{ false, "WITH w AS (SELECT n FROM b) SELECT w.n FROM w" },
        .{ true, "SELECT n FROM b WHERE n = id" },
        .{ true, "SELECT n FROM b WHERE n = a.id" },
        .{ true, "SELECT (SELECT x) FROM b" },
        .{ true, "SELECT max(n + a.x) FROM b" },
    };
    for (queries) |query| {
        var arena: ast.AstArena = .init(testing.allocator);
        defer arena.deinit();
        var parser: Parser = try .init(testing.allocator, query[1], &arena);
        defer parser.deinit();
        const stmt = (try parser.parseStatement()).?;
        errdefer std.debug.print("{s}\n", .{query[1]});
        try testing.expectEqual(query[0], try readsOuter(&session.db, &stmt.select));
    }
}
