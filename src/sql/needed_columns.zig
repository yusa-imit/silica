//! Which columns of its tables a query reads. The others do not have to be taken out of the rows,
//! which saves the time and the memory for texts that nobody asks for.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const TableInfo = @import("catalog.zig").TableInfo;
const rewrite = @import("rewrite.zig");
const select_plan = @import("select_plan.zig");

/// The names of all columns that a query names anywhere, and of the tables that it reads whole.
pub const NeededColumns = struct {
    /// Owns the names.
    arena: std.heap.ArenaAllocator,
    /// In small letters. `u.id` is there with its table, and `id` can be of any table.
    names: std.StringHashMapUnmanaged(void) = .empty,

    /// Null if a query can read columns without their names.
    pub fn create(
        gpa: Allocator,
        plan: *const planner.LogicalPlan,
    ) Allocator.Error!?*NeededColumns {
        if (!namesOutputs(plan.root)) return null;
        const self = try gpa.create(NeededColumns);
        self.* = .{ .arena = .init(gpa) };
        errdefer self.destroy(gpa);
        var failure: ?Allocator.Error = null;
        const reader: Reader = .{ .needed = self, .failure = &failure };
        const reads_all = reader.readsAll(plan.root) or
            rewrite.any(reader, []const planner.CtePlan, plan.ctes);
        if (failure) |err| return err;
        if (!reads_all) return self;
        self.destroy(gpa);
        return null;
    }

    pub fn destroy(self: *NeededColumns, gpa: Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }

    /// Whether the query can read a column of a table that it calls `name`: for each column of the
    /// table. Null if it needs all.
    pub fn ofTable(
        self: *const NeededColumns,
        gpa: Allocator,
        table: *const TableInfo,
        name: []const u8,
    ) Allocator.Error!?[]const bool {
        // `u` can mean the whole row of the table `u`, and stands for `u.*` too.
        if (self.has(null, name)) return null;
        const needed = try gpa.alloc(bool, table.columns.len);
        var count: usize = 0;
        for (needed, table.columns) |*is_needed, *column| {
            is_needed.* = self.has(null, column.name) or self.has(name, column.name);
            count += @intFromBool(is_needed.*);
        }
        if (count < needed.len) return needed;
        gpa.free(needed);
        return null;
    }

    fn add(self: *NeededColumns, table: ?[]const u8, name: []const u8) Allocator.Error!void {
        var buffer: Buffer = undefined;
        const key = keyOf(&buffer, table, name) orelse return; // `has` says yes.
        if (self.names.contains(key)) return;
        const arena = self.arena.allocator();
        try self.names.put(arena, try arena.dupe(u8, key), {});
    }

    /// Whether the query has `table.name`, or `name` without a table.
    fn has(self: *const NeededColumns, table: ?[]const u8, name: []const u8) bool {
        var buffer: Buffer = undefined;
        return self.names.contains(keyOf(&buffer, table, name) orelse return true);
    }

    const Buffer = [512]u8;

    /// Null for names that are too long.
    fn keyOf(buffer: *Buffer, table: ?[]const u8, name: []const u8) ?[]const u8 {
        const own = table orelse "";
        // The rows have the table of a column up to the first point.
        const prefix = own[0 .. std.mem.findScalar(u8, own, '.') orelse own.len];
        if (prefix.len + 1 + name.len > buffer.len) return null;
        var writer: std.Io.Writer = .fixed(buffer);
        // SAFETY: there is room for all of it.
        if (table != null) writer.print("{s}.", .{prefix}) catch unreachable;
        const start = writer.end;
        writer.writeAll(name) catch unreachable; // SAFETY: as above.
        for (buffer[start..writer.end]) |*byte| byte.* = std.ascii.toLower(byte.*);
        return writer.buffered();
    }
};

/// Whether the plan names all columns that it gives. One for the rows that a statement changes, or
/// for the source of MERGE, gives those of its tables as they are.
fn namesOutputs(node: *const PlanNode) bool {
    return switch (node.*) {
        .project, .aggregate, .values => true,
        .set_op => |operation| namesOutputs(operation.left) and namesOutputs(operation.right),
        inline .limit, .distinct, .sort, .unfold, .subquery_scan => |above| {
            return namesOutputs(above.input);
        },
        else => false,
    };
}

/// Collects the names. It holds for what reads columns in another way.
const Reader = struct {
    needed: *NeededColumns,
    failure: *?Allocator.Error,
    /// Whether the places in names are those of outputs that the plan names.
    is_behind_names: bool = false,

    pub const enters_queries = true;

    /// `node` is one whose outputs have names.
    fn readsAll(self: Reader, node: *const PlanNode) bool {
        switch (node.*) {
            inline .limit, .distinct, .sort, .unfold => |above| {
                var own = above;
                own.input = &.{ .empty = .{} };
                var reader = self;
                reader.is_behind_names = true;
                return rewrite.any(reader, @TypeOf(own), own) or self.readsAll(above.input);
            },
            else => return rewrite.any(self, *const PlanNode, node),
        }
    }

    pub fn holds(self: Reader, expr: *const Expr) ?bool {
        switch (expr.*) {
            inline .function_call, .window_function => |call| {
                if (call.args.len != 1 or !select_plan.isStar(call.args[0])) return null;
                // `count(*)` reads no column.
                var others = call;
                others.args = &.{};
                return rewrite.any(self, @TypeOf(others), others);
            },
            .column_ref => |column| {
                if (select_plan.placeOfName(column) != null) return !self.is_behind_names;
                if (select_plan.isStar(expr)) {
                    self.add(null, column.prefix orelse return true);
                } else self.add(column.prefix, column.name);
                return false;
            },
            else => return null,
        }
    }

    /// `t.*` in a query inside an expression can mean a table of the query around it.
    pub fn holdsForQuery(self: Reader, query: *const ast.SelectStmt) bool {
        for (query.columns) |column| if (column == .table_all_columns) {
            self.add(null, column.table_all_columns);
        };
        return rewrite.any(self, ast.SelectStmt, query.*);
    }

    /// It gives columns that nobody has named.
    pub fn holdsFor(_: Reader, comptime T: type) bool {
        return T == PlanNode.MatchRecognize;
    }

    fn add(self: Reader, table: ?[]const u8, name: []const u8) void {
        self.needed.add(table, name) catch |err| {
            self.failure.* = err;
        };
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;

/// Which columns of `users(id, age, name)` a query reads.
fn expectNeeded(sql: []const u8, expected: []const u8) !void {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = @import("analyzer.zig").MemorySchema.init(testing.allocator);
    defer schema.deinit();
    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("posts", &.{
        .{ .name = "number", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "user_id", .column_type = .integer, .flags = .{} },
        .{ .name = "title", .column_type = .text, .flags = .{} },
    });
    var parser = try @import("parser.zig").Parser.init(testing.allocator, sql, &arena);
    defer parser.deinit();
    const stmt = (try parser.parseStatement()).?;
    var plan = planner.Planner.init(&arena, schema.provider());
    const logical = try plan.plan(stmt);
    var optimizer: @import("optimizer.zig").Optimizer = .init(&arena);
    const optimized = try optimizer.optimize(logical);

    var names: std.Io.Writer.Allocating = .init(testing.allocator);
    defer names.deinit();
    const table = schema.provider().getTable(testing.allocator, "users").?;
    try writeNeeded(&names.writer, &optimized, &table);
    testing.expectEqualStrings(expected, std.mem.trim(u8, names.written(), " ")) catch |err| {
        std.log.err("{s}", .{sql});
        return err;
    };
}

fn writeNeeded(
    writer: *std.Io.Writer,
    plan: *const planner.LogicalPlan,
    table: *const TableInfo,
) !void {
    const gpa = testing.allocator;
    const needed = try NeededColumns.create(gpa, plan) orelse return writer.writeAll("all");
    defer needed.destroy(gpa);
    const of_table = try needed.ofTable(gpa, table, "u") orelse return writer.writeAll("all");
    defer gpa.free(of_table);
    for (table.columns, of_table) |column, is_needed| {
        if (is_needed) try writer.print("{s} ", .{column.name});
    }
}

test "a query needs the columns that it names" {
    for ([_][2][]const u8{
        .{ "SELECT 1 FROM users u", "" },
        .{ "SELECT count(*) FROM users u", "" },
        .{ "SELECT count(*) FILTER (WHERE age > 3) FROM users u", "age" },
        .{ "SELECT id, count(*) OVER (ORDER BY age) FROM users u", "id age" },
        .{ "SELECT ID FROM users u WHERE u.Age > 3", "id age" },
        .{ "SELECT max(id) FROM users u GROUP BY age HAVING count(name) > 1", "all" },
        .{ "SELECT id FROM users u ORDER BY name LIMIT 3", "id name" },
        .{ "SELECT DISTINCT ON (age) id FROM users u", "id age" },
        .{ "SELECT DISTINCT age FROM users u ORDER BY age LIMIT 2", "age" },
        .{ "SELECT age FROM users u UNION SELECT number FROM posts ORDER BY 1", "age" },
        .{ "SELECT p.title FROM posts p JOIN users u ON u.id = p.user_id", "id" },
        .{ "SELECT p.*, u.age FROM posts p JOIN users u ON u.id = p.user_id", "id age" },
        .{ "WITH q AS (SELECT id, name FROM users u) SELECT id FROM q", "id name" },
        .{ "SELECT q.* FROM (SELECT id AS x FROM users u) q", "id" },
        .{ "SELECT id FROM users u UNION ALL SELECT number FROM posts", "id" },
    }) |case| try expectNeeded(case[0], case[1]);
}

test "a query can read all columns without their names" {
    for ([_][2][]const u8{
        .{ "SELECT * FROM users u", "all" },
        .{ "SELECT u.* FROM posts p JOIN users u ON u.id = p.user_id", "all" },
        .{ "SELECT id FROM (SELECT * FROM users u) q", "all" },
        .{ "SELECT id, (SELECT count(*) FROM (SELECT u.*) q) FROM users u", "all" },
    }) |case| try expectNeeded(case[0], case[1]);
}

test "a query inside an expression names columns of the query around it" {
    for ([_][2][]const u8{
        .{ "SELECT 1 FROM users u WHERE EXISTS (SELECT 1 FROM posts WHERE user_id = age)", "age" },
        .{ "SELECT (SELECT count(*) FROM posts WHERE user_id = u.id) FROM users u", "id" },
        .{ "SELECT id FROM users u WHERE age IN (SELECT number FROM posts)", "id age" },
        .{ "SELECT title, (SELECT count(*) FROM users WHERE age = p.id) FROM posts p", "age" },
        .{ "SELECT title, (SELECT count(*) FROM users WHERE age = id) FROM posts p", "id age" },
        .{ "SELECT x.id FROM posts x JOIN users u ON u.Age = x.number", "age" },
    }) |case| try expectNeeded(case[0], case[1]);
}
