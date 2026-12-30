//! Views whose rows are those of one table, so that INSERT, UPDATE and DELETE can change the table
//! through them, as in PostgreSQL.

const std = @import("std");

const ast = @import("ast.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Parser = @import("parser.zig").Parser;
const schema = @import("schema.zig");
const select_plan = @import("select_plan.zig");

pub const UpdatableView = struct {
    base_table: []const u8,
    /// Null if the view has all rows of the table.
    where_clause: ?*const ast.Expr,
    /// The columns of its query.
    view_columns: []const ast.ResultColumn,
    check_option: ast.CheckOption,
    /// The names that `CREATE VIEW v (a, b)` gives to the columns, or none.
    column_names: []const []const u8,
};

/// Null if the name is not one of a view, or of one that has other rows than its table. `arena`
/// owns the result.
pub fn find(db: *Database, arena: *ast.AstArena, name: []const u8) ?UpdatableView {
    const gpa = arena.allocator();
    const info = db.catalog.getView(name) catch return null;
    defer info.deinit();
    const names = gpa.alloc([]const u8, info.column_names.len) catch return null;
    for (names, info.column_names) |*to, from| to.* = gpa.dupe(u8, from) catch return null;
    const query = parse(db, arena, info.sql) orelse return null;
    if (obstacleIn(db, &query) != null) return null;
    return .{
        .base_table = query.from.?.table_name.name,
        .where_clause = query.where,
        .view_columns = query.columns,
        .check_option = info.options.check,
        .column_names = names,
    };
}

fn parse(db: *Database, arena: *ast.AstArena, text: []const u8) ?ast.SelectStmt {
    const sql = arena.allocator().dupe(u8, text) catch return null;
    var parser = Parser.init(arena.allocator(), sql, arena) catch return null;
    defer parser.deinit();
    db.restoreNames(&parser) catch return null;
    const statement = (parser.parseStatement() catch return null) orelse return null;
    return switch (statement) {
        .create_view => |view| view.select,
        .select => |select| select,
        else => null,
    };
}

const others = " are not automatically updatable.";

/// Why the rows of a query are not those of one table, or null if they are.
fn obstacleIn(db: *Database, query: *const ast.SelectStmt) ?[]const u8 {
    if (query.distinct or query.distinct_on.len > 0) return "Views containing DISTINCT" ++ others;
    if (query.group_by.len > 0 or query.grouping_sets != null) {
        return "Views containing GROUP BY" ++ others;
    }
    if (query.having != null) return "Views containing HAVING" ++ others;
    if (query.set_operation != null) {
        return "Views containing UNION, INTERSECT, or EXCEPT" ++ others;
    }
    if (query.with.queries.len > 0) return "Views containing WITH" ++ others;
    // A statement would change rows that the view does not show.
    if (query.limit != null or query.offset != null) {
        return "Views containing LIMIT or OFFSET" ++ others;
    }
    for (query.columns) |column| if (column == .expr) {
        for (std.enums.values(select_plan.Call)) |call| {
            if (!select_plan.contains(call, column.expr.value)) continue;
            return switch (call) {
                .aggregate => "Views that return aggregate functions" ++ others,
                .window => "Views that return window functions" ++ others,
                .set => "Views that return set-returning functions" ++ others,
            };
        }
    };
    const no_table = "Views that do not select from a single table or view" ++ others;
    const from = query.from orelse return no_table;
    if (query.joins.len > 0 or from.* != .table_name) return no_table;
    if (from.table_name.tablesample != null) return "Views containing TABLESAMPLE" ++ others;
    const is_table = db.catalog.tableExists(from.table_name.name) catch false;
    return if (is_table) null else no_table;
}

/// Says why a statement cannot change the rows of a view, and what would help.
pub fn refuse(db: *Database, name: []const u8, command: ast.PolicyCommand) EngineError {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const info = db.catalog.getView(name) catch |err| return Database.catalogError(err);
    defer info.deinit();
    const query = parse(db, &arena, info.sql);
    const own = schema.ownName(name);
    const err = switch (command) {
        .insert => refused(db, name, "cannot insert into view \"{s}\"", own),
        .delete => refused(db, name, "cannot delete from view \"{s}\"", own),
        else => refused(db, name, "cannot update view \"{s}\"", own),
    };
    if (query) |*found| if (obstacleIn(db, found)) |why| db.detail.explain("{s}", .{why});
    const what, const event = switch (command) {
        .insert => .{ "inserting into", "INSERT" },
        .delete => .{ "deleting from", "DELETE" },
        else => .{ "updating", "UPDATE" },
    };
    const hint = "To enable {s} the view, provide an INSTEAD OF {s} trigger.";
    db.detail.suggest(hint, .{ what, event });
    return err;
}

fn refused(
    db: *Database,
    name: []const u8,
    comptime text: []const u8,
    own: []const u8,
) EngineError {
    return db.fail(EngineError.ViewNotUpdatable, name, text, .{own});
}
