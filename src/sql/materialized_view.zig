//! CREATE MATERIALIZED VIEW and REFRESH MATERIALIZED VIEW. In the catalog, such a view is a table
//! with indexes and statistics of its own, and has an entry for its query beside that. Only REFRESH
//! writes its rows.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const IndexInfo = @import("catalog.zig").IndexInfo;
const TableInfo = @import("catalog.zig").TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const index_build = @import("index_build.zig");
const NewRows = @import("new_rows.zig").NewRows;
const PlanNode = @import("planner.zig").PlanNode;
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const stored_time = @import("stored_time.zig");
const view_text = @import("view_text.zig");

/// Makes a view of the new table that has the rows of its query.
pub fn finish(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!void {
    const table = try db.openTable(stmt.name);
    defer table.deinit(db.allocator);
    var view = table;
    view.is_filled = stmt.has_data;
    db.catalog.storeTable(&view) catch |err| return Database.catalogError(err);
    const settled = try stored_time.settledView(db, arena, stmt.view_text);
    const text = try view_text.settled(db, arena, settled);
    db.catalog.setEntry(.materialized_view, stmt.name, text) catch |err|
        return Database.catalogError(err);
}

pub fn refresh(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.RefreshStmt,
) EngineError!void {
    const name = stmt.name;
    const own_name = schema.ownName(name);
    try relation.checkRelation(db, name);
    switch ((try relation.kindOf(db, name)).?) {
        .@"materialized view" => {},
        .table => {
            const text = "\"{s}\" is not a materialized view";
            return db.refuse("0A000", name, text, .{own_name});
        },
        else => {
            const text = "\"{s}\" is not a table or materialized view";
            return db.refuse("42809", name, text, .{own_name});
        },
    }
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    if (stmt.is_concurrent) try checkConcurrent(db, &table);
    fill(db, arena, &table, stmt.has_data) catch |err| {
        if (!stmt.is_concurrent or err != error.UniqueConstraintViolation) return err;
        const text = "new data for materialized view \"{s}\" contains duplicate rows without " ++
            "any null columns";
        return db.refuse("21000", name, text, .{own_name});
    };
}

/// Readers never wait for a REFRESH here, so CONCURRENTLY has nothing else to do. It is refused for
/// the same views as in PostgreSQL.
fn checkConcurrent(db: *Database, table: *const TableInfo) EngineError!void {
    if (!table.is_filled.?) {
        const text = "CONCURRENTLY cannot be used when the materialized view is not populated";
        return db.refuse("0A000", table.name, text, .{});
    }
    for (table.indexes) |*index| {
        const has_plain_columns = index.expressions.len == 0 and index.condition.len == 0;
        if (index.is_unique and index.state == .valid and has_plain_columns) return;
    }
    const text = "cannot refresh materialized view \"{s}.{s}\" concurrently";
    const place = schema.split(table.name);
    const err = db.refuse("55000", table.name, text, .{ place.schema, place.own });
    db.detail.suggest("Create a unique index with no WHERE clause on one or more columns of the " ++
        "materialized view.", .{});
    return err;
}

/// Replaces the rows of a view. The indexes are made once all of the new ones are there.
fn fill(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    has_data: bool,
) EngineError!void {
    const gpa = arena.allocator();
    const found = db.catalog.viewQuery(arena, table.name) catch |err|
        return Database.catalogError(err);
    const query = found orelse return EngineError.StorageError;
    const outer = try db.enterOwner(table.name);
    defer db.leaveCall(outer);
    // Its tables can have changed since then.
    try db.checkStatement(.{ .select = query.* });
    const select: ast.Stmt = .{ .select = query.* };
    var rows: ?NewRows = if (has_data) try .open(db, arena, table.columns, select) else null;
    defer if (rows) |*new| new.deinit();

    var target = try db.writeTarget(arena, table.name, .{ .kind = .insert, .reads_rows = false });
    const old = target.table;
    defer old.deinit(db.allocator);
    target.table.data_root_page_id = try db.emptyRows();
    target.table.indexes = &.{};
    if (rows) |*new| _ = try new.write(arena, &target);

    const indexes = try gpa.dupe(IndexInfo, table.indexes);
    var new = target.table;
    new.is_filled = has_data;
    new.indexes = indexes;
    for (indexes) |*index| {
        index.* = try db.emptyIndex(index.*);
        try index_build.fill(db, &new, index, .refuse_duplicates);
    }
    db.catalog.replaceTable(&new) catch |err| return Database.catalogError(err);
}

/// Refuses to read a view before its first REFRESH.
pub fn checkFilled(db: *Database, table: *const TableInfo) EngineError!void {
    if (table.is_filled orelse true) return;
    const text = "materialized view \"{s}\" has not been populated";
    const own_name = schema.ownName(table.name);
    const err = db.failAs("55000", EngineError.ViewNotFilled, table.name, text, .{own_name});
    db.detail.suggest("Use the REFRESH MATERIALIZED VIEW command.", .{});
    return err;
}

/// What a statement wants to do to a relation that only a table can have done to it.
pub const Use = enum { change, merge, copy, truncate, lock, trigger, policy, reference };

/// Refuses it for a materialized view.
pub fn checkUse(db: *Database, table: *const TableInfo, use: Use) EngineError!void {
    if (!table.isView()) return;
    const name = table.name;
    const sqlstate = if (use == .merge) "0A000" else "42809";
    const err = switch (use) {
        inline else => |own| db.refuse(sqlstate, name, switch (own) {
            .change => "cannot change materialized view \"{s}\"",
            .merge => "cannot execute MERGE on relation \"{s}\"",
            .copy => "cannot copy to materialized view \"{s}\"",
            .truncate, .policy => "\"{s}\" is not a table",
            .lock => "cannot lock rows in materialized view \"{s}\"",
            .trigger => "relation \"{s}\" cannot have triggers",
            .reference => "referenced relation \"{s}\" is not a table",
        }, .{schema.ownName(name)}),
    };
    if (use == .merge or use == .trigger) explain(db, .@"materialized view");
    return err;
}

/// Refuses an action of ALTER TABLE that is not for views of any kind.
pub fn checkAction(
    db: *Database,
    name: []const u8,
    kind: relation.Kind,
    action: *const ast.AlterTableAction,
) EngineError!void {
    const what = switch (action.*) {
        .rename_to, .rename_column, .set_schema, .owner => return,
        .no_change, .set_view_options, .check_index => return,
        .add_column => "ADD COLUMN",
        .drop_column => "DROP COLUMN",
        .add_constraint, .add_key => "ADD CONSTRAINT",
        .drop_constraint => "DROP CONSTRAINT",
        .validate_constraint => "VALIDATE CONSTRAINT",
        .alter_constraint => "ALTER CONSTRAINT",
        .rename_constraint => "RENAME CONSTRAINT",
        .attach_partition => "ATTACH PARTITION",
        .detach_partition => "DETACH PARTITION",
        .trigger => |change| if (change.is_enabled) "ENABLE TRIGGER" else "DISABLE TRIGGER",
        .row_security => |change| switch (change) {
            .enable => "ENABLE ROW SECURITY",
            .disable => "DISABLE ROW SECURITY",
            .force => "FORCE ROW SECURITY",
            .no_force => "NO FORCE ROW SECURITY",
        },
        .alter_column => |*change| switch (change.action) {
            .no_change => return,
            .set_default, .drop_default => if (kind == .view) return else switch (change.action) {
                .set_default => "ALTER COLUMN ... SET DEFAULT",
                else => "ALTER COLUMN ... DROP DEFAULT",
            },
            .set_type => "ALTER COLUMN ... SET DATA TYPE",
            .set_not_null => "ALTER COLUMN ... SET NOT NULL",
            .drop_not_null => "ALTER COLUMN ... DROP NOT NULL",
            .drop_expression => "ALTER COLUMN ... DROP EXPRESSION",
            else => "ALTER COLUMN",
        },
    };
    const text = "ALTER action {s} cannot be performed on relation \"{s}\"";
    const err = db.refuse("42809", name, text, .{ what, schema.ownName(name) });
    explain(db, kind);
    return err;
}

/// As `checkUse`, for the table with a name. It can be missing.
pub fn checkName(db: *Database, name: []const u8, use: Use) EngineError!void {
    const table = db.catalog.getTable(name) catch return;
    defer table.deinit(db.allocator);
    return checkUse(db, &table, use);
}

/// Refuses a FOR UPDATE for the rows of a materialized view.
pub fn checkLock(
    db: *Database,
    table: *const TableInfo,
    scan: *const PlanNode.Scan,
    clauses: []const ast.LockingClause,
) EngineError!void {
    const own_name = schema.ownName(scan.name());
    for (clauses) |*clause| {
        const is_meant = for (clause.tables) |name| {
            if (std.mem.eql(u8, name, own_name)) break true;
        } else clause.tables.len == 0;
        if (is_meant) try checkUse(db, table, .lock);
    }
}

fn explain(db: *Database, kind: relation.Kind) void {
    db.detail.explain("This operation is not supported for {t}s.", .{kind});
}
