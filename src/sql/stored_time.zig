//! What the time zone of a session does to the texts that the catalog keeps.
//!
//! `DEFAULT '2024-01-01 09:00'` of a TIMESTAMPTZ does not say its time zone. As in PostgreSQL, the
//! session that writes it says which moment it is, so the catalog gets the moment in UTC. Otherwise
//! a CHECK, the condition of an index or a view would mean something else in each session. In the
//! same way, `DEFAULT 'today'` is the day when it is written. DEFAULT current_date is a new one
//! every day. And `DEFAULT '1/8/1999'` is a day in January or in August by the DateStyle of the
//! session that writes it.
//!
//! No text helps where the value of an expression itself depends on the time zone, or on how the
//! session writes a day. An index has to find the same rows for all sessions, so it cannot have
//! such an expression.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const rule_text = @import("rule_text.zig");
const stored_text = @import("stored_text.zig");
const text_style = @import("text_style.zig");
const time_text = @import("time_text.zig");
const typing = @import("typing.zig");

/// Writes the texts of a table with their moments in UTC. Policies and triggers have done it
/// already.
pub fn settleTable(db: *Database, arena: *ast.AstArena, name: []const u8) EngineError!void {
    const gpa = arena.allocator();
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    const columns = try db.rowColumns(gpa, &table, &.{});
    const texts = stored_text.ofTable(&db.catalog, gpa, name) catch |err|
        return Database.catalogError(err);
    for (texts) |*text| {
        const target: cast.Target = switch (text.owner) {
            .default, .generated => |of| .ofColumn(&table.columns[table.columnIndex(of.name).?]),
            .check, .index => .{ .column_type = .boolean },
            else => continue,
        };
        const sql = try settledExpr(db, arena, columns, text.sql, target);
        if (sql.ptr == text.sql.ptr) continue;
        stored_text.replace(&db.catalog, gpa, text.owner, sql) catch |err|
            return Database.catalogError(err);
    }
}

/// The text of an expression with its moments in UTC, or the same one if it has none. `target` is
/// what gets the value.
pub fn settledExpr(
    db: *Database,
    arena: *ast.AstArena,
    columns: []const typing.Column,
    sql: []const u8,
    target: cast.Target,
) EngineError![]const u8 {
    if (std.mem.findScalar(u8, sql, '\'') == null) return sql;
    const parsed = try parse(db, arena, sql, true) orelse return sql;
    var use: typing.ZoneUse = .{};
    typing.noteZones(arena, sourceOf(db, &use), parsed.root.expr, columns, target) catch |err|
        return db.typingError(err);
    return settled(arena.allocator(), sql, &parsed, &use);
}

pub fn settledPolicy(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreatePolicyStmt,
) EngineError!ast.CreatePolicyStmt {
    const table = try db.openTable(stmt.table_name);
    defer table.deinit(db.allocator);
    const columns = try db.rowColumns(arena.allocator(), &table, &.{});
    var policy = stmt.*;
    const boolean: cast.Target = .{ .column_type = .boolean };
    for ([_]*?[]const u8{ &policy.using_expr_sql, &policy.with_check_expr_sql }) |sql| {
        const text = sql.* orelse continue;
        const timed = try settledExpr(db, arena, columns, text, boolean);
        sql.* = try rule_text.settled(db, arena, table.name, timed);
    }
    return policy;
}

/// The text of the condition of a trigger with its moments in UTC.
pub fn settledWhen(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTriggerStmt,
) EngineError!?[]const u8 {
    const sql = stmt.when_condition_sql orelse return null;
    // Those of a view have no row.
    const is_view = db.catalog.viewExists(stmt.table_name) catch |err|
        return Database.catalogError(err);
    if (is_view) return try settledExpr(db, arena, &.{}, sql, .{ .column_type = .boolean });
    const table = try db.openTable(stmt.table_name);
    defer table.deinit(db.allocator);
    const columns = try db.rowColumns(arena.allocator(), &table, &.{ "new", "old" });
    return try settledExpr(db, arena, columns, sql, .{ .column_type = .boolean });
}

/// As `settledExpr`, for the statement that makes a view, or the query of one.
pub fn settledView(db: *Database, arena: *ast.AstArena, sql: []const u8) EngineError![]const u8 {
    if (std.mem.findScalar(u8, sql, '\'') == null) return sql;
    const parsed = try parse(db, arena, sql, false) orelse return sql;
    var use: typing.ZoneUse = .{};
    for (parsed.root.stmts) |stmt| {
        const select: ast.Stmt = switch (stmt) {
            .create_view => |*view| .{ .select = view.select },
            .select => stmt,
            else => continue,
        };
        typing.noteZonesOf(arena, sourceOf(db, &use), select) catch |err| switch (err) {
            error.OutOfMemory => return EngineError.OutOfMemory,
            else => return sql, // It says what is wrong as soon as somebody reads the view.
        };
    }
    return settled(arena.allocator(), sql, &parsed, &use);
}

/// For the error about an expression that `changesWithSession`.
pub const why_changing = "Its value depends on the time zone, DateStyle, IntervalStyle or " ++
    "bytea_output of the session.";
pub const how_to_fix = "Name the time zone, as in (at AT TIME ZONE 'UTC')::date, or the form, " ++
    "as in to_char(day, 'YYYY-MM-DD').";

/// Whether an expression has another value with other settings, for the same row.
pub fn changesWithSession(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
    target: cast.Target,
) EngineError!bool {
    const columns = try db.rowColumns(arena.allocator(), table, &.{});
    const expr = try db.parseStoredExpr(arena, sql);
    var use: typing.ZoneUse = .{};
    typing.noteZones(arena, sourceOf(db, &use), expr, columns, target) catch |err|
        return db.typingError(err);
    return use.changes_value;
}

fn sourceOf(db: *Database, use: *typing.ZoneUse) typing.Source {
    var source = db.typeSource();
    source.zone_use = use;
    return source;
}

fn parse(
    db: *Database,
    arena: *ast.AstArena,
    sql: []const u8,
    is_expression: bool,
) EngineError!?stored_text.Parsed {
    // Nobody asks for the owner.
    return stored_text.parse(&db.catalog, arena, &.{
        .sql = sql,
        .is_expression = is_expression,
        .owner = .{ .view = "" },
    });
}

fn momentText(gpa: Allocator, noted: *const typing.ZoneUse.Moment) cast.Error![]const u8 {
    if (noted.column_type == .timestamptz) return cast.momentText(gpa, noted.text);
    const target: cast.Target = .{ .column_type = noted.column_type };
    const value = try cast.convert(gpa, .{ .text = noted.text }, target, .explicit);
    const fixed: text_style.Fixed = .begin();
    defer fixed.end();
    return cast.format(gpa, value);
}

fn settled(
    gpa: Allocator,
    sql: []const u8,
    parsed: *const stored_text.Parsed,
    use: *const typing.ZoneUse,
) Allocator.Error![]const u8 {
    var changes: std.ArrayList(stored_text.Change) = .empty;
    for (use.moments.items) |noted| {
        const text = noted.text;
        const is_fixed = switch (noted.column_type) {
            .interval => false,
            .timestamptz => cast.namesZone(text),
            else => true,
        };
        if (is_fixed and !cast.namesToday(text) and !time_text.dependsOnOrder(text)) continue;
        const moment = momentText(gpa, &noted) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue, // It is an error as soon as somebody needs it.
        };
        const quoted = try std.fmt.allocPrint(gpa, "'{s}'", .{moment});
        for (parsed.parts.literals.items) |part| {
            if (part.text.ptr != text.ptr) continue;
            try changes.append(gpa, .{ .token = part.token, .text = quoted });
        }
    }
    if (changes.items.len == 0) return sql;
    return stored_text.changed(gpa, sql, changes.items);
}
