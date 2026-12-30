//! CREATE TABLE with `LIKE table` among its columns: it gets the columns of another table, and with
//! INCLUDING what else that one has. The two have nothing to do with each other after that.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const Database = @import("engine.zig").Database;
const exclusion = @import("exclusion.zig");
const Dump = @import("dump.zig").Dump;
const EngineError = @import("engine.zig").EngineError;
const IndexInfo = catalog.IndexInfo;
const index_rule = @import("index_rule.zig");
const Parser = @import("parser.zig").Parser;
const relation = @import("relation.zig");
const sequence = @import("sequence.zig");
const sequence_text = @import("sequence_text.zig");
const TableInfo = catalog.TableInfo;

/// The same table with its own definitions only.
pub fn expanded(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!ast.CreateTableStmt {
    const gpa = arena.allocator();
    var columns: std.ArrayList(ast.ColumnDef) = .empty;
    var constraints: std.ArrayList(ast.TableConstraint) = .empty;
    var next: usize = 0;
    for (stmt.likes) |*like| {
        try columns.appendSlice(gpa, stmt.columns[next..like.place]);
        next = like.place;
        const source: Source = try .open(db, arena, like.table);
        defer source.close(db);
        const table = &source.table;
        const definition = try definitionOf(db, arena, table, like.including);
        try columns.appendSlice(gpa, definition.columns);
        try constraints.appendSlice(gpa, definition.table_constraints);
        if (!like.including.indexes) continue;
        for (table.constraints) |*constraint| {
            if (constraint.rule == .exclusion) {
                const own = try exclusion.definitionOf(db, arena, table, constraint);
                try constraints.append(gpa, own);
                continue;
            }
            const names = constraint.keyColumns() orelse continue;
            const index = table.keyIndexOf(constraint);
            const own: ast.Key = .{
                .columns = try dupeNames(gpa, names),
                .index = .{
                    .included_columns = try dupeNames(gpa, index.included_columns),
                    .are_nulls_equal = index.are_nulls_equal,
                },
            };
            try constraints.append(gpa, .{
                .rule = if (constraint.rule == .primary_key)
                    .{ .primary_key = own }
                else
                    .{ .unique = own },
                .flags = constraint.flags,
            });
        }
    }
    try columns.appendSlice(gpa, stmt.columns[next..]);
    try constraints.appendSlice(gpa, stmt.table_constraints);
    var whole = stmt.*;
    whole.likes = &.{};
    whole.columns = columns.items;
    whole.table_constraints = constraints.items;
    return whole;
}

fn dupeNames(gpa: Allocator, names: []const []const u8) Allocator.Error![]const []const u8 {
    const own = try gpa.alloc([]const u8, names.len);
    for (own, names) |*to, name| to.* = try gpa.dupe(u8, name);
    return own;
}

/// A table, a view with the columns of its query, or a composite type.
const Source = struct {
    table: TableInfo,
    is_own: bool,

    fn open(db: *Database, arena: *ast.AstArena, name: []const u8) EngineError!Source {
        const kind = try relation.kindOf(db, name) orelse .table;
        const has_rows = kind == .table or kind == .@"materialized view";
        if (has_rows) return .{ .table = try db.openTable(name), .is_own = true };
        const composite = db.catalog.findComposite(name) catch |err|
            return Database.catalogError(err);
        if (composite) |found| {
            const columns = try arena.allocator().alloc(catalog.ColumnInfo, found.fields.len);
            for (columns, found.fields) |*column, *field| column.* = .{
                .name = field.name,
                .column_type = field.type.column_type,
                .flags = .{ .has_modifier = !std.meta.eql(field.type.modifier, .{}) },
                .modifier = field.type.modifier,
            };
            return .ofColumns(name, columns);
        }
        if (kind != .view) {
            const text = "relation \"{s}\" is invalid in LIKE clause";
            const err = db.refuse("42809", name, text, .{name});
            const kinds = if (kind == .index) "indexes" else "sequences";
            db.detail.explain("This operation is not supported for {s}.", .{kinds});
            return err;
        }
        const view = try arena.create(ast.TableRef, .{ .table_name = .{ .name = name } });
        const star = try arena.allocator().dupe(ast.ResultColumn, &.{.all_columns});
        const query: ast.Stmt = .{ .select = .{ .columns = star, .from = view } };
        const columns = try db.columnsOfQuery(arena, query, &.{});
        return .ofColumns(name, columns);
    }

    fn ofColumns(name: []const u8, columns: []const catalog.ColumnInfo) Source {
        const table: TableInfo = .{ .name = name, .columns = columns, .constraints = &.{} };
        return .{ .table = table, .is_own = false };
    }

    fn close(self: *const Source, db: *Database) void {
        if (self.is_own) self.table.deinit(db.allocator);
    }
};

/// The columns, and the conditions with the names that they have.
pub fn definitionOf(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    including: ast.LikeClause.Including,
) EngineError!ast.CreateTableStmt {
    const gpa = arena.allocator();
    var text: std.Io.Writer.Allocating = .init(gpa);
    var dump: Dump = .init(db, &text.writer);
    defer dump.deinit();
    writeDefinition(db, gpa, &dump, table, including) catch |err| return switch (err) {
        error.WriteFailed, error.OutOfMemory => error.OutOfMemory,
        else => |other| Database.catalogError(other),
    };
    var parser = Parser.init(gpa, text.written(), arena) catch return error.OutOfMemory;
    db.catalog.restoreNames(&parser) catch |err| return Database.catalogError(err);
    const stmt = parser.parseStatement() catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.ParseFailed => Database.catalogError(error.InvalidSchemaData),
    };
    const definition = stmt.?.create_table;
    // A sequence of its own has a name of its own.
    const columns = try gpa.dupe(ast.ColumnDef, definition.columns);
    for (columns) |*column| if (column.identity) |*identity| {
        identity.options.name = null;
    };
    return .{
        .name = "",
        .columns = columns,
        .table_constraints = definition.table_constraints,
    };
}

fn writeDefinition(
    db: *Database,
    gpa: Allocator,
    dump: *Dump,
    table: *const TableInfo,
    including: ast.LikeClause.Including,
) anyerror!void {
    try dump.out.writeAll("CREATE TABLE a (");
    for (table.columns, 0..) |*column, i| {
        if (i > 0) try dump.out.writeAll(",");
        const own = try columnLike(db, gpa, table, column, including);
        const rest = try dump.writeColumn(table, &own, &.{});
        std.debug.assert(rest.len == 0);
    }
    if (including.constraints) for (table.constraints) |*constraint| {
        if (constraint.rule != .check) continue;
        try dump.out.writeAll(", CONSTRAINT ");
        try dump.writeName(constraint.name);
        try dump.writeExpression(" CHECK (", constraint.rule.check, ")");
    };
    try dump.out.writeAll(")");
}

fn columnLike(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    column: *const ColumnInfo,
    including: ast.LikeClause.Including,
) !ColumnInfo {
    var own = column.*;
    if (!including.defaults) own.default_expr = "";
    if (!including.generated) own.generated_expr = "";
    const is_identity = own.numbering.identity != null;
    if (own.flags.autoincrement and !(is_identity and including.identity)) {
        if (!is_identity and including.defaults) {
            // Both columns take numbers from the same sequence.
            const name = try sequence.nameOf(db, gpa, table, column);
            const quoted = try sequence_text.quoted(gpa, name);
            const literal = try std.mem.replaceOwned(u8, gpa, quoted, "'", "''");
            own.default_expr = try std.fmt.allocPrint(gpa, "nextval('{s}')", .{literal});
        }
        own.flags.autoincrement = false;
        own.numbering = .{};
    }
    own.flags.has_default = own.default_expr.len > 0;
    own.flags.is_generated = own.generated_expr.len > 0;
    own.flags.old_check = false;
    return own;
}

/// Once the table is there, it gets the indexes and the comments.
pub fn finish(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!void {
    for (stmt.likes) |*like| {
        if (!like.including.indexes and !like.including.comments) continue;
        const source: Source = try .open(db, arena, like.table);
        defer source.close(db);
        const table = &source.table;
        if (like.including.comments) for (table.columns) |*column| {
            const from: Commented = .{ .name = table.name, .column = column.name };
            try copyComment(db, from, .{ .name = stmt.name, .column = column.name });
        };
        if (like.including.comments and like.including.constraints) {
            for (table.constraints) |*constraint| {
                if (constraint.rule != .check) continue;
                const name = constraint.name;
                db.catalog.copyDescription(
                    &.{ .kind = .constraint, .owner = table.name, .name = name },
                    &.{ .kind = .constraint, .owner = stmt.name, .name = name },
                ) catch |err| return Database.catalogError(err);
            }
        }
        if (!like.including.indexes) continue;
        for (table.indexLists()) |indexes| for (indexes) |*index| {
            const name = try copyIndex(db, arena, table, index, stmt.name) orelse continue;
            if (!like.including.comments) continue;
            try copyComment(db, .{ .name = index.index_name }, .{ .name = name });
        };
    }
}

const Commented = struct { name: []const u8, column: []const u8 = "" };

fn copyComment(db: *Database, from: Commented, to: Commented) EngineError!void {
    const text = (db.catalog.getComment(db.allocator, from.name, from.column) catch |err|
        return Database.catalogError(err)) orelse return;
    defer db.allocator.free(text);
    db.catalog.setComment(to.name, to.column, text) catch |err| return Database.catalogError(err);
}

/// Returns the name of the new index, or null for one that a constraint has made already.
fn copyIndex(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    index: *const IndexInfo,
    new_table: []const u8,
) EngineError!?[]const u8 {
    if (table.isOfConstraint(index)) return null;
    var stmt = try index_rule.statementOf(db, arena, table, index);
    stmt.table = new_table;
    stmt.name = try relation.nameForIndex(db, arena.allocator(), &stmt);
    const result = try db.executeCreateIndex(&stmt);
    std.debug.assert(result.rows == null);
    return stmt.name;
}
