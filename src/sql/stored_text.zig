//! The SQL that the catalog keeps as text: the expressions of columns, constraints and policies,
//! and the statements of views, triggers and functions. What such a text names can get another name
//! or go away.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog_mod = @import("catalog.zig");
const Catalog = catalog_mod.Catalog;
const domain_mod = @import("domain.zig");
const Domain = domain_mod.Domain;
const dump = @import("dump.zig");
const Parser = @import("parser.zig").Parser;
const sql_function = @import("sql_function.zig");
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const Token = @import("tokenizer.zig").Token;
const with_query = @import("with_query.zig");

pub const StoredText = struct {
    sql: []const u8,
    /// If not, there are statements.
    is_expression: bool,
    owner: Owner,
};

/// What a text is a part of.
pub const Owner = union(enum) {
    default: OfTable,
    generated: OfTable,
    check: OfTable,
    index: OfIndex,
    /// An expression behind PARTITION BY.
    partition_key: struct { table: []const u8, expression: usize },
    policy: OfTable,
    view: []const u8,
    /// The DEFAULT of a column of a view.
    view_default: OfTable,
    materialized_view: []const u8,
    trigger: *const StoredTrigger,
    function: []const u8,
    /// The DEFAULT of a domain.
    domain_default: []const u8,
    domain_check: struct { domain: []const u8, name: []const u8 },

    /// The domain whose part it is.
    pub fn domainName(owner: Owner) ?[]const u8 {
        return switch (owner) {
            .domain_default => |name| name,
            .domain_check => |of| of.domain,
            else => null,
        };
    }

    /// The table whose part it is.
    pub fn tableName(owner: Owner) ?[]const u8 {
        return switch (owner) {
            .default, .generated, .check, .policy => |of| of.table,
            .index => |of| of.table,
            .partition_key => |of| of.table,
            .trigger => |trigger| trigger.table,
            .view, .view_default, .materialized_view => null,
            .function, .domain_default, .domain_check => null,
        };
    }

    pub const OfTable = struct { table: []const u8, name: []const u8 };
    pub const OfIndex = struct {
        table: []const u8,
        name: []const u8,
        /// Which of its expressions it is, or null for the condition.
        expression: ?usize,
    };

    /// As PostgreSQL calls it.
    pub fn format(owner: Owner, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (owner) {
            .default => |of| {
                const text = "default value for column {s} of table {s}";
                try writer.print(text, .{ of.name, of.table });
            },
            .view_default => |of| {
                const text = "default value for column {s} of view {s}";
                try writer.print(text, .{ of.name, of.table });
            },
            .generated => |of| try writer.print("column {s} of table {s}", .{ of.name, of.table }),
            .check => |of| try writer.print("constraint {s} on table {s}", .{ of.name, of.table }),
            .index => |of| try writer.print("index {s}", .{of.name}),
            .partition_key => |of| try writer.print("table {s}", .{of.table}),
            .policy => |of| try writer.print("policy {s} on table {s}", .{ of.name, of.table }),
            .domain_default => |name| try writer.print("type {s}", .{name}),
            .domain_check => |of| try writer.print("constraint {s}", .{of.name}),
            .trigger => |trigger| {
                try writer.print("trigger {s} on table {s}", .{ trigger.name, trigger.table });
            },
            .materialized_view => |name| try writer.print("materialized view {s}", .{name}),
            inline .view, .function => |name, kind| try writer.print("{t} {s}", .{ kind, name }),
        }
    }
};

/// All texts of the catalog. `arena` owns them. What is damaged has none.
pub fn all(catalog: *Catalog, arena: Allocator) ![]const StoredText {
    var texts: std.ArrayList(StoredText) = .empty;
    for (try catalog.listTables(arena)) |name| try addOfTable(catalog, arena, &texts, name);
    for (try catalog.listEntries(arena, .domain)) |entry| {
        const found = catalog.findDomain(entry.name) catch |err|
            if (isDamage(err)) continue else return err;
        const domain = found orelse continue;
        const own_default: Owner = .{ .domain_default = domain.name };
        try add(arena, &texts, domain.default_sql, own_default);
        for (domain.checks) |*check| {
            const names: @FieldType(Owner, "domain_check") = .{
                .domain = domain.name,
                .name = check.name,
            };
            try add(arena, &texts, check.sql, .{ .domain_check = names });
        }
    }
    for (try catalog.listEntries(arena, .view)) |entry| {
        try addOfView(catalog, arena, &texts, entry.name);
    }
    for (try catalog.listEntries(arena, .materialized_view)) |entry| {
        try texts.append(arena, .{
            .sql = entry.value,
            .is_expression = false,
            .owner = .{ .materialized_view = entry.name },
        });
    }
    for (try catalog.listTriggers(arena)) |trigger| {
        const owner: Owner = .{ .trigger = trigger };
        try add(arena, &texts, trigger.when_sql, owner);
        if (trigger.action == .statements) try texts.append(arena, .{
            .sql = trigger.action.statements,
            .is_expression = false,
            .owner = owner,
        });
    }
    for (try catalog.listEntries(arena, .function)) |entry| {
        const function = catalog.getFunction(entry.name) catch |err|
            if (isDamage(err)) continue else return err;
        const owner: Owner = .{ .function = function.name };
        if (function.language == .sql) try texts.append(arena, .{
            .sql = try sql_function.queryText(arena, function.body),
            .is_expression = false,
            .owner = owner,
        });
        for (function.declared) |*parameter| {
            try add(arena, &texts, parameter.default_sql, owner);
            try addType(arena, &texts, parameter.type, owner);
        }
        if (function.aggregate) |*own| try addType(arena, &texts, own.state, owner);
        switch (function.result.kind) {
            .value => |target| try addType(arena, &texts, target, owner),
            .row => |name| {
                const known = try catalog.findComposite(name);
                const row = known orelse try catalog.findRowType(name) orelse continue;
                try addType(arena, &texts, row.target(), owner);
            },
            .record, .nothing, .trigger => {},
        }
    }
    return texts.items;
}

/// As `all`, for one table.
pub fn ofTable(catalog: *Catalog, arena: Allocator, name: []const u8) ![]const StoredText {
    var texts: std.ArrayList(StoredText) = .empty;
    try addOfTable(catalog, arena, &texts, name);
    return texts.items;
}

/// An expression that names a type, if somebody has made it.
fn addType(
    arena: Allocator,
    texts: *std.ArrayList(StoredText),
    target: cast.Target,
    owner: Owner,
) !void {
    if (target.modifier.typeName().len == 0) return;
    const name = try dump.typeText(arena, target);
    try add(arena, texts, try std.fmt.allocPrint(arena, "NULL::{s}", .{name}), owner);
}

fn isDamage(err: anyerror) bool {
    return err == error.InvalidSchemaData;
}

fn addOfView(
    catalog: *Catalog,
    arena: Allocator,
    texts: *std.ArrayList(StoredText),
    name: []const u8,
) !void {
    const view = catalog.getView(name) catch |err| return if (isDamage(err)) {} else err;
    defer view.deinit();
    try texts.append(arena, .{
        .sql = try arena.dupe(u8, view.sql),
        .is_expression = false,
        .owner = .{ .view = name },
    });
    for (try catalog.viewDefaults(arena, name)) |default| {
        const own: Owner.OfTable = .{ .table = name, .name = default.name };
        try add(arena, texts, default.value, .{ .view_default = own });
    }
}

fn addOfTable(
    catalog: *Catalog,
    arena: Allocator,
    texts: *std.ArrayList(StoredText),
    name: []const u8,
) !void {
    const table = catalog.getTable(name) catch |err| return if (isDamage(err)) {} else err;
    defer table.deinit(catalog.allocator);
    for (table.columns) |*column| {
        const own: Owner.OfTable = .{ .table = name, .name = try arena.dupe(u8, column.name) };
        try add(arena, texts, column.default_expr, .{ .default = own });
        try add(arena, texts, column.generated_expr, .{ .generated = own });
    }
    for (table.constraints) |*constraint| {
        if (constraint.rule != .check) continue;
        const own: Owner.OfTable = .{ .table = name, .name = try arena.dupe(u8, constraint.name) };
        try add(arena, texts, constraint.rule.check, .{ .check = own });
    }
    for (table.indexLists()) |indexes| for (indexes) |*index| {
        if (index.isPlain()) continue;
        const own = try arena.dupe(u8, index.index_name);
        for (index.expressions, 0..) |sql, i| {
            const place: Owner.OfIndex = .{ .table = name, .name = own, .expression = i };
            try add(arena, texts, sql, .{ .index = place });
        }
        const place: Owner.OfIndex = .{ .table = name, .name = own, .expression = null };
        try add(arena, texts, index.condition, .{ .index = place });
    };
    if (table.partitioning) |*own| for (own.key.expressions, 0..) |sql, i| {
        const owner: Owner = .{ .partition_key = .{ .table = name, .expression = i } };
        try add(arena, texts, sql, owner);
    };
    const policies = catalog.policiesOf(arena, name) catch |err|
        if (isDamage(err)) return else return err;
    for (policies) |*policy| {
        const owner: Owner = .{ .policy = .{ .table = name, .name = policy.policy_name } };
        try add(arena, texts, policy.using_expr orelse "", owner);
        try add(arena, texts, policy.with_check_expr orelse "", owner);
    }
}

/// Adds an expression, unless it is empty.
fn add(
    arena: Allocator,
    texts: *std.ArrayList(StoredText),
    sql: []const u8,
    owner: Owner,
) Allocator.Error!void {
    if (sql.len == 0) return;
    try texts.append(arena, .{
        .sql = try arena.dupe(u8, sql),
        .is_expression = true,
        .owner = owner,
    });
}

/// Gives a view another text, and a table other ones for its columns, constraints and indexes. A
/// column without a text has no DEFAULT, and a domain loses a condition without one. The texts of a
/// policy, a trigger and a function cannot change.
pub fn replace(catalog: *Catalog, arena: Allocator, owner: Owner, sql: []const u8) !void {
    switch (owner) {
        .view => |name| {
            const view = try catalog.getView(name);
            defer view.deinit();
            try catalog.createView(name, sql, true, false, view.column_names, view.options);
        },
        .materialized_view => |name| try catalog.setEntry(.materialized_view, name, sql),
        .view_default => |of| try catalog.setViewDefault(of.table, of.name, sql),
        .default, .generated => |of| {
            const table = try catalog.getTable(of.table);
            defer table.deinit(catalog.allocator);
            const columns = try arena.dupe(catalog_mod.ColumnInfo, table.columns);
            const column = &columns[table.columnIndex(of.name).?];
            if (owner == .default) column.default_expr = sql else column.generated_expr = sql;
            column.flags.has_default = column.default_expr.len > 0;
            var altered = table;
            altered.columns = columns;
            try catalog.replaceTable(&altered);
            try catalog.storeColumnEntries(of.table, column);
        },
        .check => |of| {
            const table = try catalog.getTable(of.table);
            defer table.deinit(catalog.allocator);
            const constraints = try arena.dupe(catalog_mod.Constraint, table.constraints);
            for (constraints) |*constraint| {
                const is_it = constraint.rule == .check and
                    std.mem.eql(u8, constraint.name, of.name);
                if (is_it) constraint.rule = .{ .check = sql };
            }
            var altered = table;
            altered.constraints = constraints;
            try catalog.replaceTable(&altered);
        },
        .index => |of| try replaceInIndex(catalog, arena, &of, sql),
        .partition_key => |of| {
            const table = try catalog.getTable(of.table);
            defer table.deinit(catalog.allocator);
            var altered = table;
            const key = &altered.partitioning.?.key;
            const expressions = try arena.dupe([]const u8, key.expressions);
            expressions[of.expression] = sql;
            key.expressions = expressions;
            try catalog.replaceTable(&altered);
        },
        .domain_default, .domain_check => {
            var domain = (try catalog.findDomain(owner.domainName().?)).?.*;
            if (owner == .domain_default) {
                domain.default_sql = sql;
            } else {
                domain.checks = try checksWith(arena, &domain, owner.domain_check.name, sql);
            }
            try catalog.storeDomain(&domain);
        },
        .policy, .trigger, .function => unreachable,
    }
}

fn replaceInIndex(
    catalog: *Catalog,
    arena: Allocator,
    of: *const Owner.OfIndex,
    sql: []const u8,
) !void {
    const table = try catalog.getTable(of.table);
    defer table.deinit(catalog.allocator);
    var altered = table;
    const lists = [_]*[]const catalog_mod.IndexInfo{ &altered.indexes, &altered.idle_indexes };
    for (lists) |list| {
        const indexes = try arena.dupe(catalog_mod.IndexInfo, list.*);
        for (indexes) |*index| {
            if (!std.mem.eql(u8, index.index_name, of.name)) continue;
            const expressions = try arena.dupe([]const u8, index.expressions);
            if (of.expression) |i| expressions[i] = sql else index.condition = sql;
            index.expressions = expressions;
        }
        list.* = indexes;
    }
    try catalog.replaceTable(&altered);
}

/// The conditions of a domain with another text for one of them, or without it.
fn checksWith(
    arena: Allocator,
    domain: *const Domain,
    name: []const u8,
    sql: []const u8,
) Allocator.Error![]const domain_mod.Check {
    var checks: std.ArrayList(domain_mod.Check) = .empty;
    for (domain.checks) |check| {
        var own = check;
        if (std.mem.eql(u8, check.name, name)) {
            if (sql.len == 0) continue;
            own.sql = sql;
        }
        try checks.append(arena, own);
    }
    return checks.items;
}

/// What the parser has read of a text.
pub const Parsed = struct {
    root: union(enum) { expr: *const ast.Expr, stmts: []const ast.Stmt },
    /// The names of types and the string literals. An expression of `root` has the same slices.
    parts: Parser.Parts,

    /// Whether the text reads a table there, and not a query of a WITH that has its name.
    pub fn readsTable(self: *const Parsed, part: *const Parser.TablePart) bool {
        switch (self.root) {
            .expr => |expr| return with_query.isTable(*const ast.Expr, expr, part.name),
            .stmts => |stmts| for (stmts) |*stmt| {
                const holds = if (stmt.* == .select)
                    with_query.isTable(*const ast.SelectStmt, &stmt.select, part.name)
                else
                    with_query.isTable(ast.Stmt, stmt.*, part.name);
                if (holds) return true;
            },
        }
        return false;
    }
};

/// Null for a text that does not parse. Nobody can use what has it.
pub fn parse(
    catalog: *Catalog,
    arena: *ast.AstArena,
    text: *const StoredText,
) error{OutOfMemory}!?Parsed {
    const gpa = arena.allocator();
    var parser = Parser.init(gpa, text.sql, arena) catch return error.OutOfMemory;
    catalog.restoreNames(&parser) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    var parts: Parser.Parts = .{ .gpa = gpa };
    parser.parts = &parts;
    const root = readAll(&parser, gpa, text.is_expression) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    return .{ .root = root, .parts = parts };
}

fn readAll(
    parser: *Parser,
    gpa: Allocator,
    is_expression: bool,
) Parser.Error!@FieldType(Parsed, "root") {
    if (is_expression) return .{ .expr = try parser.parseExpr(0) };
    var stmts: std.ArrayList(ast.Stmt) = .empty;
    while (try parser.parseStatement()) |stmt| try stmts.append(gpa, stmt);
    return .{ .stmts = stmts.items };
}

/// What comes into a text in the place of a token.
pub const Change = struct {
    token: Token,
    text: []const u8,

    fn isBefore(_: void, a: Change, b: Change) bool {
        return a.token.start < b.token.start;
    }
};

/// The text with the changes. A token can be there more than once.
pub fn changed(
    arena: Allocator,
    sql: []const u8,
    changes: []Change,
) Allocator.Error![]const u8 {
    std.mem.sort(Change, changes, {}, Change.isBefore);
    var result: std.ArrayList(u8) = .empty;
    var end: usize = 0;
    for (changes) |change| {
        if (change.token.start < end) continue;
        try result.appendSlice(arena, sql[end..change.token.start]);
        try result.appendSlice(arena, change.text);
        end = change.token.start + change.token.len;
    }
    try result.appendSlice(arena, sql[end..]);
    return result.items;
}
