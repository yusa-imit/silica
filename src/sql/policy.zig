//! Row security: which rows of a table the policies let a statement read, change and write.
//!
//! The rules are those of PostgreSQL. A row passes if one permissive policy for the command takes
//! it, and all restrictive ones. Without a permissive policy, no row passes. Other than
//! there, they count for a superuser and for the owner of the table too, so for every statement but
//! `.dump`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const access = @import("access.zig");
const ast = @import("ast.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const materialized_view = @import("materialized_view.zig");
const notice = @import("notice.zig");
const Parser = @import("parser.zig").Parser;
const query_once = @import("query_once.zig");
const reason = @import("reason.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const role = @import("role.zig");
const schema = @import("schema.zig");
const StoredPolicy = @import("stored_policy.zig").StoredPolicy;
const stored_time = @import("stored_time.zig");

const Database = engine.Database;
const EngineError = engine.EngineError;
const Expr = ast.Expr;
const PlanNode = @import("planner.zig").PlanNode;
const Row = executor.Row;
const RowIterator = executor.RowIterator;

// ── The statements ──

/// What stands behind the name and the table, or behind FOR.
pub fn parseParts(parser: *Parser, stmt: *ast.CreatePolicyStmt) Parser.Error!void {
    if (parser.match(.kw_to)) stmt.roles = try role.parsePolicyRoles(parser);
    if (parser.match(.kw_using)) {
        stmt.using_expr, stmt.using_expr_sql = try parseCondition(parser);
    }
    if (parser.match(.kw_with)) {
        _ = try parser.expect(.kw_check);
        stmt.with_check_expr, stmt.with_check_expr_sql = try parseCondition(parser);
    }
}

fn parseCondition(parser: *Parser) Parser.Error!struct { Expr, []const u8 } {
    _ = try parser.expect(.left_paren);
    const start = parser.peek().start;
    const expr = try parser.parseExpr(0);
    const sql = try parser.sourceSince(start);
    _ = try parser.expect(.right_paren);
    return .{ expr.*, sql };
}

/// Behind ALTER POLICY.
pub fn parseAlter(parser: *Parser) Parser.Error!ast.AlterPolicyStmt {
    const name = try parser.expectIdentifier();
    _ = try parser.expect(.kw_on);
    var stmt: ast.AlterPolicyStmt = .{
        .change = .{ .policy_name = name, .table_name = try parser.expectRelation() },
    };
    if (parser.match(.kw_rename)) {
        _ = try parser.expect(.kw_to);
        stmt.new_name = try parser.expectIdentifier();
    } else try parseParts(parser, &stmt.change);
    return stmt;
}

pub fn create(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreatePolicyStmt,
) EngineError!void {
    const roles = try rolesOf(db, arena.allocator(), stmt.roles);
    try db.checkStatement(.{ .create_policy = stmt.* });
    try materialized_view.checkName(db, stmt.table_name, .policy);
    if (try find(db, arena.allocator(), stmt.table_name, stmt.policy_name) != null) {
        return isThere(db, stmt.table_name, stmt.policy_name);
    }
    const settled = try stored_time.settledPolicy(db, arena, stmt);
    var policy: StoredPolicy = .ofStatement(&settled);
    policy.roles = roles;
    db.catalog.putPolicy(&policy) catch |err| return Database.catalogError(err);
}

/// The roles that a policy names, or none if it is for everybody.
fn rolesOf(
    db: *Database,
    arena: Allocator,
    names: []const []const u8,
) EngineError![]const []const u8 {
    for (names) |name| {
        if (name.len > 0) continue;
        if (names.len > 1) {
            try notice.warn(db, "22023", "ignoring specified roles other than PUBLIC", .{});
        }
        return &.{};
    }
    for (names) |name| try role.checkThere(db, name);
    return arena.dupe([]const u8, names);
}

fn find(
    db: *Database,
    arena: Allocator,
    table: []const u8,
    name: []const u8,
) EngineError!?StoredPolicy {
    return db.catalog.findPolicy(arena, table, name) catch |err| Database.catalogError(err);
}

fn isThere(db: *Database, table: []const u8, name: []const u8) EngineError {
    const text = "policy \"{s}\" for table \"{s}\" already exists";
    return db.refuse("42710", name, text, .{ name, schema.ownName(table) });
}

pub fn alter(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterPolicyStmt,
) EngineError!void {
    const gpa = arena.allocator();
    const change = &stmt.change;
    const table = try db.openTable(change.table_name);
    defer table.deinit(db.allocator);
    try materialized_view.checkName(db, table.name, .policy);
    const roles = try rolesOf(db, gpa, change.roles);
    var policy = try find(db, gpa, table.name, change.policy_name) orelse {
        const text = "policy \"{s}\" for table \"{s}\" does not exist";
        const args = .{ change.policy_name, schema.ownName(table.name) };
        return db.refuse("42704", change.policy_name, text, args);
    };
    if (stmt.new_name) |name| return rename(db, gpa, &policy, name);

    var checked = change.*;
    checked.command = policy.command;
    const only_shows = policy.command == .select or policy.command == .delete;
    if (only_shows and change.with_check_expr != null) {
        const text = "only USING expression allowed for SELECT, DELETE";
        return db.refuse("42601", "", text, .{});
    }
    try db.checkStatement(.{ .create_policy = checked });
    const settled = try stored_time.settledPolicy(db, arena, &checked);
    if (change.roles.len > 0) policy.roles = roles;
    if (settled.using_expr_sql) |sql| policy.using_expr = sql;
    if (settled.with_check_expr_sql) |sql| policy.with_check_expr = sql;
    db.catalog.putPolicy(&policy) catch |err| return Database.catalogError(err);
}

fn rename(
    db: *Database,
    arena: Allocator,
    policy: *const StoredPolicy,
    name: []const u8,
) EngineError!void {
    const table = policy.table_name;
    if (try find(db, arena, table, name) != null) return isThere(db, table, name);
    var renamed = policy.*;
    renamed.policy_name = name;
    db.catalog.putPolicy(&renamed) catch |err| return Database.catalogError(err);
    db.catalog.moveDescription(
        &.{ .kind = .policy, .owner = table, .name = policy.policy_name },
        &.{ .kind = .policy, .owner = table, .name = name },
    ) catch |err| return Database.catalogError(err);
    db.catalog.dropPolicy(table, policy.policy_name, false) catch |err|
        return Database.catalogError(err);
}

/// What a policy says about: the rows that are there, or the new ones that a statement writes.
pub const Subject = enum { existing, new };

/// A statement that writes. PostgreSQL applies the policies for SELECT to it too if it reads rows,
/// in WHERE, in SET or in RETURNING.
pub const Write = struct {
    kind: ast.PolicyCommand,
    reads_rows: bool,
};

pub const WritePolicies = struct {
    /// Which rows the statement can change, and what it can write.
    existing: []const *const Expr,
    new: []const *const Expr,
};

pub fn drop(db: *Database, stmt: *const ast.DropPolicyStmt) EngineError!void {
    if (try relation.kindOf(db, stmt.table_name) == null and stmt.if_exists) {
        return schema.tellMissing(db, "relation", stmt.table_name);
    }
    const table = try db.openTable(stmt.table_name);
    defer table.deinit(db.allocator);
    db.catalog.dropPolicy(table.name, stmt.policy_name, false) catch |err| {
        if (err != error.TypeNotFound) return Database.catalogError(err);
        const args = .{ stmt.policy_name, schema.ownName(table.name) };
        if (stmt.if_exists) {
            const text = "policy \"{s}\" for relation \"{s}\" does not exist";
            return notice.skip(db, "00000", text, args);
        }
        const text = "policy \"{s}\" for table \"{s}\" does not exist";
        return db.refuse("42704", stmt.policy_name, text, args);
    };
}

// ── The roles ──

/// A line for each policy that names a role.
pub fn addUsesOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    uses: *std.ArrayList([]const u8),
) EngineError!void {
    for (try all(db, arena)) |*policy| {
        if (!policy.names(name)) continue;
        const args = .{ policy.policy_name, policy.table_name };
        const text = try std.fmt.allocPrint(arena, "target of policy {s} on table {s}", args);
        try uses.append(arena, text);
    }
}

fn all(db: *Database, arena: Allocator) EngineError![]const StoredPolicy {
    return db.catalog.listPolicies(arena) catch |err| Database.catalogError(err);
}

pub fn renameRole(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    for (try all(db, arena)) |policy| {
        if (!policy.names(old_name)) continue;
        const roles = try arena.dupe([]const u8, policy.roles);
        for (roles) |*name| if (std.mem.eql(u8, name.*, old_name)) {
            name.* = new_name;
        };
        var changed = policy;
        changed.roles = roles;
        db.catalog.putPolicy(&changed) catch |err| return Database.catalogError(err);
    }
}

/// Takes a role out of all policies. One that was only for it goes.
pub fn dropRole(db: *Database, arena: Allocator, name: []const u8) EngineError!void {
    for (try all(db, arena)) |policy| {
        if (!policy.names(name)) continue;
        var others: std.ArrayList([]const u8) = .empty;
        for (policy.roles) |other| {
            if (!std.mem.eql(u8, other, name)) try others.append(arena, other);
        }
        var changed = policy;
        changed.roles = others.items;
        const outcome = if (others.items.len > 0)
            db.catalog.putPolicy(&changed)
        else
            db.catalog.dropPolicy(policy.table_name, policy.policy_name, false);
        outcome catch |err| return Database.catalogError(err);
    }
}

// ── What they do ──

/// Whether the policies of a table count for the one who asks. PostgreSQL leaves out a superuser
/// too. Here one has to say `SET row_security = off`, because every session of a program that has
/// the database in it is one.
pub fn holdsFor(db: *Database, table: []const u8) EngineError!bool {
    const has_policies = db.table_cache.hasRowSecurity(&db.catalog, table) catch |err|
        return Database.catalogError(err);
    if (!has_policies) return false;
    const is_on = std.mem.eql(u8, db.config.get("row_security").?, "on");
    const asker = try access.Asker.of(db) orelse return is_on;
    if (asker.attributes.bypassrls) return false;
    if (is_on) return true;
    const text = "query would be affected by row-level security policy for table \"{s}\"";
    return access.refuse(db, table, text, .{schema.ownName(table)});
}

/// Whether the user of the session sees only a part of the rows of a table.
pub fn hidesRows(db: *Database, table: []const u8) EngineError!bool {
    const has_policies = db.table_cache.hasRowSecurity(&db.catalog, table) catch |err|
        return Database.catalogError(err);
    if (!has_policies) return false;
    if (try access.Asker.ofRole(db, db.catalog.user.current)) |asker| {
        return !asker.attributes.bypassrls;
    }
    return std.mem.eql(u8, db.config.get("row_security").?, "on");
}

/// The conditions that the policies of a table put on a statement that writes to it.
pub fn forWrite(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    write: Write,
) EngineError!WritePolicies {
    const gpa = arena.allocator();
    var existing: std.ArrayList(*const Expr) = .empty;
    var new: std.ArrayList(*const Expr) = .empty;
    if (write.kind != .insert) {
        if (try condition(db, arena, table, write.kind, .existing)) |expr| {
            try existing.append(gpa, expr);
        }
    }
    if (write.kind != .delete) {
        if (try condition(db, arena, table, write.kind, .new)) |expr| try new.append(gpa, expr);
    }
    if (write.reads_rows) if (try condition(db, arena, table, .select, .existing)) |expr| {
        const is_known = existing.items.len > 0 and areSame(existing.items[0], expr);
        if (write.kind != .insert and !is_known) try existing.append(gpa, expr);
        // The statement must not write a row that it could not read afterwards.
        if (write.kind != .delete) try new.append(gpa, expr);
    };
    return .{ .existing = existing.items, .new = new.items };
}

/// Most policies are for all commands.
fn areSame(a: *const Expr, b: *const Expr) bool {
    return rewrite.equal(rewrite.AsWritten{}, Expr, a.*, b.*);
}

/// Whether one of the values of SET reads a column.
pub fn readsColumn(assignments: []const PlanNode.ProjectColumn) bool {
    const Context = struct {
        pub const enters_queries = true;

        pub fn holds(_: @This(), expr: *const Expr) ?bool {
            return if (expr.* == .column_ref) true else null;
        }
    };
    for (assignments) |assignment| {
        if (rewrite.any(Context{}, *const Expr, assignment.expr)) return true;
    }
    return false;
}

/// The condition that the policies of a table put on a row for a command, or null if the table has
/// no row security. `arena` owns the result.
pub fn condition(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    command: ast.PolicyCommand,
    subject: Subject,
) EngineError!?*const Expr {
    if (!try holdsFor(db, table)) return null;
    // A policy that cannot be read is an error: without it, the statement would see or write rows
    // that it must not.
    const policies = db.catalog.policiesOf(arena.allocator(), table) catch
        return EngineError.StorageError;
    const asker = try access.Asker.of(db);
    const info = db.catalog.getTable(table) catch return EngineError.StorageError;
    defer info.deinit(db.allocator);
    var permissive: ?*const Expr = null;
    var restrictive: ?*const Expr = null;
    for (policies) |*policy| {
        if (policy.command != command and policy.command != .all) continue;
        if (!isFor(policy, if (asker) |*own| own else null)) continue;
        const with_check = if (subject == .new) policy.with_check_expr else null;
        const sql = with_check orelse policy.using_expr orelse continue;
        const expr = try db.policyExpr(arena, &info, sql);
        switch (policy.policy_type) {
            .permissive => permissive = try join(arena, permissive, .@"or", expr),
            .restrictive => restrictive = try join(arena, restrictive, .@"and", expr),
        }
    }
    const allowed = permissive orelse try arena.create(Expr, .{ .boolean_literal = false });
    return try join(arena, restrictive, .@"and", allowed);
}

/// A superuser belongs to every role.
fn isFor(policy: *const StoredPolicy, asker: ?*const access.Asker) bool {
    const own = asker orelse return true;
    if (policy.roles.len == 0) return true;
    return for (policy.roles) |name| {
        if (own.is(name)) break true;
    } else false;
}

fn join(
    arena: *ast.AstArena,
    left: ?*const Expr,
    op: ast.BinaryOp,
    right: *const Expr,
) Allocator.Error!*const Expr {
    const first = left orelse return right;
    return arena.create(Expr, .{ .binary_op = .{ .left = first, .op = op, .right = right } });
}

/// What the policies of a table ask of the rows of a scan. The table has some.
fn conditionOfScan(
    db: *Database,
    arena: *ast.AstArena,
    scan: PlanNode.Scan,
) EngineError!*const Expr {
    const readable = (try condition(db, arena, scan.named(), .select, .existing)).?;
    const command = scan.command orelse return readable;
    const own = (try condition(db, arena, scan.named(), command, .existing)).?;
    return if (areSame(own, readable)) readable else join(arena, own, .@"and", readable);
}

/// How deep conditions of policies can be inside each other: a policy can read a table that has
/// policies itself.
const depth_max = 16;

/// Leaves out the rows of a table that its policies hide from a statement that reads.
pub const PolicyOp = struct {
    db: *Database,
    scan: PlanNode.Scan,
    /// Null until `begin`. Before that, the condition can help to find the rows.
    input: ?RowIterator = null,
    /// Owns `predicate` and `names`.
    arena: ast.AstArena,
    predicate: *const Expr = undefined,
    /// The columns without the name of the table: a policy names the table itself, and not the
    /// alias that it has in the statement.
    names: []const []const u8 = &.{},
    /// The answers of the queries in `predicate`.
    results: *query_once.Results,

    /// The caller calls `destroy` on the result, after the last row.
    pub fn create(db: *Database, scan: PlanNode.Scan) EngineError!*PolicyOp {
        const gpa = db.allocator;
        const results: *query_once.Results = try .create(gpa, null);
        const op = gpa.create(PolicyOp) catch |err| {
            results.destroy();
            return err;
        };
        op.* = .{ .db = db, .scan = scan, .arena = .init(gpa), .results = results };
        errdefer op.destroy();
        op.predicate = try op.read();
        return op;
    }

    fn read(self: *PolicyOp) EngineError!*const Expr {
        const db = self.db;
        const explanation = db.explanation orelse
            return conditionOfScan(db, &self.arena, self.scan);
        const gpa = explanation.arena;
        const command = if (self.scan.command) |command| @tagName(command) else "";
        const user = db.acting orelse db.catalog.user.current;
        const key = try std.mem.join(gpa, "\x00", &.{ self.scan.named(), command, user });
        if (explanation.policies.get(key)) |known| return known;
        // It lives as long as the explanation.
        var arena: ast.AstArena = .init(gpa);
        const own = try conditionOfScan(db, &arena, self.scan);
        try explanation.policies.put(gpa, key, own);
        return own;
    }

    /// Whether it waits for the rows of this scan.
    pub fn isFor(self: *const PolicyOp, scan: PlanNode.Scan) bool {
        if (self.input != null or scan.command != self.scan.command) return false;
        return std.mem.eql(u8, scan.table, self.scan.table);
    }

    /// `predicate` as a list, for `index_lookup.Condition.addRules`.
    pub fn rules(self: *const PolicyOp) []const *const Expr {
        return (&self.predicate)[0..1];
    }

    /// What the queries in `predicate` have around them.
    pub fn scope(self: *const PolicyOp) *const Row {
        return &self.results.scope;
    }

    pub fn begin(self: *PolicyOp, input: RowIterator) EngineError!void {
        assert(self.input == null);
        const gpa = self.db.allocator;
        const input_names = try input.columns(gpa);
        defer gpa.free(input_names);
        const names = try self.arena.allocator().alloc([]const u8, input_names.len);
        for (names, input_names) |*name, column| name.* = executor.bareName(column);
        self.names = names;
        self.input = input;
    }

    pub fn destroy(self: *PolicyOp) void {
        const gpa = self.db.allocator;
        self.results.destroy();
        self.arena.deinit();
        gpa.destroy(self);
    }

    pub fn next(self: *PolicyOp) executor.ExecError!?Row {
        while (try self.input.?.next()) |next_row| {
            var row = next_row;
            errdefer row.deinit();
            if (try self.isReadable(&row)) return row;
            row.deinit();
        }
        return null;
    }

    fn isReadable(self: *PolicyOp, row: *const Row) executor.EvalError!bool {
        const db = self.db;
        if (db.policy_depth == depth_max) {
            const text = "infinite recursion detected in policy for relation \"{s}\"";
            const name = schema.ownName(self.scan.named());
            return reason.give(error.FunctionFailed, "42P17", text, .{name});
        }
        db.policy_depth += 1;
        defer db.policy_depth -= 1;
        const seen: Row = .{
            .columns = self.names,
            .values = row.values,
            .allocator = Allocator.failing,
            .outer = &self.results.scope,
        };
        const gpa = db.allocator;
        const catalog = &db.catalog;
        return try executor.evalCondition(db.io, gpa, self.predicate, &seen, catalog) == true;
    }

    pub fn close(self: *PolicyOp) void {
        if (self.input) |input| input.close();
    }

    pub fn columns(self: *PolicyOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.?.columns(gpa);
    }

    pub fn iterator(self: *PolicyOp) RowIterator {
        return RowIterator.from(self);
    }
};
