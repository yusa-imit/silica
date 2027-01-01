//! Keeps the user of a session from what nobody has allowed.
//!
//! A superuser may do everything, and so may everybody without a login at the server, because the
//! user of such a session is `silica`. For anybody else, the lists of `privilege.zig` count, those
//! of the roles that it belongs to too, and it needs to own what it changes.
//!
//! A statement gets here twice. `checkRead` and `checkWrite` have what its typing has found: the
//! columns that it reads and changes. That is before it runs, as in PostgreSQL. Behind them,
//! `checkPlan` sees each plan that is about to read a table, whoever has made it, so that no way
//! around the first two leads to the rows of one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const grant = @import("grant.zig");
const instead_of = @import("instead_of.zig");
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const policy = @import("policy.zig");
const predefined_role = @import("predefined_role.zig");
const privilege = @import("privilege.zig");
const Kind = privilege.Kind;
const List = privilege.List;
const Place = privilege.Place;
const Privilege = privilege.Privilege;
const relation = @import("relation.zig");
const role = @import("role.zig");
const schema = @import("schema.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const temporary = @import("temporary.zig");
const typing = @import("typing.zig");

/// What a session knows about who asks.
pub const Access = struct {
    /// Owns what counts for one statement.
    statement: std.heap.ArenaAllocator,
    /// By their names. Null for one that may do everything.
    askers: std.StringHashMapUnmanaged(?Asker) = .empty,
    /// The functions that a role may call: `role \x00 function`.
    functions: std.StringHashMapUnmanaged(void) = .empty,
    /// An aggregate calls the next function. Who may call the aggregate need not have a right to
    /// call its parts: whoever made it had one.
    is_part: bool = false,
    /// Owns `approved`.
    arena: std.heap.ArenaAllocator,
    /// The tables of which `checkRead` has let a role read some columns, or `checkWrite` the ones
    /// that it changes: `role \x00 table`. `checkPlan` does not see columns. They stay after the
    /// statement, because the rows of an open cursor can still need them.
    approved: std.StringHashMapUnmanaged(void) = .empty,

    pub fn init(gpa: Allocator) Access {
        return .{ .statement = .init(gpa), .arena = .init(gpa) };
    }

    pub fn deinit(self: *Access) void {
        self.statement.deinit();
        self.arena.deinit();
    }

    /// Another session can have changed the roles and the privileges.
    pub fn forget(self: *Access) void {
        self.askers = .empty;
        self.functions = .empty;
        _ = self.statement.reset(.retain_capacity);
        const kept_max = 256;
        if (self.approved.count() < kept_max) return;
        self.approved = .empty;
        _ = self.arena.reset(.retain_capacity);
    }

    fn approve(self: *Access, name: []const u8, table: []const u8) Allocator.Error!void {
        const arena = self.arena.allocator();
        try self.approved.put(arena, try keyFor(arena, name, table), {});
    }

    fn isApproved(self: *const Access, name: []const u8, table: []const u8) bool {
        return has(&self.approved, name, table);
    }

    fn keyFor(arena: Allocator, name: []const u8, thing: []const u8) Allocator.Error![]const u8 {
        return std.mem.concat(arena, u8, &.{ name, "\x00", thing });
    }

    fn has(
        known: *const std.StringHashMapUnmanaged(void),
        name: []const u8,
        thing: []const u8,
    ) bool {
        var buffer: [1024]u8 = undefined;
        const key = std.fmt.bufPrint(&buffer, "{s}\x00{s}", .{ name, thing }) catch return false;
        return known.contains(key);
    }
};

/// A role that is no superuser.
pub const Asker = struct {
    name: []const u8,
    /// Those whose privileges it has: itself, and the ones that it belongs to.
    roles: []const []const u8,
    attributes: Attributes = .{},

    pub const Attributes = struct {
        createrole: bool = false,
        createdb: bool = false,
        replication: bool = false,
        bypassrls: bool = false,
    };

    /// Null if the user of the session may do everything. A view reads its tables with the
    /// privileges of its owner.
    pub fn of(db: *Database) EngineError!?Asker {
        return ofRole(db, db.acting orelse db.catalog.user.current);
    }

    pub fn ofRole(db: *Database, name: []const u8) EngineError!?Asker {
        if (std.mem.eql(u8, name, privilege.own_name)) return null;
        if (db.access.askers.get(name)) |known| return known;
        const arena = db.access.statement.allocator();
        const asker = try find(db, arena, name);
        try db.access.askers.put(arena, try arena.dupe(u8, name), asker);
        return asker;
    }

    fn find(db: *Database, arena: Allocator, name: []const u8) EngineError!?Asker {
        if (predefined_role.find(name) != null) return .{
            .name = try arena.dupe(u8, name),
            .roles = try role.reachedBy(db, arena, name, .inherited),
        };
        const is_there = db.catalog.roleExists(name) catch |err| return Database.catalogError(err);
        // Somebody has dropped it while the session was there.
        if (!is_there) return .{ .name = "", .roles = &.{} };
        const info = db.catalog.getRole(name) catch |err| return Database.catalogError(err);
        defer info.deinit();
        if (info.superuser) return null;
        return .{
            .name = try arena.dupe(u8, name),
            .roles = try role.reachedBy(db, arena, name, .inherited),
            .attributes = .{
                .createrole = info.createrole,
                .createdb = info.createdb,
                .replication = info.replication,
                .bypassrls = info.bypassrls,
            },
        };
    }

    /// Whether it has the privileges of another role.
    pub fn is(self: *const Asker, name: []const u8) bool {
        return for (self.roles) |own| {
            if (std.mem.eql(u8, own, name)) break true;
        } else false;
    }

    pub fn owns(
        self: *const Asker,
        db: *Database,
        arena: Allocator,
        place: *const Place,
    ) EngineError!bool {
        return self.is(try grant.ownerOf(db, arena, place));
    }

    /// Whether one of its roles or everybody has the privilege.
    pub fn has(
        self: *const Asker,
        db: *Database,
        arena: Allocator,
        place: *const Place,
        wanted: Privilege,
    ) EngineError!bool {
        if (predefined_role.givesAll(self.roles, place.kind, wanted)) return true;
        const known = try grant.listOf(db, arena, place);
        // A column without a list has only what its table has.
        if (known == null and place.kind == .column) return false;
        const list = known orelse try List.initialOf(arena, place, privilege.own_name);
        return for (list.items.items) |*item| {
            if (!item.privileges.contains(wanted)) continue;
            if (item.grantee.len == 0 or self.is(item.grantee)) break true;
        } else false;
    }

    /// Whether the table, or each of the columns, gives the privilege. Without columns, any one
    /// that does is enough.
    pub fn hasColumns(
        self: *const Asker,
        db: *Database,
        arena: Allocator,
        table: []const u8,
        columns: []const []const u8,
        wanted: Privilege,
    ) EngineError!bool {
        if (try self.has(db, arena, &.{ .kind = .table, .name = table }, wanted)) return true;
        const is_any = columns.len == 0;
        const names = if (is_any) try grant.columnsWithLists(db, arena, table) else columns;
        for (names) |name| {
            const place: Place = .{ .kind = .column, .owner = table, .name = name };
            if (try self.has(db, arena, &place, wanted) == is_any) return is_any;
        }
        return !is_any;
    }
};

// ── What is refused ──

pub fn refuse(
    db: *Database,
    part: []const u8,
    comptime format: []const u8,
    args: anytype,
) EngineError {
    return db.failAs("42501", EngineError.PermissionDenied, part, format, args);
}

/// `permission denied for table t`
pub fn denied(db: *Database, place: *const Place) EngineError {
    const name = schema.ownName(place.name);
    const word = switch (place.kind) {
        .column => {
            const table = schema.ownName(place.owner);
            const text = "permission denied for column {s} of relation {s}";
            return refuse(db, table, text, .{ name, table });
        },
        .table, .sequence => {
            const kind = relation.kindOf(db, place.name) catch null;
            const args = .{ kind orelse .table, name };
            return refuse(db, place.name, "permission denied for {t} {s}", args);
        },
        .function => if (db.catalog.getFunction(place.name)) |function|
            if (function.aggregate != null)
                "aggregate"
            else if (function.is_procedure) "procedure" else "function"
        else |_|
            "function",
        else => @tagName(place.kind),
    };
    return refuse(db, name, "permission denied for {s} {s}", .{ word, name });
}

/// `must be owner of table t`
pub fn notOwner(db: *Database, kind: []const u8, name: []const u8) EngineError {
    const own = schema.ownName(name);
    return refuse(db, own, "must be owner of {s} {s}", .{ kind, own });
}

// ── Statements that read and change rows ──

/// A name without a schema can only be found in one that the user may look into.
fn checkSchemaOf(
    db: *Database,
    arena: Allocator,
    asker: *const Asker,
    name: []const u8,
) EngineError!void {
    // A view that is there has found its tables.
    if (db.acting != null or temporary.isName(name)) return;
    const place: Place = .{ .kind = .schema, .name = schema.split(name).schema };
    if (!try asker.has(db, arena, &place, .usage)) return denied(db, &place);
}

/// Whether the user of the session may read and change what a statement does. `reads` has what
/// `Typing` has noted about it.
pub fn checkRows(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.Stmt,
    reads: *const typing.Reads,
) EngineError!void {
    if (try Asker.of(db)) |asker| {
        for (reads.tables.keys()) |name| {
            const is_system = try relation.kindOf(db, name) == null;
            if (!is_system) try checkSchemaOf(db, arena, &asker, name);
        }
        for (reads.functions.keys()) |name| try checkSchemaOf(db, arena, &asker, name);
        try checkChange(db, arena, &asker, stmt, reads);
    }
    try checkReads(db, arena, reads);
}

/// Whether the user of the session may read what `Typing` has noted. What is stored, such as a
/// policy, has found its tables and functions, so their schemas do not count.
pub fn checkReads(db: *Database, arena: Allocator, reads: *const typing.Reads) EngineError!void {
    const asker = try Asker.of(db);
    if (asker) |*own| try checkTables(db, arena, own, reads);
    for (reads.functions.keys()) |name| {
        const function = db.catalog.getFunction(name) catch |err|
            return Database.catalogError(err);
        try checkExecute(db, function);
    }
}

fn checkTables(
    db: *Database,
    arena: Allocator,
    asker: *const Asker,
    reads: *const typing.Reads,
) EngineError!void {
    for (reads.tables.keys(), reads.tables.values()) |table, *columns| {
        try checkRead(db, arena, asker, table, columns.keys());
    }
    for (reads.locked.keys()) |table| {
        const is_allowed = try asker.hasColumns(db, arena, table, &.{}, .update);
        if (!is_allowed) return denied(db, &.{ .kind = .table, .name = table });
    }
}

/// Whether an error may show the values of a row that are in an index, or in some columns: they can
/// be what the user could not read otherwise.
pub fn mayShow(
    db: *Database,
    table: *const TableInfo,
    shown: union(enum) { index: *const IndexInfo, columns: []const []const u8 },
) EngineError!bool {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return true;
    if (try policy.holdsFor(db, table.name)) return false;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const place: Place = .{ .kind = .table, .name = table.name };
    const names = switch (shown) {
        .columns => |names| names,
        .index => |index| names: {
            if (index.expressions.len > 0) return asker.has(db, gpa, &place, .select);
            const names = try gpa.alloc([]const u8, index.columnCount());
            for (names, 0..) |*name, i| name.* = table.columns[index.columnAt(i)].name;
            break :names names;
        },
    };
    return asker.hasColumns(db, gpa, table.name, names, .select);
}

// ── Functions ──

/// Whether the user of the session may call a function. In a view, that is not its owner, but the
/// one who reads it.
pub fn checkExecute(db: *Database, function: *const StoredFunction) EngineError!void {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return;
    if (Access.has(&db.access.functions, asker.name, function.keptName())) return;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const place: Place = .{ .kind = .function, .name = function.keptName() };
    if (!try asker.has(db, arena.allocator(), &place, .execute)) return denied(db, &place);
    const statement = db.access.statement.allocator();
    const key = try Access.keyFor(statement, asker.name, function.keptName());
    try db.access.functions.put(statement, key, {});
}

/// As `checkExecute`, for a function that begins to run.
pub fn checkCall(db: *Database, function: *const StoredFunction) EngineError!void {
    const is_part = db.access.is_part;
    db.access.is_part = false;
    if (!is_part) return checkExecute(db, function);
}

/// Whether the user of the session may use a sequence for one of `any`.
pub fn checkSequence(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    any: privilege.Set,
) EngineError!void {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return;
    const place: Place = .{ .kind = .sequence, .name = name };
    var wanted = any.iterator();
    while (wanted.next()) |each| if (try asker.has(db, arena, &place, each)) return;
    return denied(db, &place);
}

/// Whether the user of the session has the privileges of a role.
pub fn isRole(db: *Database, name: []const u8) EngineError!bool {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return true;
    return asker.is(name);
}

/// Goes into a function in SQL. The caller puts the result back into `acting`.
pub fn enterFunction(db: *Database, function: *const StoredFunction) EngineError!?[]const u8 {
    try checkCall(db, function);
    const outer = db.acting;
    db.acting = null;
    return outer;
}

/// Everybody can read a table of the system, but for the ones with the passwords and with what is
/// in a file of the server.
fn checkSystem(db: *Database, table: []const u8) EngineError!void {
    const name = schema.ownName(table);
    if (std.mem.eql(u8, name, "pg_authid")) {
        return refuse(db, table, "permission denied for table pg_authid", .{});
    }
    if (std.mem.eql(u8, name, "pg_shadow")) {
        return refuse(db, table, "permission denied for view pg_shadow", .{});
    }
    if (std.mem.eql(u8, name, "pg_file_settings")) {
        return refuse(db, table, "permission denied for view pg_file_settings", .{});
    }
}

fn checkRead(
    db: *Database,
    arena: Allocator,
    asker: *const Asker,
    table: []const u8,
    columns: []const []const u8,
) EngineError!void {
    if (try relation.kindOf(db, table) == null) return checkSystem(db, table);
    if (!try asker.hasColumns(db, arena, table, columns, .select)) {
        return denied(db, &.{ .kind = .table, .name = table });
    }
    try db.access.approve(asker.name, table);
}

fn checkChange(
    db: *Database,
    arena: Allocator,
    asker: *const Asker,
    stmt: *const ast.Stmt,
    reads: *const typing.Reads,
) EngineError!void {
    // The queries in WITH can be such statements too.
    switch (stmt.*) {
        inline .select, .insert, .update, .delete, .merge => |*own| {
            for (own.with.queries) |*query| if (query.body == .change) {
                try checkChange(db, arena, asker, query.body.change, reads);
            };
        },
        else => {},
    }
    const change: Change = .{ .db = db, .arena = arena, .asker = asker, .reads = reads };
    switch (stmt.*) {
        .insert => |*insert| {
            const columns = insert.columns orelse try change.firstColumns(insert);
            try change.check(insert.table, .insert, columns);
            const clause = insert.on_conflict orelse return;
            try change.checkConflict(insert.table, clause);
        },
        .update => |*update| {
            try change.check(update.table, .update, try change.namesOf(update.assignments));
        },
        .delete => |*delete| try change.check(delete.table, .delete, null),
        .merge => |*merge| {
            for (merge.when_clauses) |*clause| switch (clause.action) {
                .nothing => {},
                .delete => try change.check(merge.target, .delete, null),
                .update => |*update| {
                    const names = try change.namesOf(update.assignments);
                    try change.check(merge.target, .update, names);
                },
                .insert => |*insert| {
                    const names = insert.columns orelse try change.allColumns(merge.target);
                    try change.check(merge.target, .insert, names);
                },
            };
            try db.access.approve(asker.name, merge.target);
        },
        .explain => |*explain| try checkChange(db, arena, asker, explain.stmt, reads),
        else => {},
    }
}

const Change = struct {
    db: *Database,
    arena: Allocator,
    asker: *const Asker,
    reads: *const typing.Reads,

    /// `columns` is null for what is only possible with a whole table.
    fn check(
        self: *const Change,
        name: []const u8,
        wanted: Privilege,
        columns: ?[]const []const u8,
    ) EngineError!void {
        const db = self.db;
        try checkSchemaOf(db, self.arena, self.asker, name);
        try self.checkAs(self.asker, name, wanted, columns);
        try db.access.approve(self.asker.name, name);
        const reads_rows = self.reads.tables.contains(name);
        var changed: Database.ChangedByView = .{
            .table = name,
            .columns = columns orelse &.{},
            .read = &.{},
        };
        while (try self.passesOn(changed.table, wanted)) {
            // What a view stands for is read and changed with the privileges of its owner, or with
            // `security_invoker` with those of whoever names it.
            const view = changed.table;
            changed = try db.changedByView(self.arena, view, changed.columns) orelse return;
            try db.access.approve(self.asker.name, changed.table);
            const owner = try Asker.ofRole(db, try db.actorOf(view)) orelse continue;
            const own_columns = if (columns == null) null else changed.columns;
            try self.checkAs(&owner, changed.table, wanted, own_columns);
            // PostgreSQL asks for all that the view reads, as for a SELECT.
            if (reads_rows) try self.checkAs(&owner, changed.table, .select, changed.read);
        }
    }

    /// Whether it is a view, and the statement changes what the view reads. A trigger INSTEAD OF
    /// does its work with its own privileges.
    fn passesOn(self: *const Change, name: []const u8, wanted: Privilege) EngineError!bool {
        const db = self.db;
        if (try relation.kindOf(db, name) != .view) return false;
        const event: ast.TriggerEvent = switch (wanted) {
            .insert => .insert,
            .update => .update,
            .delete => .delete,
            else => return true, // No view has a trigger for it.
        };
        return !(instead_of.has(&db.catalog, name, event) catch |err|
            return Database.catalogError(err));
    }

    fn checkAs(
        self: *const Change,
        asker: *const Asker,
        name: []const u8,
        wanted: Privilege,
        columns: ?[]const []const u8,
    ) EngineError!void {
        const place: Place = .{ .kind = .table, .name = name };
        const is_allowed = if (columns) |names|
            try asker.hasColumns(self.db, self.arena, name, names, wanted)
        else
            try asker.has(self.db, self.arena, &place, wanted);
        if (!is_allowed) return denied(self.db, &place);
    }

    fn checkConflict(
        self: *const Change,
        table: []const u8,
        clause: *const ast.OnConflictClause,
    ) EngineError!void {
        if (clause.action == .update) {
            try self.check(table, .update, try self.namesOf(clause.assignments));
        }
        // Whether there is a conflict says something about the values that are there.
        const target = clause.conflict_target orelse return;
        const names = switch (target) {
            .index => |*index| try self.keysOf(index.items),
            .constraint => try self.allColumns(table),
        };
        if (names.len > 0) try self.checkAs(self.asker, table, .select, names);
    }

    fn keysOf(
        self: *const Change,
        items: []const ast.IndexItem,
    ) Allocator.Error![]const []const u8 {
        var names: std.ArrayList([]const u8) = .empty;
        for (items) |*item| {
            if (item.expr.* == .column_ref) try names.append(self.arena, item.expr.column_ref.name);
        }
        return names.items;
    }

    fn namesOf(
        self: *const Change,
        assignments: []const ast.Assignment,
    ) Allocator.Error![]const []const u8 {
        const names = try self.arena.alloc([]const u8, assignments.len);
        for (names, assignments) |*name, *assignment| name.* = assignment.column;
        return names;
    }

    fn allColumns(self: *const Change, table: []const u8) EngineError![]const []const u8 {
        return grant.columnNames(self.db, self.arena, table);
    }

    /// Those of an INSERT that names none.
    fn firstColumns(
        self: *const Change,
        insert: *const ast.InsertStmt,
    ) EngineError![]const []const u8 {
        const all = try self.allColumns(insert.table);
        if (insert.query != null) return all;
        const count = if (insert.values.len == 0) 0 else insert.values[0].len;
        return all[0..@min(count, all.len)];
    }
};

/// Whether the one who runs a plan may read the tables in it.
pub fn checkPlan(db: *Database, plan: *const planner.LogicalPlan) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const asker = try Asker.of(db);
    const scans: Scans = .{ .db = db, .arena = arena.allocator(), .asker = asker };
    try scans.checkAll(plan);
}

const Scans = struct {
    db: *Database,
    arena: Allocator,
    /// Null for one who may do everything.
    asker: ?Asker,

    fn checkAll(self: *const Scans, plan: *const planner.LogicalPlan) EngineError!void {
        try self.checkQueries(plan.ctes);
        try self.check(plan.root);
    }

    fn checkQueries(self: *const Scans, queries: []const planner.CtePlan) EngineError!void {
        for (queries) |*query| {
            try self.checkQueries(query.ctes);
            if (query.change) |change| try self.checkAll(change) else try self.check(query.plan);
        }
    }

    fn check(self: *const Scans, node: *const PlanNode) EngineError!void {
        switch (node.*) {
            .scan => |*scan| if (!scan.is_cte) try self.checkTable(scan.table),
            .join => |*join| {
                try self.check(join.left);
                try self.check(join.right);
            },
            .set_op => |*both| {
                try self.check(both.left);
                try self.check(both.right);
            },
            .subquery_scan => |*query| {
                const view = query.view orelse {
                    try self.checkQueries(query.ctes);
                    return self.check(query.input);
                };
                try self.checkTable(view);
                const reader = try self.db.enterView(view);
                defer self.db.leaveView(reader);
                const inside: Scans =
                    .{ .db = self.db, .arena = self.arena, .asker = try Asker.of(self.db) };
                try inside.checkQueries(query.ctes);
                try inside.check(query.input);
            },
            .table_function_scan, .values_table_scan, .values, .empty => {},
            inline else => |*own| try self.check(own.input),
        }
    }

    fn checkTable(self: *const Scans, table: []const u8) EngineError!void {
        const db = self.db;
        const asker = if (self.asker) |*own| own else return;
        if (db.access.isApproved(asker.name, table)) return;
        const place: Place = .{ .kind = .table, .name = table };
        if (try relation.kindOf(db, table) == null) return checkSystem(db, table);
        if (!try asker.has(db, self.arena, &place, .select)) return denied(db, &place);
    }
};
