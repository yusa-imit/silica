//! Triggers: what runs before or after a statement changes the rows of a table.
//!
//! A trigger calls a function, as in PostgreSQL, or has statements of its own, in which `NEW.x` and
//! `OLD.x` stand for the values of the row that changes. Both are a part of the statement that
//! fired the trigger: they see what it has written, and an error in them is its error, so that
//! nothing of it stays. A function that runs before a row is written can give it other values, or
//! leave the row out.
//!
//! The order is the one of PostgreSQL. The triggers for the statement come first and last, also if
//! no row changes. Between them are those for each row, row by row. Triggers for the same event go
//! by name. Those before a row run for all rows before the first one is written.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const constraint_mod = @import("constraint.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const Expr = ast.Expr;
const inside = @import("inside.zig");
const instead_of = @import("instead_of.zig");
const overload = @import("overload.zig");
const Parser = @import("parser.zig").Parser;
const plpgsql = @import("plpgsql.zig");
const Ready = @import("ready_trigger.zig").Ready;
const ready_trigger = @import("ready_trigger.zig");
const record_mod = @import("record.zig");
const partition_trigger = @import("partition_trigger.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const Row = executor.Row;
const executor = @import("executor.zig");
const schema = @import("schema.zig");
const stored_trigger = @import("stored_trigger.zig");
pub const EventSet = stored_trigger.Events;
const StoredFunction = @import("stored_function.zig").StoredFunction;
const StoredTrigger = stored_trigger.StoredTrigger;
const TableInfo = @import("catalog.zig").TableInfo;
const transition_mod = @import("transition.zig");
const Transition = transition_mod.Transition;
const Value = executor.Value;

/// A row before and after a statement. `old` is null for a new row, and `new` for a deleted one.
pub const ChangedRow = struct {
    old: ?[]const Value,
    new: ?[]const Value,
    /// Where the row is in its table. Empty until a new row has a place.
    key: []const u8 = "",
    /// The partition that has it. Empty for the table of the statement.
    partition: []const u8 = "",
    /// The place among the rows of the statement, if it writes to partitions.
    turn: u64 = 0,
    /// What an UPDATE has made of the row, if it has deleted it here to put it into another
    /// partition.
    moved: ?[]const Value = null,
    /// Whether the row is new here, but comes from another partition.
    has_arrived: bool = false,

    fn event(self: ChangedRow) ast.TriggerEvent {
        if (self.old == null) return .insert;
        return if (self.new == null) .delete else .update;
    }

    /// What the statement has done, for the tables behind REFERENCING. For them, a row that goes to
    /// another partition is one UPDATE. Null for the second half of it.
    pub fn statementEvent(self: *const ChangedRow) ?ast.TriggerEvent {
        if (self.has_arrived) return null;
        return if (self.moved != null) .update else self.event();
    }

    pub fn comesBefore(_: void, a: ChangedRow, b: ChangedRow) bool {
        return a.turn < b.turn;
    }
};

/// The order in which the triggers after a statement fire, if it does several things.
pub const events_after = [_]ast.TriggerEvent{ .truncate, .delete, .update, .insert };

/// What a statement can do to the rows of a table.
pub const Events = struct {
    insert: bool = false,
    /// The columns that the statement sets, or null if it updates no row.
    update: ?[]const []const u8 = null,
    delete: bool = false,
    truncate: bool = false,

    pub fn kinds(self: Events) EventSet {
        return .init(.{
            .insert = self.insert,
            .update = self.update != null,
            .delete = self.delete,
            .truncate = self.truncate,
        });
    }

    /// What of this fires a trigger.
    fn of(self: Events, trigger: *const StoredTrigger) EventSet {
        const updates = updates: {
            const set = self.update orelse break :updates false;
            if (trigger.update_columns.len == 0) break :updates true;
            for (set) |name| if (indexOf(trigger.update_columns, name) != null) break :updates true;
            break :updates false;
        };
        const all: EventSet = .init(.{
            .insert = self.insert,
            .update = updates,
            .delete = self.delete,
            .truncate = self.truncate,
        });
        return all.intersectWith(trigger.events);
    }
};

pub const Trigger = struct {
    name: []const u8,
    /// Those that the statement has.
    events: EventSet,
    timing: ast.TriggerTiming,
    level: ast.TriggerLevel,
    transition: ast.TransitionNames,
    /// Null if it is no constraint trigger, or does not wait any more.
    constraint: ?ast.ConstraintFlags,
    condition: ?*const Expr,
    action: Action,
    /// Of the call of a function.
    arguments: []const []const u8 = &.{},
    /// The columns that the UPDATE sets.
    updated: []const []const u8 = &.{},

    const Action = union(enum) {
        statements: []const ast.Stmt,
        function: *const StoredFunction,
        ready: Ready,
    };

    fn fires(
        self: *const Trigger,
        event: ast.TriggerEvent,
        timing: ast.TriggerTiming,
        level: ast.TriggerLevel,
    ) bool {
        return self.events.contains(event) and self.timing == timing and self.level == level;
    }

    fn isBefore(_: void, a: Trigger, b: Trigger) bool {
        return std.mem.lessThan(u8, a.name, b.name);
    }
};

/// The triggers of a table that a statement fires.
pub const Triggers = struct {
    db: *Database,
    table: []const u8,
    /// The columns of the table.
    names: []const []const u8,
    /// Their types, or nothing if there is no trigger.
    types: []const cast.Target,
    /// By name.
    items: []const Trigger,
    /// The events for which another part of the statement has fired the triggers before it, or
    /// fires those after it. They fire once, however many changes in WITH are for one table.
    begun_by_other: EventSet = .empty,
    ended_by_other: EventSet = .empty,

    /// `arena` owns the result.
    pub fn load(
        db: *Database,
        arena: *ast.AstArena,
        target: *const Database.WriteTarget,
        events: Events,
    ) EngineError!Triggers {
        if (target.view != null) {
            // ON CONFLICT DO UPDATE of a view that has one for UPDATE and none for INSERT.
            const of_view: Triggers = try .loadFor(db, arena, target.named, &.{}, events);
            for (of_view.items) |trigger| {
                if (trigger.timing == .instead_of) return EngineError.ViewNotUpdatable;
            }
        }
        const table = &target.table;
        var triggers: Triggers = try .loadFor(db, arena, table.name, target.names, events);
        if (!table.isPartition()) return triggers;
        const of_parents = try rowTriggersOf(db, arena, table, table.parent, target.names, events);
        try triggers.add(arena.allocator(), of_parents);
        return triggers;
    }

    /// Those for the rows of a partition that a statement writes to through its parent.
    pub fn loadForPartition(
        db: *Database,
        arena: *ast.AstArena,
        target: *const Database.WriteTarget,
        events: Events,
    ) EngineError!Triggers {
        return loadForRows(db, arena, &target.table, target.names, events);
    }

    /// Those for each row of a table with the columns `names`, also from its parents.
    fn loadForRows(
        db: *Database,
        arena: *ast.AstArena,
        table: *const TableInfo,
        names: []const []const u8,
        events: Events,
    ) EngineError!Triggers {
        const items = try rowTriggersOf(db, arena, table, table.name, names, events);
        var triggers: Triggers =
            .{ .db = db, .table = table.name, .names = names, .types = &.{}, .items = &.{} };
        try triggers.add(arena.allocator(), items);
        return triggers;
    }

    fn add(self: *Triggers, gpa: Allocator, more: []const Trigger) EngineError!void {
        if (more.len == 0) return;
        const items = try std.mem.concat(gpa, Trigger, &.{ self.items, more });
        std.mem.sort(Trigger, items, {}, Trigger.isBefore);
        self.items = items;
        self.types = try typesOf(self.db, gpa, self.table, self.names);
    }

    /// The triggers for each row that `first` and the parents of it have.
    fn rowTriggersOf(
        db: *Database,
        arena: *ast.AstArena,
        table: *const TableInfo,
        first: []const u8,
        names: []const []const u8,
        events: Events,
    ) EngineError![]const Trigger {
        const gpa = arena.allocator();
        var items: std.ArrayList(Trigger) = .empty;
        var path: std.ArrayList([]const u8) = .empty; // From the partition up.
        var name: []const u8 = table.name;
        while (name.len > 0) {
            const is_asked = path.items.len > 0 or std.mem.eql(u8, first, table.name);
            const own: ?Triggers =
                if (is_asked) try .loadFor(db, arena, name, names, events) else null;
            if (own) |found| for (found.items) |trigger| {
                if (trigger.level != .row) continue;
                if (!try isSilenced(db, gpa, path.items, name, trigger.name)) {
                    try items.append(gpa, trigger);
                }
            };
            try path.append(gpa, name);
            if (std.mem.eql(u8, name, table.name)) {
                name = table.parent;
                continue;
            }
            const parent = try db.openTable(name);
            defer parent.deinit(db.allocator);
            name = try gpa.dupe(u8, parent.parent);
        }
        return items.items;
    }

    /// Whether the partition, or one that it is in, has switched off a trigger of `owner`.
    fn isSilenced(
        db: *Database,
        gpa: Allocator,
        path: []const []const u8,
        owner: []const u8,
        name: []const u8,
    ) EngineError!bool {
        return for (path, 1..) |own, i| {
            const parent = if (i < path.len) path[i] else owner;
            const silenced = try partition_trigger.silencedIn(db, gpa, parent, own);
            if (partition_trigger.has(silenced, name)) break true;
        } else false;
    }

    /// `load` for a table with the columns `names`.
    pub fn loadFor(
        db: *Database,
        arena: *ast.AstArena,
        table: []const u8,
        names: []const []const u8,
        events: Events,
    ) EngineError!Triggers {
        const gpa = arena.allocator();
        var items: std.ArrayList(Trigger) = .empty;
        const stored = db.catalog.triggersOf(gpa, table) catch |err| return storageError(err);
        for (stored) |trigger| {
            const fired = events.of(trigger);
            if (!trigger.is_enabled or fired.count() == 0) continue;
            const condition: ?*const Expr = if (trigger.when_sql.len > 0)
                try conditionOf(db, arena, table, trigger.when_sql)
            else
                null;
            try items.append(gpa, .{
                .name = trigger.name,
                .events = fired,
                .timing = trigger.timing,
                .level = trigger.level,
                .transition = trigger.transition,
                .constraint = if (trigger.constraint) |constraint| constraint.flags else null,
                .condition = condition,
                .action = switch (trigger.action) {
                    .statements => |sql| .{
                        .statements = try parseBody(db, arena, sql, trigger.transition),
                    },
                    .function => |*call| try calledBy(db, call.name),
                },
                .arguments = switch (trigger.action) {
                    .statements => &.{},
                    .function => |*call| call.arguments,
                },
                .updated = events.update orelse &.{},
            });
        }
        const types = if (items.items.len > 0) try typesOf(db, gpa, table, names) else &.{};
        return .{
            .db = db,
            .table = table,
            .names = names,
            .types = types,
            .items = items.items,
        };
    }

    fn typesOf(
        db: *Database,
        arena: Allocator,
        table: []const u8,
        names: []const []const u8,
    ) EngineError![]const cast.Target {
        const types = try arena.alloc(cast.Target, names.len);
        @memset(types, .{ .column_type = .untyped });
        if (names.len == 0) return types;
        const is_view = db.catalog.viewExists(table) catch |err| return storageError(err);
        if (is_view) {
            var tree: ast.AstArena = .init(arena); // Goes with the arena.
            const columns = try instead_of.typesOf(db, &tree, table);
            for (types, columns) |*to, *column| to.* = column.type;
            return types;
        }
        const info = try db.openTable(table);
        defer info.deinit(db.allocator);
        for (types, names) |*to, name| {
            const place = info.columnIndex(name) orelse continue;
            to.* = .ofColumn(&info.columns[place]);
        }
        return types;
    }

    /// WHEN of a trigger. The triggers of a view do not run, and its columns are not needed.
    fn conditionOf(
        db: *Database,
        arena: *ast.AstArena,
        table: []const u8,
        sql: []const u8,
    ) EngineError!*const Expr {
        const info = db.catalog.getTable(table) catch |err| switch (err) {
            error.TableNotFound => return db.parseStoredExpr(arena, sql),
            else => return EngineError.StorageError,
        };
        defer info.deinit(db.allocator);
        const names = try arena.allocator().alloc([]const u8, info.columns.len);
        for (names, info.columns) |*name, column| {
            name.* = try arena.allocator().dupe(u8, column.name);
        }
        var rows: WholeRows = .{ .arena = arena.allocator(), .names = names };
        const condition = try rows.expr(try db.parseStoredExpr(arena, sql));
        return db.typedRowExpr(arena, &info, &.{ "new", "old" }, condition);
    }

    /// Before the statement looks for its rows.
    pub fn beforeStatement(self: *const Triggers) EngineError!void {
        for ([_]ast.TriggerEvent{ .insert, .update, .delete, .truncate }) |event| {
            if (self.begun_by_other.contains(event)) continue;
            try self.fireAll(event, .before, .statement, null, &.{});
        }
    }

    /// Whether `beforeStatement` has fired a trigger for an event.
    pub fn hasBefore(self: *const Triggers, event: ast.TriggerEvent) bool {
        for (self.items) |trigger| {
            if (trigger.fires(event, .before, .statement)) return true;
        }
        return false;
    }

    /// Whether something runs before a row changes, so that `beforeRow` has to be asked.
    pub fn hasBeforeRow(self: *const Triggers) bool {
        for (self.items) |trigger| {
            if (trigger.timing == .before and trigger.level == .row) return true;
        }
        return false;
    }

    /// Whether something runs before the statement or before a row, or in the place of it.
    pub fn hasAnyBefore(self: *const Triggers) bool {
        for (self.items) |trigger| if (trigger.timing != .after) return true;
        return false;
    }

    /// The values that a row gets: what the statement has `given`, then what the BEFORE triggers
    /// make of it, and last the generated columns. Null if a trigger leaves the row as it is. They
    /// have been checked. `change` has the old row.
    pub fn complete(
        self: *const Triggers,
        arena: Allocator,
        target: *const Database.WriteTarget,
        change: ChangedRow,
        given: []Value,
    ) EngineError!?[]Value {
        const values = try self.proposed(arena, target, change, given) orelse return null;
        try self.db.completeRow(arena, target, values);
        return values;
    }

    /// The values that the BEFORE triggers make of those that the statement has `given`, or null.
    /// The generated columns have none yet.
    pub fn proposed(
        self: *const Triggers,
        arena: Allocator,
        target: *const Database.WriteTarget,
        change: ChangedRow,
        given: []Value,
    ) EngineError!?[]Value {
        if (self.hasBeforeRow()) {
            // The triggers see no value in them, as in PostgreSQL.
            for (target.generated) |column| given[column.index] = .null_value;
            const row: ChangedRow = .{ .old = change.old, .new = given, .key = change.key };
            const changed = try self.beforeRow(arena, row) orelse return null;
            return try arena.dupe(Value, changed.new.?);
        }
        return given;
    }

    /// Runs the triggers before a row changes. The result has the values that they give to the row,
    /// or is null if one of them leaves the row as it is. `arena` owns the values.
    pub fn beforeRow(
        self: *const Triggers,
        arena: Allocator,
        row: ChangedRow,
    ) EngineError!?ChangedRow {
        return self.changedBy(.before, arena, row);
    }

    /// Runs the triggers that do what a statement wants of a row of a view. The result is null if
    /// one of them has left the row out. `arena` owns the values that they give to it.
    pub fn insteadOfRow(
        self: *const Triggers,
        arena: Allocator,
        row: ChangedRow,
    ) EngineError!?ChangedRow {
        return self.changedBy(.instead_of, arena, row);
    }

    fn changedBy(
        self: *const Triggers,
        timing: ast.TriggerTiming,
        arena: Allocator,
        row: ChangedRow,
    ) EngineError!?ChangedRow {
        const event = row.event();
        var changed = row;
        for (self.items) |*trigger| {
            if (!trigger.fires(event, timing, .row)) continue;
            switch (try self.fire(arena, trigger, event, changed, &.{})) {
                .same => {},
                .left_out => return null,
                .values => |values| if (event != .delete) {
                    changed.new = values;
                },
            }
        }
        return changed;
    }

    /// Whether one of them has given a name to the rows of the statement.
    pub fn hasTransition(self: *const Triggers) bool {
        for (self.items) |trigger| if (!trigger.transition.isEmpty()) return true;
        return false;
    }

    /// After all rows are written. `all` are those of the whole statement, and those that a trigger
    /// can have a name for. So it is below.
    pub fn after(
        self: *const Triggers,
        rows: []const ChangedRow,
        all: []const ChangedRow,
    ) EngineError!void {
        for (rows) |row| try self.afterRow(row, all);
        try self.afterStatements(all);
    }

    pub fn afterStatements(self: *const Triggers, all: []const ChangedRow) EngineError!void {
        for (events_after) |event| try self.afterStatement(event, all);
    }

    pub fn afterRow(
        self: *const Triggers,
        row: ChangedRow,
        all: []const ChangedRow,
    ) EngineError!void {
        try self.fireAll(row.event(), .after, .row, row, all);
    }

    pub fn afterStatement(
        self: *const Triggers,
        event: ast.TriggerEvent,
        all: []const ChangedRow,
    ) EngineError!void {
        if (self.ended_by_other.contains(event)) return;
        try self.fireAll(event, .after, .statement, null, all);
    }

    fn fireAll(
        self: *const Triggers,
        event: ast.TriggerEvent,
        timing: ast.TriggerTiming,
        level: ast.TriggerLevel,
        row: ?ChangedRow,
        all: []const ChangedRow,
    ) EngineError!void {
        assert((row != null) == (level == .row));
        var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
        defer arena.deinit();
        for (self.items) |*trigger| {
            if (!trigger.fires(event, timing, level)) continue;
            _ = try self.fire(arena.allocator(), trigger, event, row, all);
            _ = arena.reset(.retain_capacity);
        }
    }

    const Outcome = union(enum) {
        same,
        left_out,
        values: []const Value,
    };

    /// `result_arena` owns the values of the result.
    fn fire(
        self: *const Triggers,
        result_arena: Allocator,
        trigger: *const Trigger,
        event: ast.TriggerEvent,
        row: ?ChangedRow,
        all: []const ChangedRow,
    ) EngineError!Outcome {
        const db = self.db;
        try db.catalog.stack_depth.enter();
        defer db.catalog.stack_depth.leave();
        const outer = try inside.enterNow(db);
        defer db.pages.source = outer;
        db.catalog.transition_count += 1;
        const transition: Transition = .{
            .names = trigger.transition,
            .table = self.table,
            .event = event,
            .rows = all,
            .outer = db.catalog.transition,
            .number = db.catalog.transition_count,
        };
        db.catalog.transition = &transition;
        defer db.catalog.transition = transition.outer;

        var arena: ast.AstArena = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        var values: RowValues = .{
            .arena = gpa,
            .names = self.names,
            .types = self.types,
            .row = row,
        };
        if (trigger.condition) |stored| {
            const condition = try values.expr(stored);
            const no_row: Row = .{ .columns = &.{}, .values = &.{}, .allocator = gpa };
            if (!try db.isTrue(gpa, condition, &no_row)) return .same;
        }
        if (trigger.constraint) |flags| {
            const waiting = &db.current_txn.?.deferred;
            if (waiting.waits(trigger.name, flags)) {
                try waiting.keepCall(self.table, trigger.name, row.?);
                return .same;
            }
        }
        // `pg_trigger_depth()` in WHEN does not count the trigger itself.
        db.trigger_depth += 1;
        defer db.trigger_depth -= 1;
        switch (trigger.action) {
            .statements => |statements| for (statements) |statement| {
                try inside.run(db, try rewrite.map(gpa, &values, ast.Stmt, statement));
            },
            .function, .ready => {
                const fired: plpgsql.Event = .{
                    .trigger = trigger,
                    .event = event,
                    .table = self.table,
                    .names = self.names,
                    .types = self.types,
                    .row = row,
                };
                const given = switch (trigger.action) {
                    .ready => |ready| try ready_trigger.fire(db, result_arena, ready, &fired),
                    .function => |function| try plpgsql.fire(db, result_arena, function, &fired),
                    .statements => unreachable, // SAFETY: The case is one of the other two.
                };
                return if (given) |own| .{ .values = own } else .left_out;
            },
        }
        return .same;
    }
};

/// Runs constraint triggers that have waited. Those of a table stay loaded until another one or
/// other definitions are needed.
pub const Late = struct {
    db: *Database,
    arena: ast.AstArena,
    loaded: ?Loaded = null,

    const Loaded = struct {
        triggers: Triggers,
        event: ast.TriggerEvent,
        schema: u64,
        path: u64,
    };

    pub fn init(db: *Database) Late {
        return .{ .db = db, .arena = .init(db.allocator) };
    }

    pub fn deinit(self: *Late) void {
        self.arena.deinit();
    }

    /// Runs one for a row of a table. Nothing happens if one of them is gone, as after DROP SCHEMA.
    pub fn run(
        self: *Late,
        table: []const u8,
        name: []const u8,
        row: ChangedRow,
    ) EngineError!void {
        const triggers = try self.load(table, row.event()) orelse return;
        const values = row.new orelse row.old.?;
        // ALTER TABLE has looked for the rows that wait, and so should all others.
        if (values.len != triggers.names.len) return EngineError.StorageError;
        for (triggers.items) |*trigger| {
            if (!std.mem.eql(u8, trigger.name, name)) continue;
            var own = trigger.*;
            own.constraint = null;
            own.condition = null; // It was looked at when the row changed.
            var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
            defer arena.deinit();
            _ = try triggers.fire(arena.allocator(), &own, row.event(), row, &.{});
            return;
        }
    }

    fn load(self: *Late, name: []const u8, event: ast.TriggerEvent) EngineError!?*const Triggers {
        const db = self.db;
        if (self.loaded) |*own| {
            const is_same = own.event == event and own.schema == db.pages.schema_change_count and
                own.path == db.catalog.path.key and std.mem.eql(u8, own.triggers.table, name);
            if (is_same) return &own.triggers;
        }
        self.loaded = null;
        self.arena.reset();
        const gpa = self.arena.allocator();
        const exists = db.catalog.tableExists(name) catch |err| return storageError(err);
        if (!exists) return null;
        const found = try db.openTable(name);
        defer found.deinit(db.allocator);
        const names = try gpa.alloc([]const u8, found.columns.len);
        for (names, found.columns) |*own, column| own.* = try gpa.dupe(u8, column.name);
        const events: Events = switch (event) {
            .insert => .{ .insert = true },
            .update => .{ .update = names },
            .delete => .{ .delete = true },
            .truncate => .{ .truncate = true },
        };
        var triggers: Triggers = try .loadForRows(db, &self.arena, &found, names, events);
        triggers.table = try gpa.dupe(u8, name);
        self.loaded = .{
            .triggers = triggers,
            .event = event,
            .schema = db.pages.schema_change_count,
            .path = db.catalog.path.key,
        };
        return &self.loaded.?.triggers;
    }
};

fn storageError(err: anyerror) EngineError {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
}

/// The function that a trigger calls. One of the user comes first.
fn calledBy(db: *Database, name: []const u8) EngineError!Trigger.Action {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const functions = overload.all(&db.catalog, arena.allocator(), name) catch |err|
        return storageError(err);
    if (overload.withTypes(functions, &.{})) |function| return .{ .function = function };
    const ready = Ready.find(&db.catalog, name) catch |err| return storageError(err);
    if (ready) |own| return .{ .ready = own };
    const asked = schema.asked(name);
    return db.refuse("42883", asked, "function {s}() does not exist", .{asked});
}

/// The statements of a body.
fn parseBody(
    db: *Database,
    arena: *ast.AstArena,
    body: []const u8,
    transition: ast.TransitionNames,
) EngineError![]const ast.Stmt {
    const gpa = arena.allocator();
    const text = try gpa.dupe(u8, body);
    var parser = Parser.init(gpa, text, arena) catch return EngineError.ParseError;
    defer parser.deinit();
    try db.useSessionNames(&parser);
    parser.transition = transition;
    var statements: std.ArrayList(ast.Stmt) = .empty;
    while (parser.parseStatement() catch return EngineError.ParseError) |statement| {
        try statements.append(gpa, statement);
    }
    return statements.items;
}

fn indexOf(names: []const []const u8, name: []const u8) ?usize {
    for (names, 0..) |candidate, i| if (std.ascii.eqlIgnoreCase(candidate, name)) return i;
    return null;
}

/// `NEW.x` or `OLD.x`, or null for any other expression.
fn rowReference(expr: *const Expr) ?struct { is_new: bool, column: []const u8 } {
    if (expr.* != .column_ref) return null;
    const prefix = expr.column_ref.prefix orelse return null;
    const is_new = std.ascii.eqlIgnoreCase(prefix, "new");
    if (!is_new and !std.ascii.eqlIgnoreCase(prefix, "old")) return null;
    return .{ .is_new = is_new, .column = expr.column_ref.name };
}

/// `NEW`, `NEW.*` and those of OLD in a condition, which has no columns without a table.
fn wholeRow(expr: *const Expr) ?[]const u8 {
    if (expr.* != .column_ref) return null;
    const name = expr.column_ref;
    if (name.prefix != null and !std.mem.eql(u8, name.name, "*")) return null;
    const row = name.prefix orelse name.name;
    const is_row = std.ascii.eqlIgnoreCase(row, "new") or std.ascii.eqlIgnoreCase(row, "old");
    return if (is_row) row else null;
}

/// Writes the columns of a row in the places of `NEW` and `OLD` in a condition.
const WholeRows = struct {
    arena: Allocator,
    names: []const []const u8,

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    pub fn expr(self: *WholeRows, from: *const Expr) Error!*const Expr {
        const to = try self.arena.create(Expr);
        if (wholeRow(from)) |row| {
            to.* = .{ .record = .{
                .names = try record_mod.joinNames(self.arena, self.names),
                .values = try self.fieldsOf(row),
            } };
            return to;
        }
        if (from.* != .row_constructor) return rewrite.children(self.arena, self, from);
        // `ROW(NEW.*)` has the columns as its own.
        var list: std.ArrayList(*const Expr) = .empty;
        for (from.row_constructor) |value| {
            const row = wholeRow(value);
            if (row != null and value.column_ref.prefix != null) {
                try list.appendSlice(self.arena, try self.fieldsOf(row.?));
            } else try list.append(self.arena, try self.expr(value));
        }
        to.* = .{ .row_constructor = list.items };
        return to;
    }

    fn fieldsOf(self: *const WholeRows, row: []const u8) Error![]const *const Expr {
        const fields = try self.arena.alloc(*const Expr, self.names.len);
        for (fields, self.names) |*field, name| {
            const own = try self.arena.create(Expr);
            own.* = .{ .column_ref = .{ .prefix = row, .name = name } };
            field.* = own;
        }
        return fields;
    }
};

/// Writes the values of the row in the places of NEW.x and OLD.x.
const RowValues = struct {
    arena: Allocator,
    names: []const []const u8,
    types: []const cast.Target,
    row: ?ChangedRow,

    pub const Error = EngineError;
    pub const enters_queries = true;

    pub fn expr(self: *RowValues, from: *const Expr) Error!*const Expr {
        const reference = rowReference(from) orelse return rewrite.children(self.arena, self, from);
        const row = self.row orelse return EngineError.AnalysisError;
        const values = (if (reference.is_new) row.new else row.old) orelse
            return EngineError.AnalysisError;
        const index = indexOf(self.names, reference.column) orelse
            return EngineError.AnalysisError;
        const to = try self.arena.create(Expr);
        to.* = try cast.variableToExpr(self.arena, values[index], self.types[index]);
        return to;
    }
};

/// What of a trigger can name a column. What stands before its statements says when they run.
pub const Parts = enum { conditions, statements, all };

/// The triggers of a table that need one of its columns by name.
pub fn readersOf(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    column: []const u8,
    parts: Parts,
) EngineError![]const *const StoredTrigger {
    const gpa = arena.allocator();
    const stored = db.catalog.triggersOf(gpa, table) catch |err| return storageError(err);
    var readers: std.ArrayList(*const StoredTrigger) = .empty;
    for (stored) |own| {
        if (try namesColumn(db, arena, own, column, parts)) try readers.append(gpa, own);
    }
    return readers.items;
}

/// Whether a BEFORE trigger can run for a row of a partitioned table, whatever happens to the row:
/// one of the table, of its partitions, or of the tables that it is a partition of. An UPDATE
/// deletes a row in one partition and inserts it into another one.
pub fn familyHasBefore(db: *Database, gpa: Allocator, table: []const u8) EngineError!bool {
    const all = db.catalog.listTriggers(gpa) catch |err| return storageError(err);
    for (all) |trigger| {
        if (trigger.timing != .before or trigger.level != .row or !trigger.is_enabled) continue;
        if (try isWithin(db, gpa, trigger.table, table)) return true;
        if (try isWithin(db, gpa, table, trigger.table)) return true;
    }
    return false;
}

/// Whether a table is `outer` or a partition of it, at any depth.
fn isWithin(db: *Database, gpa: Allocator, table: []const u8, outer: []const u8) EngineError!bool {
    var name = table;
    while (!std.mem.eql(u8, name, outer)) {
        if (!(db.catalog.tableExists(name) catch |err| return storageError(err))) return false;
        const info = try db.openTable(name);
        defer info.deinit(db.allocator);
        if (info.parent.len == 0) return false;
        name = try gpa.dupe(u8, info.parent);
    }
    return true;
}

fn namesColumn(
    db: *Database,
    arena: *ast.AstArena,
    trigger: *const StoredTrigger,
    column: []const u8,
    parts: Parts,
) EngineError!bool {
    const Reference = struct {
        column: []const u8,

        pub const enters_queries = true;

        pub fn holds(self: @This(), expr: *const Expr) ?bool {
            const reference = rowReference(expr) orelse return null;
            return std.ascii.eqlIgnoreCase(reference.column, self.column);
        }
    };
    const reference: Reference = .{ .column = column };
    if (parts != .statements) {
        if (indexOf(trigger.update_columns, column) != null) return true;
        if (trigger.when_sql.len > 0) {
            const condition = db.parseStoredExpr(arena, trigger.when_sql) catch return false;
            if (rewrite.any(reference, *const Expr, condition)) return true;
        }
    }
    // A function looks its names up when it runs, as in PostgreSQL.
    if (parts == .conditions or trigger.action == .function) return false;
    const body = parseBody(db, arena, trigger.action.statements, trigger.transition) catch
        return false;
    for (body) |statement| if (rewrite.any(reference, ast.Stmt, statement)) return true;
    return false;
}

// ── CREATE TRIGGER ─────────────────────────

/// Refuse a trigger that could not do what it says. The tables and columns in the body can still
/// come after it, so they are looked up when it fires.
pub fn check(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTriggerStmt,
) EngineError!void {
    const is_view = db.catalog.viewExists(stmt.table_name) catch |err|
        return Database.catalogError(err);
    try checkKind(db, stmt, is_view);
    const table = if (is_view)
        (try instead_of.target(db, arena, stmt.table_name)).table
    else
        try db.openTable(stmt.table_name);
    defer if (!is_view) table.deinit(db.allocator);
    const names = try arena.allocator().alloc([]const u8, table.columns.len);
    for (names, table.columns) |*name, column| name.* = column.name;
    for (stmt.update_columns) |name| {
        if (indexOf(names, name) == null) return db.noColumn(stmt.table_name, name);
    }
    if (stmt.events.contains(.truncate) and stmt.level == .row) {
        const text = "TRUNCATE FOR EACH ROW triggers are not supported";
        return db.refuse("0A000", "", text, .{});
    }
    if (stmt.timing == .instead_of) try checkInstead(db, stmt);
    if (stmt.constraint) |constraint| {
        if (constraint.from.len > 0) (try db.openTable(constraint.from)).deinit(db.allocator);
        if (table.findConstraint(stmt.name) != null) {
            return constraint_mod.exists(db, table.name, stmt.name);
        }
    }
    try transition_mod.check(db, stmt, &table);

    const references: WrongReference = .{
        .names = names,
        .events = stmt.events,
        .level = stmt.level,
    };
    if (stmt.when_condition) |condition| {
        try checkCondition(db, stmt, names, condition);
    }
    const sql = switch (stmt.action) {
        .statements => |sql| sql,
        .function => |*call| {
            const called = try calledBy(db, call.name);
            if (called == .ready or called.function.result.kind == .trigger) return;
            const text = "function {s} must return type trigger";
            return db.refuse("42P17", call.name, text, .{call.name});
        },
    };
    const body = parseBody(db, arena, sql, stmt.transition) catch |err| {
        if (err != error.ParseError) return err;
        const text = "the body of the trigger \"{s}\" has a syntax error";
        return db.fail(err, stmt.name, text, .{stmt.name});
    };
    if (body.len == 0) {
        const text = "the body of the trigger \"{s}\" is empty";
        return db.fail(EngineError.ParseError, stmt.name, text, .{stmt.name});
    }
    for (body) |statement| {
        switch (statement) {
            .select, .insert, .update, .delete, .merge => {},
            // Such a statement ends the transaction, or changes the tables under the one that
            // is running.
            else => {
                const text = "a trigger can only have SELECT, INSERT, UPDATE, DELETE and MERGE";
                return db.refuse("0A000", stmt.name, text, .{});
            },
        }
        if (rewrite.any(references, ast.Stmt, statement)) return wrongReference(db, stmt);
    }
}

/// Refuse a trigger that a table or a view cannot have.
fn checkKind(
    db: *Database,
    stmt: *const ast.CreateTriggerStmt,
    is_view: bool,
) EngineError!void {
    const own = schema.ownName(stmt.table_name);
    if (!is_view) {
        if (stmt.timing != .instead_of) return;
        if (try relation.kindOf(db, stmt.table_name) != .table) return;
        const err = db.refuse("42809", own, "\"{s}\" is a table", .{own});
        db.detail.explain("Tables cannot have INSTEAD OF triggers.", .{});
        return err;
    }
    const why = if (stmt.timing != .instead_of and stmt.level == .row)
        "Views cannot have row-level BEFORE or AFTER triggers."
    else if (stmt.events.contains(.truncate))
        "Views cannot have TRUNCATE triggers."
    else if (!stmt.transition.isEmpty())
        "Triggers on views cannot have transition tables."
    else
        return;
    const err = db.refuse("42809", own, "\"{s}\" is a view", .{own});
    db.detail.explain("{s}", .{why});
    return err;
}

fn checkInstead(db: *Database, stmt: *const ast.CreateTriggerStmt) EngineError!void {
    const text = if (stmt.level != .row)
        "INSTEAD OF triggers must be FOR EACH ROW"
    else if (stmt.when_condition != null)
        "INSTEAD OF triggers cannot have WHEN conditions"
    else if (stmt.update_columns.len > 0)
        "INSTEAD OF triggers cannot have column lists"
    else
        return;
    return db.refuse("0A000", stmt.name, "{s}", .{text});
}

/// Refuse a condition that reads something other than the rows that the trigger has.
fn checkCondition(
    db: *Database,
    stmt: *const ast.CreateTriggerStmt,
    names: []const []const u8,
    condition: *const Expr,
) EngineError!void {
    const Search = struct {
        names: []const []const u8,
        found: *?*const Expr,
        kind: enum { parameter, other_column, new, old, no_column },

        pub const enters_queries = true;

        pub fn holds(self: @This(), expr: *const Expr) ?bool {
            if (self.kind == .parameter) return if (expr.* == .bind_parameter) true else null;
            if (expr.* != .column_ref) return null;
            const reference = rowReference(expr);
            const is_row = wholeRow(expr) != null or reference != null;
            const is_found = switch (self.kind) {
                .parameter => unreachable,
                .other_column => !is_row,
                .new, .old => |kind| is_row and isRowOf(expr, @tagName(kind)),
                .no_column => if (wholeRow(expr) != null) false else if (reference) |own|
                    indexOf(self.names, own.column) == null
                else
                    false,
            };
            if (is_found) self.found.* = expr;
            return is_found;
        }

        fn isRowOf(expr: *const Expr, row: []const u8) bool {
            const name = expr.column_ref.prefix orelse expr.column_ref.name;
            return std.ascii.eqlIgnoreCase(name, row);
        }
    };
    var found: ?*const Expr = null;
    var search: Search = .{ .names = names, .found = &found, .kind = .parameter };
    if (rewrite.any(search, *const Expr, condition)) return wrongReference(db, stmt);
    search.kind = .other_column;
    if (rewrite.any(search, *const Expr, condition)) {
        const text = "WHEN of a trigger reads only NEW and OLD, as in NEW.id";
        return db.refuse("42P17", stmt.name, text, .{});
    }
    inline for (.{ .new, .old }) |row| {
        search.kind = row;
        if (rewrite.any(search, *const Expr, condition)) {
            const missing = if (row == .new) .delete else .insert;
            const rows = if (row == .new) "NEW" else "OLD";
            const event = if (row == .new) "DELETE" else "INSERT";
            if (stmt.level == .statement) {
                const text = "statement trigger's WHEN condition cannot reference column values";
                return db.refuse("42P17", "", text, .{});
            }
            if (stmt.events.contains(missing)) {
                const text = "{s} trigger's WHEN condition cannot reference {s} values";
                return db.refuse("42P17", "", text, .{ event, rows });
            }
        }
    }
    search.kind = .no_column;
    if (rewrite.any(search, *const Expr, condition)) {
        const name = found.?.column_ref;
        const text = "column {s}.{s} does not exist";
        return db.refuse("42703", name.name, text, .{ name.prefix.?, name.name });
    }
}

fn wrongReference(db: *Database, stmt: *const ast.CreateTriggerStmt) EngineError {
    const text = "the trigger \"{s}\" has a parameter, or a NEW or OLD that is not there for it";
    return db.refuse("42P17", stmt.name, text, .{stmt.name});
}

/// Finds a value that the trigger does not have: a parameter, or NEW or OLD where there is none.
const WrongReference = struct {
    names: []const []const u8,
    events: EventSet,
    level: ast.TriggerLevel,

    pub const enters_queries = true;

    pub fn holds(self: WrongReference, expr: *const Expr) ?bool {
        if (expr.* == .bind_parameter) return true;
        const reference = rowReference(expr) orelse return null;
        if (self.level == .statement) return true;
        if (self.events.contains(if (reference.is_new) .delete else .insert)) return true;
        if (std.mem.eql(u8, reference.column, "*")) return false;
        return indexOf(self.names, reference.column) == null;
    }
};
