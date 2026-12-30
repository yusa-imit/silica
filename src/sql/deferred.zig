//! The keys and foreign keys that a transaction may break for a while.
//!
//! Most rows fulfil a DEFERRABLE foreign key at once, also when it is DEFERRED. Only a key that
//! does not is kept here, and is looked at again when the transaction commits. By then the row that
//! it names is there, or no row has the key any more, or the transaction fails. So it is with the
//! values that two rows have in a UNIQUE or a PRIMARY KEY.
//!
//! Nothing leaves the list before the transaction ends: ROLLBACK TO can bring back a row that SET
//! CONSTRAINTS IMMEDIATE has not seen.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const constraint_mod = @import("constraint.zig");
const Constraint = constraint_mod.Constraint;
const Database = @import("engine.zig").Database;
const deferrable_key = @import("deferrable_key.zig");
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const foreign_key = @import("foreign_key.zig");
const Reference = foreign_key.Reference;
const TableInfo = @import("catalog.zig").TableInfo;
const schema = @import("schema.zig");
const Value = executor.Value;

/// Those of one transaction.
pub const Deferred = struct {
    /// Owns the rest.
    arena: std.heap.ArenaAllocator,
    broken: std.ArrayList(Broken) = .empty,
    /// What SET CONSTRAINTS has said, the newest last.
    orders: std.ArrayList(Order) = .empty,

    /// A place in both lists, for a savepoint.
    pub const Mark = struct { broken: usize, orders: usize };

    pub fn init(gpa: Allocator) Deferred {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(self: *Deferred) void {
        self.arena.deinit();
    }

    pub fn mark(self: *const Deferred) Mark {
        return .{ .broken = self.broken.items.len, .orders = self.orders.items.len };
    }

    pub fn rollbackTo(self: *Deferred, place: Mark) void {
        self.broken.shrinkRetainingCapacity(place.broken);
        self.orders.shrinkRetainingCapacity(place.orders);
    }

    /// Whether the constraint is checked at the end of the transaction, as things are now.
    pub fn waits(self: *const Deferred, name: []const u8, flags: ast.ConstraintFlags) bool {
        if (!flags.is_deferrable) return false;
        var i = self.orders.items.len;
        while (i > 0) {
            i -= 1;
            const order = &self.orders.items[i];
            const one = order.constraint orelse return order.is_deferred;
            if (std.mem.eql(u8, one, name)) return order.is_deferred;
        }
        return flags.is_deferred;
    }

    /// Look at the key again at the end. `row` is of the table that has changed.
    pub fn keep(
        self: *Deferred,
        reference: *const Reference,
        changed: Side,
        row: []const Value,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        const table = if (changed == .child) reference.child else reference.parent;
        const key = &reference.key;
        const names = if (changed == .child) key.columns else key.parent_columns;
        const values = try gpa.alloc(Value, names.len);
        for (values, names) |*value, name| {
            const place = table.columnIndex(name) orelse return EngineError.ColumnNotFound;
            value.* = try row[place].dupe(gpa);
        }
        try self.broken.append(gpa, .{
            .table = try gpa.dupe(u8, reference.child.name),
            .changed_table = try gpa.dupe(u8, table.name),
            .constraint = try gpa.dupe(u8, reference.name),
            .changed = changed,
            .values = values,
        });
    }

    /// Look at a UNIQUE or a PRIMARY KEY again at the end, of which two rows have these values.
    pub fn keepKey(
        self: *Deferred,
        table: []const u8,
        constraint: []const u8,
        values: []const Value,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        const own = try gpa.alloc(Value, values.len);
        for (own, values) |*copy, value| copy.* = try value.dupe(gpa);
        const name = try gpa.dupe(u8, table);
        try self.broken.append(gpa, .{
            .table = name,
            .changed_table = name,
            .constraint = try gpa.dupe(u8, constraint),
            .changed = null,
            .values = own,
        });
    }

    /// At the end of the transaction.
    pub fn check(self: *const Deferred, db: *Database) EngineError!void {
        for (self.broken.items) |*broken| try broken.check(db);
    }

    /// SET CONSTRAINTS. The constraints that are IMMEDIATE from now on are checked first.
    pub fn set(self: *Deferred, db: *Database, given: *const ast.SetConstraints) EngineError!void {
        const gpa = self.arena.allocator();
        if (!given.is_deferred) for (self.broken.items) |*broken| {
            const is_meant = if (given.names) |names| has(names, broken.constraint) else true;
            if (is_meant) try broken.check(db);
        };
        const is_deferred = given.is_deferred;
        const names = given.names orelse {
            return self.orders.append(gpa, .{ .constraint = null, .is_deferred = is_deferred });
        };
        for (names) |name| {
            const own = try gpa.dupe(u8, name);
            try self.orders.append(gpa, .{ .constraint = own, .is_deferred = is_deferred });
        }
    }

    /// Refuse to alter or empty a table that has a broken key, which could not be found after that.
    pub fn checkTable(
        self: *const Deferred,
        db: *Database,
        table: []const u8,
        comptime statement: []const u8,
    ) EngineError!void {
        for (self.broken.items) |*broken| {
            const is_meant = std.mem.eql(u8, broken.table, table) or
                std.mem.eql(u8, broken.changed_table, table);
            if (!is_meant) continue;
            broken.check(db) catch |err| {
                switch (err) {
                    error.ForeignKeyViolation, error.UniqueConstraintViolation => {},
                    else => return err,
                }
                const text = "cannot " ++ statement ++ " \"{s}\" because it has pending " ++
                    "trigger events";
                const refused = db.refuse("55006", table, text, .{schema.ownName(table)});
                const detail = "Constraint \"{s}\" of table \"{s}\" is broken until now.";
                db.detail.explain(detail, .{ broken.constraint, schema.ownName(broken.table) });
                return refused;
            };
        }
    }

    fn has(names: []const []const u8, wanted: []const u8) bool {
        for (names) |name| if (std.mem.eql(u8, name, wanted)) return true;
        return false;
    }
};

/// The table that a statement has changed: the one with the foreign key, or the one that it names.
pub const Side = enum { child, parent };

const Order = struct {
    /// Null for all.
    constraint: ?[]const u8,
    is_deferred: bool,
};

const Broken = struct {
    /// The table with the constraint.
    table: []const u8,
    constraint: []const u8,
    /// Null for a UNIQUE or a PRIMARY KEY.
    changed: ?Side,
    changed_table: []const u8,
    /// The key, in the order of the columns of the constraint.
    values: []const Value,

    /// An error if the key is broken still.
    fn check(self: *const Broken, db: *Database) EngineError!void {
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const child = try foreign_key.openTable(db, self.table) orelse return;
        defer child.deinit(db.allocator);
        const constraint = child.findConstraint(self.constraint) orelse return;
        const changed = self.changed orelse
            return deferrable_key.checkAgain(db, gpa, &child, constraint, self.values);
        if (constraint.rule != .foreign_key) return;
        const parent_name = constraint.rule.foreign_key.parent;
        const parent = try foreign_key.openTable(db, parent_name) orelse return;
        defer parent.deinit(db.allocator);

        const reference: Reference = try .init(gpa, constraint.*, &child, &parent);
        const key = &reference.key;
        const child_row = try self.rowOf(gpa, &child, key.columns);
        const parent_row = try self.rowOf(gpa, &parent, key.parent_columns);
        const found = switch (changed) {
            .child => found: {
                if (try reference.hasParentOf(db, gpa, child_row)) return;
                break :found try reference.keyOfChild(db, gpa, child_row);
            },
            .parent => found: {
                if (try reference.hasKeyOf(db, gpa, parent_row)) return;
                break :found try reference.keyOfParent(db, gpa, parent_row);
            },
        } orelse return;
        const rows = try reference.rowsWith(db, gpa, found, parent_row, 1);
        if (rows.len == 0) return;
        return switch (changed) {
            .child => reference.noParent(db, gpa, child_row),
            .parent => reference.isNamed(db, gpa, parent_row),
        };
    }

    /// A row with nothing but the key.
    fn rowOf(
        self: *const Broken,
        gpa: Allocator,
        table: *const TableInfo,
        names: []const []const u8,
    ) EngineError![]const Value {
        const row = try gpa.alloc(Value, table.columns.len);
        @memset(row, .null_value);
        for (names, self.values) |name, value| {
            row[table.columnIndex(name) orelse return EngineError.ColumnNotFound] = value;
        }
        return row;
    }
};

/// The names behind SET CONSTRAINTS have to be those of constraints that can wait.
pub fn checkNames(db: *Database, names: []const []const u8) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const tables = db.catalog.listEntries(gpa, .table) catch |err|
        return Database.catalogError(err);
    for (names) |name| {
        var is_there = false;
        for (tables) |entry| {
            const table = try db.openTable(entry.name);
            defer table.deinit(db.allocator);
            const constraint: *const Constraint = table.findConstraint(name) orelse continue;
            is_there = true;
            if (constraint.flags.is_deferrable) continue;
            return db.refuse("42809", name, "constraint \"{s}\" is not deferrable", .{name});
        }
        if (is_there) continue;
        return db.refuse("42704", name, "constraint \"{s}\" does not exist", .{name});
    }
}
