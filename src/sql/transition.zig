//! The rows that a statement has changed, as the tables that a trigger names with REFERENCING.
//!
//! The function of the trigger reads them like other tables. Its parser puts such a name into a
//! schema that nobody can make, so that nothing else finds the table: neither the text of a view
//! nor a function that the trigger calls.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const freeValues = @import("engine.zig").freeValues;
const ExecError = executor.ExecError;
const reason = @import("reason.zig");
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const schema = @import("schema.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const ChangedRow = @import("trigger.zig").ChangedRow;
const Value = executor.Value;

/// Before the name of such a table. Schemas that begin with `pg_` are those of the system.
const prefix = "pg_transition.";

pub fn isOne(table: []const u8) bool {
    return std.mem.startsWith(u8, table, prefix);
}

/// What the function that has the name can see. The rows last as long as the trigger runs.
pub const Transition = struct {
    names: ast.TransitionNames,
    /// The table that has changed.
    table: []const u8,
    event: ast.TriggerEvent,
    /// All rows of the statement, those of other events too.
    rows: []const ChangedRow,
    /// Of the trigger around this one.
    outer: ?*const Transition = null,
    /// The place among all that the session had.
    number: u64,

    fn valuesOf(self: *const Transition, side: Side, row: *const ChangedRow) ?[]const Value {
        if (row.statementEvent() != self.event) return null;
        return switch (side) {
            .old => row.old,
            // An UPDATE can have put the row into another partition.
            .new => row.new orelse row.moved,
        };
    }
};

const Side = enum { old, new };

/// The name for the catalog if the trigger gives this one to a table. `arena` owns it.
pub fn fullName(
    arena: Allocator,
    names: *const ast.TransitionNames,
    name: []const u8,
) Allocator.Error!?[]const u8 {
    if (sideOf(names, name) == null) return null;
    return try std.mem.concat(arena, u8, &.{ prefix, name });
}

fn sideOf(names: *const ast.TransitionNames, name: []const u8) ?Side {
    if (name.len == 0) return null;
    if (std.mem.eql(u8, names.old, name)) return .old;
    return if (std.mem.eql(u8, names.new, name)) .new else null;
}

/// Refuse a trigger that cannot have such tables.
pub fn check(
    db: *Database,
    stmt: *const ast.CreateTriggerStmt,
    table: *const TableInfo,
) EngineError!void {
    const names = &stmt.transition;
    if (names.isEmpty()) return;
    if (stmt.level == .row and table.isPartitioned()) {
        const shown = schema.ownName(table.name);
        const refused = db.refuse("42809", table.name, "\"{s}\" is a partitioned table", .{shown});
        const text = "ROW triggers with transition tables are not supported on partitioned tables.";
        db.detail.explain(text, .{});
        return refused;
    }
    if (stmt.level == .row and table.isPartition()) {
        const text = "ROW triggers with transition tables are not supported on partitions";
        return db.refuse("0A000", table.name, text, .{});
    }
    const why = mistakeOf(stmt) orelse return;
    return switch (why.sqlstate) {
        inline .not_supported, .wrong => |state| db.refuse(
            if (state == .wrong) "42P17" else "0A000",
            stmt.name,
            "{s}",
            .{why.text},
        ),
    };
}

const Mistake = struct { sqlstate: enum { not_supported, wrong }, text: []const u8 };

fn mistakeOf(stmt: *const ast.CreateTriggerStmt) ?Mistake {
    const names = &stmt.transition;
    if (stmt.timing != .after) return .{
        .sqlstate = .wrong,
        .text = "transition table name can only be specified for an AFTER trigger",
    };
    if (stmt.events.contains(.truncate)) return .{
        .sqlstate = .not_supported,
        .text = "TRUNCATE triggers with transition tables are not supported",
    };
    if (stmt.events.count() > 1) return .{
        .sqlstate = .not_supported,
        .text = "transition tables cannot be specified for triggers with more than one event",
    };
    if (stmt.update_columns.len > 0) return .{
        .sqlstate = .not_supported,
        .text = "transition tables cannot be specified for triggers with column lists",
    };
    if (names.new.len > 0 and stmt.events.contains(.delete)) return .{
        .sqlstate = .wrong,
        .text = "NEW TABLE can only be specified for an INSERT or UPDATE trigger",
    };
    if (names.old.len > 0 and stmt.events.contains(.insert)) return .{
        .sqlstate = .wrong,
        .text = "OLD TABLE can only be specified for a DELETE or UPDATE trigger",
    };
    if (std.mem.eql(u8, names.old, names.new)) return .{
        .sqlstate = .wrong,
        .text = "OLD TABLE name and NEW TABLE name cannot be the same",
    };
    return null;
}

/// The table that has changed, if this is the name of one that the trigger which runs can read.
pub fn tableOf(catalog: *const Catalog, name: []const u8) ?[]const u8 {
    if (!isOne(name)) return null;
    const transition = catalog.transition orelse return null;
    if (sideOf(&transition.names, name[prefix.len..]) == null) return null;
    return transition.table;
}

/// The columns of the table that has changed, without all that belongs to its pages.
pub fn describe(catalog: *Catalog, full_name: []const u8) anyerror!TableInfo {
    const changed = tableOf(catalog, full_name) orelse return error.TableNotFound;
    const gpa = catalog.allocator;
    const name = try gpa.dupe(u8, full_name);
    errdefer gpa.free(name);
    var table = try catalog.getTable(changed);
    const columns = table.columns;
    table.columns = &.{};
    table.deinit(gpa);
    return .{ .name = name, .columns = columns, .constraints = &.{} };
}

pub const ScanOp = struct {
    gpa: Allocator,
    /// The one that `catalog` has now can be of a trigger that this scan has fired.
    catalog: *const Catalog,
    number: u64,
    side: Side,
    /// With the name that the table has in the query. The operator owns them.
    names: []const []const u8,
    place: usize = 0,

    /// `describe` has found the table. The operator owns the names, unless this fails.
    pub fn create(
        gpa: Allocator,
        catalog: *const Catalog,
        full_name: []const u8,
        names: []const []const u8,
    ) Allocator.Error!*ScanOp {
        assert(isOne(full_name));
        const transition = catalog.transition.?;
        const side = sideOf(&transition.names, full_name[prefix.len..]).?;
        const self = try gpa.create(ScanOp);
        self.* = .{
            .gpa = gpa,
            .catalog = catalog,
            .number = transition.number,
            .side = side,
            .names = names,
        };
        return self;
    }

    pub fn destroy(self: *ScanOp) void {
        for (self.names) |name| self.gpa.free(name);
        self.gpa.free(self.names);
        self.gpa.destroy(self);
    }

    pub fn next(self: *ScanOp) ExecError!?Row {
        const transition = try self.current();
        while (self.place < transition.rows.len) {
            const row = &transition.rows[self.place];
            self.place += 1;
            const found = transition.valuesOf(self.side, row) orelse continue;
            return .{
                .columns = try self.columns(self.gpa),
                .values = try self.whole(found),
                .allocator = self.gpa,
            };
        }
        return null;
    }

    /// A cursor can outlive the trigger, but the rows do not.
    fn current(self: *const ScanOp) ExecError!*const Transition {
        var next_one = self.catalog.transition;
        while (next_one) |one| : (next_one = one.outer) if (one.number == self.number) return one;
        const text = "the trigger that has this transition table has ended";
        return reason.give(error.TypeError, "55000", text, .{});
    }

    /// A row from before ALTER TABLE ADD COLUMN is shorter.
    fn whole(self: *const ScanOp, found: []const Value) Allocator.Error![]Value {
        const values = try self.gpa.alloc(Value, self.names.len);
        @memset(values, .null_value);
        errdefer freeValues(self.gpa, values);
        const count = @min(values.len, found.len);
        for (values[0..count], found[0..count]) |*to, from| to.* = try from.dupe(self.gpa);
        return values;
    }

    pub fn close(self: *ScanOp) void {
        _ = self; // The chain frees it.
    }

    pub fn columns(self: *ScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }

    pub fn iterator(self: *ScanOp) RowIterator {
        return RowIterator.from(self);
    }
};
