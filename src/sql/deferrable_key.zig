//! PRIMARY KEY, UNIQUE and EXCLUDE that are DEFERRABLE. Two rows can have the same values in their
//! columns while a statement runs, or a transaction if it is DEFERRED.
//!
//! The index of a key has an entry for each row, so it can hold both of them. Writing a row looks
//! for another one only for the other keys, and `cascade.zig` asks here when all rows are written.

const std = @import("std");
const Allocator = std.mem.Allocator;

const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const Constraint = @import("constraint.zig").Constraint;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const exclusion = @import("exclusion.zig");
const index_rule = @import("index_rule.zig");
const table_index = @import("table_index.zig");
const Value = @import("executor.zig").Value;

pub fn hasAny(table: *const TableInfo) bool {
    for (table.constraints) |*constraint| {
        if (constraint.flags.is_deferrable and constraint.hasIndex()) return true;
    }
    return false;
}

/// Whether the index is that of a DEFERRABLE key.
pub fn isIndex(table: *const TableInfo, index: *const IndexInfo) bool {
    const constraint = table.constraintOf(index) orelse return false;
    return constraint.flags.is_deferrable;
}

/// An error if a new row has the values of another one, unless the transaction can still end that.
pub fn check(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    row: []const Value,
) EngineError!void {
    for (table.indexes) |*index| {
        const constraint: *const Constraint = table.constraintOf(index) orelse continue;
        if (!constraint.flags.is_deferrable) continue;
        const values = try index_rule.valuesOf(db, scratch, table, index, row) orelse continue;
        const txn = &(db.current_txn orelse return EngineError.NoActiveTransaction);
        if (!txn.deferred.waits(constraint.name, constraint.flags)) {
            try checkValues(db, scratch, table, index, values);
            continue;
        }
        const is_broken = if (constraint.rule == .exclusion)
            try exclusion.findOther(db, scratch, table, index, values) != null
        else
            try isTwice(db, scratch, index, values);
        if (!is_broken) continue;
        try txn.deferred.keepKey(table.name, constraint.name, values);
    }
}

/// An error if two rows have the values of a key still.
pub fn checkAgain(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    constraint: *const Constraint,
    values: []const Value,
) EngineError!void {
    for (table.indexes) |*index| {
        if (table.constraintOf(index) != constraint) continue;
        return checkValues(db, scratch, table, index, values);
    }
}

/// An error if another row than the one with the values cannot be with it.
fn checkValues(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    values: []const Value,
) EngineError!void {
    if (exclusion.signsOf(table, index) == null) {
        if (!try isTwice(db, scratch, index, values)) return;
        return db.duplicateKey(table, index, values, .writing_row);
    }
    const other = try exclusion.findOther(db, scratch, table, index, values) orelse return;
    return exclusion.isBroken(db, table, index, values, other, .writing_row);
}

fn isTwice(
    db: *Database,
    scratch: Allocator,
    index: *const IndexInfo,
    values: []const Value,
) EngineError!bool {
    // NULL is not equal to NULL.
    for (values) |value| if (value == .null_value) return false;
    const key = table_index.keyOf(scratch, db.pages, values, values.len) catch |err|
        return Database.rowWriteError(err);
    const rows = table_index.findRows(scratch, db.pages, index.root_page_id, key, 2) catch |err|
        return Database.rowWriteError(err);
    return rows.len == 2;
}
