//! A sequence is a relation with one row, which pg_dump reads: `SELECT last_value, is_called FROM
//! orders_id_seq`. Here it is a view over a function that PostgreSQL has since version 18.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const evalError = @import("system_function.zig").evalError;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const ObjectType = @import("catalog.zig").ObjectType;
const Place = @import("privilege.zig").Place;
const Privilege = @import("privilege.zig").Privilege;
const quotedText = @import("dump.zig").quotedText;
const schema = @import("schema.zig");
const sequence = @import("sequence.zig");
const SetFunction = @import("set_function.zig").Function;
const Snapshot = @import("system_catalog.zig").Snapshot;
const tokenizer = @import("tokenizer.zig");
const Value = executor.Value;

pub const columns = [_][]const u8{ "last_value", "log_cnt", "is_called" };

/// The query of the view, or null if there is no such sequence. The caller owns it.
pub fn queryOf(catalog: *Catalog, gpa: Allocator, full: []const u8) !?[]const u8 {
    if (!try isThere(catalog, full)) return null;
    const quoted = try std.fmt.allocPrint(gpa, "{f}", .{Quoted{ .name = schema.split(full) }});
    defer gpa.free(quoted);
    const literal = try quotedText(gpa, quoted);
    defer gpa.free(literal);
    const text = "SELECT last_value, 0::bigint, is_called\n" ++
        "FROM pg_get_sequence_data({s}::regclass)";
    return try std.fmt.allocPrint(gpa, text, .{literal});
}

/// With the schema, whatever the path is.
const Quoted = struct {
    name: schema.Name,

    pub fn format(self: Quoted, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try tokenizer.writeName(out, self.name.schema);
        try out.writeByte('.');
        try tokenizer.writeName(out, self.name.own);
    }
};

fn isThere(catalog: *Catalog, full: []const u8) !bool {
    if (try catalog.hasEntry(.sequence, full)) return true;
    return sequence.isOfOldColumn(catalog, catalog.allocator, full);
}

pub const data_function: SetFunction = .{
    .columns = &.{ "last_value", "is_called" },
    .types = &.{ .{ .column_type = .integer }, .{ .column_type = .boolean } },
    .rows = readData,
};

fn readData(
    db: *Database,
    arena: Allocator,
    arguments: []const Value,
) EvalError![]const []const Value {
    const number = switch (arguments[0]) {
        .null_value => return &.{},
        .integer => |number| std.math.cast(u32, number) orelse return &.{},
        else => return error.TypeError,
    };
    const snapshot = Snapshot.open(db) catch |err| return evalError(db, err);
    defer snapshot.release();
    const found = snapshot.relations.getPtr(number) orelse return &.{};
    if (found.kind != .sequence) return &.{};
    checkMayRead(db, arena, found.name) catch |err| return evalError(db, err);
    const own = &found.kind.sequence.sequence;
    const row = try arena.dupe(Value, &.{
        .{ .integer = own.last },
        .{ .boolean = own.is_called },
    });
    return arena.dupe([]const Value, &.{row});
}

/// The view has the same check, but somebody can call the function without it.
fn checkMayRead(db: *Database, arena: Allocator, name: []const u8) EngineError!void {
    const asker = try access.Asker.of(db) orelse return;
    const place: Place = .{ .kind = .sequence, .name = name };
    for ([_]Privilege{ .select, .usage }) |wanted| {
        if (try asker.has(db, arena, &place, wanted)) return;
    }
    return access.denied(db, &place);
}
