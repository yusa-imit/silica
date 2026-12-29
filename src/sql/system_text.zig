//! The definitions of the objects of a database as SQL text, as the functions `pg_get_...` of
//! PostgreSQL give them, and the names behind the numbers of the objects.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const column_names = @import("column_names.zig");
const Constraint = catalog.Constraint;
const Dump = @import("dump.zig").Dump;
const ObjectType = catalog.ObjectType;
const quotedText = @import("dump.zig").quotedText;
const schema_mod = @import("schema.zig");
const sequence = @import("sequence.zig");
const sequence_text = @import("sequence_text.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const view_text = @import("view_text.zig");
const system_catalog = @import("system_catalog.zig");
const Relation = system_catalog.Relation;
const Snapshot = system_catalog.Snapshot;
const system_types = @import("system_types.zig");
const TableInfo = catalog.TableInfo;
const tokenizer = @import("tokenizer.zig");

// ── Names ──

/// With quotes where PostgreSQL needs them.
pub fn writeName(out: *Writer, name: []const u8) Writer.Error!void {
    const is_plain = for (name, 0..) |byte, i| switch (byte) {
        'a'...'z', '_' => {},
        '0'...'9' => if (i == 0) break false,
        else => break false,
    } else !quoted_words.has(name);
    const quote = if (is_plain) "" else "\"";
    try out.print("{s}{s}{s}", .{ quote, name, quote });
}

/// The keywords that cannot be a name everywhere.
const quoted_words = words: {
    @setEvalBranchQuota(20_000);
    const text = "all analyse analyze and any array as asc asymmetric authorization between " ++
        "bigint binary bit boolean both case cast char character check coalesce collate " ++
        "collation column concurrently constraint create cross current_catalog current_date " ++
        "current_role current_schema current_time current_timestamp current_user dec " ++
        "decimal default deferrable desc distinct do else end except exists extract false " ++
        "fetch float for foreign freeze from full grant greatest group grouping having " ++
        "ilike in initially inner inout int integer intersect interval into is isnull join " ++
        "json_array json_arrayagg json_object json_objectagg lateral leading least left " ++
        "like limit localtime localtimestamp national natural nchar none normalize not " ++
        "notnull null nullif numeric offset on only or order out outer overlaps overlay " ++
        "placing position precision primary real references returning right row select " ++
        "session_user setof similar smallint some substring symmetric system_user table " ++
        "tablesample then time timestamp to trailing treat trim true union unique user " ++
        "using values varchar variadic verbose when where window with xmlattributes " ++
        "xmlconcat xmlelement xmlexists xmlforest xmlnamespaces xmlparse xmlpi xmlroot " ++
        "xmlserialize xmltable";
    var pairs: []const struct { []const u8 } = &.{};
    var words = std.mem.tokenizeScalar(u8, text, ' ');
    while (words.next()) |word| pairs = pairs ++ .{.{word}};
    break :words std.StaticStringMap(void).initComptime(pairs);
};

fn writeNames(out: *Writer, names: []const []const u8) Writer.Error!void {
    for (names, 0..) |name, i| {
        if (i > 0) try out.writeAll(", ");
        try writeName(out, name);
    }
}

/// The name of an object. The number itself if there is none, as in PostgreSQL.
pub fn writeObject(
    out: *Writer,
    snapshot: *Snapshot,
    object_type: ObjectType,
    number: u32,
) Writer.Error!void {
    if (number == 0) return out.writeAll("-");
    switch (object_type) {
        .oid, .tid, .xid, .cid => {},
        .regclass => if (snapshot.relations.getPtr(number)) |relation| {
            return writePlaced(out, snapshot, .relation, relation);
        },
        .regnamespace => if (snapshot.schemas.get(number)) |name| return writeName(out, name),
        .regproc, .regprocedure => {
            if (snapshot.functions.getPtr(number)) |function| {
                try writePlaced(out, snapshot, .function, function);
                if (object_type == .regproc) return;
                try out.writeAll("(");
                for (function.info.parameters, 0..) |*parameter, i| {
                    if (i > 0) try out.writeAll(",");
                    try writeTarget(out, snapshot, parameter.type);
                }
                return out.writeAll(")");
            }
            if (ownFunctionName(number)) |own| return own.write(out);
        },
        .regrole => if (roleName(snapshot, number)) |name| return writeName(out, name),
        .regtype => if (try writeType(out, snapshot, number, null)) return,
    }
    try out.print("{d}", .{number});
}

/// The name of a relation, a type or a function, with its schema if a statement would not find it
/// without.
fn writePlaced(
    out: *Writer,
    snapshot: *const Snapshot,
    kind: Snapshot.Kind,
    object: anytype,
) Writer.Error!void {
    if (!snapshot.isVisible(kind, object.schema, object.own)) {
        try writeSchema(out, snapshot, object.schema);
    }
    return writeName(out, object.own);
}

/// The name of a schema before something in it.
fn writeSchema(out: *Writer, snapshot: *const Snapshot, number: u32) Writer.Error!void {
    try writeName(out, snapshot.schemas.get(number) orelse return);
    try out.writeAll(".");
}

/// As `writePlaced`, for a table by its name in the catalog.
fn writeTable(out: *Writer, snapshot: *const Snapshot, name: []const u8) Writer.Error!void {
    const relation = snapshot.findRelation(name) orelse return writeName(out, name);
    return writePlaced(out, snapshot, .relation, relation);
}

pub fn roleName(snapshot: *const Snapshot, number: u32) ?[]const u8 {
    if (number == system_catalog.owner) return system_catalog.own_name;
    const role = snapshot.roles.getPtr(number) orelse return null;
    return role.name;
}

pub fn roleNamed(snapshot: *const Snapshot, name: []const u8) ?u32 {
    if (std.mem.eql(u8, name, system_catalog.own_name)) return system_catalog.owner;
    for (snapshot.roles.keys(), snapshot.roles.values()) |number, *role| {
        if (std.mem.eql(u8, role.name, name)) return number;
    }
    return null;
}

/// The functions that read and write the values of the types. They have names, but nobody can call
/// them.
const OwnFunction = struct {
    /// The type, or the kind of types.
    prefix: []const u8,
    separator: []const u8,
    last: []const u8,

    fn write(self: OwnFunction, out: *Writer) Writer.Error!void {
        try out.print("{s}{s}{s}", .{ self.prefix, self.separator, self.last });
    }
};

const function_ends = [_][]const u8{ "in", "out", "recv", "send" };
const own_function_min = 14_000;
/// The functions for all types of a kind.
pub const own_function_kinds = [_][]const u8{ "enum", "array", "domain", "range", "multirange" };
pub const own_function_count =
    (system_types.types.len + own_function_kinds.len) * function_ends.len;

fn ownFunction(place: usize) OwnFunction {
    const last = function_ends[place % function_ends.len];
    const owner = place / function_ends.len;
    if (owner >= system_types.types.len) {
        const kind = own_function_kinds[owner - system_types.types.len];
        return .{ .prefix = kind, .separator = "_", .last = last };
    }
    const own_type = &system_types.types[owner];
    const separator = if (own_type.hasLongFunctionNames()) "_" else "";
    return .{ .prefix = own_type.name, .separator = separator, .last = last };
}

fn hasOwnFunction(place: usize) bool {
    const owner = place / function_ends.len;
    return owner >= system_types.types.len or !system_types.types[owner].sharesFunctions();
}

fn ownFunctionName(number: u32) ?OwnFunction {
    if (number < own_function_min or number >= own_function_min + own_function_count) return null;
    return ownFunction(number - own_function_min);
}

/// The number of the first of the four functions of a type or a kind of types.
pub fn ownFunctionNumber(prefix: []const u8) u32 {
    const place = for (&system_types.types, 0..) |*own_type, i| {
        if (std.mem.eql(u8, own_type.name, prefix)) break i;
    } else for (own_function_kinds, system_types.types.len..) |kind, i| {
        if (std.mem.eql(u8, kind, prefix)) break i;
    } else unreachable; // SAFETY: the callers go through the same lists.
    return @intCast(own_function_min + place * function_ends.len);
}

/// The name of the function in a place of the list, or null if there is none. `gpa` owns it.
pub fn ownFunctionAt(gpa: Allocator, place: usize) Allocator.Error!?struct { u32, []const u8 } {
    if (!hasOwnFunction(place)) return null;
    const function = ownFunction(place);
    const parts = [_][]const u8{ function.prefix, function.separator, function.last };
    return .{ @intCast(own_function_min + place), try std.mem.concat(gpa, u8, &parts) };
}

pub fn findOwnFunction(name: []const u8) ?u32 {
    for (0..own_function_count) |place| {
        if (!hasOwnFunction(place)) continue;
        const function = ownFunction(place);
        const rest = std.mem.cutPrefix(u8, name, function.prefix) orelse continue;
        const last = std.mem.cutPrefix(u8, rest, function.separator) orelse continue;
        if (std.mem.eql(u8, last, function.last)) return @intCast(own_function_min + place);
    }
    return null;
}

// ── Types ──

/// Writes a type as `format_type` does. `limits` is null if nobody asked for them. False if there
/// is no such type, and then nothing is written.
pub fn writeType(
    out: *Writer,
    snapshot: *const Snapshot,
    number: u32,
    limits: ?i32,
) Writer.Error!bool {
    if (try system_types.write(out, number, limits)) return true;
    for (snapshot.types.values()) |*own| {
        if (own.number != number and own.array != number) continue;
        try writePlaced(out, snapshot, .type, own);
        if (own.array == number) try out.writeAll("[]");
        return true;
    }
    return false;
}

fn writeTarget(out: *Writer, snapshot: *const Snapshot, target: cast.Target) Writer.Error!void {
    const is_known = try writeType(out, snapshot, snapshot.typeNumber(target), null);
    if (!is_known) try out.writeAll("anyarray");
}

// ── Columns ──

/// Whether the column has a row in `pg_attrdef`.
pub fn hasDefault(column: *const ColumnInfo) bool {
    if (column.flags.is_generated or column.isSerial()) return true;
    return column.default_expr.len > 0 and
        !std.ascii.eqlIgnoreCase(std.mem.trim(u8, column.default_expr, " "), "null");
}

/// What a column has if nobody gives it a value, or how it is computed. The snapshot owns it.
pub fn defaultOf(
    snapshot: *Snapshot,
    table: *const TableInfo,
    column: *const ColumnInfo,
) !?[]const u8 {
    if (!hasDefault(column)) return null;
    const arena = snapshot.arena.allocator();
    if (column.flags.is_generated) return column.generated_expr;
    if (column.isSerial()) {
        const found = try sequence.peek(snapshot.db, arena, table, column);
        var name: Writer.Allocating = .init(arena);
        writeTable(&name.writer, snapshot, found.name) catch return error.OutOfMemory;
        return try std.fmt.allocPrint(arena, "nextval({s}::regclass)", .{
            try quotedText(arena, name.written()),
        });
    }
    return try defaultText(snapshot, column.default_expr, .ofColumn(column));
}

const SequenceNames = struct {
    snapshot: *const Snapshot,

    pub fn writeName(self: SequenceNames, out: *Writer, full: []const u8) Writer.Error!void {
        return writeTable(out, self.snapshot, full);
    }
};

/// The text of a DEFAULT for a value of a type. The snapshot owns it.
pub fn defaultText(snapshot: *Snapshot, stored: []const u8, wanted: cast.Target) ![]const u8 {
    const arena = snapshot.arena.allocator();
    const sql = try sequence_text.shown(arena, stored, SequenceNames{ .snapshot = snapshot });
    var tokens: tokenizer.Tokenizer = .init(sql);
    const first = tokens.next();
    if (tokens.next().type != .eof) return sql;
    if (first.type == .string_literal) {
        // Programs that read the schema tell a text from an expression by the type behind it.
        var target = wanted.withoutDomain();
        target.modifier.length = 0;
        const number = snapshot.typeNumber(target);
        var text: Writer.Allocating = .init(arena);
        text.writer.print("{s}::", .{first.lexeme(sql)}) catch return error.OutOfMemory;
        const is_known = writeType(&text.writer, snapshot, number, null) catch
            return error.OutOfMemory;
        return if (is_known) text.written() else sql;
    }
    for ([_][]const u8{ "current_date", "current_time", "current_timestamp" }) |clock| {
        if (!std.ascii.eqlIgnoreCase(clock, first.lexeme(sql))) continue;
        return try std.ascii.allocUpperString(arena, clock);
    }
    return sql;
}

/// The numbers of the columns that a condition reads.
pub fn columnsIn(arena: Allocator, table: *const TableInfo, sql: []const u8) ![]const u16 {
    var places: std.ArrayList(u16) = .empty;
    for (table.columns, 1..) |*column, number| {
        if (column_names.isIn(sql, column.name)) try places.append(arena, @intCast(number));
    }
    return places.items;
}

// ── Constraints and indexes ──

/// `is_pretty` leaves out parentheses and names of schemas that say nothing.
pub fn writeConstraint(
    out: *Writer,
    snapshot: *const Snapshot,
    /// Null for that of a domain.
    table: ?*const TableInfo,
    constraint: *const Constraint,
    is_pretty: bool,
) Writer.Error!void {
    switch (constraint.rule) {
        .primary_key, .unique => |names| {
            const is_primary = constraint.rule == .primary_key;
            try out.writeAll(if (is_primary) "PRIMARY KEY (" else "UNIQUE (");
            try writeNames(out, names);
            try out.writeAll(")");
        },
        .check => |sql| {
            const before, const after = if (is_pretty) .{ "(", ")" } else .{ "((", "))" };
            try out.print("CHECK {s}{s}{s}", .{ before, sql, after });
        },
        .foreign_key => |*key| {
            try out.writeAll("FOREIGN KEY (");
            try writeNames(out, key.columns);
            try out.writeAll(") REFERENCES ");
            try writeTable(out, snapshot, key.parent);
            try out.writeAll("(");
            try writeNames(out, key.parent_columns);
            try out.writeAll(")");
            try writeAction(out, " ON UPDATE ", key.on_update);
            try writeAction(out, " ON DELETE ", key.on_delete);
        },
        .exclusion => |signs| try writeExclusion(out, table.?, constraint.name, signs, is_pretty),
    }
    const flags = constraint.flags;
    if (flags.is_deferrable) try out.writeAll(" DEFERRABLE");
    if (flags.is_deferred) try out.writeAll(" INITIALLY DEFERRED");
    if (flags.is_not_valid) try out.writeAll(" NOT VALID");
}

fn writeExclusion(
    out: *Writer,
    table: *const TableInfo,
    name: []const u8,
    signs: []const []const u8,
    is_pretty: bool,
) Writer.Error!void {
    const info = for (table.indexes) |*index| {
        if (table.isNamedLike(index, name)) break index;
    } else return;
    try out.print("EXCLUDE USING {s} (", .{@tagName(info.index_type)});
    const index: Relation.Index = .{ .info = info, .table = table, .table_number = 0 };
    try writeParts(out, index, signs, is_pretty);
    if (info.condition.len == 0) return;
    try out.writeAll(" WHERE (");
    if (is_pretty) try out.writeAll(info.condition) else try writeCondition(out, info.condition);
    try out.writeAll(")");
}

fn writeAction(
    out: *Writer,
    before: []const u8,
    action: ast.ForeignKeyAction,
) Writer.Error!void {
    const text = switch (action) {
        .no_action => return,
        .restrict => "RESTRICT",
        .cascade => "CASCADE",
        .set_null => "SET NULL",
        .set_default => "SET DEFAULT",
    };
    try out.print("{s}{s}", .{ before, text });
}

/// The statement for an index, or only the name of its column `number` if that is not 0.
pub fn writeIndex(
    out: *Writer,
    snapshot: *const Snapshot,
    index: Relation.Index,
    number: u32,
    is_pretty: bool,
) Writer.Error!void {
    const info = index.info;
    const key_count = info.columnCount();
    if (number > 0) {
        if (number <= key_count) return writePart(out, index, number - 1, true);
        const place = number - key_count - 1;
        if (place < info.included_columns.len) try writeName(out, info.included_columns[place]);
        return;
    }
    try out.writeAll(if (info.is_unique) "CREATE UNIQUE INDEX " else "CREATE INDEX ");
    try writeName(out, schema_mod.ownName(info.index_name));
    try out.writeAll(" ON ");
    const table = snapshot.findRelation(index.table.name).?;
    if (is_pretty) {
        try writePlaced(out, snapshot, .relation, table);
    } else {
        try writeSchema(out, snapshot, table.schema);
        try writeName(out, table.own);
    }
    try out.print(" USING {s} (", .{@tagName(info.index_type)});
    try writeParts(out, index, null, is_pretty);
    if (info.condition.len == 0) return;
    try out.writeAll(" WHERE ");
    if (is_pretty) return out.writeAll(info.condition);
    try writeCondition(out, info.condition);
}

/// The columns of an index. `signs` are the operators of an EXCLUDE.
fn writeParts(
    out: *Writer,
    index: Relation.Index,
    signs: ?[]const []const u8,
    is_pretty: bool,
) Writer.Error!void {
    const info = index.info;
    for (0..info.columnCount()) |i| {
        if (i > 0) try out.writeAll(", ");
        try writePart(out, index, i, is_pretty);
        if (info.classAt(i)) |class| try out.print(" {s}", .{class});
        try out.print("{f}", .{info.orderAt(i)});
        if (signs) |texts| try out.print(" WITH {s}", .{texts[i]});
    }
    try out.writeAll(")");
    if (info.included_columns.len == 0) return;
    try out.writeAll(" INCLUDE (");
    try writeNames(out, info.included_columns);
    try out.writeAll(")");
}

/// The condition of an index with parentheses, which only the name of a column does without.
pub fn writeCondition(out: *Writer, sql: []const u8) Writer.Error!void {
    var tokens: tokenizer.Tokenizer = .init(sql);
    _ = tokens.next();
    const is_name = tokens.next().type == .eof;
    const before, const after = if (is_name) .{ "", "" } else .{ "(", ")" };
    try out.print("{s}{s}{s}", .{ before, sql, after });
}

fn writePart(out: *Writer, index: Relation.Index, i: usize, is_pretty: bool) Writer.Error!void {
    switch (index.info.partAt(i)) {
        .column => |place| try writeName(out, index.table.columns[place].name),
        // Its own parentheses are in the text.
        .expression => |sql| if (is_pretty or sql[0] != '(')
            try out.writeAll(sql)
        else
            try out.print("({s})", .{sql}),
    }
}

// ── Views and functions ──

pub fn writeView(out: *Writer, info: *const catalog.Catalog.ViewInfo) Writer.Error!void {
    try writeQuery(out, view_text.queryOf(info.sql, info.check_option));
}

/// The query of a view, as `pg_get_viewdef` gives it.
pub fn writeQuery(out: *Writer, sql: []const u8) Writer.Error!void {
    try out.print(" {s};", .{std.mem.trim(u8, sql, " \t\r\n")});
}

/// Which parameters to write.
const ParameterKind = enum {
    /// The columns of RETURNS TABLE.
    table,
    others,
    /// All of them, and IN before those that have it.
    of_procedure,
};

pub fn kindOf(function: *const StoredFunction) ParameterKind {
    return if (function.is_procedure) .of_procedure else .others;
}

pub fn writeParameters(
    out: *Writer,
    snapshot: *const Snapshot,
    parameters: []const stored_function.Parameter,
    kind: ParameterKind,
) Writer.Error!void {
    var is_first = true;
    for (parameters) |*parameter| {
        if ((parameter.mode == .table) != (kind == .table)) continue;
        if (!is_first) try out.writeAll(", ");
        is_first = false;
        try out.writeAll(switch (parameter.mode) {
            .in => if (kind == .of_procedure) "IN " else "",
            .table => "",
            .out => "OUT ",
            .inout => "INOUT ",
            .variadic => "VARIADIC ",
        });
        if (parameter.name.len > 0) {
            try writeName(out, parameter.name);
            try out.writeAll(" ");
        }
        try writeTarget(out, snapshot, parameter.type);
        if (parameter.default_sql.len > 0) try out.print(" DEFAULT {s}", .{parameter.default_sql});
    }
}

pub fn writeResult(
    out: *Writer,
    snapshot: *const Snapshot,
    function: *const StoredFunction,
) Writer.Error!void {
    if (function.hasTable()) {
        try out.writeAll("TABLE(");
        try writeParameters(out, snapshot, function.outputs, .table);
        return out.writeAll(")");
    }
    if (function.result.is_set) try out.writeAll("SETOF ");
    switch (function.result.kind) {
        .value => |target| try writeTarget(out, snapshot, target),
        .row => |table| try writeTable(out, snapshot, table),
        .record, .trigger => |_, tag| try out.writeAll(@tagName(tag)),
        .nothing => try out.writeAll("void"),
    }
}

/// The statement that makes a function, with the lines of PostgreSQL.
pub fn writeFunction(
    out: *Writer,
    snapshot: *const Snapshot,
    placed: *const system_catalog.Function,
) Writer.Error!void {
    const function = placed.info;
    const word, const quote = if (function.is_procedure)
        .{ "PROCEDURE", "$procedure$" }
    else
        .{ "FUNCTION", "$function$" };
    try out.print("CREATE OR REPLACE {s} ", .{word});
    try writeSchema(out, snapshot, placed.schema);
    try writeName(out, placed.own);
    try out.writeAll("(");
    try writeParameters(out, snapshot, function.declared, kindOf(function));
    try out.writeAll(")");
    if (!function.is_procedure) {
        try out.writeAll("\n RETURNS ");
        try writeResult(out, snapshot, function);
    }
    try out.print("\n LANGUAGE {s}\n", .{function.language_name});
    const volatility = switch (function.volatility) {
        .vol => "",
        .stable => " STABLE",
        .immutable => " IMMUTABLE",
    };
    const strict = if (function.is_strict) " STRICT" else "";
    const definer = if (function.is_definer) " SECURITY DEFINER" else "";
    if (volatility.len + strict.len + definer.len > 0) {
        try out.print("{s}{s}{s}\n", .{ volatility, strict, definer });
    }
    if (function.path) |*path| {
        for (path.names, 0..) |name, i| {
            try out.print("{s}'{s}'", .{ if (i == 0) " SET search_path TO " else ", ", name });
        }
        try out.writeAll("\n");
    }
    try out.print("AS {s}{s}{s}\n", .{ quote, function.body, quote });
}

/// The statement that makes a trigger.
pub fn writeTrigger(
    snapshot: *Snapshot,
    out: *Writer,
    trigger: *const StoredTrigger,
) !void {
    var dump: Dump = .init(snapshot.db, out);
    defer dump.deinit();
    try dump.writeTriggerStatement(trigger, .all);
}
