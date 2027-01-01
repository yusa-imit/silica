//! The types of the columns of a query and of the parameters of a statement, before it runs. A
//! client of the server asks for both, and reads and writes the values as it is told.
//!
//! A value has its type at run time, so this is a forecast. `untyped` stands for one that cannot be
//! made: the kind of `NULL`, of `'text'`, and of functions that give what they find.

const std = @import("std");
const function_mod = @import("function.zig");
const function_rows = @import("function_rows.zig");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const analyzer = @import("analyzer.zig");
const settings_mod = @import("../config/parameters.zig");
const ast = @import("ast.zig");
const Expr = ast.Expr;
const caseless = @import("caseless.zig");
const cast = @import("cast.zig");
const call_failure = @import("call_failure.zig");
const cast_failure = @import("cast_failure.zig");
const TypeName = cast_failure.TypeName;
const bits_function = @import("bits_function.zig");
const catalog = @import("catalog.zig");
const composite_mod = @import("composite.zig");
const cursor = @import("cursor.zig");
const Composite = composite_mod.Composite;
const UnnestColumn = composite_mod.UnnestColumn;
const Catalog = catalog.Catalog;
const ColumnType = catalog.ColumnType;
const Enumeration = @import("enumeration.zig").Enumeration;
const hidden_column = @import("hidden_column.zig");
const hstore = @import("hstore.zig");
const hstore_function = @import("hstore_function.zig");
const enum_functions = @import("array_function.zig").enum_functions;
const TableFunction = @import("json_function.zig").TableFunction;
const set_function = @import("set_function.zig");
const Parser = @import("parser.zig").Parser;
const mac_address = @import("mac_address.zig");
const log_place = @import("log_place.zig");
const money = @import("money.zig");
const network_function = @import("network_function.zig");
const range_function = @import("range_function.zig");
const range_mod = @import("range.zig");
const part_change = @import("part_change.zig");
const pattern_list = @import("pattern_list.zig");
const point = @import("point.zig");
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const record_mod = @import("record.zig");
const json_constructor = @import("json_constructor.zig");
const json_fields = @import("json_fields.zig");
const json_function = @import("json_function.zig");
const json_path = @import("json_path.zig");
const overload = @import("overload.zig");
const own_cast = @import("own_cast.zig");
const own_function = @import("own_function.zig");
const polymorphic = @import("polymorphic.zig");
const reason = @import("reason.zig");
const extended = @import("extended.zig");
const Value = @import("executor.zig").Value;
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const select_plan = @import("select_plan.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const explain_statement = @import("explain_statement.zig");
const extension = @import("extension.zig");
const object_names = @import("object_names.zig");
const spread_function = @import("spread_function.zig");
const system_function = @import("system_function.zig");
const system_tables = @import("system_tables.zig");
const system_text = @import("system_text.zig");
const trigram_function = @import("trigram_function.zig");
const vector_function = @import("vector_function.zig");
const system_types = @import("system_types.zig");
const text_style = @import("text_style.zig");
const Target = cast.Target;
const window_name = @import("window_name.zig");
const with_query = @import("with_query.zig");

pub const Column = struct {
    /// The table or its alias, for a column inside a query.
    table: []const u8 = "",
    name: []const u8,
    type: Target = untyped,
    /// Whether USING has made it a part of another column. Then only its table finds it.
    is_shared: bool = false,
    /// Whether its table has the columns of `hidden_column.zig` too.
    has_hidden: bool = false,
    /// The name of the table in the catalog, or of the type of the rows of a function. An empty
    /// text if there is none.
    of_table: []const u8 = "",
    /// What has the column in FROM.
    source: ?*const ast.TableRef = null,
    /// Whether an outer join can have a row without one of that table.
    is_optional: bool = false,
    is_not_null: bool = false,
    /// Those of the rows that a column has, if they are known.
    fields: ?[]const Column = null,
    /// Only for a column that a table or a view has itself.
    origin: ?Origin = null,
    /// Only for one that two tables share, if somebody wants to know what the statement reads.
    sides: ?*const Sides = null,

    pub const Sides = struct { left: Column, right: Column, join: ast.JoinType };
};

/// A column by its names in the catalog.
pub const Origin = struct {
    table: []const u8,
    column: []const u8,
    /// Whether the query calls it something else, as in `FROM t AS q (a, b)`.
    has_other_name: bool = false,
};

/// What a query reads, for the text of a view. Its slices are those of the statement.
pub const Uses = struct {
    names: std.ArrayList(Name) = .empty,
    stars: std.ArrayList(Star) = .empty,
    tables: std.ArrayList([]const u8) = .empty,
    /// The columns that USING and NATURAL join by.
    shared: std.ArrayList(Origin) = .empty,
    naturals: std.ArrayList(Natural) = .empty,
    /// Those that `FROM t AS q (a, b)` gives other names, by their places.
    counted: std.ArrayList(Origin) = .empty,
    /// The fields of composite types.
    fields: std.ArrayList(Field) = .empty,
    /// The names in `u.full_name` and `(home).label` that are those of functions.
    row_calls: std.ArrayList([]const u8) = .empty,
    /// The functions of a user.
    calls: std.ArrayList(Call) = .empty,
    casts: std.ArrayList(*const own_cast.Cast) = .empty,

    /// The first name is the one in the statement, and the second that of the catalog.
    pub const Call = struct { name: []const u8, function: []const u8 };

    /// A `.name` behind a row. The name is the one in the expression.
    pub const Field = struct { of: []const u8, name: []const u8 };

    /// The name of a column in an expression.
    pub const Name = struct {
        name: *const Expr,
        /// Null if it is the name of something else, such as an output of a query.
        origin: ?Origin,
        /// What has to stand before the name, if nothing does: without it, the name could mean
        /// something else once another table of the query gets a column.
        prefix: ?[]const u8,
    };

    /// The columns by which NATURAL JOIN joins a table.
    pub const Natural = struct { table: *const ast.TableRef, columns: []const Column };

    /// The columns that a star stands for.
    pub const Star = struct {
        items: []const ast.ResultColumn,
        place: usize,
        columns: []const Column,
        /// What `(home).*` stands for: the column or the expression with the row.
        row: ?*const Expr = null,
        /// Whether the names of the columns need their tables before them.
        needs_prefix: bool,
    };
};

/// The columns that a statement reads, for `access.zig`. The names are those of the catalog.
pub const Reads = struct {
    arena: Allocator,
    /// Without a column, the statement only wants to know how many rows there are.
    tables: std.StringArrayHashMapUnmanaged(Columns) = .empty,
    /// The tables whose rows FOR UPDATE and the like lock.
    locked: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// Those of a user that it calls.
    functions: std.StringArrayHashMapUnmanaged(void) = .empty,

    pub const Columns = std.StringArrayHashMapUnmanaged(void);

    fn noteTable(self: *Reads, table: []const u8) Allocator.Error!*Columns {
        const entry = try self.tables.getOrPutValue(self.arena, table, .empty);
        return entry.value_ptr;
    }

    fn note(self: *Reads, column: *const Column) Allocator.Error!void {
        const origin = column.origin orelse return;
        const columns = try self.noteTable(origin.table);
        try columns.put(self.arena, origin.column, {});
    }
};

pub const Description = struct {
    /// Null if the statement gives no rows.
    columns: ?[]const Column,
    parameters: []const Target,
};

const untyped: Target = .{ .column_type = .untyped };

/// The column that says of a table that it has a row, where no column of its own does.
const row_mark = [_]u8{select_plan.slot_mark} ++ "row";
/// The column that has the whole row, see `Shared.wholes`.
const row_whole = [_]u8{select_plan.slot_mark} ++ "whole";

/// The type without limits. The INTEGER of that is a BIGINT.
fn plain(column_type: ColumnType) Target {
    return .{ .column_type = column_type };
}

const bigint = plain(.integer);
const integer = integerOf(4);

fn cannotBecome(from: Target, to: Target) error{EnumsDiffer} {
    const text = "could not convert type {f} to {f}";
    const names = .{ TypeName{ .target = from }, TypeName{ .target = to } };
    return reason.give(@as(error{EnumsDiffer}, error.EnumsDiffer), "42846", text, names);
}

/// The column that gets a value.
const Filled = struct { name: []const u8 = "", type: Target };

fn wrongColumn(own: Target, column: Filled) error{EnumsDiffer} {
    const text = cast_failure.wrong_column_text;
    const names = .{ column.name, TypeName{ .target = column.type }, TypeName{ .target = own } };
    const err = reason.give(@as(error{EnumsDiffer}, error.EnumsDiffer), "42804", text, names);
    reason.suggest(cast_failure.wrong_column_hint, .{});
    return err;
}

/// The type of the numbers with so many bytes, see `TypeModifier.precision`.
fn integerOf(bytes: u8) Target {
    return .{ .column_type = .integer, .modifier = .{ .precision = bytes } };
}

fn typeOfNumber(number: i64) Target {
    return if (std.math.cast(i32, number) != null) integer else bigint;
}

pub const Error = Allocator.Error || error{
    /// Views read views too deep.
    TooManyViews,
    /// Values that share a place have types that have nothing in common, such as a date and a
    /// number in one COALESCE.
    TypesDiffer,
    /// A value of an enum becomes one of another enum.
    EnumsDiffer,
    /// The operator does not take the types of its sides, such as `tsvector @@ tsvector`.
    NoOperator,
    /// The database has no operator with this sign for the types, see `WrongLabel`.
    MissingOperator,
    /// A text of the statement is no `tsvector` or `tsquery`.
    InvalidSearchText,
    /// A text of the statement is no value of the type that it needs. `reason.give` has said why.
    InvalidValue,
    ValueOutOfRange,
    /// `enum_range(1)` and its like.
    EnumNeeded,
    /// A text of the statement is no value of an enum, see `WrongLabel`.
    InvalidLabel,
    /// A name is one of a column and of a variable, see `Variables.wrong_name`.
    AmbiguousVariable,
    /// A row has no field with a name, see `WrongLabel`.
    NoField,
};

/// Where the types come from.
pub const Source = struct {
    catalog: *Catalog,
    schema: analyzer.SchemaProvider,
    /// Gets what `InvalidLabel` is about.
    wrong_label: *?WrongLabel,
    /// Gets what the time zone of the session does, if somebody wants to know it.
    zone_use: ?*ZoneUse = null,
    /// Gets what the statement reads, if somebody wants to know it.
    uses: ?*Uses = null,
    /// The same, for somebody who looks whether the user may read it.
    reads: ?*Reads = null,
    /// Gets the functions of the operators that an extension has, if somebody wants to know them.
    operators: ?*std.ArrayList([]const u8) = null,
    /// Gets the types of some expressions, if somebody wants to know them.
    sought: ?Sought = null,
};

/// Expressions of a statement, and a type for each. It stays as it is for one that nobody reads.
pub const Sought = struct {
    exprs: []const *const Expr,
    types: []Target,

    fn note(self: Sought, expr: *const Expr, own: Target) void {
        for (self.exprs, self.types) |wanted, *to| if (wanted == expr) {
            to.* = own;
        };
    }
};

/// What an expression has to do with the time zone of the session, and with how the session reads
/// and writes days.
pub const ZoneUse = struct {
    /// The texts of the statement that become a time or a day.
    moments: std.ArrayList(Moment) = .empty,
    /// Whether the same row has another value with other settings.
    changes_value: bool = false,

    pub const Moment = struct { text: []const u8, column_type: ColumnType };
};

pub const WrongLabel = struct { text: []const u8, type_name: []const u8 };

/// The types that a statement has from outside.
pub const Known = struct {
    /// The columns that a query can read beside those of its tables.
    outer: []const Column = &.{},
    /// Those of the parameters, as far as they are known. The others get theirs here.
    parameters: []Target = &.{},
    /// Those that the client has declared. They say which one of several functions a call means.
    declared: []const Target = &.{},
    /// A client gets the name of a `regclass`. A view and a new table keep its number.
    shown: Shown = .all,
};

/// The columns of a result that have the names of the objects, and not their numbers.
pub const Shown = union(enum) {
    all,
    none,
    /// For each column.
    some: []const bool,

    fn has(self: Shown, place: usize) bool {
        return switch (self) {
            .all => true,
            .none => false,
            .some => |own| place < own.len and own[place],
        };
    }
};

/// `arena` owns the result. `parameters` has the types that the client gives, and gets the ones
/// that the statement gives.
pub fn describe(
    arena: *ast.AstArena,
    source: Source,
    stmt: ast.Stmt,
    parameters: []Target,
    shown: Shown,
) Error!Description {
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = parameters,
        .shown = shown,
    };
    const columns = try typing.statement(stmt);
    const is_shown = stmt == .select or stmt == .call;
    if (!is_shown or !hasNamedNumbers(columns)) {
        return .{ .columns = columns, .parameters = parameters };
    }
    const own = try shownColumns(arena.allocator(), columns.?, shown);
    return .{ .columns = own, .parameters = parameters };
}

/// The columns with the types that a client gets for them.
pub fn shownColumns(
    arena: Allocator,
    columns: []const Column,
    shown: Shown,
) Allocator.Error![]const Column {
    const own = try arena.dupe(Column, columns);
    for (own, 0..) |*column, i| {
        if (shown.has(i)) column.type = shownType(column.type);
    }
    return own;
}

/// The type that a client gets for a value.
fn shownType(target: Target) Target {
    if (system_function.textFunction(target) == null) return target;
    if (target.objectType() == .tid) {
        const text: Target =
            .{ .column_type = .text, .modifier = .{ .precision = catalog.TypeModifier.place } };
        return if (target.column_type == .array) arrayOf(text) else text;
    }
    const is_list = target.column_type == .array and !target.isVector();
    return if (is_list) arrayOf(plain(.text)) else plain(.text);
}

/// The type of a variable that gets what `shownType` shows: the text of a `tid` can stand for one.
pub fn keptType(target: Target) Target {
    const is_list = target.column_type == .array;
    const element = if (is_list) target.element() else target;
    if (element.column_type != .text) return target;
    if (element.modifier.precision != catalog.TypeModifier.place) return target;
    const place = hidden_column.Column.ctid.target();
    return if (is_list) arrayOf(place) else place;
}

/// Whether a column has a type such as `regclass`, of which a client gets a text.
fn hasNamedNumbers(columns: ?[]const Column) bool {
    return for (columns orelse return false) |*column| {
        if (system_function.textFunction(column.type) != null) break true;
        const inner = if (column.type.column_type == .array) column.type.element() else column.type;
        if (inner.column_type == .record) break true; // It can have one of them in a field.
    } else false;
}

/// A statement in which values that share a place have the same type: the results of a CASE, the
/// arguments of COALESCE, the rows of VALUES, the elements of an array, and both sides of a UNION.
/// PostgreSQL gives them their type before the statement runs. Without it,
/// `greatest(d, '2024-1-1')` takes a date or a text, and 1 is an integer beside 2.5.
///
/// A text beside the value of an enum becomes a value of it, and one beside a CHAR loses the spaces
/// at its end. That does not wait until the statement runs, because the value does not know its
/// type. So `needs_types` has to tell whether a table of the statement can have such a column.
///
/// `arena` owns what is new.
pub fn shareTypes(
    arena: *ast.AstArena,
    source: Source,
    stmt: ast.Stmt,
    known: Known,
    needs_types: bool,
) Error!ast.Stmt {
    const is_open_call = stmt == .call and stmt.call.overload == .open;
    const has_places = is_open_call or rewrite.any(SharedPlaces{}, ast.Stmt, stmt);
    if (!needs_types and !has_places and !try hasCasts(source)) return stmt;
    var shared: Shared = .{ .arena = arena.allocator() };
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = known.parameters,
        .declared = known.declared,
        .shared = &shared,
        .outer = .{ .columns = known.outer },
        .shown = known.shown,
    };
    const columns = try typing.statement(stmt);
    var typed = try rewrite.map(shared.arena, &shared, ast.Stmt, stmt);
    // The values of the parameters no longer tell their types when the statement runs.
    if (shared.procedure) |name| typed.call.overload = .{ .one = name };
    if (known.shown == .none or typed != .select or !hasNamedNumbers(columns)) return typed;
    return .{ .select = try shared.withNames(&typed.select, columns.?, known.shown) };
}

/// Whether somebody has made a cast, which any expression can need.
fn hasCasts(source: Source) Error!bool {
    return source.catalog.hasEntries(.cast) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
}

/// Whether what reads one of these columns can have to go through `shareTypes` or `shareTypesIn`.
pub fn needTypes(columns: []const Column) bool {
    return for (columns) |*column| {
        if (column.type.column_type == .timestamptz) break true;
        const modifier = &column.type.modifier;
        if (modifier.enumeration != null or modifier.composite != null) break true;
        if (column.type.hasCharacters() or column.type.isCaseless()) break true;
        if (column.type.isCode()) break true;
        if (column.type.rangeKind() != null or column.fields != null) break true;
        if (system_function.textFunction(column.type) != null) break true;
    } else false;
}

/// As `shareTypes`, for an expression that can read `columns`.
pub fn shareTypesIn(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    columns: []const Column,
) Error!*const Expr {
    if (!needTypes(columns) and !rewrite.any(SharedPlaces{}, *const Expr, expr) and
        !rewrite.any(RowNames{ .columns = columns }, *const Expr, expr) and
        !try hasCasts(source)) return expr;
    var shared: Shared = .{ .arena = arena.allocator() };
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = &.{},
        .shared = &shared,
    };
    _ = try typing.typeOf(expr, &.{ .columns = columns });
    return shared.expr(expr);
}

/// As `shareTypesIn`, for a value that a column of the type `target` gets.
pub fn shareTypesFor(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    columns: []const Column,
    target: Target,
) Error!*const Expr {
    const has_names = target.objectType() != null or target.modifier.composite != null or
        target.isText() and rewrite.bare(expr).* != .string_literal;
    if (!has_names) return shareTypesIn(arena, source, expr, columns);
    var shared: Shared = .{ .arena = arena.allocator() };
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = &.{},
        .shared = &shared,
    };
    const own = try typing.typeOf(expr, &.{ .columns = columns });
    try typing.putNames(expr, own, target);
    return shared.expr(expr);
}

/// The variables of a function, which its SQL can name where no column has the name.
pub const Variables = struct {
    arena: Allocator,
    /// The ones of the inner blocks come first.
    items: []const Variable,
    /// The expressions that stand for a variable, with its place in `items`.
    uses: std.AutoHashMapUnmanaged(*const Expr, usize) = .empty,
    /// What a name is that a variable and a column have.
    conflict: Conflict = .refused,
    /// Gets what `AmbiguousVariable` is about.
    wrong_name: []const u8 = "",

    pub const Conflict = enum { refused, variable, column };

    pub const Variable = struct {
        /// What can stand before the name: the label of a block, or a record. Empty if nothing can.
        qualifier: []const u8,
        name: []const u8,
        is_field: bool = false,
        type: Target,
    };

    fn find(self: *const Variables, name: ast.Name) ?usize {
        for (self.items, 0..) |*item, i| {
            if (!std.ascii.eqlIgnoreCase(item.name, name.name)) continue;
            const prefix = name.prefix orelse if (item.is_field) continue else return i;
            if (item.qualifier.len == 0) continue;
            if (std.ascii.eqlIgnoreCase(item.qualifier, prefix)) return i;
        }
        return null;
    }
};

/// Finds out which names in a statement or an expression are those of variables.
pub fn findVariables(
    arena: *ast.AstArena,
    source: Source,
    code: union(enum) { expr: *const Expr, statement: ast.Stmt },
    variables: *Variables,
) Error!void {
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = &.{},
        .variables = variables,
    };
    switch (code) {
        .expr => |expr| _ = try typing.typeOf(expr, &.{}),
        .statement => |stmt| _ = try typing.statement(stmt),
    }
}

/// The columns of a view.
pub fn columnsOfView(
    arena: *ast.AstArena,
    source: Source,
    name: []const u8,
) Error![]const Column {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    return try typing.viewColumns(name) orelse &.{};
}

/// The columns that a query gives to a view or to a new table.
pub fn columnsOfQuery(
    arena: *ast.AstArena,
    source: Source,
    query: *const ast.SelectStmt,
) Error![]const Column {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    return (try typing.statement(.{ .select = query.* })).?;
}

/// The type of an expression that reads a row of a table.
pub fn typeIn(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    table: *const catalog.TableInfo,
) Error!Target {
    const columns = try arena.allocator().alloc(Column, table.columns.len);
    for (columns, table.columns) |*to, *column| {
        to.* = .{ .table = table.name, .name = column.name, .type = .ofColumn(column) };
    }
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = &.{},
    };
    return typing.typeOf(expr, &.{ .columns = columns });
}

/// The type of an expression that can read `columns`.
pub fn typeWith(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    columns: []const Column,
) Error!Target {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    return typing.typeOf(expr, &.{ .columns = columns });
}

/// Looks for the types of the expressions in `source.sought`.
pub fn findTypesIn(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    table: *const catalog.TableInfo,
) Error!void {
    assert(source.sought != null);
    _ = try typeIn(arena, source, expr, table);
}

/// As `findTypesIn`, in a statement.
pub fn findTypesOf(arena: *ast.AstArena, source: Source, stmt: ast.Stmt) Error!void {
    assert(source.sought != null);
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    _ = try typing.statement(stmt);
}

/// Looks through an expression that something with the type `target` gets, for `source.zone_use`.
pub fn noteZones(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    columns: []const Column,
    target: Target,
) Error!void {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    const own = try typing.typeOf(expr, &.{ .columns = columns });
    try typing.noteMoment(expr, target);
    typing.noteMix(&.{ own, target });
}

/// As `noteZones`, for a statement.
pub fn noteZonesOf(arena: *ast.AstArena, source: Source, stmt: ast.Stmt) Error!void {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    _ = try typing.statement(stmt);
}

/// The procedure that a CALL means. Null if there is none with the name.
pub fn procedureOf(
    arena: *ast.AstArena,
    source: Source,
    call: *const ast.CallStmt,
    parameters: []Target,
) Error!?*const StoredFunction {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = parameters };
    const types = try typing.typesOf(call.args, &.{});
    return typing.functionFor(call, &.ofStatement(call), types);
}

/// A statement in which each call in FROM means one function. Only the types of its arguments can
/// tell that, and a name in the statement can be a column of its rows. Returns the statement as it
/// is if something in it is wrong: others say what.
pub fn withTables(
    arena: *ast.AstArena,
    source: Source,
    stmt: ast.Stmt,
    /// The types of the parameters, as far as the client has declared them.
    declared: []const Target,
) Allocator.Error!ast.Stmt {
    if (!rewrite.any(OpenTables{}, ast.Stmt, stmt)) return stmt;
    var shared: Shared = .{ .arena = arena.allocator() };
    var typing: Typing = .{
        .arena = arena,
        .source = source,
        .parameters = &.{},
        .declared = declared,
        .shared = &shared,
    };
    _ = typing.statement(stmt) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return stmt;
    };
    var tables: SettledTables = .{ .arena = shared.arena, .settled = &shared.settled };
    return rewrite.map(shared.arena, &tables, ast.Stmt, stmt);
}

/// Goes through an expression for what `source` notes, such as `operators` and `uses`.
pub fn noteIn(
    arena: *ast.AstArena,
    source: Source,
    expr: *const Expr,
    columns: []const Column,
) Error!void {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    _ = try typing.typeOf(expr, &.{ .columns = columns });
}

/// As `noteIn`, for a statement.
pub fn noteOf(arena: *ast.AstArena, source: Source, stmt: ast.Stmt) Error!void {
    var typing: Typing = .{ .arena = arena, .source = source, .parameters = &.{} };
    _ = try typing.statement(stmt);
}

/// Notes what a query reads, and gives its columns.
pub fn usesOf(
    arena: *ast.AstArena,
    source: Source,
    stmt: ast.Stmt,
    uses: *Uses,
) Error![]const Column {
    var own = source;
    own.uses = uses;
    var typing: Typing = .{ .arena = arena, .source = own, .parameters = &.{} };
    return try typing.statement(stmt) orelse &.{};
}

/// Whether a statement can have the name before that of a column. The parser makes names such as
/// `*VALUES*` for what has none.
pub fn isTableName(name: []const u8) bool {
    return name.len > 0 and std.mem.findScalar(u8, name, '*') == null and !Parser.isUnnamed(name);
}

/// Finds the names of tables that stand for a row, and queries, which can have some.
const RowNames = struct {
    columns: []const Column,

    pub const enters_queries = true;

    pub fn holdsForQuery(_: RowNames, _: *const ast.SelectStmt) bool {
        return true;
    }

    pub fn holds(self: RowNames, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const name = expr.column_ref;
        if (std.mem.eql(u8, name.name, "*")) return name.prefix != null;
        if (name.prefix != null) return false;
        return for (self.columns) |*column| {
            if (std.mem.eql(u8, column.table, name.name)) break true;
        } else false;
    }
};

const CallInFrom = @FieldType(ast.TableRef, "table_function");

/// The calls in FROM that can mean more than one function.
const OpenTables = struct {
    pub const enters_queries = true;

    pub fn holds(_: OpenTables, _: *const Expr) ?bool {
        return null;
    }

    pub fn holdsForTable(_: OpenTables, table: *const ast.TableRef) ?bool {
        if (table.* != .table_function) return null;
        return if (table.table_function.overload == .open) true else null;
    }
};

/// Puts the functions into those calls.
const SettledTables = struct {
    arena: Allocator,
    settled: *const std.AutoHashMapUnmanaged(*const ast.TableRef, CallInFrom),

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    pub fn expr(self: *SettledTables, from: *const Expr) Allocator.Error!*const Expr {
        return rewrite.children(self.arena, self, from);
    }

    pub fn tableRef(
        self: *SettledTables,
        from: *const ast.TableRef,
        mapped: *const ast.TableRef,
    ) Allocator.Error!*const ast.TableRef {
        const call = self.settled.get(from) orelse return mapped;
        const copy = try self.arena.create(ast.TableRef);
        copy.* = mapped.*;
        copy.table_function.overload = call.overload;
        copy.table_function.columns = call.columns;
        return copy;
    }
};

/// Finds the places whose values share a type.
const SharedPlaces = struct {
    pub const enters_queries = true;

    pub fn holds(_: SharedPlaces, expr: *const Expr) ?bool {
        switch (expr.*) {
            .case_expr, .array_constructor, .field => return true,
            .column_ref => |name| if (name.is_field) return true,
            .cast => |conversion| {
                const modifier = &conversion.modifier;
                if (modifier.enumeration != null or modifier.composite != null) return true;
                if (conversion.target_type == .type_char) return true;
                if (conversion.modifier.element == .type_char) return true;
                if (conversion.target_type == .type_code) return true;
                if (conversion.modifier.element == .type_code) return true;
                if (conversion.target_type == .type_object) return true;
                if (conversion.modifier.element == .type_object) return true;
                // See `noteMoment`.
                if (conversion.target_type == .type_timestamptz) return true;
                // See `networkType`.
                if (conversion.target_type == .type_inet) return true;
                if (conversion.target_type == .type_cidr) return true;
                // See `rangeSignType`.
                if (conversion.target_type == .type_range) return true;
                if (conversion.target_type == .type_multirange) return true;
                if (conversion.modifier.element == .type_range) return true;
                if (conversion.modifier.element == .type_multirange) return true;
                // See `readAsText`.
                if (conversion.target_type == .type_citext) return true;
                if (conversion.modifier.element == .type_citext) return true;
                // See `readOnce`.
                if (conversion.target_type == .type_extended) return true;
                if (conversion.modifier.element == .type_extended) return true;
            },
            .binary_op => |binary| switch (binary.op) {
                .concat, .left_shift, .right_shift, .modulo => return true,
                .add, .subtract, .multiply, .divide => return true, // See `noteSize`.
                else => {},
            },
            .unary_op => |unary| {
                if (unary.op == .negate and unary.operand.* != .integer_literal) return true;
            },
            .function_call => |call| {
                if (call.overload == .open or call.is_open_json) return true;
                if (isShared(call.name) or isNullIf(call.name)) return true;
                if (hasSize(call.name)) return true;
                if (enum_functions.has(call.name) or isSum(call.name)) return true;
                if (json_fields.Function.find(call.name) != null) return true;
                if (range_mod.Kind.find(call.name) != null) return true;
                if (std.ascii.eqlIgnoreCase(call.name, "multirange")) return true;
                if (system_function.find(call.name) != null) return true;
                if (set_function.find(call.name)) |own| if (own.types.len > 0) return true;
                if (call.is_operator and trigramFunction(call.name) != null) return true;
                if (extension.isTyped(call.name)) return true;
            },
            .window_function => |call| {
                if (takesDefault(call.name) or isSum(call.name) or call.is_open_json) return true;
            },
            .is_json => return true,
            else => {},
        }
        return null;
    }

    pub fn holdsForTable(_: SharedPlaces, table: *const ast.TableRef) ?bool {
        return OpenTables.holdsForTable(.{}, table);
    }

    pub fn holdsFor(_: SharedPlaces, comptime T: type) bool {
        return T == ast.SetOperation or T == @FieldType(ast.TableRef, "values_table");
    }

    fn isShared(name: []const u8) bool {
        for ([_][]const u8{ "coalesce", "greatest", "least" }) |shared| {
            if (std.ascii.eqlIgnoreCase(name, shared)) return true;
        }
        return false;
    }

    /// The functions whose result can be larger than the type of their arguments.
    fn hasSize(name: []const u8) bool {
        for ([_][]const u8{ "abs", "gcd", "lcm" }) |own| {
            if (std.ascii.eqlIgnoreCase(name, own)) return true;
        }
        return false;
    }

    /// The sum of a BIGINT is a NUMERIC, which divides in another way.
    fn isSum(name: []const u8) bool {
        return std.ascii.eqlIgnoreCase(name, "sum");
    }

    fn isTypeOf(name: []const u8) bool {
        return std.ascii.eqlIgnoreCase(name, "pg_typeof");
    }

    fn isNullIf(name: []const u8) bool {
        return std.ascii.eqlIgnoreCase(name, "nullif");
    }

    /// Whether the third argument is a value for the place of the first one.
    fn takesDefault(name: []const u8) bool {
        return std.ascii.eqlIgnoreCase(name, "lag") or std.ascii.eqlIgnoreCase(name, "lead");
    }
};

/// The values that get another type because of the place that they share.
const Shared = struct {
    arena: Allocator,
    exprs: std.AutoHashMapUnmanaged(*const Expr, ast.TypeName) = .empty,
    /// The function for an operator that depends on the types beside it: a `||` with an array,
    /// where a NULL is an element or an array, a `<<` or `>>` of less than eight bytes, and those
    /// of `pg_trgm`.
    operators: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    sets: std.AutoHashMapUnmanaged(*const ast.SetOperation, []const ?ast.TypeName) = .empty,
    /// The calls of `enum_range` and its like. Their arguments can be NULL and only have a type.
    ranges: std.AutoHashMapUnmanaged(*const Expr, *const Enumeration) = .empty,
    /// The calls of functions of `json_fields.zig`. Their first argument can be NULL too.
    json_rows: std.AutoHashMapUnmanaged(*const Expr, *const Composite) = .empty,
    /// The functions that make a text of the number of an object, or the number of a text.
    names: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The values that change by a cast of a user, with the function in the catalog that does it.
    /// Without one, their text does.
    own_casts: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The queries of INSERT with such values, and the functions for their columns. Null is for a
    /// column that goes in as it is.
    inserted: std.AutoHashMapUnmanaged(*const ast.SelectStmt, []const ?[]const u8) = .empty,
    /// The rows that need the names of the objects in them. See `object_names.zig`.
    row_names: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The texts that are a list of names, with the function for each of them.
    name_lists: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The calls of `pg_typeof`, with the name of the type.
    type_names: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The elements of an `int2vector` and an `oidvector`, which begin at 0.
    subscripts: std.AutoHashMapUnmanaged(*const Expr, void) = .empty,
    /// The operators and functions that give a SMALLINT or an INTEGER.
    sizes: std.AutoHashMapUnmanaged(*const Expr, ast.IntegerSize) = .empty,
    /// Those of a NAME, see `isLetter`.
    letters: std.AutoHashMapUnmanaged(*const Expr, void) = .empty,
    /// What the changes in a part of a value have to know of its type, for each step.
    part_changes: std.AutoHashMapUnmanaged(*const Expr, []const PartKind) = .empty,
    /// The calls that give the places of such elements.
    places: std.AutoHashMapUnmanaged(*const Expr, void) = .empty,
    /// The names of tables that stand for a row, and the row.
    rows: std.AutoHashMapUnmanaged(*const Expr, *const Expr) = .empty,
    /// The texts that are a TIMESTAMPTZ, with the moment in UTC.
    moments: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The calls of functions that `caseless.zig` has for a CITEXT.
    caseless: std.AutoHashMapUnmanaged(*const Expr, void) = .empty,
    /// The calls of `json_constructor.zig` whose result is a JSONB.
    binary_json: std.AutoHashMapUnmanaged(*const Expr, void) = .empty,
    /// The names in the catalog of the functions that calls with more than one choice mean.
    chosen: std.AutoHashMapUnmanaged(*const anyopaque, []const u8) = .empty,
    /// The one of the procedure that a CALL means.
    procedure: ?[]const u8 = null,
    /// Such calls in FROM, with the function and its columns.
    settled: std.AutoHashMapUnmanaged(*const ast.TableRef, CallInFrom) = .empty,
    /// The calls of functions of extensions.
    of_extensions: std.AutoHashMapUnmanaged(*const Expr, *const system_function.Function) = .empty,
    /// The `IN` whose query has a CITEXT in some columns, where a text is compared with it.
    text_lists: std.AutoHashMapUnmanaged(*const Expr, []const bool) = .empty,
    /// The fields for the stars behind rows, by their items in the list of a query.
    row_stars: std.AutoHashMapUnmanaged(*const ast.ResultColumn, []const *const Expr) = .empty,
    /// The tables that need a column to tell whether they have a row, see `row_mark`.
    marked: std.AutoHashMapUnmanaged(*const ast.TableRef, void) = .empty,
    /// The tables with a name for two columns whose rows somebody wants as a whole, with all names.
    /// Such a row comes from the table itself, because no name tells the columns apart.
    wholes: std.AutoHashMapUnmanaged(*const ast.TableRef, []const u8) = .empty,
    /// The functions that `u.full_name` calls, and their arguments.
    row_calls: std.AutoHashMapUnmanaged(*const Expr, RowCall) = .empty,
    /// The fields of such a row, by what stands for it.
    whole_fields: std.AutoHashMapUnmanaged(*const Expr, []const *const Expr) = .empty,
    /// The calls of `unnest` that give the fields of rows.
    unnested: std.AutoHashMapUnmanaged(*const ast.TableRef, []const UnnestColumn) = .empty,

    const RowCall = struct { name: []const u8, row: *const Expr };

    const PartKind = union(enum) {
        elements,
        keys,
        key,
        /// The names of all fields.
        field: []const u8,
    };

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    /// `own` are the types that `exprs` have, and `target` is the one that they get.
    fn add(
        self: *Shared,
        exprs: []const *const Expr,
        own: []const Target,
        target: Target,
    ) error{ OutOfMemory, TypesDiffer, EnumsDiffer }!void {
        for (exprs, own) |value, from| {
            if (!try changes(value, from, target)) continue;
            const type_name = withoutLength(target).toAst() orelse continue;
            try self.exprs.put(self.arena, value, type_name);
        }
    }

    /// `value` is of a type whose text is not that of its number.
    fn addName(self: *Shared, value: *const Expr, target: Target) Allocator.Error!void {
        const name = system_function.textFunction(target) orelse return;
        try self.names.put(self.arena, value, name);
    }

    /// The query with the names of the objects in the place of their numbers. It is a query around
    /// the other one, because its ORDER BY and GROUP BY can go by the numbers.
    fn withNames(
        self: *Shared,
        select: *const ast.SelectStmt,
        columns: []const Column,
        shown_columns: Shown,
    ) Allocator.Error!ast.SelectStmt {
        const around = try self.aroundQuery(select, columns.len);
        const items = try self.arena.alloc(ast.ResultColumn, columns.len);
        for (around.values, items, columns, 0..) |value, *item, *column, place| {
            const shown = if (!shown_columns.has(place))
                value
            else if (system_function.textFunction(column.type)) |function|
                try self.callOf(function, value)
            else if (try object_names.placesOf(self.arena, column)) |places|
                try self.rowWithNames(value, places)
            else
                value;
            item.* = .{ .expr = .{ .value = shown, .alias = column.name } };
        }
        return .{ .columns = items, .from = around.from, .with = select.with };
    }

    const Around = struct { from: *const ast.TableRef, values: []const *const Expr };

    /// A query as a table in the FROM of another one, and the names of its columns there.
    fn aroundQuery(
        self: *Shared,
        select: *const ast.SelectStmt,
        count: usize,
    ) Allocator.Error!Around {
        const alias = "result";
        const inner = try self.arena.create(ast.SelectStmt);
        inner.* = select.*;
        // Only the WITH of the statement itself can change rows.
        inner.with = .{};
        const names = try self.arena.alloc([]const u8, count);
        const values = try self.arena.alloc(*const Expr, count);
        for (names, values, 1..) |*name, *value, place| {
            name.* = try std.fmt.allocPrint(self.arena, "column{d}", .{place});
            const column = try self.arena.create(Expr);
            column.* = .{ .column_ref = .{ .prefix = alias, .name = name.* } };
            value.* = column;
        }
        const from = try self.arena.create(ast.TableRef);
        from.* = .{ .subquery = .{ .select = inner, .alias = alias, .column_names = names } };
        return .{ .from = from, .values = values };
    }

    /// The query of an INSERT with the casts of a user around it, so that they change nothing in
    /// it: its ORDER BY and DISTINCT are for the values that it had.
    pub fn innerQuery(
        self: *Shared,
        from: *const ast.SelectStmt,
        copy: *const ast.SelectStmt,
    ) Shared.Error!*const ast.SelectStmt {
        const functions = self.inserted.get(from) orelse return copy;
        const around = try self.aroundQuery(copy, functions.len);
        const items = try self.arena.alloc(ast.ResultColumn, functions.len);
        for (around.values, items, functions) |value, *item, function| {
            const changed_value = if (function) |name| try self.ownCastOf(value, name) else value;
            item.* = .{ .expr = .{ .value = changed_value } };
        }
        const outer = try self.arena.create(ast.SelectStmt);
        outer.* = .{ .columns = items, .from = around.from, .with = copy.with };
        return outer;
    }

    /// A value behind the cast of a user. Without a function, its text goes on.
    fn ownCastOf(
        self: *Shared,
        value: *const Expr,
        function: []const u8,
    ) Allocator.Error!*const Expr {
        if (function.len > 0) return self.callOfOwn(function, value);
        return self.castTo(value, .{ .data_type = .type_text });
    }

    fn rowWithNames(
        self: *Shared,
        row: *const Expr,
        places: []const u8,
    ) Allocator.Error!*const Expr {
        const literal = try self.arena.create(Expr);
        literal.* = .{ .string_literal = places };
        const result = try self.arena.create(Expr);
        const arguments = try self.arena.dupe(*const Expr, &.{ row, literal });
        result.* = .{ .function_call = .{ .name = "record_names", .args = arguments } };
        return result;
    }

    fn callOf(
        self: *Shared,
        name: []const u8,
        argument: *const Expr,
    ) Allocator.Error!*const Expr {
        const result = try self.arena.create(Expr);
        const arguments = try self.arena.dupe(*const Expr, &.{argument});
        result.* = .{ .function_call = .{ .name = name, .args = arguments } };
        return result;
    }

    /// A text or a parameter beside the value of an enum, a CHAR, a CITEXT or a `tid`.
    fn addText(self: *Shared, value: *const Expr, target: Target) Allocator.Error!void {
        const is_list = target.column_type == .array and rewrite.bare(value).* == .string_literal;
        const names_objects = is_list and target.element().objectType() != .tid;
        if (names_objects) if (system_function.inputFunction(target.element())) |name| {
            return self.name_lists.put(self.arena, value, name);
        };
        const is_place = target.objectType() == .tid;
        if (!is_place) if (system_function.inputFunction(target)) |name| {
            if (rewrite.bare(value).* == .string_literal) {
                try self.names.put(self.arena, value, name);
            }
            return;
        };
        const has_fields = target.column_type == .array and target.modifier.composite != null;
        const has_rules = target.modifier.enumeration != null or target.hasCharacters() or
            has_fields or target.isCode() or
            target.isCaseless() or target.rangeKind() != null or is_place or
            target.extendedKind() != null;
        if (!has_rules) return;
        switch (rewrite.bare(value).*) {
            .string_literal, .bind_parameter => {},
            else => return,
        }
        try self.exprs.put(self.arena, value, withoutLength(target).toAst().?);
    }

    fn addMoment(self: *Shared, literal: *const Expr) Allocator.Error!void {
        const text = cast.momentText(self.arena, literal.string_literal) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return, // The statement fails if a row needs it.
        };
        try self.moments.put(self.arena, literal, text);
    }

    fn changes(
        value: *const Expr,
        from: Target,
        target: Target,
    ) error{ TypesDiffer, EnumsDiffer }!bool {
        if (isTyped(from)) return differs(from, target);
        if (target.column_type == .untyped) return false;
        const has_rules = target.hasCharacters() or target.isCode();
        if (target.column_type == .text and !has_rules) return false;
        return switch (rewrite.bare(value).*) {
            .string_literal => true,
            // A program can bind 2.5 where the others are integers, and means it.
            .bind_parameter => !isNumber(target.column_type),
            else => false,
        };
    }

    /// Whether a value of a type has to change to become one of the other.
    fn differs(from: Target, target: Target) error{ TypesDiffer, EnumsDiffer }!bool {
        if (!isTyped(from) or !isTyped(target)) return false;
        if (from.isOtherOwn(target)) return cannotBecome(from, target);
        if (from.isOtherText(target)) return error.TypesDiffer;
        if (!from.column_type.canShareWith(target.column_type)) return error.TypesDiffer;
        if (from.extendedKind() != target.extendedKind()) return true;
        if (from.column_type == .array) {
            return differs(from.element(), target.element());
        }
        // All of these are texts.
        if (from.column_type == .citext) return target.column_type != .citext;
        if (target.column_type == .text) return target.hasCharacters() and !from.hasCharacters();
        return from.column_type != target.column_type;
    }

    /// What to say of values without a type that all of them can have. `what` is the place that
    /// they share, such as COALESCE, or nothing if it has no name.
    fn refuse(
        err: error{ TypesDiffer, EnumsDiffer },
        what: []const u8,
        own: []const Target,
        target: Target,
    ) error{ TypesDiffer, EnumsDiffer } {
        if (what.len == 0) return err;
        const Refused = error{EnumsDiffer};
        var known = untyped;
        for (own) |each| {
            if (!isTyped(each)) continue;
            defer known = common(known, each);
            if (!isTyped(known)) continue;
            if (system_types.categoryOf(known) == system_types.categoryOf(each)) continue;
            const text = "{s} types {f} and {f} cannot be matched";
            const names = .{ what, TypeName{ .target = known }, TypeName{ .target = each } };
            return reason.give(@as(Refused, error.EnumsDiffer), "42804", text, names);
        }
        for (own) |each| {
            if (differs(each, target)) |_| continue else |_| {}
            const text = "{s} could not convert type {f} to {f}";
            const place = if (std.mem.eql(u8, what, "CASE")) "CASE/WHEN" else what;
            const names = .{ place, TypeName{ .target = each }, TypeName{ .target = target } };
            return reason.give(@as(Refused, error.EnumsDiffer), "42846", text, names);
        }
        return err;
    }

    /// `left` and `right` are the types beside a `||`, and one of them is an array.
    fn addJoin(
        self: *Shared,
        join: *const Expr,
        left: Target,
        right: Target,
    ) error{ OutOfMemory, TypesDiffer }!void {
        // A text or a NULL of the statement is an array beside one. The operator does that.
        if (!isTyped(left) or !isTyped(right)) return;
        const element_left = if (left.column_type == .array) elementOf(left) else left;
        const element_right = if (right.column_type == .array) elementOf(right) else right;
        // In a list of lists, the elements are arrays.
        const has_list = element_left.column_type == .array or element_right.column_type == .array;
        if (!has_list and !element_left.column_type.canShareWith(element_right.column_type)) {
            return error.TypesDiffer;
        }
        const name = if (left.column_type != .array)
            "array_prepend"
        else if (right.column_type != .array)
            "array_append"
        else
            "array_cat";
        try self.operators.put(self.arena, join, name);
    }

    fn addSet(
        self: *Shared,
        operation: *const ast.SetOperation,
        left: []const Column,
        right: []const Column,
        both: []const Column,
    ) error{ OutOfMemory, TypesDiffer, EnumsDiffer }!void {
        if (left.len != right.len) return; // The analyzer refuses it.
        const types = try self.arena.alloc(?ast.TypeName, both.len);
        const what = switch (operation.op) {
            .@"union", .union_all => "UNION",
            .intersect, .intersect_all => "INTERSECT",
            .except, .except_all => "EXCEPT",
        };
        for (types, left, right, both, 0..) |*to, a, b, column, i| {
            const own = [_]Target{ a.type, b.type };
            for (own) |from| _ = differs(from, column.type) catch |err|
                return refuse(err, what, &own, column.type);
            const left_differs = try differs(a.type, column.type) or !isTyped(a.type);
            const right_differs = try differs(b.type, column.type) or !isTyped(b.type);
            // The query on the right can be a set operation of its own.
            const rest = if (operation.right.set_operation) |next| self.sets.get(next) else null;
            const rest_differs = rest != null and i < rest.?.len and rest.?[i] != null;
            const is_same = !left_differs and !right_differs and !rest_differs;
            to.* = if (is_same) null else withoutLength(column.type).toAst();
        }
        try self.sets.put(self.arena, operation, types);
    }

    /// Puts a CAST around the values that change, and a function in the place of some operators.
    pub fn expr(self: *Shared, from: *const Expr) Shared.Error!*const Expr {
        const value = self.rows.get(from) orelse try self.callOfRow(from) orelse
            try self.rowWithStars(from) orelse
            try self.changed(from, try rewrite.children(self.arena, self, from));
        if (self.own_casts.get(from)) |function| return self.ownCastOf(value, function);
        if (self.names.get(from)) |name| return self.callOf(name, value);
        if (self.row_names.get(from)) |places| return self.rowWithNames(value, places);
        if (self.name_lists.get(from)) |name| {
            const texts: ast.TypeName = .{
                .data_type = .type_array,
                .modifier = .{ .element = .type_text },
            };
            return self.callOf(name, try self.castTo(value, texts));
        }
        const target = self.exprs.get(from) orelse return value;
        return self.castTo(value, target);
    }

    fn callOfRow(self: *Shared, from: *const Expr) Shared.Error!?*const Expr {
        const known = self.row_calls.get(from) orelse return null;
        return try self.callOfOwn(known.name, try self.expr(known.row));
    }

    /// A call of a function of a user, by its name in the catalog.
    fn callOfOwn(
        self: *Shared,
        full: []const u8,
        argument: *const Expr,
    ) Allocator.Error!*const Expr {
        const name = overload.nameOf(full);
        const call = try self.callOf(name, argument);
        if (name.len == full.len) return call;
        const own = try self.arena.create(Expr);
        own.* = call.*;
        own.function_call.overload = .{ .one = full };
        return own;
    }

    /// The expression itself with what its own types make of it.
    fn changed(
        self: *Shared,
        from: *const Expr,
        copy: *const Expr,
    ) Allocator.Error!*const Expr {
        if (self.operators.get(from)) |name| {
            const call = try self.arena.create(Expr);
            const arguments = if (copy.* == .function_call)
                copy.function_call.args
            else
                try self.arena.dupe(*const Expr, &.{ copy.binary_op.left, copy.binary_op.right });
            call.* = .{ .function_call = .{
                .name = name,
                .args = arguments,
                .is_operator = true,
                .of_extension = extension.functionNamed(name),
            } };
            return call;
        }
        if (self.moments.get(from)) |text| {
            const literal = try self.arena.create(Expr);
            literal.* = .{ .string_literal = text };
            return self.castTo(literal, .{ .data_type = .type_timestamptz });
        }
        if (self.type_names.get(from)) |name| {
            const literal = try self.arena.create(Expr);
            literal.* = .{ .string_literal = name };
            const both = [_]*const Expr{ literal, copy.function_call.args[0] };
            const call = try self.arena.create(Expr);
            call.* = copy.*;
            call.function_call.args = try self.arena.dupe(*const Expr, &both);
            call.function_call.written = call.function_call.name; // It is not what is written.
            return call;
        }
        if (self.subscripts.contains(from)) return self.fromOne(copy);
        if (self.letters.contains(from)) return self.letterOf(copy);
        if (self.sizes.get(from)) |size| {
            const own = try self.arena.create(Expr);
            own.* = copy.*;
            switch (own.*) {
                .unary_op => |*unary| unary.size = size,
                .binary_op => |*binary| binary.size = size,
                .function_call => |*call| call.size = size,
                else => unreachable, // SAFETY: `noteSize` is for these.
            }
            return own;
        }
        if (self.part_changes.get(from)) |kinds| {
            const steps = try self.arena.dupe(ast.PartStep, copy.part_change.steps);
            for (steps, kinds) |*step, kind| switch (kind) {
                .elements => {},
                .keys => {
                    const places = step.elements;
                    step.* = .{ .keys = places };
                },
                .key => {
                    const places = step.elements;
                    step.* = .{ .key = places };
                },
                .field => |names| step.field.names = names,
            };
            const change = try self.arena.create(Expr);
            change.* = copy.*;
            change.part_change.steps = steps;
            return change;
        }
        if (self.places.contains(from)) return self.moved(.subtract, copy);
        if (self.ranges.get(from)) |enumeration| return self.withLabels(copy, enumeration);
        if (self.json_rows.get(from)) |composite| {
            const call = try self.arena.create(Expr);
            call.* = copy.*;
            call.function_call.row_type = composite;
            return call;
        }
        if (self.caseless.contains(from)) return caseless.standFor(self.arena, copy);
        if (self.binary_json.contains(from)) return json_constructor.withBinary(self.arena, copy);
        if (self.chosen.get(from)) |name| {
            const call = try self.arena.create(Expr);
            call.* = copy.*;
            switch (call.*) {
                inline .function_call, .window_function => |*own| own.overload = .{ .one = name },
                else => unreachable, // SAFETY: `functionFor` is for calls.
            }
            return call;
        }
        if (self.of_extensions.get(from)) |function| {
            const call = try self.arena.create(Expr);
            call.* = copy.*;
            call.function_call.of_extension = function;
            return call;
        }
        if (self.text_lists.get(from)) |columns| return self.withTextList(copy, columns);
        return try self.readOnce(copy) orelse copy;
    }

    /// `x IN (SELECT ...)` with some columns of the query as texts.
    fn withTextList(
        self: *Shared,
        in: *const Expr,
        columns: []const bool,
    ) Allocator.Error!*const Expr {
        const alias = "result";
        const names = try self.arena.alloc([]const u8, columns.len);
        const items = try self.arena.alloc(ast.ResultColumn, columns.len);
        for (names, items, columns, 1..) |*name, *item, is_text, place| {
            name.* = try std.fmt.allocPrint(self.arena, "column{d}", .{place});
            const value = try self.arena.create(Expr);
            value.* = .{ .column_ref = .{ .prefix = alias, .name = name.* } };
            const text: ast.TypeName = .{ .data_type = .type_text };
            const own = if (is_text) try self.castTo(value, text) else value;
            item.* = .{ .expr = .{ .value = own } };
        }
        const inner = in.in_list.list[0].subquery;
        const from = try self.arena.create(ast.TableRef);
        from.* = .{ .subquery = .{ .select = inner, .alias = alias, .column_names = names } };
        const query = try self.arena.create(ast.SelectStmt);
        query.* = .{ .columns = items, .from = from };
        const list = try self.arena.create(Expr);
        list.* = .{ .subquery = query };
        const result = try self.arena.create(Expr);
        result.* = in.*;
        result.in_list.list = try self.arena.dupe(*const Expr, &.{list});
        return result;
    }

    fn castTo(
        self: *Shared,
        value: *const Expr,
        target: ast.TypeName,
    ) Allocator.Error!*const Expr {
        if (value.* == .string_literal) {
            const wanted: Target = .fromAst(target.data_type, target.modifier);
            if (system_function.inputFunction(wanted)) |name| return self.callOf(name, value);
        }
        const conversion = try self.arena.create(Expr);
        conversion.* = .{ .cast = .{
            .expr = value,
            .target_type = target.data_type,
            .modifier = target.modifier,
        } };
        return try self.readOnce(conversion) orelse conversion;
    }

    /// The value of a CAST that makes a vector or its like of a text of the statement. Null for any
    /// other expression. A text of a thousand numbers takes longer to read than to compare.
    fn readOnce(self: *Shared, conversion: *const Expr) Allocator.Error!?*const Expr {
        if (conversion.* != .cast or conversion.cast.target_type != .type_extended) return null;
        const literal = rewrite.bare(conversion.cast.expr);
        const target: Target = .fromAst(.type_extended, conversion.cast.modifier);
        const kind = target.extendedKind() orelse return null;
        if (target.modifier.domain != null) return null;
        const value: Value = switch (literal.*) {
            .string_literal => |text| .{ .text = text },
            .extended_literal => |bytes| .{ .extended = bytes }, // One that a client has sent.
            else => return null,
        };
        const length = target.modifier.length;
        const bytes = extended.convert(self.arena, value, kind, length, true) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null; // A row says it.
        const result = try self.arena.create(Expr);
        result.* = .{ .extended_literal = bytes };
        return result;
    }

    /// The subscript for an array whose first element has the number 1.
    fn fromOne(self: *Shared, subscript: *const Expr) Allocator.Error!*const Expr {
        const result = try self.arena.create(Expr);
        const written = subscript.array_subscript;
        const places = try self.arena.dupe(ast.ArrayPlace, written.places);
        for (places) |*place| {
            if (place.first) |first| place.first = try self.moved(.add, first);
            if (place.last) |last| place.last = try self.moved(.add, last);
        }
        result.* = .{ .array_subscript = .{ .array = written.array, .places = places } };
        return result;
    }

    fn letterOf(self: *Shared, subscript: *const Expr) Allocator.Error!*const Expr {
        const written = subscript.array_subscript;
        const one = try self.arena.create(Expr);
        one.* = .{ .integer_literal = 1 };
        const place = try self.moved(.add, written.places[0].last.?);
        const result = try self.arena.create(Expr);
        const arguments = try self.arena.dupe(*const Expr, &.{ written.array, place, one });
        result.* = .{ .function_call = .{ .name = "substr", .args = arguments } };
        return result;
    }

    fn moved(self: *Shared, op: ast.BinaryOp, place: *const Expr) Allocator.Error!*const Expr {
        const one = try self.arena.create(Expr);
        one.* = .{ .integer_literal = 1 };
        const result = try self.arena.create(Expr);
        result.* = .{ .binary_op = .{ .op = op, .left = place, .right = one } };
        return result;
    }

    /// The call with all values of the enum as one more argument in front.
    fn withLabels(
        self: *Shared,
        call: *const Expr,
        enumeration: *const Enumeration,
    ) Allocator.Error!*const Expr {
        const values = try self.arena.alloc(*const Expr, enumeration.labels.len);
        const target: ast.TypeName = .{
            .data_type = .type_enum,
            .modifier = .{ .enumeration = enumeration },
        };
        for (values, enumeration.labels) |*value, label| {
            const text = try self.arena.create(Expr);
            text.* = .{ .string_literal = label.text };
            value.* = try self.castTo(text, target);
        }
        const all = try self.arena.create(Expr);
        all.* = .{ .array_constructor = values };
        const result = try self.arena.create(Expr);
        result.* = call.*;
        result.function_call.name = enum_functions.get(call.function_call.name).?;
        result.function_call.args = try std.mem.concat(self.arena, *const Expr, &.{
            &.{all},
            call.function_call.args,
        });
        return result;
    }

    /// `(SELECT q.*, true AS mark FROM ... AS q) AS q` in the place of a table that needs the mark.
    pub fn tableRef(
        self: *Shared,
        from: *const ast.TableRef,
        mapped: *const ast.TableRef,
    ) Shared.Error!*const ast.TableRef {
        const known = self.unnested.get(from);
        var copy = if (known) |columns| try self.withFields(mapped, columns) else mapped;
        if (self.settled.contains(from)) {
            var tables: SettledTables = .{ .arena = self.arena, .settled = &self.settled };
            copy = try tables.tableRef(from, copy);
        }
        const whole = self.wholes.get(from);
        if (whole == null and !self.marked.contains(from)) return copy;
        const alias = switch (from.*) {
            .table_name => |table| table.alias orelse table.name,
            .table_function => |function| function.alias orelse function.name,
            inline .subquery, .values_table => |query| query.alias,
            .joined => return copy,
        };
        const own = try self.arena.create(Expr);
        own.* = if (whole) |names|
            .{ .record = .{ .names = names, .values = try self.valuesByPlace(names) } }
        else
            .{ .boolean_literal = true };
        const items = [_]ast.ResultColumn{
            .{ .table_all_columns = alias },
            .{ .expr = .{ .value = own, .alias = if (whole == null) row_mark else row_whole } },
        };
        const select = try self.arena.create(ast.SelectStmt);
        select.* = .{ .columns = try self.arena.dupe(ast.ResultColumn, &items), .from = copy };
        const marked = try self.arena.create(ast.TableRef);
        marked.* = .{ .subquery = .{
            .select = select,
            .alias = alias,
            .is_lateral = switch (from.*) {
                inline .subquery, .values_table => |query| query.is_lateral,
                .table_function => true,
                else => false,
            },
        } };
        return marked;
    }

    /// What stands for the whole row of a table with a name for two columns. An outer join gives
    /// NULL where there is none.
    fn wholeRow(
        self: *Shared,
        table: []const u8,
        source: *const ast.TableRef,
        names: []const u8,
    ) Allocator.Error!*const Expr {
        try self.wholes.put(self.arena, source, names);
        const row = try self.arena.create(Expr);
        row.* = .{ .column_ref = .{ .prefix = table, .name = row_whole } };
        const fields = try self.arena.alloc(*const Expr, record_mod.countOf(names));
        for (fields, 0..) |*to, place| {
            const field = try self.arena.create(Expr);
            const name = try select_plan.placeName(self.arena, place);
            field.* = .{ .field = .{ .row = row, .name = name.name } };
            to.* = field;
        }
        try self.whole_fields.put(self.arena, row, fields);
        return row;
    }

    /// The columns of a row by their places, as many as there are names.
    fn valuesByPlace(self: *Shared, names: []const u8) Allocator.Error![]const *const Expr {
        const values = try self.arena.alloc(*const Expr, record_mod.countOf(names));
        for (values, 0..) |*value, place| {
            const column = try self.arena.create(Expr);
            column.* = .{ .column_ref = try select_plan.placeName(self.arena, place) };
            value.* = column;
        }
        return values;
    }

    /// `(SELECT (q.c1).city AS city, ... FROM unnest(...) AS q (c1, ...)) AS q`
    fn withFields(
        self: *Shared,
        ref: *const ast.TableRef,
        columns: []const UnnestColumn,
    ) Shared.Error!*const ast.TableRef {
        const arena = self.arena;
        var call = ref.table_function;
        const alias = call.alias orelse call.name;
        const count = call.args.len + @intFromBool(call.with_ordinality);
        const names = try arena.alloc([]const u8, count);
        const values = try arena.alloc(*const Expr, count);
        for (names, values, 1..) |*name, *to, place| {
            name.* = try std.fmt.allocPrint(arena, "column{d}", .{place});
            const value = try arena.create(Expr);
            value.* = .{ .column_ref = .{ .prefix = alias, .name = name.* } };
            to.* = value;
        }
        const has_number = call.with_ordinality;
        const items = try arena.alloc(ast.ResultColumn, columns.len + @intFromBool(has_number));
        for (items[0..columns.len], columns) |*item, *column| {
            const value = values[column.argument];
            const field = try arena.create(Expr);
            if (column.field) |name| field.* = .{ .field = .{ .row = value, .name = name } };
            const own = if (column.field == null) value else field;
            item.* = .{ .expr = .{ .value = own, .alias = column.name } };
        }
        const given = call.column_names;
        if (has_number) items[columns.len] = .{ .expr = .{
            .value = values[count - 1],
            .alias = if (given.len > columns.len) given[columns.len] else "ordinality",
        } };
        call.alias = alias;
        call.column_names = names;
        const inner = try arena.create(ast.TableRef);
        inner.* = .{ .table_function = call };
        const select = try arena.create(ast.SelectStmt);
        select.* = .{ .columns = items, .from = inner };
        const result = try arena.create(ast.TableRef);
        result.* = .{ .subquery = .{ .select = select, .alias = alias, .is_lateral = true } };
        return result;
    }

    /// The elements of a row, where `u.*` stands for each of its columns.
    pub fn rowOfValues(
        self: *Shared,
        values: []const *const Expr,
    ) Shared.Error!?[]const *const Expr {
        const has_star = for (values) |value| {
            if (self.starOf(value) != null) break true;
        } else false;
        if (!has_star) return null;
        var list: std.ArrayList(*const Expr) = .empty;
        for (values) |value| {
            if (self.starOf(value)) |fields| {
                try list.appendSlice(self.arena, fields);
            } else try list.append(self.arena, try self.expr(value));
        }
        return list.items;
    }

    /// `ROW(u.*, 1)`
    fn rowWithStars(self: *Shared, from: *const Expr) Shared.Error!?*const Expr {
        if (from.* != .row_constructor) return null;
        const values = try self.rowOfValues(from.row_constructor) orelse return null;
        const row = try self.arena.create(Expr);
        row.* = .{ .row_constructor = values };
        return row;
    }

    fn starOf(self: *const Shared, value: *const Expr) ?[]const *const Expr {
        if (value.* != .column_ref or !std.mem.eql(u8, value.column_ref.name, "*")) return null;
        const row = self.rows.get(value) orelse return null;
        return switch (row.*) {
            .record => |record| record.values,
            .case_expr => |choice| choice.else_expr.?.record.values,
            else => self.whole_fields.get(row).?,
        };
    }

    /// The list with the fields of a row in the place of `(home).*`.
    pub fn resultColumns(
        self: *Shared,
        items: []const ast.ResultColumn,
    ) Shared.Error!?[]const ast.ResultColumn {
        if (self.row_stars.count() == 0) return null;
        var list: std.ArrayList(ast.ResultColumn) = .empty;
        for (items) |*item| {
            if (self.row_stars.get(item)) |fields| {
                for (fields) |field| try list.append(self.arena, .{ .expr = .{
                    .value = try self.expr(field),
                    .alias = ast.outputName(field),
                } });
            } else try list.append(
                self.arena,
                try rewrite.map(self.arena, self, ast.ResultColumn, item.*),
            );
        }
        return list.items;
    }

    /// A result has the name of what the statement says, and not of the functions in its place.
    pub fn resultColumn(
        self: *Shared,
        from: ast.ResultColumn,
        copy: ast.ResultColumn,
    ) ast.ResultColumn {
        _ = self;
        if (from != .expr or from.expr.alias != null) return copy;
        const name = ast.outputName(from.expr.value);
        if (std.mem.eql(u8, name, ast.outputName(copy.expr.value))) return copy;
        return .{ .expr = .{ .value = copy.expr.value, .alias = name } };
    }

    pub fn setOperation(
        self: *Shared,
        from: *const ast.SetOperation,
        copy: *ast.SetOperation,
    ) Shared.Error!void {
        copy.types = self.sets.get(from) orelse &.{};
    }
};

/// The columns that the expressions of a query can name.
const Scope = struct {
    columns: []const Column = &.{},
    outer: ?*const Scope = null,

    fn find(self: *const Scope, name: ast.Name) Target {
        return self.lookUp(name) orelse untyped;
    }

    /// The columns of the innermost query that has the table, or none.
    fn columnsOf(self: *const Scope, table: []const u8) []const Column {
        var scope: ?*const Scope = self;
        while (scope) |inner| : (scope = inner.outer) {
            for (inner.columns) |*column| {
                if (std.mem.eql(u8, column.table, table)) return inner.columns;
            }
        }
        return &.{};
    }

    fn lookUp(self: *const Scope, name: ast.Name) ?Target {
        return if (self.columnNamed(name)) |found| found.type else null;
    }

    /// Whether a name can mean a column of more than one table.
    fn hasMoreThan(self: *const Scope, table: []const u8) bool {
        var scope: ?*const Scope = self;
        while (scope) |inner| : (scope = inner.outer) {
            for (inner.columns) |*own| if (!std.mem.eql(u8, own.table, table)) return true;
        }
        return false;
    }

    fn columnNamed(self: *const Scope, name: ast.Name) ?*const Column {
        var scope: ?*const Scope = self;
        while (scope) |inner| : (scope = inner.outer) {
            for (inner.columns) |*own| {
                if (name.prefix == null and own.is_shared) continue;
                const table = name.prefix orelse own.table;
                if (!std.mem.eql(u8, table, own.table)) continue;
                if (std.ascii.eqlIgnoreCase(name.name, own.name)) return own;
            }
            if (inner.hiddenNamed(name)) |found| return found;
        }
        return null;
    }

    fn hiddenNamed(self: *const Scope, name: ast.Name) ?*const Column {
        const hidden = hidden_column.Column.named(name.name) orelse return null;
        for (self.columns) |*own| {
            const table = name.prefix orelse own.table;
            if (!own.has_hidden or !std.mem.eql(u8, table, own.table)) continue;
            return &hidden_columns[@backingInt(hidden)];
        }
        return null;
    }

    const hidden_columns: [hidden_column.count]Column = columns: {
        var columns: [hidden_column.count]Column = undefined;
        for (&columns, std.enums.values(hidden_column.Column)) |*to, column| {
            to.* = .{ .name = @tagName(column), .type = column.target() };
        }
        break :columns columns;
    };
};

const Typing = struct {
    arena: *ast.AstArena,
    source: Source,
    parameters: []Target,
    /// See `Known`.
    declared: []const Target = &.{},
    /// The WITH queries that can be read, the inner ones last.
    ctes: std.ArrayList(Cte) = .empty,
    /// The windows of the query that have names.
    windows: []const ast.WindowDef = &.{},
    view_depth: u8 = 0,
    /// Gets the values that need another type. Null if only the types are asked for.
    shared: ?*Shared = null,
    /// What the statement can read beside its tables.
    outer: Scope = .{},
    /// The names that the statement can use besides. Null if it is not one of a function.
    variables: ?*Variables = null,
    /// The types of the values of each `ROW(...)` that has got its type.
    row_types: std.AutoHashMapUnmanaged(*const Expr, []const Target) = .empty,
    /// The columns of a new row that get only parts of their values, by the NULL that they are so
    /// far.
    new_values: std.AutoHashMapUnmanaged(*const Expr, Target) = .empty,
    new_names: std.AutoHashMapUnmanaged(*const Expr, []const u8) = .empty,
    /// The type of the last row that something has asked for a field of, if it has a name.
    composite_name: ?[]const u8 = null,
    /// For the statement itself, and not for the queries inside it. See `Known`.
    shown: Shown = .none,

    const Cte = struct { name: []const u8, columns: []const Column };

    fn statement(self: *Typing, stmt: ast.Stmt) Error!?[]const Column {
        const cte_count = self.ctes.items.len;
        defer self.ctes.shrinkRetainingCapacity(cte_count);
        const shown = self.shown;
        self.shown = .none;
        switch (stmt) {
            .select => {}, // `query` does it.
            inline .insert, .update, .delete, .merge => |*change| {
                try self.addWith(&change.with, &self.outer);
            },
            else => {},
        }
        switch (stmt) {
            .select => |select| return try self.query(&select, &self.outer),
            .insert => |insert| return self.insertRows(&insert, shown),
            .update => |update| {
                const scope: Scope = .{
                    .columns = try self.changedColumns(update.table, update.alias, update.from),
                };
                try self.assign(update.assignments, &scope);
                if (update.where) |where| try self.condition(where, &scope, "WHERE");
                return self.returning(update.returning, &scope, shown);
            },
            .delete => |delete| {
                const scope: Scope = .{
                    .columns = try self.changedColumns(delete.table, delete.alias, delete.using),
                };
                if (delete.where) |where| try self.condition(where, &scope, "WHERE");
                return self.returning(delete.returning, &scope, shown);
            },
            .merge => |merge| {
                const both = try self.mergeRows(&merge);
                return self.returning(merge.returning, &both, shown);
            },
            .call => |*call| return self.outputsOf(call),
            .create_table, .declare_cursor => {
                if (stmt.ownQuery()) |select| _ = try self.query(select, &self.outer);
                return null;
            },
            .explain => |explain| {
                _ = try self.statement(explain.stmt.*);
                const columns = try self.arena.allocator().dupe(Column, &.{.{
                    .name = explain_statement.column_name,
                    .type = .{
                        .column_type = if (explain.options.format == .json) .json else .text,
                    },
                }});
                return columns;
            },
            .show => |show| {
                const name = show.parameter orelse
                    return try self.textColumns(&settings_mod.columns);
                // If there is no such setting, the statement says so when it runs.
                const definition = settings_mod.find(name) orelse
                    return try self.textColumns(&.{name});
                return try self.textColumns(&.{definition.name});
            },
            else => return null,
        }
    }

    /// The columns that a procedure gives, or null if it gives none.
    fn outputsOf(self: *Typing, call: *const ast.CallStmt) Error!?[]const Column {
        const types = try self.typesOf(call.args, &self.outer);
        const own = self.source.catalog;
        const procedure = try self.functionFor(call, &.ofStatement(call), types) orelse return null;
        if (self.shared) |shared| if (call.overload == .open) {
            shared.procedure = procedure.name;
        };
        const parameters = procedure.arguments();
        const count = @min(call.args.len, parameters.len);
        for (call.args[0..count], parameters[0..count]) |arg, *parameter| {
            self.giveParameter(arg, parameter.type);
        }
        const arena = self.arena.allocator();
        return function_rows.columnsOf(own, arena, procedure) catch |err|
            if (err == error.OutOfMemory) error.OutOfMemory else null;
    }

    fn textColumns(self: *Typing, names: []const []const u8) Error![]const Column {
        const columns = try self.arena.allocator().alloc(Column, names.len);
        for (columns, names) |*column, name| column.* = .{ .name = name, .type = plain(.text) };
        return columns;
    }

    fn insertRows(
        self: *Typing,
        insert: *const ast.InsertStmt,
        shown: Shown,
    ) Error!?[]const Column {
        const columns = try self.targetColumns(insert.table, insert.alias);
        const scope: Scope = .{ .columns = columns };
        for (insert.values) |row| for (row, 0..) |value, i| {
            try self.noteInserted(columns, insert.columns, i, value);
            const own = try self.typeOf(value, &.{});
            try self.put(value, own, insertedColumn(columns, insert.columns, i));
        };
        if (insert.query) |stmt| {
            for (stmt.columns, 0..) |item, i| {
                if (item != .expr) continue;
                try self.noteInserted(columns, insert.columns, i, item.expr.value);
            }
            const given = try self.query(stmt, &self.outer);
            const functions = try self.arena.allocator().alloc(?[]const u8, given.len);
            for (given, functions, 0..) |*column, *function, i| {
                const target = insertedColumn(columns, insert.columns, i);
                function.* = null;
                if (try self.ownCast(column.type, target.type, .assignment)) |found| {
                    function.* = try self.noteCast(column.type, found);
                    continue;
                }
                if (column.type.isOtherOwn(target.type)) return wrongColumn(column.type, target);
            }
            for (functions) |function| if (function != null) {
                const shared = self.shared orelse break;
                try shared.inserted.put(shared.arena, stmt, functions);
                break;
            };
            for (stmt.columns, 0..) |item, i| {
                if (item != .expr) break; // The place of those behind a star is not known here.
                const target = insertedColumn(columns, insert.columns, i);
                try self.put(item.expr.value, untyped, target);
                // The queries of a UNION have one type for a column, whatever becomes of it.
                if (stmt.set_operation != null or i >= given.len) continue;
                try self.putName(item.expr.value, given[i].type, target.type);
            }
        }
        if (insert.on_conflict) |clause| {
            const arena = self.arena.allocator();
            // The user has the values of the new row already.
            const excluded = try self.withoutOrigin(
                try self.targetColumns(insert.table, "excluded"),
            );
            const both: Scope = .{
                .columns = try std.mem.concat(arena, Column, &.{ columns, excluded }),
            };
            try self.assign(clause.assignments, &both);
            if (clause.where) |where| try self.condition(where, &both, "WHERE");
        }
        return self.returning(insert.returning, &scope, shown);
    }

    /// What an UPDATE or a DELETE can read: its table, and then the ones beside it, which do not
    /// see that table.
    fn changedColumns(
        self: *Typing,
        table: []const u8,
        alias: ?[]const u8,
        beside: ?ast.JoinedTables,
    ) Error![]const Column {
        const own = try self.targetColumns(table, alias);
        const others = try self.joinedColumns(beside orelse return own, &.{}, &.{});
        return std.mem.concat(self.arena.allocator(), Column, &.{ own, others });
    }

    fn noteInserted(
        self: *Typing,
        columns: []const Column,
        names: ?[]const []const u8,
        i: usize,
        value: *const Expr,
    ) Error!void {
        // Only a statement that names its columns can have a part of one.
        const own_names = names orelse return;
        if (i >= own_names.len) return;
        try self.noteNewValue(value, own_names[i], insertedColumn(columns, names, i).type);
    }

    /// The type of the column that gets the value in place `i` of a new row.
    fn insertedColumn(columns: []const Column, names: ?[]const []const u8, i: usize) Filled {
        const own_names = names orelse {
            if (i >= columns.len) return .{ .type = untyped };
            return .{ .name = columns[i].name, .type = columns[i].type };
        };
        if (i >= own_names.len) return .{ .type = untyped };
        const scope: Scope = .{ .columns = columns };
        return .{ .name = own_names[i], .type = scope.find(.{ .name = own_names[i] }) };
    }

    /// Those of a table that the statement changes. It reads only the ones that it names.
    fn targetColumns(
        self: *Typing,
        name: []const u8,
        alias: ?[]const u8,
    ) Error![]const Column {
        const reads = self.source.reads orelse return self.tableColumns(name, alias);
        const is_read = reads.tables.contains(name);
        const columns = try self.tableColumns(name, alias);
        if (!is_read) _ = reads.tables.orderedRemove(name);
        return columns;
    }

    fn withoutOrigin(self: *Typing, columns: []const Column) Error![]const Column {
        if (self.source.reads == null) return columns;
        const own = try self.arena.allocator().dupe(Column, columns);
        for (own) |*column| column.origin = null;
        return own;
    }

    /// Returns the columns of both sides, in the order that `*` has in RETURNING.
    fn mergeRows(self: *Typing, merge: *const ast.MergeStmt) Error!Scope {
        const target = try self.targetColumns(merge.target, merge.target_alias);
        const source = try self.fromColumns(merge.source, &.{}, &.{});
        const both: Scope = .{
            .columns = try std.mem.concat(self.arena.allocator(), Column, &.{ source, target }),
        };
        try self.condition(merge.on, &both, "JOIN/ON");
        for (merge.when_clauses) |clause| {
            // A clause for rows without a partner sees one of the tables alone.
            const visible: Scope = switch (clause.condition) {
                .matched => both,
                .not_matched => .{ .columns = source },
                .not_matched_source => .{ .columns = target },
            };
            if (clause.extra_cond) |extra| try self.condition(extra, &visible, "WHEN");
            switch (clause.action) {
                .delete, .nothing => {},
                .update => |update| try self.assignIn(update.assignments, target, &visible),
                .insert => |insert| for (insert.values, 0..) |value, i| {
                    try self.noteInserted(target, insert.columns, i, value);
                    const own = try self.typeOf(value, &visible);
                    try self.put(value, own, insertedColumn(target, insert.columns, i));
                },
            }
        }
        return both;
    }

    /// The columns of the target are the first ones of `scope`.
    fn assign(self: *Typing, assignments: []const ast.Assignment, scope: *const Scope) Error!void {
        return self.assignIn(assignments, scope.columns, scope);
    }

    fn assignIn(
        self: *Typing,
        assignments: []const ast.Assignment,
        target: []const Column,
        scope: *const Scope,
    ) Error!void {
        const own_scope: Scope = .{ .columns = target };
        for (assignments) |assignment| {
            const own = try self.typeOf(assignment.value, scope);
            const column = own_scope.find(.{ .name = assignment.column });
            try self.checkText(assignment.value, column);
            try self.put(assignment.value, own, .{ .name = assignment.column, .type = column });
        }
    }

    fn returning(
        self: *Typing,
        clause: ?[]const ast.ResultColumn,
        scope: *const Scope,
        shown: Shown,
    ) Error!?[]const Column {
        const items = clause orelse return null;
        const columns = try self.outputs(items, scope);
        if (shown == .none or !hasNamedNumbers(columns)) return columns;
        // There is no query around the statement, so the values themselves change to texts.
        var place: usize = 0;
        for (items) |*item| place += try self.showItem(item, columns, place, scope, shown);
        return try shownColumns(self.arena.allocator(), columns, shown);
    }

    /// Gives an item of RETURNING the names of the objects. Returns how many columns it has.
    fn showItem(
        self: *Typing,
        item: *const ast.ResultColumn,
        /// Those of all items. The ones of this item begin at `place`.
        columns: []const Column,
        place: usize,
        scope: *const Scope,
        shown: Shown,
    ) Error!usize {
        if (item.* == .expr) {
            if (shown.has(place)) {
                try self.showNames(item.expr.value, columns[place].type, scope);
            }
            return 1;
        }
        const arena = self.arena.allocator();
        var values: std.ArrayList(*const Expr) = .empty;
        if (try self.starRow(item.*, scope)) |row| {
            const fields = try self.fieldsOfRow(row, "*", scope) orelse &[_]Column{};
            for (fields) |*field| {
                const own: Expr = .{ .field = .{ .row = row, .name = field.name } };
                try values.append(arena, try self.arena.create(Expr, own));
            }
        } else for (scope.columns) |*column| {
            const is_meant = switch (item.*) {
                .all_columns => !column.is_shared,
                .table_all_columns => |table| std.mem.eql(u8, table, column.table),
                .expr => unreachable, // SAFETY: it has returned.
            };
            if (!is_meant) continue;
            const prefix = if (column.table.len > 0) column.table else null;
            const name: ast.Name = .{ .prefix = prefix, .name = column.name };
            try values.append(arena, try self.arena.create(Expr, .{ .column_ref = name }));
        }
        const count = values.items.len;
        const shared = self.shared orelse return count;
        const own = columns[place..][0..count];
        if (!hasNamedNumbers(own)) return count;
        for (values.items, own, place..) |value, *column, i| {
            _ = try self.typeOf(value, scope); // For the parts of a row.
            if (shown.has(i)) try self.showNames(value, column.type, scope);
        }
        try shared.row_stars.put(shared.arena, item, values.items);
        return count;
    }

    // ── Queries ──

    fn noteLocked(
        reads: *Reads,
        clauses: []const ast.LockingClause,
        columns: []const Column,
    ) Allocator.Error!void {
        for (clauses) |*clause| for (columns) |*column| {
            const origin = column.origin orelse continue;
            const is_meant = clause.tables.len == 0 or for (clause.tables) |table| {
                if (std.ascii.eqlIgnoreCase(table, column.table)) break true;
            } else false;
            if (is_meant) try reads.locked.put(reads.arena, origin.table, {});
        };
    }

    fn query(self: *Typing, stmt: *const ast.SelectStmt, outer: *const Scope) Error![]const Column {
        const arena = self.arena.allocator();
        const cte_count = self.ctes.items.len;
        defer self.ctes.shrinkRetainingCapacity(cte_count);
        try self.addWith(&stmt.with, outer);

        const scope: Scope = .{
            .columns = if (stmt.from) |from|
                try self.joinedColumns(.{ .first = from, .joins = stmt.joins }, outer, outer)
            else
                &.{},
            .outer = outer,
        };

        if (self.source.reads) |reads| try noteLocked(reads, stmt.locking_clauses, scope.columns);
        const windows = self.windows;
        defer self.windows = windows;
        self.windows = stmt.window_defs;
        const columns = try self.outputs(stmt.columns, &scope);
        if (stmt.where) |where| try self.condition(where, &scope, "WHERE");
        if (stmt.having) |having| try self.condition(having, &scope, "HAVING");
        for (stmt.distinct_on) |key| {
            if (!try self.noteOutput(key, stmt.columns)) _ = try self.typeOf(key, &scope);
        }
        try self.keyTypes(stmt.group_by, stmt.columns, &scope);
        for (stmt.grouping_sets orelse &.{}) |keys| {
            try self.keyTypes(keys, stmt.columns, &scope);
        }
        for (stmt.window_defs, 0..) |window, i| {
            _ = try self.typesOf(window.partition_by, &scope);
            for (window.order_by) |item| _ = try self.typeOf(item.expr, &scope);
            const frame = window.frame orelse continue;
            const order_by = window_name.ofDefinition(stmt.window_defs, i).window.order_by;
            try self.frameTypes(frame, order_by, &scope);
        }
        for (stmt.order_by) |item| {
            if (try self.noteOutput(item.expr, stmt.columns)) continue;
            try self.keyTypes(&.{item.expr}, stmt.columns, &scope);
        }
        for ([_]?*const Expr{ stmt.limit, stmt.offset }) |count| {
            try self.want(count orelse continue, &scope, bigint);
        }

        const operation = stmt.set_operation orelse return columns;
        const right = try self.query(operation.right, outer);
        const both = try arena.dupe(Column, columns);
        for (both, 0..) |*column, i| {
            if (i < right.len) column.type = common(column.type, right[i].type);
        }
        try self.giveOutputs(stmt.columns, both);
        var next: ?*const ast.SetOperation = operation;
        while (next) |each| : (next = each.right.set_operation) {
            try self.giveOutputs(each.right.columns, both);
        }
        if (self.shared) |shared| try shared.addSet(operation, columns, right, both);
        return both;
    }

    /// Gives the parameters that are outputs of a query the types of the outputs.
    fn giveOutputs(
        self: *Typing,
        items: []const ast.ResultColumn,
        columns: []const Column,
    ) Allocator.Error!void {
        for (items[0..@min(items.len, columns.len)], 0..) |item, i| {
            if (item != .expr) return; // The place of those behind a star is not known here.
            const target = columns[i].type;
            if (isTyped(target)) self.giveParameter(item.expr.value, target);
            const shared = self.shared orelse continue;
            if (target.objectType() != null) try shared.addText(item.expr.value, target);
        }
    }

    /// The keys of GROUP BY or ORDER BY. A name can be that of an output, which is no variable.
    fn keyTypes(
        self: *Typing,
        keys: []const *const Expr,
        items: []const ast.ResultColumn,
        scope: *const Scope,
    ) Error!void {
        for (keys) |key| {
            const is_output = self.variables != null and isOutput(key, items);
            if (!is_output) _ = try self.typeOf(key, scope);
        }
    }

    /// Whether the key is the name of an output of the query, which comes before the name of a
    /// column in ORDER BY.
    fn isOutput(key: *const Expr, items: []const ast.ResultColumn) bool {
        if (key.* != .column_ref or key.column_ref.prefix != null) return false;
        return for (items) |item| {
            if (item != .expr) continue;
            const name = item.expr.alias orelse ast.outputName(item.expr.value);
            if (std.ascii.eqlIgnoreCase(name, key.column_ref.name)) break true;
        } else false;
    }

    /// Whether the key is the name of an output, and somebody wants to know what the names are.
    fn noteOutput(
        self: *Typing,
        key: *const Expr,
        items: []const ast.ResultColumn,
    ) Error!bool {
        const uses = self.source.uses orelse return false;
        if (!isOutput(key, items)) return false;
        const use: Uses.Name = .{ .name = key, .origin = null, .prefix = null };
        try uses.names.append(self.arena.allocator(), use);
        return true;
    }

    fn addWith(self: *Typing, with: *const ast.With, outer: *const Scope) Error!void {
        for (with.queries) |*cte| try self.addCte(cte, with.is_recursive, outer);
    }

    fn addCte(
        self: *Typing,
        cte: *const ast.CteDefinition,
        is_recursive: bool,
        outer: *const Scope,
    ) Error!void {
        const arena = self.arena.allocator();
        if (is_recursive and with_query.mistake(cte) == null and with_query.readsItself(cte)) {
            return self.addRecursion(cte, outer);
        }
        const own = switch (cte.body) {
            .select => |select| try self.query(select, outer),
            .change => |change| try self.statement(change.*) orelse &.{},
        };
        const columns = try self.cteColumns(cte, own);
        try self.ctes.append(arena, .{ .name = cte.name, .columns = columns });
    }

    /// The part that does not read the query itself has the types.
    fn addRecursion(
        self: *Typing,
        cte: *const ast.CteDefinition,
        outer: *const Scope,
    ) Error!void {
        const arena = self.arena.allocator();
        const select = cte.body.select; // `with_query.mistake` refuses a change here.
        const first = try with_query.withoutStep(arena, select);
        const columns = try self.query(&first, outer);
        var inner = cte.*;
        inner.trail = .{};
        const own = try self.cteColumns(&inner, columns);
        try self.ctes.append(arena, .{ .name = cte.name, .columns = own });
        const both = try self.query(select, outer);
        for (columns, 0..) |column, i| {
            if (i == both.len) break;
            // The next run would read another type than this one.
            const has_changed = Shared.differs(both[i].type, column.type) catch true;
            if (!has_changed) continue;
            const text = "recursive query \"{s}\" column {d} has type {f} in non-recursive term " ++
                "but type {f} overall";
            const types = [_]TypeName{ .{ .target = column.type }, .{ .target = both[i].type } };
            const names = .{ cte.name, i + 1, types[0], types[1] };
            const refused = reason.give(@as(Error, error.InvalidValue), "42804", text, names);
            const hint = "Cast the output of the non-recursive term to the correct type.";
            reason.suggest(hint, .{});
            return refused;
        }
        self.ctes.items[self.ctes.items.len - 1].columns = try self.cteColumns(cte, both);
    }

    fn cteColumns(
        self: *Typing,
        cte: *const ast.CteDefinition,
        own: []const Column,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        var buffer: [3]ast.Trail.Column = undefined; // SAFETY: `columns` writes those it gives.
        const added = cte.trail.columns(&buffer);
        const columns = try arena.alloc(Column, own.len + added.len);
        for (columns[0..own.len], own, 0..) |*to, column, i| to.* = .{
            .table = cte.name,
            .name = if (i < cte.column_names.len) cte.column_names[i] else column.name,
            .type = column.type,
        };
        for (columns[own.len..], added) |*to, column| to.* = .{
            .table = cte.name,
            .name = column.name,
            .type = switch (column.kind) {
                .mark => try self.typeOf(cte.trail.cycle.?.cycle_value, &.{}),
                .rows => arrayOf(plain(.record)),
                .depth => plain(.record),
            },
        };
        return columns;
    }

    /// The columns that a SELECT list or a RETURNING clause gives.
    fn outputs(
        self: *Typing,
        items: []const ast.ResultColumn,
        scope: *const Scope,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        var columns: std.ArrayList(Column) = .empty;
        if (self.source.uses) |uses| try self.noteStars(uses, items, scope);
        for (items, 0..) |item, place| if (try self.starRow(item, scope)) |row| {
            try columns.appendSlice(arena, try self.fieldsOfStar(items, place, row, scope));
        } else switch (item) {
            .all_columns => for (scope.columns) |column| {
                if (column.is_shared) continue;
                if (self.source.reads) |reads| try reads.note(&column);
                try columns.append(arena, .{
                    .name = column.name,
                    .type = column.type,
                    .fields = column.fields,
                });
            },
            .table_all_columns => |table| for (scope.columns) |column| {
                if (!std.mem.eql(u8, table, column.table)) continue;
                if (self.source.reads) |reads| try reads.note(&column);
                try columns.append(arena, .{
                    .name = column.name,
                    .type = column.type,
                    .fields = column.fields,
                });
            },
            .expr => |output| {
                // The user has not asked for the place of a row.
                const reads = self.source.reads;
                defer self.source.reads = reads;
                if (output.alias) |alias| if (std.mem.eql(u8, alias, cursor.place_name)) {
                    self.source.reads = null;
                };
                const target = try self.typeOf(output.value, scope);
                const inner = if (target.column_type == .array) target.element() else target;
                try columns.append(arena, .{
                    .name = output.alias orelse ast.outputName(output.value),
                    .type = target,
                    .fields = if (inner.column_type == .record)
                        try self.fieldsOfType(target) orelse
                            try self.fieldsOf(output.value, scope)
                    else
                        null,
                });
            },
        };
        return columns.items;
    }

    /// What has the row of `(home).*`, if that is no table.
    fn starRow(self: *Typing, item: ast.ResultColumn, scope: *const Scope) Error!?*const Expr {
        switch (item) {
            .all_columns => return null,
            .table_all_columns => |name| {
                if (scope.columnsOf(name).len > 0) return null;
                if (scope.columnNamed(.{ .name = name }) == null) return null;
                return try self.arena.create(Expr, .{ .column_ref = .{ .name = name } });
            },
            .expr => return if (ast.isRowStar(item)) item.expr.value.field.row else null,
        }
    }

    /// The columns that `(home).*` stands for.
    fn fieldsOfStar(
        self: *Typing,
        items: []const ast.ResultColumn,
        place: usize,
        row: *const Expr,
        scope: *const Scope,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        const fields = try self.fieldsOfRow(row, "*", scope) orelse {
            const text = "record type has not been registered";
            return reason.give(error.InvalidValue, "42809", text, .{});
        };
        const columns = try arena.alloc(Column, fields.len);
        for (columns, fields) |*to, *field| {
            to.* = .{ .name = field.name, .type = field.type, .fields = field.fields };
        }
        if (self.source.uses) |uses| try uses.stars.append(arena, .{
            .items = items,
            .place = place,
            .columns = columns,
            .row = row,
            .needs_prefix = false,
        });
        const shared = self.shared orelse return columns;
        const values = try shared.arena.alloc(*const Expr, columns.len);
        for (values, columns) |*value, *column| {
            const field: Expr = .{ .field = .{ .row = row, .name = column.name } };
            value.* = try self.arena.create(Expr, field);
        }
        try shared.row_stars.put(shared.arena, &items[place], values);
        return columns;
    }

    fn noteStars(
        self: *Typing,
        uses: *Uses,
        items: []const ast.ResultColumn,
        scope: *const Scope,
    ) Error!void {
        const arena = self.arena.allocator();
        for (items, 0..) |item, place| {
            if (try self.starRow(item, scope) != null) continue;
            var columns: std.ArrayList(Column) = .empty;
            for (scope.columns) |column| switch (item) {
                .all_columns => if (!column.is_shared) try columns.append(arena, column),
                .table_all_columns => |table| {
                    if (std.mem.eql(u8, table, column.table)) try columns.append(arena, column);
                },
                .expr => break,
            };
            if (item == .expr) continue;
            const needs_prefix = for (columns.items) |*column| {
                if (scope.hasMoreThan(column.table)) break true;
            } else false;
            try uses.stars.append(arena, .{
                .items = items,
                .place = place,
                .columns = columns.items,
                .needs_prefix = needs_prefix,
            });
        }
    }

    // ── Tables ──

    /// The columns of tables that are joined. `outer` has the tables before them. `query_outer` is
    /// what the whole query can read beside its tables.
    fn joinedColumns(
        self: *Typing,
        joined: ast.JoinedTables,
        outer: *const Scope,
        query_outer: *const Scope,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        var scope: Scope = .{
            .columns = try self.fromColumns(joined.first, outer, query_outer),
            .outer = outer,
        };
        for (joined.joins) |join| {
            const own = try self.fromColumns(join.table, &scope, query_outer);
            const type_ = join.join_type;
            const columns = try self.optional(own, type_ == .left or type_ == .full);
            const is_optional = type_ == .right or type_ == .full;
            scope.columns = try self.optional(scope.columns, is_optional);
            const both_count = scope.columns.len + columns.len;
            scope.columns = if (join.using) |using|
                try self.shareColumns(using, type_, scope.columns, columns)
            else
                try std.mem.concat(arena, Column, &.{ scope.columns, columns });
            const is_natural = if (join.using) |using| using.columns == null else false;
            if (is_natural) if (self.source.uses) |uses| {
                const shared = scope.columns[0 .. scope.columns.len - both_count];
                try uses.naturals.append(arena, .{ .table = join.table, .columns = shared });
            };
            if (join.on_condition) |on| try self.condition(on, &scope, "JOIN/ON");
        }
        return scope.columns;
    }

    fn optional(
        self: *Typing,
        columns: []const Column,
        is_optional: bool,
    ) Allocator.Error![]const Column {
        if (!is_optional) return columns;
        const copy = try self.arena.allocator().dupe(Column, columns);
        for (copy) |*column| column.is_optional = true;
        return copy;
    }

    /// The columns of a JOIN with USING. The shared ones come first.
    fn shareColumns(
        self: *Typing,
        using: ast.Using,
        join: ast.JoinType,
        left: []const Column,
        right: []const Column,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        const own_left = try arena.dupe(Column, left);
        const own_right = try arena.dupe(Column, right);
        var shared: std.ArrayList(Column) = .empty;
        if (using.columns) |names| {
            for (names) |name| {
                // The analyzer refuses a name that a side does not have.
                const a = findShown(own_left, name) orelse continue;
                const b = findShown(own_right, name) orelse continue;
                try shared.append(arena, try self.share(using, join, a, b));
            }
        } else for (own_left) |*a| {
            if (a.is_shared) continue;
            const b = findShown(own_right, a.name) orelse continue;
            try shared.append(arena, try self.share(using, join, a, b));
        }
        return std.mem.concat(arena, Column, &.{ shared.items, own_left, own_right });
    }

    fn findShown(columns: []Column, name: []const u8) ?*Column {
        return for (columns) |*column| {
            if (!column.is_shared and std.ascii.eqlIgnoreCase(column.name, name)) break column;
        } else null;
    }

    fn share(
        self: *Typing,
        using: ast.Using,
        join: ast.JoinType,
        left: *Column,
        right: *Column,
    ) Error!Column {
        var shared: Column = .{
            .table = using.alias orelse "",
            .name = left.name,
            .type = common(left.type, right.type),
        };
        if (self.source.uses) |uses| {
            const sides: Column.Sides = .{ .left = left.*, .right = right.*, .join = join };
            shared.sides = try self.arena.create(Column.Sides, sides);
            for ([_]*const Column{ left, right }) |column| {
                const origin = column.origin orelse continue;
                try uses.shared.append(self.arena.allocator(), origin);
            }
        }
        if (self.source.reads) |reads| for ([_]*const Column{ left, right }) |column| {
            try reads.note(column);
        };
        left.is_shared = true;
        right.is_shared = true;
        return shared;
    }

    /// `scope` has the tables before this one, which a LATERAL query and a function can read. Other
    /// queries can read `query_outer`.
    fn fromColumns(
        self: *Typing,
        ref: *const ast.TableRef,
        scope: *const Scope,
        query_outer: *const Scope,
    ) Error![]const Column {
        const columns = try self.columnsIn(ref, scope, query_outer);
        if (ref.* == .joined or self.shared == null) return columns;
        const copy = try self.arena.allocator().dupe(Column, columns);
        for (copy) |*column| {
            column.source = ref;
            column.is_optional = false;
            if (ref.* != .table_name) column.is_not_null = false;
        }
        return copy;
    }

    fn columnsIn(
        self: *Typing,
        ref: *const ast.TableRef,
        scope: *const Scope,
        query_outer: *const Scope,
    ) Error![]const Column {
        switch (ref.*) {
            .table_name => |table| {
                var i = if (table.is_in_schema) 0 else self.ctes.items.len;
                while (i > 0) {
                    i -= 1;
                    const cte = self.ctes.items[i];
                    if (!std.mem.eql(u8, cte.name, table.name)) continue;
                    return self.withTable(cte.columns, table.alias orelse table.name, &.{});
                }
                return self.tableColumns(table.name, table.alias);
            },
            .subquery => |subquery| {
                const outer = if (subquery.is_lateral) scope else query_outer;
                if (subquery.is_table) if (self.source.uses) |uses| {
                    const table = subquery.select.from.?;
                    const columns = try self.columnsIn(table, scope, query_outer);
                    return self.renamedTable(uses, columns, subquery.alias, subquery.column_names);
                };
                const columns = try self.query(subquery.select, outer);
                return self.withTable(columns, subquery.alias, subquery.column_names);
            },
            .table_function => {
                const function = try self.settledCall(ref, scope);
                var row_type: []const u8 = "";
                if (function.columns.len > 0) {
                    const own = try self.ownFunctionType(ref, &.{
                        .name = function.name,
                        .args = function.args,
                        .overload = function.overload,
                    }, scope);
                    const has_row = own.column_type == .record and !function.with_ordinality;
                    if (has_row) if (own.modifier.composite) |row| {
                        row_type = row.name;
                    };
                }
                const arguments = try self.typesOfSet(function.name, function.args, scope);
                if (std.ascii.eqlIgnoreCase(function.name, "unnest")) {
                    if (try self.unnestedRows(ref, arguments)) |columns| return columns;
                }
                const columns = try self.functionColumns(.{
                    .function_name = function.name,
                    .args = function.args,
                    .alias = function.alias,
                    .with_ordinality = function.with_ordinality,
                    .column_names = function.column_names,
                    .columns = function.columns,
                }, arguments);
                for (columns) |*column| column.of_table = row_type;
                return columns;
            },
            .values_table => |values| return self.valuesColumns(
                values.rows,
                values.alias,
                values.column_names,
                scope,
            ),
            .joined => |joined| return self.joinedColumns(joined, scope, query_outer),
        }
    }

    /// As `withTable`, for a table. The columns still are those of the table.
    fn renamedTable(
        self: *Typing,
        uses: *Uses,
        columns: []const Column,
        alias: []const u8,
        names: []const []const u8,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        const result = try arena.dupe(Column, try self.withTable(columns, alias, names));
        for (result, columns, 0..) |*column, *own, i| {
            column.has_hidden = own.has_hidden;
            column.of_table = own.of_table;
            var origin = own.origin orelse continue;
            origin.has_other_name = i < names.len;
            column.origin = origin;
            if (i < names.len) try uses.counted.append(arena, origin);
        }
        return result;
    }

    fn withTable(
        self: *Typing,
        columns: []const Column,
        table: []const u8,
        names: []const []const u8,
    ) Error![]const Column {
        const result = try self.arena.allocator().dupe(Column, columns);
        for (result, 0..) |*column, i| {
            column.table = table;
            column.has_hidden = false;
            column.of_table = "";
            column.origin = null;
            column.is_not_null = false;
            if (i < names.len) column.name = names[i];
        }
        return result;
    }

    fn tableColumns(self: *Typing, name: []const u8, alias: ?[]const u8) Error![]const Column {
        const arena = self.arena.allocator();
        const info = self.source.catalog.getTable(name) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (try self.viewColumns(name)) |found| {
                const columns = try self.arena.allocator().dupe(
                    Column,
                    try self.withTable(found, alias orelse name, &.{}),
                );
                for (columns) |*column| column.of_table = name;
                return self.withOrigin(columns, name);
            }
            const table = system_tables.find(name) orelse return &.{};
            const columns = try arena.alloc(Column, table.columns.len);
            for (columns, table.columns) |*to, *column| {
                to.* = .{
                    .table = alias orelse name,
                    .name = column.name,
                    .type = .ofColumn(column),
                    .has_hidden = true,
                };
            }
            return columns;
        };
        defer info.deinit(self.source.catalog.allocator);
        const columns = try arena.alloc(Column, info.columns.len);
        for (columns, info.columns) |*to, *column| to.* = .{
            .table = alias orelse name,
            .name = try arena.dupe(u8, column.name),
            .type = .ofColumn(column),
            .has_hidden = true,
            .of_table = name,
            .is_not_null = column.flags.not_null,
        };
        return self.withOrigin(columns, name);
    }

    /// Notes that the statement reads the table or the view.
    fn withOrigin(self: *Typing, columns: []const Column, table: []const u8) Error![]const Column {
        const arena = self.arena.allocator();
        if (self.source.uses) |uses| {
            try uses.tables.append(arena, table);
        } else if (self.source.reads == null) return columns;
        if (self.source.reads) |reads| _ = try reads.noteTable(table);
        const result = try arena.dupe(Column, columns);
        for (result) |*column| column.origin = .{ .table = table, .column = column.name };
        return result;
    }

    fn viewColumns(self: *Typing, name: []const u8) Error!?[]const Column {
        const arena = self.arena.allocator();
        const view = self.source.catalog.getView(name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        defer view.deinit();
        if (self.view_depth >= planner.view_depth_max) return error.TooManyViews;

        var parser = Parser.init(arena, try arena.dupe(u8, view.sql), self.arena) catch
            return error.OutOfMemory;
        self.source.catalog.restoreNames(&parser) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        const found = parser.parseStatement() catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        const stmt = found orelse return null;
        const select = switch (stmt) {
            .create_view => |create| create.select,
            .select => |select| select,
            else => return null,
        };
        // A view sees neither the WITH queries nor the parameters of the statement.
        var own_source = self.source;
        own_source.uses = null;
        own_source.reads = null; // The view reads them for its owner.
        var inside: Typing = .{
            .arena = self.arena,
            .source = own_source,
            .parameters = &.{},
            .view_depth = self.view_depth + 1,
        };
        const names = try arena.alloc([]const u8, view.column_names.len);
        for (names, view.column_names) |*to, from| to.* = try arena.dupe(u8, from);
        return try self.withTable(try inside.query(&select, &.{}), name, names);
    }

    fn valuesColumns(
        self: *Typing,
        rows: []const []const *const Expr,
        alias: []const u8,
        names: []const []const u8,
        scope: *const Scope,
    ) Error![]const Column {
        const arena = self.arena.allocator();
        if (rows.len == 0) return &.{};
        const columns = try arena.alloc(Column, rows[0].len);
        for (columns, 0..) |*column, i| {
            const default = try std.fmt.allocPrint(arena, "column{d}", .{i + 1});
            const cells = try arena.alloc(*const Expr, rows.len);
            for (cells, rows) |*cell, row| {
                if (row.len != columns.len) return &.{}; // The analyzer refuses it.
                cell.* = row[i];
            }
            column.* = .{
                .table = alias,
                .name = if (i < names.len) names[i] else default,
                .type = try self.sharedType("VALUES", cells, scope),
            };
        }
        return columns;
    }

    /// The types of the arguments of a function that gives a set of rows.
    fn typesOfSet(
        self: *Typing,
        name: []const u8,
        args: []const *const Expr,
        scope: *const Scope,
    ) Error![]const Target {
        const types = try self.typesOf(args, scope);
        if (args.len == 0) return types;
        if (set_function.documentType(name)) |document| self.giveParameter(args[0], document);
        // One of the user has types of its own, see `ownFunctionType`.
        const function = set_function.find(name) orelse return types;
        if (function.takes_type) |target| try self.give(args[0], target);
        const count = @min(args.len, function.arguments.len);
        for (args[0..count], function.arguments[0..count]) |arg, wanted| {
            if (wanted.typeOfText(.untyped)) |target| self.giveParameter(arg, target);
            if (wanted == .path) try self.checkPath(arg);
        }
        if (std.ascii.eqlIgnoreCase(name, "generate_series")) self.giveSeries(args, types);
        if (!std.ascii.eqlIgnoreCase(name, "unnest")) return types;
        // The function reads an array, which a multirange becomes for it.
        const arrays = try self.arena.allocator().dupe(Target, types);
        for (arrays, args) |*array, arg| if (array.column_type == .multirange) {
            const kind = array.rangeKind() orelse continue;
            array.* = arrayOf(kind.range());
            const shared = self.shared orelse continue;
            try shared.names.put(shared.arena, arg, range_function.parts_name);
        };
        return arrays;
    }

    /// The parameters of a series have the type of its other ends, or are the step between them.
    fn giveSeries(self: *Typing, args: []const *const Expr, types: []const Target) void {
        const own = seriesType(types);
        if (!isTyped(own)) return;
        for (args, 0..) |arg, i| {
            const is_step = i == 2 and isMoment(own.column_type);
            const target = if (i == 3) plain(.text) else if (is_step) plain(.interval) else own;
            self.giveParameter(arg, target);
        }
    }

    /// The call with the function that it means, and the columns of that one.
    fn settledCall(self: *Typing, ref: *const ast.TableRef, scope: *const Scope) Error!CallInFrom {
        var call = ref.table_function;
        if (call.overload != .open) return call;
        const own: OwnCall = .{ .name = call.name, .args = call.args, .overload = .open };
        const function = try self.functionFor(ref, &own, try self.typesOf(call.args, scope)) orelse
            return call;
        call.overload = .{ .one = function.name };
        const arena = self.arena.allocator();
        const known = function_rows.columnsOf(self.source.catalog, arena, function) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else null;
        if (known) |columns| {
            call.columns = try own_function.written(arena, function, columns, call.alias);
        }
        if (self.shared) |shared| try shared.settled.put(shared.arena, ref, call);
        return call;
    }

    /// The columns of `unnest` for arrays of rows. Null if there are none.
    fn unnestedRows(
        self: *Typing,
        ref: *const ast.TableRef,
        arrays: []const Target,
    ) Error!?[]const Column {
        const arena = self.arena.allocator();
        const call = ref.table_function;
        const known = try composite_mod.unnestColumns(arena, arrays, call.column_names) orelse
            return null;
        const has_number = call.with_ordinality;
        const table = call.alias orelse call.name;
        const columns = try arena.alloc(Column, known.len + @intFromBool(has_number));
        for (columns[0..known.len], known) |*column, *own| {
            column.* = .{ .table = table, .name = own.name, .type = own.type };
        }
        const names = call.column_names;
        if (has_number) columns[known.len] = .{
            .table = table,
            .name = if (names.len > known.len) names[known.len] else "ordinality",
            .type = plain(.integer),
        };
        if (self.shared) |shared| try shared.unnested.put(shared.arena, ref, known);
        return columns;
    }

    fn functionColumns(
        self: *Typing,
        scan: PlanNode.TableFunctionScan,
        arguments: []const Target,
    ) Error![]Column {
        const arena = self.arena.allocator();
        const table = scan.alias orelse overload.nameOf(scan.function_name);
        const names = try planner.tableFunctionColumns(arena, scan);
        const columns = try arena.alloc(Column, names.len);
        for (columns, names, 0..) |*column, name, i| {
            const is_ordinality = scan.with_ordinality and i + 1 == names.len;
            column.* = .{
                .table = table,
                .name = name,
                .type = if (is_ordinality)
                    plain(.integer)
                else if (i < scan.columns.len)
                    .fromAst(scan.columns[i].type.data_type, scan.columns[i].type.modifier)
                else
                    rowFunctionType(scan.function_name, i, arguments),
            };
        }
        return columns;
    }

    /// The type of what a function of the user gives. The parameters of the statement among its
    /// arguments get the types of its own.
    fn ownFunctionType(
        self: *Typing,
        /// The expression or the table with the call.
        from: *const anyopaque,
        call: *const OwnCall,
        scope: *const Scope,
    ) Error!Target {
        const name, const args = .{ call.name, call.args };
        const given = try self.typesOf(args, scope);
        const function = try self.functionFor(from, call, given) orelse return untyped;
        if (self.source.uses) |uses| {
            const own_call: Uses.Call = .{ .name = name, .function = function.keptName() };
            try uses.calls.append(self.arena.allocator(), own_call);
        }
        if (self.source.reads) |reads| {
            try reads.functions.put(reads.arena, function.keptName(), {});
        }
        const count = @min(args.len, function.parameters.len);
        if (function.aggregate != null) try checkTaken(function, schema.ownName(name), given);
        for (args[0..count], given[0..count], function.parameters[0..count]) |arg, own, *wanted| {
            if (own.isOtherOwn(wanted.type)) {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), name, given);
            }
            self.giveParameter(arg, wanted.type);
            if (wanted.type.objectType() != null) try self.readNames(arg, own, wanted.type);
        }
        return self.resultOf(function);
    }

    /// An aggregate gets no text for a number, not even one that says a number.
    fn checkTaken(
        function: *const StoredFunction,
        name: []const u8,
        given: []const Target,
    ) Error!void {
        const count = @min(given.len, function.parameters.len);
        for (given[0..count], function.parameters[0..count]) |own, *wanted| {
            if (!isTyped(own) or overload.becomes(own, wanted.type)) continue;
            const wrong: call_failure.NoFunction = .{ .name = name, .types = given };
            return call_failure.tellMissing(@as(Error, error.InvalidValue), &wrong);
        }
    }

    const OwnCall = struct {
        name: []const u8,
        args: []const *const Expr,
        overload: ast.Overload,
        is_procedure: bool = false,

        /// Of a call in an expression.
        fn of(expr: *const Expr) OwnCall {
            return switch (rewrite.bare(expr).*) {
                .function_call => |*call| .{
                    .name = call.name,
                    .args = call.args,
                    .overload = call.overload,
                },
                .window_function => |*call| .{
                    .name = call.name,
                    .args = call.args,
                    .overload = call.overload,
                },
                else => unreachable, // SAFETY: `functionType` is only for these.
            };
        }

        fn ofStatement(call: *const ast.CallStmt) OwnCall {
            return .{
                .name = call.name,
                .args = call.args,
                .overload = call.overload,
                .is_procedure = true,
            };
        }
    };

    /// The function of the user that a call with arguments of these types means. Null if there is
    /// none, which the analyzer says.
    fn functionFor(
        self: *Typing,
        from: *const anyopaque,
        call: *const OwnCall,
        given: []const Target,
    ) Error!?*const StoredFunction {
        const own = self.source.catalog;
        if (call.overload != .open) {
            const known = own.getFunction(call.overload.nameFor(call.name)) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else null;
            if (known.is_procedure != call.is_procedure) return refuseKind(call, given);
            return known;
        }
        const arena = self.arena.allocator();
        const types = try self.withDeclared(call.args, given);
        const functions = overload.all(own, arena, call.name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        const shown = schema.ownName(call.name);
        const function = switch (try overload.choose(arena, functions, types)) {
            .one => |function| function,
            .none => return call_failure.tellMissing(@as(Error, error.InvalidValue), &.{
                .is_procedure = call.is_procedure,
                .name = shown,
                .types = types,
            }),
            .many => {
                const wrong: call_failure.NotUnique = .{
                    .is_procedure = call.is_procedure,
                    .name = shown,
                    .types = types,
                };
                const err = reason.give(@as(Error, error.InvalidValue), "42725", "{f}", .{wrong});
                reason.suggest(call_failure.NotUnique.hint, .{});
                reason.pointAt(err, shown);
                return err;
            },
        };
        if (function.is_procedure != call.is_procedure) return refuseKind(call, types);
        const settled = if (polymorphic.has(function))
            try self.withTypesOf(function, types) orelse return null
        else
            function;
        if (self.shared) |shared| try shared.chosen.put(shared.arena, from, settled.name);
        return settled;
    }

    /// A function with `anyelement` or its like, for arguments of these types.
    fn withTypesOf(
        self: *Typing,
        function: *const StoredFunction,
        given: []const Target,
    ) Error!?*const StoredFunction {
        const arena = self.arena.allocator();
        const own = try overload.withTexts(arena, given);
        // SAFETY: `overload.choose` takes no function that they do not fit.
        const types = (try polymorphic.settle(arena, function.arguments(), own)).?;
        for (function.declared) |*parameter| {
            try checkArrayOf(&types, parameter.type);
            if (types.of(parameter.type) != null) continue;
            const text = "could not determine polymorphic type because input has type unknown";
            return reason.give(@as(Error, error.InvalidValue), "42804", text, .{});
        }
        if (function.result.kind == .value) try checkArrayOf(&types, function.result.kind.value);
        const name = try polymorphic.nameFor(arena, function.name, &types);
        return self.source.catalog.getFunction(name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
    }

    /// Refuses `anyarray` beside an `anyelement` that is an array.
    fn checkArrayOf(types: *const polymorphic.Types, declared: Target) Error!void {
        const kind = polymorphic.Kind.of(declared) orelse return;
        const element = types.elementFor(kind) orelse return;
        if (kind.isArray()) try checkElement(element);
    }

    /// Refuses an array of arrays, which no type stands for.
    fn checkElement(element: Target) Error!void {
        if (element.column_type != .array) return;
        const text = "could not find array type for data type {f}";
        const name: TypeName = .{ .target = element };
        return reason.give(@as(Error, error.InvalidValue), "42704", text, .{name});
    }

    /// The types of the arguments with those that the client has declared for its parameters.
    fn withDeclared(
        self: *Typing,
        args: []const *const Expr,
        types: []const Target,
    ) Allocator.Error![]const Target {
        if (self.declared.len == 0) return types;
        const own = try self.arena.allocator().dupe(Target, types);
        for (own, args) |*to, arg| {
            const inner = rewrite.bare(arg);
            if (isTyped(to.*) or inner.* != .bind_parameter) continue;
            if (inner.bind_parameter < self.declared.len) {
                to.* = self.declared[inner.bind_parameter];
            }
        }
        return own;
    }

    fn refuseKind(call: *const OwnCall, types: []const Target) Error {
        const wrong: call_failure.OtherKind = .{
            .wants_procedure = call.is_procedure,
            .name = schema.ownName(call.name),
            .types = types,
        };
        const err = reason.give(@as(Error, error.InvalidValue), "42809", "{f}", .{wrong});
        reason.suggest("{s}", .{wrong.hint()});
        reason.pointAt(err, wrong.name);
        return err;
    }

    /// The type of what a function of the user gives.
    fn resultOf(self: *Typing, function: *const StoredFunction) Error!Target {
        return switch (function.result.kind) {
            .value => |target| target,
            .row => |of| self.rowTypeNamed(of),
            .record => plain(.record),
            .nothing, .trigger => untyped,
        };
    }

    // ── Expressions ──

    /// Look through a value that has to be of a type. If it is a parameter, it gets this type.
    fn want(self: *Typing, expr: *const Expr, scope: *const Scope, wanted: Target) Error!void {
        _ = try self.typeOf(expr, scope);
        self.giveParameter(expr, wanted);
    }

    /// `place` is where the condition stands, for the message.
    fn condition(
        self: *Typing,
        expr: *const Expr,
        scope: *const Scope,
        place: []const u8,
    ) Error!void {
        try self.needBoolean(expr, try self.typeOf(expr, scope), place);
    }

    /// As `condition`, for an expression that has the type `own`.
    fn needBoolean(self: *Typing, expr: *const Expr, own: Target, place: []const u8) Error!void {
        self.giveParameter(expr, plain(.boolean));
        if (own.column_type == .boolean or !isTyped(own) or isBound(expr)) return;
        const text = "argument of {s} must be type boolean, not type {f}";
        const name: TypeName = .{ .target = own };
        return reason.give(error.InvalidValue, "42804", text, .{ place, name });
    }

    /// The numbers of a part of an array. Returns whether the part is a slice.
    fn typePlaces(self: *Typing, places: []const ast.ArrayPlace, scope: *const Scope) Error!bool {
        var has_slice = false;
        for (places) |place| {
            for ([_]?*const Expr{ place.first, place.last }) |number| {
                const written = number orelse continue;
                try self.want(written, scope, integer);
                try self.checkText(written, integer);
            }
            if (place.is_slice) has_slice = true;
        }
        return has_slice;
    }

    /// The keys and places in a JSONB.
    fn typeSteps(self: *Typing, places: []const ast.ArrayPlace, scope: *const Scope) Error!void {
        for (places) |place| {
            if (place.is_slice) {
                const text = "jsonb subscript does not support slices";
                return reason.give(error.InvalidValue, "42804", text, .{});
            }
            const step = place.last.?;
            const own = try self.typeOf(step, scope);
            const is_step = own.column_type == .integer or own.column_type == .text or
                own.column_type == .citext or !isTyped(own);
            if (!is_step) {
                const text = "subscript type {f} is not supported";
                const name: TypeName = .{ .target = own };
                const refused = reason.give(error.InvalidValue, "42804", text, .{name});
                reason.suggest("jsonb subscript must be coercible to either integer or text.", .{});
                return refused;
            }
            self.giveParameter(step, plain(.text));
        }
    }

    /// The only subscript of an `hstore`.
    fn typeKey(self: *Typing, places: []const ast.ArrayPlace, scope: *const Scope) Error!void {
        if (places.len != 1 or places[0].is_slice) return hstore.refuseSubscripts();
        const key = places[0].last.?;
        _ = try self.typeOf(key, scope); // Any value becomes a text here.
        self.giveParameter(key, plain(.text));
    }

    /// The distances of a frame from the row. For ROWS and GROUPS they are numbers. For RANGE they
    /// are what can be added to a value of the only key.
    fn frameTypes(
        self: *Typing,
        frame: *const ast.WindowFrameSpec,
        order_by: []const ast.OrderByItem,
        scope: *const Scope,
    ) Error!void {
        for ([_]ast.WindowFrameBound{ frame.start, frame.end }) |bound| {
            const offset = bound.offset() orelse continue;
            const own = try self.typeOf(offset, scope);
            const offset_type: TypeName = .{ .target = own };
            if (frame.mode != .range) {
                if (isTyped(own) and !isNumber(own.column_type)) {
                    const mode = if (frame.mode == .rows) "ROWS" else "GROUPS";
                    const text = "argument of {s} must be type bigint, not type {f}";
                    return reason.give(error.InvalidValue, "42804", text, .{ mode, offset_type });
                }
                try self.giveOffset(offset, own, bigint);
                continue;
            }
            if (order_by.len != 1) continue; // The planner refuses it.
            const key = try self.typeOf(order_by[0].expr, scope);
            if (!isTyped(key)) continue;
            const key_type: TypeName = .{ .target = key };
            const text = "RANGE with offset PRECEDING/FOLLOWING is not supported for column " ++
                "type {f}";
            const wanted = distanceOf(key) orelse
                return reason.give(error.InvalidValue, "0A000", text, .{key_type});
            if (isTyped(own) and !isDistance(own, key)) {
                const both = text ++ " and offset type {f}";
                const refused =
                    reason.give(error.InvalidValue, "0A000", both, .{ key_type, offset_type });
                reason.suggest("Cast the offset value to an appropriate type.", .{});
                return refused;
            }
            try self.giveOffset(offset, own, wanted);
        }
    }

    fn giveOffset(self: *Typing, offset: *const Expr, own: Target, wanted: Target) Error!void {
        try self.give(offset, wanted);
        if (isTyped(own)) return;
        const shared = self.shared orelse return;
        try shared.exprs.put(shared.arena, offset, withoutLength(wanted).toAst().?);
    }

    /// The type of the distance between two values, for a text or a parameter.
    fn distanceOf(key: Target) ?Target {
        return switch (key.column_type) {
            .integer, .real, .numeric => key,
            .date, .time, .timestamp, .timestamptz, .interval => plain(.interval),
            else => null,
        };
    }

    fn isDistance(own: Target, key: Target) bool {
        return switch (own.column_type) {
            .integer => isNumber(key.column_type) or key.column_type == .date,
            .real, .numeric => isNumber(key.column_type),
            .interval, .time => !isNumber(key.column_type),
            else => false,
        };
    }

    /// The type of an expression whose type was `own`, once it stands where a place wants another
    /// one. That is the type of a parameter which had none. To ask `typeOf` twice would double the
    /// time for each level of an expression.
    fn typeWith(self: *Typing, expr: *const Expr, own: Target, wanted: Target) Target {
        if (isTyped(own) or rewrite.bare(expr).* != .bind_parameter) return own;
        self.giveParameter(expr, wanted);
        return withoutLength(wanted);
    }

    /// A value of the type `own` goes into a column of another one, which takes a text as it is.
    fn put(self: *Typing, expr: *const Expr, own: Target, filled: Filled) Error!void {
        const column = filled.type;
        if (try self.ownCast(own, column, .assignment)) |found| {
            return self.useCast(expr, own, found);
        }
        if (own.isOtherOwn(column)) return wrongColumn(own, filled);
        try self.checkLabel(expr, column);
        try self.noteMoment(expr, column);
        self.giveParameter(expr, column);
        try self.putNames(expr, own, column);
    }

    /// The cast that a user has made from one type to another, if it is for such a place.
    fn ownCast(
        self: *Typing,
        from: Target,
        to: Target,
        place: enum { explicit, assignment },
    ) Error!?*const own_cast.Cast {
        if (!isTyped(from) or !isTyped(to)) return null;
        // As in PostgreSQL, nothing uses the cast of a domain.
        const source, const target = .{ from.withoutDomain(), to.withoutDomain() };
        const arena = self.arena.allocator();
        const found = own_cast.find(self.source.catalog, arena, source, target) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        const own = found orelse return null;
        return if (place == .explicit or own.context != .explicit) own else null;
    }

    fn useCast(
        self: *Typing,
        expr: *const Expr,
        from: Target,
        own: *const own_cast.Cast,
    ) Error!void {
        const function = try self.noteCast(from, own) orelse return;
        const shared = self.shared orelse return;
        try shared.own_casts.put(shared.arena, expr, function);
    }

    /// The function of a cast that the statement needs, which is empty if the text of the value is
    /// enough. Null if the value is a text already.
    fn noteCast(self: *Typing, from: Target, own: *const own_cast.Cast) Error!?[]const u8 {
        if (self.source.uses) |uses| try uses.casts.append(self.arena.allocator(), own);
        const function = own.function;
        if (function.len == 0) return if (from.column_type == .text) null else function;
        if (self.source.reads) |reads| try reads.functions.put(reads.arena, function, {});
        return function;
    }

    /// The names of objects that a column gets, or the texts that are such names for it.
    fn putNames(
        self: *Typing,
        expr: *const Expr,
        own: Target,
        column: Target,
    ) Allocator.Error!void {
        const shared = self.shared orelse return;
        if (column.objectType() != null) try shared.addText(expr, column);
        if (column.modifier.composite) |composite| try self.putFields(expr, composite);
        try self.putName(expr, own, column);
    }

    /// The texts of `ROW('users', 1)` that are the names of objects.
    fn putFields(
        self: *Typing,
        expr: *const Expr,
        composite: *const Composite,
    ) Allocator.Error!void {
        const shared = self.shared orelse return;
        const row = rewrite.bare(expr);
        if (row.* != .row_constructor or row.row_constructor.len != composite.fields.len) return;
        for (row.row_constructor, composite.fields) |value, *field| {
            if (field.type.objectType() != null) try shared.addText(value, field.type);
            if (field.type.modifier.composite) |inner| try self.putFields(value, inner);
        }
    }

    /// A column for texts gets the name of an object, and not its number.
    fn putName(self: *Typing, expr: *const Expr, own: Target, column: Target) Allocator.Error!void {
        const shared = self.shared orelse return;
        if (column.isText()) try shared.addName(expr, own);
    }

    /// A text or a list of them, of the type `own`, becomes a `regclass` or its like.
    fn readNames(
        self: *Typing,
        expr: *const Expr,
        own: Target,
        target: Target,
    ) Allocator.Error!void {
        const shared = self.shared orelse return;
        if (target.objectType() == .tid) return;
        const is_list = target.column_type == .array;
        const inner = if (is_list and own.column_type == .array) own.element() else own;
        if (isTyped(inner) and !inner.isText()) return;
        if (isTyped(own) and (own.column_type == .array) != is_list) return;
        const element = if (is_list) target.element() else target;
        const name = system_function.inputFunction(element) orelse return;
        const names = if (is_list) &shared.name_lists else &shared.names;
        try names.put(shared.arena, expr, name);
    }

    /// `expr`, of the type `own`, becomes a text or a JSON. The objects in it get their names.
    fn showNames(
        self: *Typing,
        expr: *const Expr,
        own: Target,
        scope: *const Scope,
    ) Error!void {
        const shared = self.shared orelse return;
        if (system_function.textFunction(own) != null) return shared.addName(expr, own);
        const inner = if (own.column_type == .array) own.element() else own;
        const is_row = inner.column_type == .record and inner.modifier.composite == null;
        const column: Column = .{
            .name = "",
            .type = own,
            .fields = if (is_row) try self.fieldsOf(expr, scope) else null,
        };
        const places = try object_names.placesOf(shared.arena, &column) orelse return;
        try shared.row_names.put(shared.arena, expr, places);
    }

    /// `expr` stands beside something of a type. If it has none of its own, it gets this one.
    fn give(self: *Typing, expr: *const Expr, target: Target) Error!void {
        self.giveParameter(expr, target);
        try self.checkText(expr, target);
        try self.noteMoment(expr, target);
        if (self.shared) |shared| try shared.addText(expr, target);
    }

    /// A CITEXT beside a value that is no such one is compared as a text.
    fn readAsText(
        self: *Typing,
        expr: *const Expr,
        own: Target,
        beside: Target,
    ) Allocator.Error!void {
        const shared = self.shared orelse return;
        if (!own.isCaseless() or beside.isCaseless() or !isTyped(beside)) return;
        const is_array = own.column_type == .array;
        const target = if (is_array) arrayOf(plain(.text)) else plain(.text);
        try shared.exprs.put(shared.arena, expr, target.toAst().?);
    }

    /// As in PostgreSQL, a text of the statement is a moment as soon as something says that it is a
    /// TIMESTAMPTZ. The time zone that the session has later does not move it. And `today` is the
    /// day of the statement.
    fn noteMoment(self: *Typing, expr: *const Expr, target: Target) Allocator.Error!void {
        const has_zone = target.column_type == .timestamptz;
        const has_words = switch (target.column_type) {
            .date, .time, .timestamp => self.source.zone_use != null,
            .interval => self.source.zone_use != null and target.modifier.range() == null and
                text_style.session.interval == .sql_standard, // It reads a sign in another way.
            else => false,
        };
        if (!has_zone and !has_words) return;
        const literal = rewrite.bare(expr);
        if (literal.* != .string_literal) return;
        const text = literal.string_literal;
        if (self.source.zone_use) |use| {
            const moment: ZoneUse.Moment = .{ .text = text, .column_type = target.column_type };
            try use.moments.append(self.arena.allocator(), moment);
        }
        if (!has_zone) return;
        if (self.shared) |shared| try shared.addMoment(literal);
    }

    /// Notes that a value depends on the time zone of the session if one of the types is a
    /// TIMESTAMPTZ and another one is a time without a zone or a text.
    fn noteMix(self: *Typing, types: []const Target) void {
        const use = self.source.zone_use orelse return;
        var has_zone = false;
        var has_none = false;
        for (types) |own| switch (own.column_type) {
            .timestamptz => has_zone = true,
            .date, .time, .timestamp, .text => has_none = true,
            else => {},
        };
        if (has_zone and has_none) use.changes_value = true;
    }

    /// Notes that a value depends on DateStyle, IntervalStyle or bytea_output of the session if it
    /// is the text of one that they are for, or the other way round.
    fn noteStyle(self: *Typing, from: Target, to: Target) void {
        const use = self.source.zone_use orelse return;
        const reads = switch (to.column_type) {
            .date, .time, .timestamp, .timestamptz, .interval => true,
            else => false,
        };
        const is_from_text = from.column_type == .text or from.column_type == .citext;
        const is_to_text = to.column_type == .text or to.column_type == .citext;
        if (is_from_text and reads or is_to_text and hasStyle(from)) use.changes_value = true;
    }

    /// Whether the session says how the text of a value is.
    fn hasStyle(target: Target) bool {
        const inner = if (target.column_type == .array) target.element() else target;
        return switch (inner.column_type) {
            .date, .timestamp, .timestamptz, .interval, .blob, .record, .range, .multirange => true,
            else => false,
        };
    }

    /// A text of the statement has to be a value of the type that it gets, also if no row needs it.
    fn checkText(self: *Typing, expr: *const Expr, target: Target) Error!void {
        if (target.modifier.enumeration != null) return self.checkLabel(expr, target);
        if (!isTyped(target) or target.column_type == .text) return;
        // The name of an object is looked up later, and an array of texts can be anything.
        const is_object = target.objectType() != null or system_function.hasObjects(target);
        if (is_object and target.objectType() != .tid) return;
        const literal = rewrite.bare(expr);
        if (literal.* != .string_literal) return;
        const value: Value = .{ .text = literal.string_literal };
        const arena = self.arena.allocator();
        // `3 4` is no INTERVAL, and it is one of DAY TO HOUR.
        const wanted = if (target.column_type == .interval) target else withoutLimits(target);
        _ = cast.cast(arena, value, wanted, .explicit) catch |err| {
            reason.pointAt(err, literal.string_literal);
            return switch (err) {
                // What is missing here can be there for the row.
                error.TypeError => {},
                else => |refused| refused,
            };
        };
    }

    /// A text of the statement has to be a value of the enum, also if no row needs it.
    fn checkLabel(self: *Typing, expr: *const Expr, target: Target) Error!void {
        const enumeration = target.modifier.enumeration orelse return;
        const text = switch (rewrite.bare(expr).*) {
            .string_literal => |text| text,
            else => return,
        };
        const is_label = if (target.column_type == .@"enum")
            enumeration.indexOf(text) != null
        else is_label: {
            const arena = self.arena.allocator();
            _ = cast.cast(arena, .{ .text = text }, withoutLimits(target), .explicit) catch |err|
                switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => break :is_label false,
                };
            break :is_label true;
        };
        if (is_label) return;
        self.source.wrong_label.* = .{
            .text = text,
            .type_name = if (target.column_type == .@"enum") enumeration.name else "",
        };
        return error.InvalidLabel;
    }

    /// If `expr` is a parameter without a type, it has this one.
    fn giveParameter(self: *Typing, expr: *const Expr, target: Target) void {
        const inner = rewrite.bare(expr);
        if (inner.* != .bind_parameter) return;
        if (inner.bind_parameter >= self.parameters.len) return;
        const parameter = &self.parameters[inner.bind_parameter];
        if (!isTyped(parameter.*)) parameter.* = withoutLength(target);
    }

    fn typesOf(
        self: *Typing,
        exprs: []const *const Expr,
        scope: *const Scope,
    ) Error![]const Target {
        const types = try self.arena.allocator().alloc(Target, exprs.len);
        for (types, exprs) |*to, expr| to.* = try self.typeOf(expr, scope);
        return types;
    }

    /// The type that all of the values get. Parameters among them get it too.
    fn oneType(self: *Typing, exprs: []const *const Expr, scope: *const Scope) Error!Target {
        return self.oneTypeFor(exprs, &.{"="}, scope);
    }

    /// `signs` are how the first value is compared with the other ones, for the message. The last
    /// is for the rest of them too.
    fn oneTypeFor(
        self: *Typing,
        exprs: []const *const Expr,
        signs: []const []const u8,
        scope: *const Scope,
    ) Error!Target {
        if (exprs.len == 0 or try self.oneRowType(exprs, signs, scope)) return untyped;
        const own = try self.typesOf(exprs, scope);
        self.noteMix(own);
        var target = own[0];
        for (own[1..], 0..) |each, i| {
            const sign = signs[@min(i, signs.len - 1)];
            if (!canCompare(exprs[0], target, exprs[i + 1], each)) {
                return self.missingOperator(target, sign, each);
            }
            target = common(target, each);
        }
        for (exprs, own) |expr, each| {
            try self.give(expr, target);
            try self.readAsText(expr, each, target);
        }
        return target;
    }

    /// As `oneType` for each place of rows, as in `(a, b) = (1, 'x')`. False if they are not all
    /// rows of the same length.
    fn oneRowType(
        self: *Typing,
        exprs: []const *const Expr,
        signs: []const []const u8,
        scope: *const Scope,
    ) Error!bool {
        const first = rewrite.bare(exprs[0]);
        if (first.* != .row_constructor) return false;
        const places = first.row_constructor;
        for (exprs[1..]) |expr| {
            const row = rewrite.bare(expr);
            if (row.* != .row_constructor or row.row_constructor.len != places.len) return false;
        }
        const values = try self.arena.allocator().alloc(*const Expr, exprs.len);
        for (0..places.len) |i| {
            for (values, exprs) |*value, expr| value.* = rewrite.bare(expr).row_constructor[i];
            _ = try self.oneTypeFor(values, signs, scope);
        }
        return true;
    }

    /// As `oneType`, for values that share a place, so that they become values of this type.
    /// `what` is the name of the place in an error, or nothing.
    fn sharedType(
        self: *Typing,
        what: []const u8,
        exprs: []const *const Expr,
        scope: *const Scope,
    ) Error!Target {
        const own = try self.typesOf(exprs, scope);
        var target = if (own.len == 0) untyped else own[0];
        for (own) |each| target = common(target, each);
        for (own, exprs) |each, expr| _ = Shared.differs(each, target) catch |err| {
            // The value that a program has bound becomes what the others are, if it can.
            if (rewrite.bare(expr).* == .bind_parameter) continue;
            return Shared.refuse(err, what, own, target);
        };
        if (self.shared) |shared| try shared.add(exprs, own, target);
        self.noteMix(own);
        for (exprs) |expr| {
            try self.checkText(expr, target);
            try self.noteMoment(expr, target);
            self.giveParameter(expr, target);
        }
        return target;
    }

    /// Each argument of `rank(...) WITHIN GROUP (ORDER BY ...)` gets a type with what it is
    /// compared with.
    fn placeType(
        self: *Typing,
        expr: *const Expr,
        function: planner.AggFunc,
        scope: *const Scope,
    ) Error!Target {
        const call = &expr.ordered_set_agg;
        const count = @min(call.args.len, call.order_by.len);
        for (call.args[0..count], call.order_by[0..count]) |arg, item| {
            const own = try self.typeOf(item.expr, scope);
            const given = try self.typeOf(arg, scope);
            const both = common(own, given);
            const are_like = overload.becomes(own, both) and overload.becomes(given, both);
            if (!are_like and isTyped(own) and isTyped(given)) {
                const text = "WITHIN GROUP types {f} and {f} cannot be matched";
                const shown = .{ TypeName{ .target = own }, TypeName{ .target = given } };
                return reason.give(@as(Error, error.InvalidValue), "42804", text, shown);
            }
            _ = try self.sharedType("", &.{ item.expr, arg }, scope);
        }
        return switch (function) {
            .rank, .dense_rank => bigint,
            else => plain(.real),
        };
    }

    /// The type of a value. What an operator or a function makes of a NUMERIC(4, 2) or a VARCHAR(4)
    /// does not have to fit into it.
    fn typeOf(self: *Typing, expr: *const Expr, scope: *const Scope) Error!Target {
        const target = try self.typeWithLimits(expr, scope);
        if (self.source.sought) |sought| sought.note(expr, target);
        const is_choice = switch (expr.*) {
            .column_ref, .paren, .cast, .subquery => return target,
            .case_expr => true,
            .function_call => |call| SharedPlaces.isShared(call.name),
            else => false,
        };
        var result = withoutLimits(target);
        // One of several values of a domain is one too.
        if (is_choice) result.modifier.domain = target.modifier.domain;
        return result;
    }

    fn nameType(
        self: *Typing,
        expr: *const Expr,
        name: ast.Name,
        scope: *const Scope,
    ) Error!Target {
        const column = scope.lookUp(name);
        if (self.source.uses) |uses| try self.noteName(uses, expr, name, scope);
        if (self.source.reads) |reads| try noteRead(reads, name, scope);
        const variables = self.variables orelse
            return column orelse self.rowType(expr, name, scope);
        const place = variables.find(name) orelse
            return column orelse self.rowType(expr, name, scope);
        if (column != null) switch (variables.conflict) {
            .variable => {},
            .column => return column.?,
            .refused => {
                variables.wrong_name = name.name;
                return error.AmbiguousVariable;
            },
        };
        try variables.uses.put(variables.arena, expr, place);
        return variables.items[place].type;
    }

    fn noteRead(reads: *Reads, name: ast.Name, scope: *const Scope) Allocator.Error!void {
        const found = scope.columnNamed(name);
        if (found) |column| if (column.origin != null) return reads.note(column);
        // A list cannot name a column such as `ctid`, so all of the table has to be allowed.
        const is_hidden = found != null and hidden_column.Column.named(name.name) != null;
        if (found != null and !is_hidden) return;
        // The others can be the whole row of a table.
        const table = name.prefix orelse if (is_hidden) null else name.name;
        var next: ?*const Scope = scope;
        while (next) |inner| : (next = inner.outer) for (inner.columns) |*column| {
            const is_meant = std.mem.eql(u8, table orelse column.table, column.table);
            if (is_meant and (column.has_hidden or !is_hidden)) try reads.note(column);
        };
    }

    fn noteName(
        self: *Typing,
        uses: *Uses,
        expr: *const Expr,
        name: ast.Name,
        scope: *const Scope,
    ) Error!void {
        var use: Uses.Name = .{ .name = expr, .origin = null, .prefix = null };
        if (scope.columnNamed(name)) |column| {
            const is_clear = name.prefix != null or !isTableName(column.table) or
                column.table.len == 0 or !scope.hasMoreThan(column.table);
            use.origin = column.origin;
            if (!is_clear) use.prefix = column.table;
        }
        try uses.names.append(self.arena.allocator(), use);
    }

    /// `u` and `u.*` are a whole row of `FROM users u`, if no column has the name.
    fn rowType(
        self: *Typing,
        expr: *const Expr,
        name: ast.Name,
        scope: *const Scope,
    ) Error!Target {
        if (name.is_field) {
            const arena = self.arena;
            const row = try arena.create(Expr, .{ .column_ref = .{ .name = name.prefix.? } });
            const field = try arena.create(Expr, .{ .field = .{ .row = row, .name = name.name } });
            const own = try self.fieldType(expr, row, name.name, scope);
            const shared = self.shared orelse return own;
            if (!shared.row_calls.contains(expr)) try shared.rows.put(shared.arena, expr, field);
            return own;
        }
        const is_star = std.mem.eql(u8, name.name, "*");
        const table = if (is_star) name.prefix else if (name.prefix == null) name.name else null;
        const alias = table orelse {
            return if (is_star) untyped else self.typeOfRowCall(expr, name, scope);
        };
        const columns = scope.columnsOf(alias);
        if (columns.len == 0) return untyped;
        if (self.shared) |shared| {
            try shared.rows.put(shared.arena, expr, try self.rowOf(alias, columns));
        }
        return self.typeOfRow(alias, columns);
    }

    /// `u.full_name` for a table `u` without such a column.
    fn typeOfRowCall(
        self: *Typing,
        expr: *const Expr,
        name: ast.Name,
        scope: *const Scope,
    ) Error!Target {
        if (scope.columnsOf(name.prefix.?).len == 0) return untyped;
        const row = try self.arena.create(Expr, .{ .column_ref = .{ .name = name.prefix.? } });
        if (try self.callWith(expr, row, name.name, scope)) |own| return own;
        const text = "column {s}.{s} does not exist";
        const args = .{ name.prefix.?, name.name };
        return reason.give(error.InvalidValue, "42703", text, args);
    }

    /// The type of the function that takes the row, if there is one with the name.
    fn callWith(
        self: *Typing,
        expr: *const Expr,
        row: *const Expr,
        name: []const u8,
        scope: *const Scope,
    ) Error!?Target {
        const own = self.source.catalog;
        const found = schema.findOfRow(own, self.arena.allocator(), name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        if (found.len == 0) return null;
        const uses = self.source.uses;
        const given = given: {
            self.source.uses = null; // What the row names has been noted.
            defer self.source.uses = uses;
            break :given try self.typeOf(row, scope);
        };
        if (given.column_type != .record or given.modifier.composite == null) return null;
        const function = for (found) |function| {
            if (!given.isOtherOwn(function.parameters[0].type)) break function;
        } else return null;
        if (uses) |all| {
            // `nameType` has noted it as the name of a column.
            for (all.names.items, 0..) |use, i| if (use.name == expr) {
                _ = all.names.orderedRemove(i);
                break;
            };
            try all.row_calls.append(self.arena.allocator(), name);
        }
        if (self.shared) |shared| {
            const call: Shared.RowCall = .{ .name = function.name, .row = row };
            try shared.row_calls.put(shared.arena, expr, call);
        }
        return try self.resultOf(function);
    }

    /// The type of the rows of a table of a query. Those of a subquery have none with a name.
    fn typeOfRow(self: *Typing, table: []const u8, columns: []const Column) Error!Target {
        const first = for (columns) |*column| {
            if (std.mem.eql(u8, column.table, table)) break column;
        } else unreachable; // SAFETY: `columnsOf` has found one.
        if (first.of_table.len == 0) return plain(.record);
        return self.rowTypeNamed(first.of_table);
    }

    /// The type of the rows of a table, or a composite type.
    fn rowTypeNamed(self: *Typing, name: []const u8) Error!Target {
        const own = self.source.catalog;
        const composite = own.findComposite(name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else plain(.record);
        const found = composite orelse own.findRowType(name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else plain(.record);
        return if (found) |row| row.target() else plain(.record);
    }

    /// The type of `(row).name`.
    fn fieldType(
        self: *Typing,
        expr: *const Expr,
        row: *const Expr,
        name: []const u8,
        scope: *const Scope,
    ) Error!Target {
        const fields = try self.fieldsOfRow(row, name, scope) orelse return untyped;
        for (fields) |*field| if (std.mem.eql(u8, field.name, name)) {
            if (self.source.uses) |uses| if (self.composite_name) |of| {
                try uses.fields.append(self.arena.allocator(), .{ .of = of, .name = name });
            };
            return field.type;
        };
        if (self.composite_name) |type_name| {
            if (try self.callWith(expr, row, name, scope)) |own| return own;
            const text = "column \"{s}\" not found in data type {s}";
            return reason.give(error.InvalidValue, "42703", text, .{ name, type_name });
        }
        self.source.wrong_label.* = .{ .text = name, .type_name = "" };
        return error.NoField;
    }

    /// The columns of the row before `.name`. Null if nobody knows them.
    fn fieldsOfRow(
        self: *Typing,
        row: *const Expr,
        name: []const u8,
        scope: *const Scope,
    ) Error!?[]const Column {
        const own = try self.typeOf(row, scope);
        self.composite_name = null;
        if (own.column_type != .record and isTyped(own)) {
            const text = "column notation .{s} applied to type {f}, which is not a composite type";
            const type_name: TypeName = .{ .target = own };
            return reason.give(error.InvalidValue, "42809", text, .{ name, type_name });
        }
        const fields = try self.fieldsOfType(own) orelse return self.fieldsOf(row, scope);
        self.composite_name = own.modifier.composite.?.name;
        return fields;
    }

    /// The columns of a row whose type has a name.
    fn fieldsOfType(self: *Typing, target: Target) Allocator.Error!?[]const Column {
        const composite = target.modifier.composite orelse return null;
        if (target.column_type != .record) return null;
        const columns = try self.arena.allocator().alloc(Column, composite.fields.len);
        for (columns, composite.fields) |*column, *field| {
            column.* = .{ .name = field.name, .type = field.type };
        }
        return columns;
    }

    /// The columns of a row, or of the rows in an array, if the expression says which it has.
    fn fieldsOf(self: *Typing, expr: *const Expr, scope: *const Scope) Error!?[]const Column {
        const arena = self.arena.allocator();
        switch (rewrite.bare(expr).*) {
            .column_ref => |name| {
                if (scope.columnNamed(name)) |found| return found.fields;
                const is_star = std.mem.eql(u8, name.name, "*");
                const table = (if (is_star) name.prefix else name.name) orelse return null;
                var fields: std.ArrayList(Column) = .empty;
                for (scope.columnsOf(table)) |*column| {
                    if (std.mem.eql(u8, column.table, table)) try fields.append(arena, column.*);
                }
                return fields.items;
            },
            .array_constructor => |elements| {
                return if (elements.len > 0) self.fieldsOf(elements[0], scope) else null;
            },
            .function_call => |call| {
                const is_list = std.ascii.eqlIgnoreCase(call.name, "array_agg");
                if (is_list and call.args.len == 1) return self.fieldsOf(call.args[0], scope);
                if (try set_function.fieldsOf(arena, call.name)) |fields| return fields;
                const functions = self.source.catalog;
                const is_open = call.overload == .open;
                const types = if (is_open) try self.typesOf(call.args, scope) else &.{};
                const own = rewrite.bare(expr); // Without parentheses around the call.
                const function = try self.functionFor(own, &.of(own), types) orelse return null;
                if (!function.givesRows()) return null;
                return function_rows.columnsOf(functions, arena, function) catch |err|
                    if (err == error.OutOfMemory) error.OutOfMemory else null;
            },
            .row_constructor => |values| {
                const types = self.row_types.get(rewrite.bare(expr)) orelse
                    try self.typesOf(values, scope);
                var fields: std.ArrayList(Column) = .empty;
                for (types, values) |own, value| {
                    const is_open = own.column_type == .record and own.modifier.composite == null;
                    const inner = if (is_open) try self.fieldsOf(value, scope) else null;
                    // `u.*` stands for each of its columns.
                    const is_star = value.* == .column_ref and
                        std.mem.eql(u8, value.column_ref.name, "*");
                    if (is_star) {
                        try fields.appendSlice(arena, inner orelse return null);
                    } else try fields.append(arena, .{ .name = "", .type = own, .fields = inner });
                }
                for (fields.items, 1..) |*field, number| {
                    field.name = try std.fmt.allocPrint(arena, "f{d}", .{number});
                }
                return fields.items;
            },
            // The record of a function in PL/pgSQL.
            .record => |record| {
                const types = try self.typesOf(record.values, scope);
                const fields = try arena.alloc(Column, types.len);
                var names: record_mod.Names = .{ .rest = record.names };
                for (fields, types) |*field, own| {
                    field.* = .{ .name = try arena.dupe(u8, names.next()), .type = own };
                }
                return fields;
            },
            .field => |field| {
                const outer = try self.fieldsOf(field.row, scope) orelse return null;
                for (outer) |*own| if (std.mem.eql(u8, own.name, field.name)) return own.fields;
                return null;
            },
            else => return null,
        }
    }

    /// The columns as a row, or NULL where an outer join has none.
    fn rowOf(self: *Typing, table: []const u8, columns: []const Column) Error!*const Expr {
        const arena = self.arena;
        const gpa = arena.allocator();
        var names: std.ArrayList([]const u8) = .empty;
        var values: std.ArrayList(*const Expr) = .empty;
        var key: ?[]const u8 = null;
        for (columns) |*column| {
            if (!std.mem.eql(u8, column.table, table)) continue;
            // The statement can live longer than the table that the name is from.
            const own_name = try gpa.dupe(u8, column.name);
            try names.append(gpa, own_name);
            const name: ast.Name = .{ .prefix = table, .name = own_name };
            try values.append(gpa, try arena.create(Expr, .{ .column_ref = name }));
            if (key == null and column.is_not_null) key = own_name;
        }
        const first = for (columns) |*column| {
            if (std.mem.eql(u8, column.table, table)) break column;
        } else unreachable; // SAFETY: `columnsOf` has found one.
        const all_names = try record_mod.joinNames(gpa, names.items);
        if (first.source) |source| if (hasTwice(names.items)) {
            return self.shared.?.wholeRow(table, source, all_names);
        };
        const row = try arena.create(Expr, .{ .record = .{
            .names = all_names,
            .values = values.items,
        } });
        if (!first.is_optional) return row;
        if (key == null and first.has_hidden) key = hiddenKeyOf(names.items);
        if (key == null) if (first.source) |source| {
            try self.shared.?.marked.put(self.shared.?.arena, source, {});
            key = row_mark;
        };
        const mark: ast.Name = .{ .prefix = table, .name = key orelse return row };
        const is_missing = try arena.create(Expr, .{ .is_null = .{
            .expr = try arena.create(Expr, .{ .column_ref = mark }),
        } });
        return arena.create(Expr, .{ .case_expr = .{
            .when_clauses = try gpa.dupe(ast.WhenClause, &.{.{
                .condition = is_missing,
                .result = try arena.create(Expr, .null_literal),
            }}),
            .else_expr = row,
        } });
    }

    fn hasTwice(names: []const []const u8) bool {
        return for (names, 1..) |name, next| {
            for (names[next..]) |other| if (std.ascii.eqlIgnoreCase(name, other)) return true;
        } else false;
    }

    /// A hidden column of a table with these columns, which every row has.
    fn hiddenKeyOf(names: []const []const u8) ?[]const u8 {
        const key = @tagName(hidden_column.Column.ctid);
        return for (names) |name| {
            // A file of an earlier version can have such a table.
            if (std.ascii.eqlIgnoreCase(name, key)) break null;
        } else key;
    }

    fn typeWithLimits(self: *Typing, expr: *const Expr, scope: *const Scope) Error!Target {
        switch (expr.*) {
            .integer_literal => |number| return typeOfNumber(number),
            .float_literal => return plain(.real),
            .numeric_literal => return plain(.numeric),
            .blob_literal => return plain(.blob),
            .extended_literal => |bytes| return extended.Kind.ofValue(bytes).target(0),
            .boolean_literal => return plain(.boolean),
            .string_literal, .null_literal, .column_default => return untyped,
            .column_ref => |name| return self.nameType(expr, name, scope),
            .bind_parameter => |i| {
                return if (i < self.parameters.len) self.parameters[i] else untyped;
            },
            .paren => |inner| return self.typeOf(inner, scope),
            .unary_op => |unary| switch (unary.op) {
                .negate => {
                    const operand = try self.typeOf(unary.operand, scope);
                    // The lowest INTEGER is a number that has no positive one beside it.
                    if (unary.operand.* != .integer_literal) return self.noteSize(expr, operand);
                    return typeOfNumber(-unary.operand.integer_literal);
                },
                .not => {
                    try self.condition(unary.operand, scope, "NOT");
                    return plain(.boolean);
                },
                .bitwise_not => {
                    const own = try self.typeOf(unary.operand, scope);
                    const operand = self.typeWith(unary.operand, own, integer);
                    if (bits_function.isOwn(operand)) return bits_function.bit;
                    if (mac_address.isOwn(operand)) return operand;
                    return if (operand.column_type == .cidr) plain(.inet) else operand;
                },
            },
            .binary_op => |binary| {
                return switch (binary.op) {
                    .concat => self.joinType(expr, scope),
                    .left_shift, .right_shift => self.shiftType(expr, scope),
                    else => self.operatorType(expr, scope),
                };
            },
            .cast => |conversion| {
                const target: Target = .fromAst(conversion.target_type, conversion.modifier);
                const own = try self.typeOf(conversion.expr, scope);
                if (try self.ownCast(own, target, .explicit)) |found| {
                    try self.useCast(conversion.expr, own, found);
                    return target;
                }
                const is_there = range_function.canCast(own, target) and
                    bits_function.canCast(own, target) and
                    mac_address.canCast(own, target) and money.canCast(own, target) and
                    point.canCast(own, target) and log_place.canCast(own, target);
                if (own.isOtherOwn(target) or own.isNoEnumOf(target) or !is_there) {
                    const text = "cannot cast type {f} to {f}";
                    const from: TypeName = .{ .target = own };
                    const to: TypeName = .{ .target = target };
                    return reason.give(error.InvalidValue, "42846", text, .{ from, to });
                }
                if (own.isCode() and target.column_type == .integer) {
                    if (self.shared) |shared| {
                        try shared.names.put(shared.arena, conversion.expr, "char_number");
                    }
                    return target;
                }
                try self.checkText(conversion.expr, target);
                try self.noteMoment(conversion.expr, target);
                self.noteMix(&.{ own, target });
                self.noteStyle(own, target);
                if (system_function.inputFunction(target)) |name| {
                    const is_place = target.objectType() == .tid;
                    self.giveParameter(conversion.expr, if (is_place) target else plain(.text));
                    const is_text = !isTyped(own) or own.column_type == .text;
                    if (self.shared) |shared| if (is_text) {
                        try shared.names.put(shared.arena, conversion.expr, name);
                    };
                    return target;
                }
                self.giveParameter(conversion.expr, target);
                if (target.objectType() != null) {
                    try self.readNames(conversion.expr, own, target);
                }
                if (target.isText()) try self.showNames(conversion.expr, own, scope);
                if (target.column_type != .array or !own.beginsAtZero()) return target;
                if (target.modifier.element != .integer) return own;
                var result = target;
                result.modifier.scale = catalog.TypeModifier.from_zero;
                return result;
            },
            .case_expr => |case| return self.caseType(&case, scope),
            .subquery => |subquery| {
                const columns = try self.query(subquery, scope);
                return if (columns.len > 0) columns[0].type else untyped;
            },
            .array_subquery => |subquery| {
                const columns = try self.query(subquery, scope);
                return arrayOf(if (columns.len > 0) columns[0].type else untyped);
            },
            .function_call => |call| {
                if (call.is_operator) if (try self.signType(expr, scope)) |target| return target;
                if (call.filter_clause) |filter| try self.condition(filter, scope, "FILTER");
                for (call.order_by) |item| _ = try self.typeOf(item.expr, scope);
                if (enum_functions.has(call.name)) return self.rangeType(expr, scope);
                if (json_fields.Function.find(call.name)) |function| {
                    return self.rowFromJson(expr, function, scope);
                }
                return self.callType(expr, call.name, call.args, scope);
            },
            .window_function => |call| {
                if (call.filter_clause) |filter| try self.condition(filter, scope, "FILTER");
                _ = try self.typesOf(call.partition_by, scope);
                for (call.order_by) |item| _ = try self.typeOf(item.expr, scope);
                if (call.frame) |frame| {
                    const found, _ = window_name.ofCall(self.windows, &call);
                    try self.frameTypes(frame, found.window.order_by, scope);
                }
                return self.callType(expr, call.name, call.args, scope);
            },
            .ordered_set_agg => |call| {
                if (call.filter_clause) |filter| try self.condition(filter, scope, "FILTER");
                for (call.order_by) |item| _ = try self.typeOf(item.expr, scope);
                const types = try self.typesOf(call.args, scope);
                if (planner.orderedSetFromName(call.name)) |function| {
                    if (function.isHypothetical()) return self.placeType(expr, function, scope);
                }
                for (call.args, types) |arg, own| {
                    if (isTyped(own)) continue;
                    self.giveParameter(arg, plain(.real));
                    try self.checkText(arg, plain(.real));
                    if (self.shared) |shared| try shared.add(&.{arg}, &.{own}, plain(.real));
                }
                const key = if (call.order_by.len > 0)
                    try self.typeOf(call.order_by[0].expr, scope)
                else
                    untyped;
                const is_between = std.ascii.eqlIgnoreCase(call.name, "percentile_cont");
                const is_length = key.column_type == .interval;
                const result = if (is_between and !is_length) plain(.real) else key;
                // A list of parts gives a list of values.
                const has_list = types.len > 0 and types[0].column_type == .array;
                return if (has_list) arrayOf(result) else result;
            },
            .array_constructor => |elements| {
                return arrayOf(try self.sharedType("ARRAY", elements, scope));
            },
            .array_subscript => |subscript| {
                const array = try self.typeOf(subscript.array, scope);
                if (array.column_type == .jsonb) {
                    try self.typeSteps(subscript.places, scope);
                    return plain(.jsonb);
                }
                if (hstore_function.isOwn(array)) {
                    try self.typeKey(subscript.places, scope);
                    return plain(.text);
                }
                if (point.isOwn(array)) {
                    if (try self.typePlaces(subscript.places, scope)) return point.refuseSlices();
                    return plain(.real);
                }
                const is_letter = isLetter(array, subscript.places);
                if (!is_letter) try checkArray(array);
                const has_slice = try self.typePlaces(subscript.places, scope);
                if (is_letter) {
                    if (self.shared) |shared| try shared.letters.put(shared.arena, expr, {});
                    return plain(.text);
                }
                if (self.shared) |shared| if (array.beginsAtZero()) {
                    try shared.subscripts.put(shared.arena, expr, {});
                };
                return if (has_slice) withoutLimits(array) else elementOf(array);
            },
            .part_change => {
                const whole = &expr.part_change.whole.*;
                const is_new = whole.* == .null_literal;
                const known = if (is_new) self.new_values.get(whole) else null;
                return self.changeType(expr, known orelse try self.typeOf(whole, scope), scope);
            },
            .row_constructor => |values| {
                const types = try self.typesOf(values, scope);
                try self.row_types.put(self.arena.allocator(), expr, types);
                return plain(.record);
            },
            .record => |record| {
                _ = try self.typesOf(record.values, scope);
                return plain(.record);
            },
            .field => |field| return self.fieldType(expr, field.row, field.name, scope),
            else => {
                try self.conditionTypes(expr, scope);
                return plain(.boolean);
            },
        }
    }

    /// The type of a value with a change in a part of it. `whole` is the one of the value.
    fn changeType(
        self: *Typing,
        expr: *const Expr,
        whole: Target,
        scope: *const Scope,
    ) Error!Target {
        const change = &expr.part_change;
        var column = self.changedColumn(expr);
        var holder: part_change.Holder = .{ .column = column };
        var target = whole;
        const kinds = try self.arena.allocator().alloc(Shared.PartKind, change.steps.len);
        for (kinds, change.steps) |*kind, step| switch (step) {
            .field => |*field| {
                const own = try part_change.fieldType(target, field.name, column);
                const composite = target.modifier.composite;
                kind.* = .{ .field = if (composite) |of| of.names else "" };
                holder = .{ .field = field.name };
                column = field.name;
                target = own;
            },
            .elements, .keys, .key => |places| if (target.column_type == .jsonb) {
                kind.* = .keys;
                try self.typeSteps(places, scope);
            } else if (hstore_function.isOwn(target)) {
                kind.* = .key;
                try self.typeKey(places, scope);
                holder = .{ .column = column };
                target = plain(.text);
            } else {
                kind.* = .elements;
                try checkArray(target);
                const has_slice = try self.typePlaces(places, scope);
                holder = .{ .column = column };
                if (isTyped(target) and !has_slice) target = target.element();
            },
        };
        if (self.shared) |shared| try shared.part_changes.put(shared.arena, expr, kinds);
        const own = try self.typeOf(change.value, scope);
        try part_change.check(holder, own, target);
        try self.checkText(change.value, target);
        try self.put(change.value, own, .{ .type = target });
        return whole;
    }

    /// The name of the column that a change is in.
    fn changedColumn(self: *const Typing, expr: *const Expr) []const u8 {
        var whole = expr;
        while (whole.* == .part_change) whole = whole.part_change.whole;
        return switch (whole.*) {
            .column_ref => |name| name.name,
            else => self.new_names.get(whole) orelse "",
        };
    }

    /// The type and the name of the column that gets a value in a new row, for a change in a part
    /// of it.
    fn noteNewValue(
        self: *Typing,
        value: *const Expr,
        name: []const u8,
        target: Target,
    ) Error!void {
        if (value.* != .part_change) return;
        var whole = value;
        while (whole.* == .part_change) whole = whole.part_change.whole;
        try self.new_values.put(self.arena.allocator(), whole, target);
        try self.new_names.put(self.arena.allocator(), whole, name);
    }

    /// What the expressions inside a condition are.
    fn conditionTypes(self: *Typing, expr: *const Expr, scope: *const Scope) Error!void {
        switch (expr.*) {
            .between => |between| {
                const exprs: [3]*const Expr = .{ between.expr, between.low, between.high };
                _ = try self.oneTypeFor(&exprs, &.{ ">=", "<=" }, scope);
            },
            .in_list => |in| {
                if (in.list[0].* == .subquery) return self.inQuery(expr, scope);
                const values = try self.arena.allocator().alloc(*const Expr, in.list.len + 1);
                values[0] = in.expr;
                @memcpy(values[1..], in.list);
                _ = try self.oneType(values, scope);
            },
            .is_null => |is_null| _ = try self.typeOf(is_null.expr, scope),
            .is_distinct_from => |two| {
                if (two.is_truth) return self.condition(two.left, scope, two.truth());
                _ = try self.oneType(&.{ two.left, two.right }, scope);
            },
            .is_json => |is_json| {
                const own = try self.typeOf(is_json.expr, scope);
                self.giveParameter(is_json.expr, plain(.text));
                if (isTyped(own) and !json_function.isDocumentType(own.column_type)) {
                    const text = "cannot use type {f} in IS JSON predicate";
                    const name: TypeName = .{ .target = own };
                    return reason.give(error.InvalidValue, "42804", text, .{name});
                }
            },
            .like => |like| {
                const own = try self.typeOf(like.expr, scope);
                const pattern = try self.typeOf(like.pattern, scope);
                const is_bound = isBound(like.expr) or isBound(like.pattern);
                if (!like.similar and !is_bound and !canBeLike(own, pattern)) {
                    return self.missingOperator(own, like.sign(), pattern);
                }
                self.giveParameter(like.expr, plain(.text));
                self.giveParameter(like.pattern, plain(.text));
                if (pattern.column_type != .citext) return;
                // Beside one of these, a text of the statement is one too.
                if (self.shared) |shared| try shared.addText(like.expr, pattern);
            },
            .exists => |exists| _ = try self.query(exists.subquery, scope),
            inline .any, .all => |each| {
                try self.quantifiedTypes(each.expr, each.op, each.array, scope);
            },
            else => unreachable, // `typeOf` has the others.
        }
    }

    /// `value op ANY (list)`, where the list is an array or the only column of a query.
    fn quantifiedTypes(
        self: *Typing,
        value_expr: *const Expr,
        op: ast.BinaryOp,
        list: *const Expr,
        scope: *const Scope,
    ) Error!void {
        const value = try self.typeOf(value_expr, scope);
        const array = if (list.* == .array_subquery) array: {
            const columns = try self.query(list.array_subquery, scope);
            const column = if (columns.len > 0) columns[0].type else untyped;
            if (column.column_type != .array) break :array arrayOf(column);
            // An array of a row is compared with the value, and not its elements.
            if (isTyped(value) and
                (value.column_type != .array or !areComparable(value, column)))
            {
                return self.missingOperator(value, op.sign(), column);
            }
            return self.give(value_expr, withoutLimits(column));
        } else try self.typeOf(list, scope);
        try checkList(array);
        const is_known = isTyped(value) and !value.isOtherText(array);
        if (is_known and !canCompare(value_expr, arrayOf(value), list, array)) {
            return self.missingOperator(value, op.sign(), elementOf(array));
        }
        try self.give(list, arrayOf(value));
        try self.give(value_expr, elementOf(array));
        try self.readAsText(list, array, value);
        try self.readAsText(value_expr, value, elementOf(array));
    }

    /// `expr IN (SELECT ...)`, where `expr` can be a row.
    fn inQuery(self: *Typing, in: *const Expr, scope: *const Scope) Error!void {
        const wanted = rewrite.bare(in.in_list.expr);
        const is_row = wanted.* == .row_constructor;
        const fields = if (is_row) wanted.row_constructor else &.{in.in_list.expr};
        const own = try self.typesOf(fields, scope);
        const columns = try self.query(in.in_list.list[0].subquery, scope);
        if (columns.len != fields.len) return; // The analyzer refuses it.
        const are_texts = try self.arena.allocator().alloc(bool, columns.len);
        for (are_texts, fields, own, columns) |*is_text, field, each, *column| {
            self.noteMix(&.{ each, column.type });
            const is_fit = is_row or isBound(field) or areComparable(each, column.type);
            if (!is_fit) {
                return self.missingOperator(each, "=", column.type);
            }
            try self.give(field, column.type);
            try self.readAsText(field, each, column.type);
            is_text.* = column.type.isCaseless() and isTyped(each) and !each.isCaseless();
        }
        if (std.mem.findScalar(bool, are_texts, true) == null) return;
        if (self.shared) |shared| try shared.text_lists.put(shared.arena, in, are_texts);
    }

    fn caseType(
        self: *Typing,
        case: *const @FieldType(Expr, "case_expr"),
        scope: *const Scope,
    ) Error!Target {
        const arena = self.arena.allocator();
        var conditions: std.ArrayList(*const Expr) = .empty;
        var results: std.ArrayList(*const Expr) = .empty;
        if (case.operand) |operand| try conditions.append(arena, operand);
        // PostgreSQL begins with this one too, which matters for a CHAR beside a TEXT.
        if (case.else_expr) |result| try results.append(arena, result);
        for (case.when_clauses) |when| {
            try conditions.append(arena, when.condition);
            try results.append(arena, when.result);
            if (case.operand == null) try self.condition(when.condition, scope, "CASE/WHEN");
        }
        _ = try self.oneType(conditions.items, scope);
        const target = try self.sharedType("CASE", results.items, scope);
        // Without an ELSE, there is a NULL.
        return if (case.else_expr == null) target.withoutDomain() else target;
    }

    /// The type of `left || right`.
    fn joinType(self: *Typing, join: *const Expr, scope: *const Scope) Error!Target {
        const left = join.binary_op.left;
        const right = join.binary_op.right;
        var a = try self.typeOf(left, scope);
        var b = try self.typeOf(right, scope);
        if (a.column_type == .array or b.column_type == .array) {
            const are_alike = canBeJoined(a, b) and !a.isOtherOwn(b) and !a.isOtherText(b);
            if (!are_alike) return self.missingOperator(a, "||", b);
            // The operator does this for the other types, whose values know them.
            if (!isTyped(a) and hasOwnKind(b)) {
                try self.give(left, b);
                a = b;
            } else if (!isTyped(b) and hasOwnKind(a)) {
                try self.give(right, a);
                b = a;
            }
            if (a.column_type == .array) self.giveParameter(right, a);
            if (b.column_type == .array) self.giveParameter(left, b);
            if (self.shared) |shared| try shared.addJoin(join, a, b);
            return joinedArray(a, b);
        }
        if (range_function.isRange(a) and range_function.isRange(b)) {
            return self.missingOperator(a, "||", b);
        }
        const sides: Sides = .{ .left = left, .right = right, .a = a, .b = b };
        if (try self.hstoreType(.concat, &sides)) |own| return own;
        if (try self.bitsType(.concat, &sides)) |own| return own;
        for ([_]Target{ a, b }, [_]Target{ b, a }) |own, beside| {
            const is_text = beside.column_type == .text or beside.column_type == .citext;
            if (bits_function.isOwn(own) and !is_text) return self.missingOperator(a, "||", b);
        }
        if (try self.vectorBeside(&sides)) |kind| return kind.target(0);
        // Beside a text, any other value becomes one too.
        for ([_]*const Expr{ left, right }, [_]Target{ a, b }) |side, own| {
            const shared = self.shared orelse break;
            if (own.column_type != .extended) continue;
            try shared.exprs.put(shared.arena, side, plain(.text).toAst().?);
        }
        self.noteMix(&.{ a, b, plain(.text) });
        const is_text = a.column_type != .blob and b.column_type != .blob;
        if (is_text) for ([_]Target{ a, b }) |own| self.noteStyle(own, plain(.text));
        try self.showNames(left, a, scope);
        try self.showNames(right, b, scope);
        const own: ColumnType = if (isTyped(a)) a.column_type else b.column_type;
        const is_same = a.column_type == b.column_type or !isTyped(a) or !isTyped(b);
        const is_kept = switch (own) {
            .blob, .jsonb, .tsvector, .tsquery => true,
            else => false,
        };
        const joined = if (is_kept and is_same) own else .text;
        self.giveParameter(left, plain(joined));
        self.giveParameter(right, plain(joined));
        return plain(joined);
    }

    /// The two sides of an operator.
    const Sides = struct {
        left: *const Expr,
        right: *const Expr,
        /// The types of the two.
        a: Target,
        b: Target,
    };

    fn sidesOf(
        self: *Typing,
        left: *const Expr,
        right: *const Expr,
        scope: *const Scope,
    ) Error!Sides {
        const a = try self.typeOf(left, scope);
        const b = try self.typeOf(right, scope);
        return .{ .left = left, .right = right, .a = a, .b = b };
    }

    /// The type of an operator that the parser makes a function of, or null if the function gets
    /// its type as any other one.
    fn signType(self: *Typing, expr: *const Expr, scope: *const Scope) Error!?Target {
        const call = expr.function_call;
        const trigram = trigramFunction(call.name);
        const network = network_function.signOfFunction(call.name);
        const of_range = range_function.signOfFunction(call.name);
        const of_vector = vector_function.signOfFunction(call.name);
        const has_function = trigram == null and network == null and of_range == null;
        const is_same = call.is_operator and std.mem.eql(u8, call.name, point.same_function);
        if (has_function and of_vector == null and !is_same) return null;
        const sides = try self.sidesOf(call.args[0], call.args[1], scope);
        if (is_same) {
            if (!point.areOwn(sides.a, sides.b)) {
                return self.missingOperator(sides.a, "~=", sides.b);
            }
            const own = extended.Kind.point.target(0);
            for (call.args) |side| try self.give(side, own);
            return plain(.boolean);
        }
        if (of_vector) |sign| return try self.vectorDistance(expr, sign, &sides) orelse
            self.missingOperator(sides.a, sign, sides.b);
        if (std.mem.eql(u8, call.name, "tsquery_phrase")) {
            if (try self.pointDistance(expr, &sides)) |target| return target;
            if (try self.vectorDistance(expr, "<->", &sides)) |target| return target;
        }
        if (of_range) |sign| if (try self.rangeSignType(sign, &sides)) |target| return target;
        const own = if (network) |sign|
            try self.networkType(sign, &sides)
        else if (trigram == null)
            return self.missingOperator(sides.a, of_range.?, sides.b)
        else own: {
            const has_other_meaning = std.mem.eql(u8, trigram.?, "similarity_dist");
            break :own try self.trigramType(expr, trigram.?, &sides, has_other_meaning);
        };
        if (own) |target| return target;
        if (network == null and call.args.len == 2) {
            const fits = (!isTyped(sides.a) or sides.a.column_type == .tsquery) and
                (!isTyped(sides.b) or sides.b.column_type == .tsquery);
            if (!fits) return self.missingOperator(sides.a, "<->", sides.b);
        }
        const result = function_results.get(call.name).?;
        return try self.resultType(call.name, result, call.args, &.{ sides.a, sides.b });
    }

    /// The type of the vectors at the sides of an operator, which both get. Null if there is none.
    fn vectorBeside(self: *Typing, sides: *const Sides) Error!?extended.Kind {
        var kind: ?extended.Kind = null;
        for ([_]Target{ sides.a, sides.b }) |side| {
            if (!isTyped(side)) continue;
            if (side.column_type != .extended) return null;
            const own = side.extendedKind() orelse return null;
            if (!own.isVector()) return null;
            kind = if (kind) |other| own.beside(other) else own;
        }
        const own = kind orelse return null;
        for ([_]*const Expr{ sides.left, sides.right }) |side| try self.give(side, own.target(0));
        return own;
    }

    /// The type of `h -> 'key'` and its like. Null if there is no such operator between the two, or
    /// if none of them is an `hstore`.
    fn hstoreType(self: *Typing, op: ast.BinaryOp, sides: *const Sides) Error!?Target {
        const operator = hstore_function.find(op, sides.a, sides.b) orelse return null;
        try self.give(sides.left, operator.left);
        try self.give(sides.right, operator.right);
        return operator.result;
    }

    /// The type of an operator with bits, the address of a card, MONEY or a place in the log at one
    /// side. Null if there is no such operator.
    fn bitsType(self: *Typing, op: ast.BinaryOp, sides: *const Sides) Error!?Target {
        const target = bits_function.resultOf(op, sides.a, sides.b) orelse
            mac_address.resultOf(op, sides.a, sides.b) orelse
            money.resultOf(op, sides.a, sides.b) orelse
            point.resultOf(op, sides.a, sides.b) orelse
            log_place.resultOf(op, sides.a, sides.b) orelse return null;
        const is_shift = op == .left_shift or op == .right_shift;
        if (is_shift and !point.areOwn(sides.a, sides.b)) {
            try self.give(sides.right, integer);
            return target;
        }
        // A text beside a value of the type becomes one too.
        if (!isTyped(sides.a)) try self.give(sides.left, withoutLength(sides.b));
        if (!isTyped(sides.b)) try self.give(sides.right, withoutLength(sides.a));
        return target;
    }

    /// The type of an operator with a type of an extension at one side. Null for a comparison of
    /// two that can be compared, and for other types.
    fn extendedSignType(self: *Typing, op: ast.BinaryOp, sides: *const Sides) Error!?Target {
        if (try self.bitsType(op, sides)) |target| return target;
        if (op == .@"and" or op == .@"or") return null;
        if (point.areOwn(sides.a, sides.b)) {
            return self.missingOperator(sides.a, op.sign(), sides.b);
        }
        const is_own = hstore_function.isOwn(sides.a) or hstore_function.isOwn(sides.b);
        if (!is_own) return self.vectorSignType(op, sides);
        if (try self.hstoreType(op, sides)) |target| return target;
        const is_equality = op == .equal or op == .not_equal;
        if (is_equality and areComparable(sides.a, sides.b)) return null;
        return self.missingOperator(sides.a, op.sign(), sides.b);
    }

    /// As `extendedSignType`, for vectors.
    fn vectorSignType(self: *Typing, op: ast.BinaryOp, sides: *const Sides) Error!?Target {
        if (sides.a.column_type != .extended and sides.b.column_type != .extended) return null;
        switch (op) {
            .add, .subtract, .multiply => {
                if (try self.vectorBeside(sides)) |kind| return kind.target(0);
            },
            .equal,
            .not_equal,
            .less_than,
            .greater_than,
            .less_than_or_equal,
            .greater_than_or_equal,
            => {
                const left = sides.a.extendedKind() orelse return null;
                const right = sides.b.extendedKind() orelse return null;
                const shared = self.shared orelse return null;
                const beside = left.beside(right) orelse return null;
                const target = beside.target(0).toAst().?;
                if (left == right) return null;
                for ([_]*const Expr{ sides.left, sides.right }) |side| {
                    try shared.exprs.put(shared.arena, side, target);
                }
                return null;
            },
            else => {},
        }
        return self.missingOperator(sides.a, op.sign(), sides.b);
    }

    /// The type of `a <-> b` between two points. Null if none of the two is one.
    fn pointDistance(self: *Typing, expr: *const Expr, sides: *const Sides) Error!?Target {
        if (!point.areOwn(sides.a, sides.b)) return null;
        const own = extended.Kind.point.target(0);
        for ([_]*const Expr{ sides.left, sides.right }) |side| try self.give(side, own);
        if (self.shared) |shared| {
            try shared.operators.put(shared.arena, expr, point.distance_function);
        }
        return plain(.real);
    }

    /// The type of `a <-> b` and its like, or null if none of the two is a vector.
    fn vectorDistance(
        self: *Typing,
        expr: *const Expr,
        sign: []const u8,
        sides: *const Sides,
    ) Error!?Target {
        const kind = try self.vectorBeside(sides) orelse return null;
        const name = vector_function.distanceOf(sign, kind);
        const arena = self.arena.allocator();
        const own = extension.operatorFunction(self.source.catalog, arena, name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        if (self.source.operators) |list| try list.append(arena, name);
        if (self.shared) |shared| {
            const kept = try shared.arena.dupe(u8, own orelse return null);
            try shared.operators.put(shared.arena, expr, kept);
        }
        return plain(.real);
    }

    /// The type of an operator of `pg_trgm`, or null if `expr` is none. `%` and `<->` are such ones
    /// between texts only.
    fn trigramType(
        self: *Typing,
        expr: *const Expr,
        name: []const u8,
        sides: *const Sides,
        has_other_meaning: bool,
    ) Error!?Target {
        const a, const b = .{ sides.a, sides.b };
        const are_texts = isTextOrOpen(a) and isTextOrOpen(b);
        if (has_other_meaning and !are_texts) return null;
        const arena = self.arena.allocator();
        const own = extension.operatorFunction(self.source.catalog, arena, name) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else null;
        if (own == null or !are_texts) {
            if (has_other_meaning and !isTyped(a) and !isTyped(b)) return null;
            return self.missingOperator(a, trigram_function.signOf(name).?, b);
        }
        self.giveParameter(sides.left, plain(.text));
        self.giveParameter(sides.right, plain(.text));
        if (self.source.operators) |list| try list.append(arena, name);
        if (self.shared) |shared| {
            try shared.operators.put(shared.arena, expr, try shared.arena.dupe(u8, own.?));
        }
        return trigram_function.resultOf(name);
    }

    /// The type of an operator with a network at one side, or null if there is none.
    fn networkType(self: *Typing, sign: []const u8, sides: *const Sides) Error!?Target {
        const a, const b = .{ sides.a, sides.b };
        const has_network = network_function.isNetwork(a.column_type) or
            network_function.isNetwork(b.column_type);
        const is_open = !isTyped(a) and !isTyped(b);
        if (!has_network and !is_open and std.mem.endsWith(u8, sign, "=")) {
            return self.missingOperator(a, sign, b);
        }
        if (!has_network) return null;
        const operator = network_function.Operator.find(sign, a.column_type, b.column_type) orelse
            return self.missingOperator(a, sign, b);
        try self.give(sides.left, plain(operator.left));
        try self.give(sides.right, plain(operator.right));
        return plain(operator.result);
    }

    /// The type of an operator with a range or a multirange at one side, or null if there is none.
    fn rangeSignType(self: *Typing, sign: []const u8, sides: *const Sides) Error!?Target {
        if (!range_function.isRange(sides.a) and !range_function.isRange(sides.b)) return null;
        const own = range_function.typesOf(sign, sides.a, sides.b) orelse
            return self.missingOperator(sides.a, sign, sides.b);
        try self.give(sides.left, own.left);
        try self.give(sides.right, own.right);
        return own.result;
    }

    /// The type of `int4range(1, 5)`, `int4multirange(a, b)` or `int4multirange(VARIADIC array)`.
    fn newRange(
        self: *Typing,
        called: []const u8,
        args: []const *const Expr,
        scope: *const Scope,
    ) Error!Target {
        const name = spread_function.writtenName(called);
        // SAFETY: `functionType` has found it.
        const kind, const what = range_mod.Kind.find(name).?;
        const types = try self.typesOf(args, scope);
        const is_range = what == .range;
        const is_spread = name.len < called.len;
        for (args, types, 0..) |arg, own, i| {
            const is_flags = is_range and i == 2;
            const wanted = if (is_flags)
                plain(.text)
            else if (is_range)
                kind.element()
            else if (is_spread) Target.arrayOf(kind.range()) else kind.range();
            const is_taken = if (is_flags)
                own.column_type == .text or !isTyped(own)
            else if (is_range)
                range_function.takesEnd(kind, own)
            else if (isTyped(own))
                overload.isSame(own, wanted)
            else
                !is_spread or rewrite.bare(arg).* != .string_literal;
            if (!is_taken) {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), name, types);
            }
            try self.give(arg, wanted);
        }
        return if (is_range) kind.range() else kind.multirange();
    }

    /// All arguments of `range_merge` and its like have the same type.
    fn giveRanges(
        self: *Typing,
        name: []const u8,
        args: []const *const Expr,
        types: []const Target,
    ) Error!void {
        const first = for (types) |own| {
            if (range_function.isRange(own)) break own;
        } else unreachable; // SAFETY: `resultOf` has found one.
        for (args, types) |arg, own| {
            const is_other = own.column_type != first.column_type or own.isOtherOwn(first);
            if (isTyped(own) and is_other) {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), name, types);
            }
            try self.give(arg, first);
        }
    }

    fn missingOperator(self: *Typing, a: Target, sign: []const u8, b: Target) Error {
        const gpa = self.arena.allocator();
        var text: std.Io.Writer.Allocating = .init(gpa);
        for ([_]Target{ a, b }, 0..) |target, i| {
            if (i > 0) text.writer.print(" {s} ", .{sign}) catch return error.OutOfMemory;
            const own_name: TypeName = .{ .target = target };
            text.writer.print("{f}", .{own_name}) catch return error.OutOfMemory;
        }
        self.source.wrong_label.* = .{ .text = text.written(), .type_name = "" };
        return error.MissingOperator;
    }

    /// The type of `left << right` or `left >> right`, which is the one of the left side. It says
    /// which bits there are.
    fn shiftType(self: *Typing, shift: *const Expr, scope: *const Scope) Error!Target {
        const sides = try self.sidesOf(shift.binary_op.left, shift.binary_op.right, scope);
        const sign = network_function.signOf(shift.binary_op.op).?;
        if (try self.rangeSignType(sign, &sides)) |target| return target;
        if (try self.networkType(sign, &sides)) |target| return target;
        if (try self.bitsType(shift.binary_op.op, &sides)) |target| return target;
        for ([_]Target{ sides.a, sides.b }) |own| {
            if (!isTyped(own) or own.column_type == .integer) continue;
            return self.missingOperator(sides.a, sign, sides.b);
        }
        self.giveParameter(sides.right, integer);
        const target = withoutLimits(self.typeWith(sides.left, sides.a, integer));
        const is_left = shift.binary_op.op == .left_shift;
        const shared = self.shared orelse return target;
        if (target.column_type != .integer) return target;
        const name = switch (target.modifier.precision) {
            2 => if (is_left) "int2shl" else "int2shr",
            4 => if (is_left) "int4shl" else "int4shr",
            else => return target,
        };
        try shared.operators.put(shared.arena, shift, name);
        return target;
    }

    fn operatorType(self: *Typing, expr: *const Expr, scope: *const Scope) Error!Target {
        const op, const left, const right = switch (expr.*) {
            .binary_op => |binary| .{ binary.op, binary.left, binary.right },
            else => unreachable, // SAFETY: the caller has looked.
        };
        const sides = try self.sidesOf(left, right, scope);
        const a, const b = .{ sides.a, sides.b };
        const is_bound = isBound(left) or isBound(right);
        if (range_function.signOf(op)) |sign| {
            if (try self.rangeSignType(sign, &sides)) |target| return target;
        }
        if (network_function.signOf(op)) |sign| {
            if (try self.networkType(sign, &sides)) |target| return target;
        }
        if (op == .modulo) {
            const own = try self.trigramType(expr, "similarity_op", &sides, true);
            if (own) |target| return target;
        }
        if (try self.extendedSignType(op, &sides)) |target| return target;
        switch (op) {
            .add, .subtract, .multiply, .divide, .modulo => {
                if (op == .subtract and a.column_type == .jsonb) return plain(.jsonb);
                if (a.column_type.isNeverComputed() or b.column_type.isNeverComputed()) {
                    if (!is_bound) return self.missingOperator(a, op.sign(), b);
                }
                if (besideParameter(op, b)) |target| self.giveParameter(left, target);
                if (besideParameter(op, a)) |target| self.giveParameter(right, target);
                self.noteMoved(op, a, b);
                return self.noteSize(expr, arithmeticType(op, a, b));
            },
            .equal,
            .not_equal,
            .less_than,
            .greater_than,
            .less_than_or_equal,
            .greater_than_or_equal,
            => {
                if (!canCompare(left, a, right, b)) {
                    return self.missingOperator(a, op.sign(), b);
                }
                self.noteMix(&.{ a, b });
                if (try self.oneRowType(&.{ left, right }, &.{op.sign()}, scope)) {
                    return plain(.boolean);
                }
                try self.give(left, b);
                try self.give(right, a);
                try self.readAsText(left, a, b);
                try self.readAsText(right, b, a);
                return plain(.boolean);
            },
            .@"and", .@"or" => {
                const place = if (op == .@"and") "AND" else "OR";
                try self.needBoolean(left, a, place);
                try self.needBoolean(right, b, place);
                return plain(.boolean);
            },
            .concat => unreachable, // `joinType` has it.
            .bitwise_and, .bitwise_or, .bitwise_xor => {
                self.giveParameter(left, if (isTyped(b)) b else integer);
                self.giveParameter(right, if (isTyped(a)) a else integer);
                return withoutLimits(common(a, b));
            },
            .left_shift, .right_shift => unreachable, // `shiftType` has them.
            .json_extract, .json_path_extract => {
                if (!isDocumentOrOpen(a)) return self.missingOperator(a, op.sign(), b);
                return plain(if (a.column_type == .jsonb) .jsonb else .json);
            },
            .json_extract_text, .json_path_extract_text => {
                if (!isDocumentOrOpen(a)) return self.missingOperator(a, op.sign(), b);
                return plain(.text);
            },
            .json_delete_path => return plain(.jsonb),
            .json_contains, .json_contained_by => {
                if (!canCompare(left, a, right, b)) return self.missingOperator(a, op.sign(), b);
                try self.give(left, b);
                try self.give(right, a);
                return plain(.boolean);
            },
            .json_key_exists => {
                self.giveParameter(right, plain(.text));
                return plain(.boolean);
            },
            .json_any_key_exists, .json_all_keys_exist => {
                self.giveParameter(right, arrayOf(plain(.text)));
                return plain(.boolean);
            },
            .ts_match => {
                if (a.column_type == .jsonb or b.column_type == .jsonpath) {
                    try self.givePath(left, a, right, b);
                } else try self.giveSearch(left, a, right, b);
                return plain(.boolean);
            },
        }
    }

    /// A day of a time zone does not always have 24 hours, so the sum with an interval depends on
    /// the zone.
    fn noteMoved(self: *Typing, op: ast.BinaryOp, a: Target, b: Target) void {
        const use = self.source.zone_use orelse return;
        const has_zone = a.column_type == .timestamptz or b.column_type == .timestamptz;
        const other = if (a.column_type == .timestamptz) b else a;
        const is_difference = op == .subtract and
            (other.column_type == .timestamptz or !isTyped(other));
        if (has_zone and !is_difference) use.changes_value = true;
    }

    /// `document @@ query`, or the other way round if the document is a `tsvector`. PostgreSQL
    /// takes a text of the statement for a text where one can be.
    fn giveSearch(
        self: *Typing,
        left: *const Expr,
        a: Target,
        right: *const Expr,
        b: Target,
    ) Error!void {
        const wanted_left: ColumnType = switch (a.column_type) {
            .tsvector, .tsquery, .text => a.column_type,
            .citext => .text,
            .untyped => if (b.column_type == .tsvector) .tsquery else .text,
            else => return error.NoOperator,
        };
        const wanted_right: ColumnType = switch (wanted_left) {
            .tsvector => .tsquery,
            .tsquery => .tsvector,
            else => if (b.column_type == .tsquery) .tsquery else .text,
        };
        const own_right: ColumnType = if (b.column_type == .citext) .text else b.column_type;
        if (isTyped(b) and own_right != wanted_right) return error.NoOperator;
        self.giveParameter(left, plain(wanted_left));
        self.giveParameter(right, plain(wanted_right));
        if (wanted_left == .tsquery) try self.checkSearchText(left, wanted_left);
        if (wanted_right != .text) try self.checkSearchText(right, wanted_right);
    }

    /// `document @@ path`.
    fn givePath(
        self: *Typing,
        left: *const Expr,
        a: Target,
        right: *const Expr,
        b: Target,
    ) Error!void {
        for ([_]Target{ a, b }, [_]ColumnType{ .jsonb, .jsonpath }) |own, wanted| {
            if (isTyped(own) and own.column_type != wanted) return error.NoOperator;
        }
        self.giveParameter(left, plain(.jsonb));
        self.giveParameter(right, plain(.jsonpath));
        try self.checkPath(right);
    }

    /// As `checkSearchText`, for a JSONPATH.
    fn checkPath(self: *Typing, expr: *const Expr) Error!void {
        const text = switch (rewrite.bare(expr).*) {
            .string_literal => |text| text,
            else => return,
        };
        _ = json_path.parse(self.arena.allocator(), text) catch |err| {
            reason.pointAt(err, text);
            return err;
        };
    }

    /// A text of the statement has to be a value of the type, also if there is no row.
    fn checkSearchText(self: *Typing, expr: *const Expr, wanted: ColumnType) Error!void {
        const text = switch (rewrite.bare(expr).*) {
            .string_literal => |text| text,
            else => return,
        };
        const arena = self.arena.allocator();
        _ = cast.cast(arena, .{ .text = text }, plain(wanted), .explicit) catch |err| {
            reason.pointAt(err, text);
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidSearchText;
        };
    }

    /// `enum_range(NULL::mood)` and its like
    fn rangeType(self: *Typing, call: *const Expr, scope: *const Scope) Error!Target {
        const target = try self.oneType(call.function_call.args, scope);
        const enumeration = target.modifier.enumeration orelse return error.EnumNeeded;
        if (target.column_type != .@"enum") return error.EnumNeeded;
        if (self.shared) |shared| try shared.ranges.put(shared.arena, call, enumeration);
        const is_array = std.ascii.eqlIgnoreCase(call.function_call.name, "enum_range");
        return if (is_array) arrayOf(target) else target;
    }

    /// `jsonb_populate_record(NULL::users, document)` and its like
    fn rowFromJson(
        self: *Typing,
        expr: *const Expr,
        function: json_fields.Function,
        scope: *const Scope,
    ) Error!Target {
        const call = &expr.function_call;
        const types = try self.typesOf(call.args, scope);
        if (types.len < 2) return untyped; // The analyzer has refused it.
        const wanted = function.source();
        try self.give(call.args[1], wanted);
        const name = call.written orelse call.name;
        const own = if (call.row_type) |known| known.target() else types[0];
        const is_other = types[1].column_type != wanted.column_type or types[1].isOtherOwn(wanted);
        if (isTyped(types[1]) and is_other) {
            return call_failure.tellTypes(@as(Error, error.InvalidValue), name, types);
        }
        if (own.column_type != .record) {
            const err: Error = error.InvalidValue;
            if (isTyped(own)) {
                const text = "first argument of {s} must be a row type";
                return reason.give(err, "42804", text, .{name});
            }
            const text = "could not determine polymorphic type because input has type unknown";
            return reason.give(err, "42804", text, .{});
        }
        const composite = own.modifier.composite orelse {
            const text = "could not determine row type for result of {s}";
            const err = reason.give(@as(Error, error.InvalidValue), "0A000", text, .{name});
            reason.suggest("Give the row a type, as in NULL::name.", .{});
            return err;
        };
        if (self.shared) |shared| try shared.json_rows.put(shared.arena, expr, composite);
        return if (function.is_set) arrayOf(own) else own;
    }

    /// A text of the statement in the place of an element whose type is a composite one.
    fn giveRow(self: *Typing, arg: *const Expr, target: Target) Allocator.Error!void {
        const shared = self.shared orelse return;
        const is_text = rewrite.bare(arg).* == .string_literal;
        if (!is_text or target.column_type != .record) return;
        try shared.exprs.put(shared.arena, arg, target.toAst().?);
    }

    /// The parameters of a statement that are arguments of a function have the types of these. A
    /// text beside an array of enums is one of these, or an array of them.
    fn giveArguments(
        self: *Typing,
        name: []const u8,
        args: []const *const Expr,
        types: []const Target,
    ) Error!void {
        const own = setting_functions.get(name) orelse &.{};
        for (args[0..@min(args.len, own.len)], own[0..@min(args.len, own.len)]) |arg, wanted| {
            self.giveParameter(arg, plain(wanted));
        }
        const named = function_mod.find(name) orelse return;
        if (pattern_list.ofFunction(name)) |own_sign| {
            try self.checkPatterns(own_sign[0], types[0], types[1]);
        }
        const own_types = try self.arena.allocator().alloc(ColumnType, types.len);
        for (own_types, types) |*to, each| to.* = each.column_type;
        const function = named.formFor(own_types);
        const array: Target = for (types, 0..) |each, i| {
            if (!hasOwnKind(each)) continue;
            if (each.column_type == .array) break each;
            if (function.argument(i) == .element) break arrayOf(each);
        } else untyped;
        const known: Target = for (types) |each| {
            if (each.column_type == .array and each.modifier.element != .untyped) break each;
        } else untyped;
        const has_moment = std.mem.findScalar(ColumnType, own_types, .timestamptz) != null;
        for (args, types, 0..) |arg, arg_type, i| {
            const argument = function.argument(i) orelse return;
            if (argument == .path) try self.checkPath(arg);
            if (argument == .moment_in_zone or (argument == .moment and has_moment)) {
                try self.noteMoment(arg, plain(.timestamptz));
            }
            if (isTyped(array) and (argument == .array or argument == .element)) {
                const wanted = if (argument == .array) array else elementOf(array);
                const is_other = isTyped(arg_type) and arg_type.column_type != wanted.column_type;
                const are_alike = areComparable(arg_type, wanted) and
                    !arg_type.isOtherOwn(wanted) and !arg_type.isOtherText(wanted);
                if (is_other or !are_alike) {
                    // The parser makes a function of this one operator.
                    if (std.mem.eql(u8, name, "arrayoverlap")) {
                        return self.missingOperator(types[0], "&&", types[1]);
                    }
                    return call_failure.tellTypes(@as(Error, error.InvalidValue), name, types);
                }
                try self.give(arg, wanted);
                try self.giveRow(arg, wanted);
                continue;
            }
            const beside = switch (argument) {
                .array => withoutLimits(known),
                .element => withoutLimits(elementOf(known)),
                else => untyped,
            };
            // There are no arrays of arrays.
            if (argument == .element and arg_type.column_type == .array) {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), name, types);
            }
            if (isTyped(known) and isTyped(beside)) {
                self.giveParameter(arg, beside);
                const has_names = beside.objectType() != null;
                if (has_names) if (self.shared) |shared| try shared.addText(arg, beside);
            }
            const target = argument.typeOfText(.untyped) orelse continue;
            switch (target.column_type) {
                .array => if (target.modifier.element != .untyped) self.giveParameter(arg, target),
                .integer => self.giveParameter(arg, integer),
                else => self.giveParameter(arg, target),
            }
        }
    }

    /// Refuses `a = ANY (b)` if `b` is no array.
    fn checkList(list: Target) Error!void {
        if (!isTyped(list) or list.column_type == .array) return;
        const text = "op ANY/ALL (array) requires array on right side";
        return reason.give(@as(Error, error.InvalidValue), "42809", text, .{});
    }

    /// Refuses `1 LIKE ANY (list)` and `text LIKE ANY (numbers)`.
    fn checkPatterns(
        self: *Typing,
        sign: pattern_list.Sign,
        text: Target,
        list: Target,
    ) Error!void {
        try checkList(list);
        // The texts of `ARRAY['a%', 'b%']` have become ones already.
        const element = if (isTyped(list)) elementOf(list) else untyped;
        const pattern = if (isTyped(element)) element else plain(.text);
        if (isTextOrOpen(text) and isTextOrOpen(pattern)) return;
        return self.missingOperator(text, @tagName(sign), pattern);
    }

    /// NULLIF compares its arguments with `=` and gives the left side of that: NULLIF(1, 2.5) is a
    /// NUMERIC, and NULLIF('1', 2) an INTEGER. A SMALLINT can be compared with a BIGINT as it is.
    fn nullIfType(self: *Typing, args: []const *const Expr, scope: *const Scope) Error!Target {
        const own = try self.typesOf(args, scope);
        const left, const right = .{ own[0], own[1] };
        const has_numbers = isNumber(left.column_type) and isNumber(right.column_type) and
            left.column_type != right.column_type;
        const target = if (has_numbers or !isTyped(left)) common(left, right) else left;
        if (!canCompare(args[0], left, args[1], right)) {
            return self.missingOperator(left, "=", right);
        }
        if (self.shared) |shared| try shared.add(args[0..1], own[0..1], target);
        for (args) |arg| try self.give(arg, target);
        return notVarchar(withoutLimits(target));
    }

    const setting_functions = std.StaticStringMap([]const ColumnType).initComptime(.{
        .{ "current_setting", &.{ .text, .boolean } },
        .{ "set_config", &.{ .text, .text, .boolean } },
    });

    /// The functions that show a value of any type as a text.
    const functions_of_texts = std.StaticStringMap(void).initComptime(.{
        .{"array_to_json"},    .{"array_to_string"},   .{"concat"},
        .{"concat_ws"},        .{"format"},            .{"json_agg"},
        .{"json_build_array"}, .{"json_build_object"}, .{"json_object_agg"},
        .{"jsonb_agg"},        .{"jsonb_build_array"}, .{"jsonb_build_object"},
        .{"jsonb_object_agg"}, .{"row_to_json"},       .{"quote_literal"},
        .{"quote_nullable"},   .{"to_json"},           .{"to_jsonb"},
    });

    /// Whether a function shows a value of any type as a text. Those of `json_constructor.zig` have
    /// a word behind the name, or a rule at its end.
    fn takesTexts(name: []const u8) bool {
        if (functions_of_texts.has(std.mem.sliceTo(name, ' '))) return true;
        const func = planner.aggFuncFromName(name) orelse return false;
        return func.jsonRules() != null;
    }

    /// The type of a call of a function, an aggregate or a window function.
    fn callType(
        self: *Typing,
        call: *const Expr,
        name: []const u8,
        args: []const *const Expr,
        scope: *const Scope,
    ) Error!Target {
        if (args.len == 1 and SharedPlaces.isTypeOf(name)) {
            return self.typeOfType(call, args[0], scope);
        }
        const target = try self.functionType(call, name, args, scope);
        const shared = self.shared orelse return target;
        if (target.column_type == .numeric and SharedPlaces.isSum(name)) {
            // The sum of whole numbers is one, until the statement needs the NUMERIC.
            try shared.exprs.put(shared.arena, call, target.toAst().?);
        }
        for ([_][]const u8{
            "array_lower",
            "array_position",
            "array_upper",
        }) |other| {
            if (!std.ascii.eqlIgnoreCase(name, other) or args.len == 0) continue;
            if (!(try self.typeOf(args[0], scope)).beginsAtZero()) continue;
            try shared.places.put(shared.arena, call, {});
        }
        const has_size = call.* == .function_call and SharedPlaces.hasSize(name);
        return if (has_size) self.noteSize(call, target) else target;
    }

    /// Notes what a whole number must have room in, if an expression gives one.
    fn noteSize(self: *Typing, expr: *const Expr, target: Target) Allocator.Error!Target {
        const shared = self.shared orelse return target;
        if (target.column_type != .integer or target.objectType() != null) return target;
        const size: ast.IntegerSize = switch (target.modifier.precision) {
            2 => .two,
            4 => .four,
            else => return target,
        };
        try shared.sizes.put(shared.arena, expr, size);
        return target;
    }

    /// `pg_typeof(value)`
    fn typeOfType(
        self: *Typing,
        call: *const Expr,
        value: *const Expr,
        scope: *const Scope,
    ) Error!Target {
        const result = system_function.objectTarget(.regtype);
        const known = try self.typeOf(value, scope);
        const is_as_it_is = switch (rewrite.bare(value).*) {
            .string_literal, .null_literal, .bind_parameter => true,
            else => isTyped(known),
        };
        // The column of a subquery is a text when nothing else is known about it.
        const target = if (is_as_it_is) known else plain(.text);
        const shared = self.shared orelse return result;
        var text: std.Io.Writer.Allocating = .init(shared.arena);
        const own_name = target.modifier.typeName();
        if (own_name.len > 0) {
            const is_domain = target.modifier.domain != null;
            const end = if (target.column_type == .array and !is_domain) "[]" else "";
            system_text.writeName(&text.writer, own_name) catch return error.OutOfMemory;
            text.writer.writeAll(end) catch return error.OutOfMemory;
        } else {
            const plain_name: TypeName = .{ .target = target };
            text.writer.print("{f}", .{plain_name}) catch return error.OutOfMemory;
        }
        try shared.type_names.put(shared.arena, call, text.written());
        return result;
    }

    /// The type of a function about the objects of the catalog.
    fn catalogType(
        self: *Typing,
        function: *const system_function.Function,
        args: []const *const Expr,
        scope: *const Scope,
    ) Error!Target {
        // Null if they do not say it, or if there is none.
        var kind: ?extended.Kind = null;
        for (args, 0..) |arg, i| {
            const own = try self.typeOf(arg, scope);
            if (i == function.arguments.len) break;
            if (own.column_type != .extended) continue;
            const found = own.extendedKind() orelse continue;
            if (!found.isVector()) continue;
            kind = if (kind) |other| found.beside(other) else found;
        }
        const either = (kind orelse extended.Kind.vector).target(0);
        for (args, 0..) |arg, i| {
            const own = try self.typeOf(arg, scope);
            if (i == function.arguments.len) break;
            const wanted = function.arguments[i];
            if (wanted.column_type == .extended) {
                try self.give(arg, if (wanted.extendedKind() == null) either else wanted);
                continue;
            }
            const is_name = system_function.inputFunction(wanted) != null;
            self.giveParameter(arg, if (is_name) plain(.text) else wanted);
            if (wanted.column_type != .text) continue;
            if (self.shared) |shared| try shared.addName(arg, own);
        }
        const is_open = function.result.column_type == .extended and
            function.result.extendedKind() == null;
        return if (is_open) either else function.result;
    }

    fn functionType(
        self: *Typing,
        call: *const Expr,
        name: []const u8,
        args: []const *const Expr,
        scope: *const Scope,
    ) Error!Target {
        var buffer: [32]u8 = undefined;
        const lower = if (name.len <= buffer.len) std.ascii.lowerString(&buffer, name) else name;
        if (set_function.find(lower)) |function| {
            const types = try self.typesOfSet(lower, args, scope);
            try self.noteCaseless(call, lower, args, types);
            if (function.columns.len > 1) return plain(.record);
            return rowFunctionType(lower, 0, types);
        }
        if (system_function.find(lower)) |function| return self.catalogType(function, args, scope);
        const of_extension = extension.findFunction(self.source.catalog, name) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else null; // A call says it.
        if (of_extension) |function| {
            if (call.* == .function_call) if (self.shared) |shared| {
                try shared.of_extensions.put(shared.arena, call, function);
            };
            return self.catalogType(function, args, scope);
        }
        if (range_mod.Kind.find(spread_function.writtenName(lower)) != null) {
            return self.newRange(lower, args, scope);
        }
        const own_name = std.mem.sliceTo(lower, ' '); // Behind it stands a rule for the function.
        const result = function_results.get(lower) orelse function_results.get(own_name) orelse {
            return self.ownFunctionType(call, &.of(call), scope);
        };
        if (SharedPlaces.isShared(name)) {
            const what = try std.ascii.allocUpperString(self.arena.allocator(), name);
            return self.sharedType(what, args, scope);
        }
        if (args.len == 2 and SharedPlaces.isNullIf(name)) return self.nullIfType(args, scope);
        if (result == .common) return self.oneType(args, scope);
        if (args.len == 3 and SharedPlaces.takesDefault(name)) {
            try self.want(args[1], scope, integer);
            const types = try self.typesOf(args, scope);
            _ = Shared.differs(types[2], common(types[0], types[2])) catch {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), name, types);
            };
            return self.sharedType("", &.{ args[0], args[2] }, scope);
        }
        const types = try self.typesOf(args, scope);
        if (spread_function.isOne(lower)) {
            const last = types[types.len - 1];
            if (isTyped(last) and last.column_type != .array) {
                const text = "VARIADIC argument must be an array";
                return reason.give(error.InvalidValue, "42804", text, .{});
            }
        }
        try self.noteCaseless(call, lower, args, types);
        const own_type = try self.resultType(lower, result, args, types);
        if (takesTexts(lower)) for (args, types) |arg, own| try self.showNames(arg, own, scope);
        return if (try self.isBinaryJson(call, types)) plain(.jsonb) else own_type;
    }

    /// Whether the call is one like `JSON_ARRAY(document)` whose result is a JSONB.
    fn isBinaryJson(
        self: *Typing,
        call: *const Expr,
        types: []const Target,
    ) Allocator.Error!bool {
        const is_open = switch (call.*) {
            .function_call => |*own| own.is_open_json,
            .window_function => |*own| own.is_open_json,
            else => false,
        };
        if (!is_open) return false;
        const has_rows = call.* == .function_call and call.function_call.args.len == 1 and
            call.function_call.args[0].* == .array_subquery;
        for (types) |*own| {
            const target = if (has_rows) own.element() else own.*;
            if (target.column_type == .jsonb) break;
        } else return false;
        if (self.shared) |shared| try shared.binary_json.put(shared.arena, call, {});
        return true;
    }

    /// Notes a call of a function that `caseless.zig` has for these types.
    fn noteCaseless(
        self: *Typing,
        call: *const Expr,
        lower: []const u8,
        args: []const *const Expr,
        types: []const Target,
    ) Allocator.Error!void {
        if (types.len < 2 or types[0].column_type != .citext) return;
        const is_open = !isTyped(types[1]) or types[1].column_type == .citext;
        const is_operator = call.* == .function_call and call.function_call.is_operator;
        const is_one = if (is_operator)
            types.len == 2 and std.mem.eql(u8, lower, "regexp_like")
        else
            is_open and caseless.has(lower, types.len);
        if (!is_one) return;
        self.giveParameter(args[1], types[0]);
        if (self.shared) |shared| try shared.caseless.put(shared.arena, call, {});
    }

    /// What a function gives for arguments of these types.
    fn resultType(
        self: *Typing,
        lower: []const u8,
        result: Result,
        args: []const *const Expr,
        types: []const Target,
    ) Error!Target {
        const is_computed = switch (result) {
            .average, .rounded, .sum, .variance => true,
            else => std.mem.eql(u8, lower, "abs"),
        };
        if (is_computed and types.len > 0 and types[0].column_type.isNeverComputed()) {
            if (!isBound(args[0])) {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), lower, types);
            }
        }
        const has_order = std.mem.eql(u8, lower, "min") or std.mem.eql(u8, lower, "max");
        const has_money = types.len == 1 and money.isOwn(types[0]);
        const has_place = types.len == 1 and log_place.isOwn(types[0]);
        const lacks_order = types.len == 1 and !has_money and !has_place and
            (types[0].column_type == .extended or range_function.isRange(types[0]));
        if ((has_order and lacks_order) or (has_money and std.mem.eql(u8, lower, "avg"))) {
            return call_failure.tellTypes(@as(Error, error.InvalidValue), lower, types);
        }
        if (types.len == 1 and std.mem.eql(u8, lower, "age")) {
            const own = types[0];
            if (own.objectType() == .xid) return integer;
            if (own.column_type == .integer) {
                return call_failure.tellTypes(@as(Error, error.InvalidValue), lower, types);
            }
        }
        if (range_function.resultOf(lower, types)) |target| {
            try self.giveRanges(lower, args, types);
            return target;
        }
        try self.giveArguments(lower, args, types);
        if (types.len > 0 and std.mem.eql(u8, lower, "array_fill")) try checkElement(types[0]);
        if (types.len > 0 and bits_function.isOwn(types[0]) and bits_function.givesBits(lower)) {
            return bits_function.bit;
        }
        if (mac_address.resultOfCall(lower, types)) |target| return target;
        if (point.resultOfCall(lower)) |target| return target;
        if (self.source.zone_use) |use| {
            const has_zone = for (types) |own| {
                if (own.column_type == .timestamptz) break true;
            } else result == .plain and result.plain.column_type == .timestamptz;
            if (has_zone and !keepsMoments(lower, types)) use.changes_value = true;
            if (writesText(lower)) for (types) |own| self.noteStyle(own, plain(.text));
        }
        const first = if (types.len > 0) types[0] else untyped;
        return switch (result) {
            .common => unreachable,
            .first => if (isExtreme(lower)) notVarchar(first) else first,
            .rounded => if (types.len > 1)
                plain(.numeric)
            else if (first.column_type == .integer)
                plain(.real)
            else
                first,
            .average => switch (first.column_type) {
                .real, .interval, .untyped => plain(first.column_type),
                .extended => withoutLength(first),
                else => plain(.numeric),
            },
            .exact_or_real => exactOrReal(types),
            // PostgreSQL has a base only for NUMERIC.
            .logarithm => if (types.len > 1 and !hasReal(types))
                plain(.numeric)
            else
                exactOrReal(types),
            .variance => plain(if (first.column_type == .real) .real else .numeric),
            .second => if (types.len > 1) types[1] else untyped,
            .element_of_first => elementOf(first),
            .sum => switch (first.column_type) {
                .integer => if (first.modifier.precision == 0) plain(.numeric) else bigint,
                .extended => withoutLength(first),
                // The sum can have more digits than the column.
                .numeric => plain(.numeric),
                else => first,
            },
            .text_or_bytes => plain(if (first.column_type == .blob) .blob else .text),
            .document => for (types) |own| {
                if (own.column_type == .json or own.column_type == .jsonb) break own;
            } else plain(.text),
            .truncated => {
                const time = if (types.len > 1) types[1].column_type else .untyped;
                if (isDuration(time)) return plain(.interval);
                const has_zone = for (types) |own| {
                    if (own.column_type == .timestamptz) break true;
                } else false;
                return plain(if (has_zone) .timestamptz else instantOf(time));
            },
            .in_zone => {
                const has_none = types.len > 1 and types[1].column_type == .timestamp;
                return plain(if (has_none) .timestamptz else .timestamp);
            },
            .array_of_first => arrayOf(first),
            .text_array => arrayOf(plain(.text)),
            .overlap => for (types) |own| {
                if (own.column_type == .tsquery) break plain(.tsquery);
            } else plain(.boolean),
            .integer_array => arrayOf(integer),
            .plain => |target| target,
        };
    }
};

/// Whether a function with a TIMESTAMPTZ has the same value in all time zones.
fn keepsMoments(name: []const u8, types: []const Target) bool {
    const always = [_][]const u8{
        "clock_timestamp",       "current_timestamp", "isfinite", "now",
        "num_nonnulls",          "num_nulls",         "timezone", "statement_timestamp",
        "transaction_timestamp",
    };
    for (always) |known| if (std.mem.eql(u8, name, known)) return true;
    if (std.mem.eql(u8, name, "to_timestamp")) return types.len == 1;
    if (types.len != 3) return false;
    if (std.mem.eql(u8, name, "date_trunc")) return true; // The third one is a time zone.
    if (!std.mem.eql(u8, name, "date_bin")) return false;
    return for (types[1..]) |own| { // The width comes first.
        if (own.column_type != .timestamptz and isTyped(own)) break false;
    } else true;
}

/// Whether a function takes values of any type and makes a text of them.
fn writesText(name: []const u8) bool {
    const known = [_][]const u8{
        "array_to_string", "concat", "concat_ws", "format", "quote_literal", "quote_nullable",
    };
    return for (known) |own| {
        if (std.mem.eql(u8, own, name)) break true;
    } else false;
}

// ── Types ──

fn isTyped(target: Target) bool {
    return target.column_type != .untyped;
}

/// Whether it is an enum, a range, a composite type or an array of such values. These do not tell
/// which one.
fn hasOwnKind(target: Target) bool {
    const modifier = &target.modifier;
    return modifier.enumeration != null or modifier.composite != null or
        target.rangeKind() != null or target.isCode();
}

/// The analyzer refuses to compare most columns that have nothing in common. It does not know the
/// types of most functions, nor which enum is which, nor the elements of an array. `ARRAY['a']` has
/// texts, as in PostgreSQL.
fn areComparable(a: Target, b: Target) bool {
    const have_elements = a.column_type == .array and b.column_type == .array;
    const are_near = !have_elements or a.modifier.element.canShareWith(b.modifier.element);
    return are_near and a.column_type.canShareWith(b.column_type) and haveOneKind(a, b);
}

/// Whether `||` can make an array of the two, of which one is an array.
fn canBeJoined(a: Target, b: Target) bool {
    const left, const right = .{ a.column_type, b.column_type };
    const are_near = if (left == .array and right == .array)
        a.modifier.element.canShareWith(b.modifier.element)
    else if (left == .array)
        a.modifier.element.canShareWith(right)
    else
        b.modifier.element.canShareWith(left);
    return are_near and haveOneKind(a, b);
}

/// `areComparable` for two expressions.
fn canCompare(left: *const Expr, a: Target, right: *const Expr, b: Target) bool {
    if (isBound(left) or isBound(right)) return haveOneKind(a, b);
    return areComparable(a, b);
}

/// The value that a program has bound becomes what stands beside it, if it can.
fn isBound(expr: *const Expr) bool {
    return rewrite.bare(expr).* == .bind_parameter;
}

/// Whether the two are not of two enums, two types of ranges or arrays of two types.
fn haveOneKind(a: Target, b: Target) bool {
    if (a.isOtherEnum(b)) return false;
    if (a.rangeKind()) |kind| if (b.rangeKind()) |other| {
        if (kind != other) return false;
    };
    if (a.column_type != .array or b.column_type != .array) return true;
    // Rows of two types can be compared, and lists of them cannot.
    if (a.isOtherOwn(b) or a.isOtherText(b)) return false;
    const has_enum = a.modifier.enumeration != null or b.modifier.enumeration != null;
    return !has_enum or a.modifier.element == b.modifier.element;
}

/// Whether LIKE has an operator for the two. One for a BLOB takes a text of the statement too.
pub fn canBeLike(a: Target, pattern: Target) bool {
    if (isTextOrOpen(a) and isTextOrOpen(pattern)) return true;
    return a.column_type == .blob and pattern.column_type != .text;
}

fn isNumber(column_type: ColumnType) bool {
    return switch (column_type) {
        .integer, .numeric, .real => true,
        else => false,
    };
}

/// `typname[0]`, the first letter of a NAME.
fn isLetter(array: Target, places: []const ast.ArrayPlace) bool {
    return array.isName() and places.len == 1 and !places[0].is_slice;
}

fn checkArray(array: Target) Error!void {
    if (!isTyped(array) or array.column_type == .array) return;
    const text = "cannot subscript type {f} because it does not support subscripting";
    const name: TypeName = .{ .target = array };
    return reason.give(error.InvalidValue, "42804", text, .{name});
}

/// An array of arrays has the type of these: it is one with more dimensions.
fn arrayOf(element: Target) Target {
    const inner = withoutLimits(element);
    if (inner.column_type == .array) return inner;
    return .{ .column_type = .array, .modifier = .{
        .element = inner.column_type,
        .length = inner.modifier.length,
        .precision = inner.modifier.precision,
        .enumeration = inner.modifier.enumeration,
        .composite = inner.modifier.composite,
    } };
}

/// How many bytes an INTEGER has says which type it is, and is no limit here. The length of a CHAR
/// is the least that a client gets.
fn withoutLimits(target: Target) Target {
    return .{
        .column_type = target.column_type,
        .modifier = .{
            .element = target.modifier.element,
            .length = if (target.hasCharacters()) target.modifier.length else 0,
            .precision = if (target.hasNamedPrecision()) target.modifier.precision else 0,
            .enumeration = target.modifier.enumeration,
            .composite = target.modifier.composite,
        },
    };
}

/// The type for a text or a parameter that stands beside a value of the type.
pub fn withoutLength(target: Target) Target {
    var result = withoutLimits(target);
    result.modifier.length = 0;
    return result;
}

/// PostgreSQL compares a VARCHAR as a TEXT, and what the comparison gives is one.
fn notVarchar(target: Target) Target {
    const is_varchar = target.column_type == .text and !target.hasCharacters();
    return if (is_varchar) plain(.text) else target;
}

fn isExtreme(name: []const u8) bool {
    return std.mem.eql(u8, name, "min") or std.mem.eql(u8, name, "max");
}

fn elementOf(array: Target) Target {
    return if (array.column_type == .array) withoutLimits(array.element()) else untyped;
}

/// The type of `a || b` with an array. An element can be of a wider type of numbers.
fn joinedArray(a: Target, b: Target) Target {
    const left = if (a.column_type == .array) elementOf(a) else withoutLimits(a);
    const right = if (b.column_type == .array) elementOf(b) else withoutLimits(b);
    return arrayOf(common(left, right));
}

/// The type of a place where values of both types can be.
fn common(left: Target, right: Target) Target {
    if (std.meta.eql(left, right)) return left;
    // Only a place with nothing but values of one domain has it.
    const a = left.withoutDomain();
    const b = right.withoutDomain();
    if (std.meta.eql(a, b)) return a;
    if (!isTyped(a)) return if (b.hasCharacters()) withoutLength(b) else b;
    if (!isTyped(b)) return if (a.hasCharacters()) withoutLength(a) else a;
    if (a.hasIntegers() and b.hasIntegers() and a.column_type == b.column_type) {
        if (a.objectType() != null and b.objectType() != null) {
            // Of two types of objects, all that is left is the number.
            var numbers = a;
            numbers.modifier.precision = @backingInt(catalog.ObjectType.oid);
            return numbers;
        }
        const is_wider = a.modifier.precision == 0 or
            (b.modifier.precision != 0 and a.modifier.precision > b.modifier.precision);
        return if (is_wider) a else b;
    }
    if (a.column_type == .array and b.column_type == .array) {
        return arrayOf(common(elementOf(a), elementOf(b)));
    }
    if (a.column_type == b.column_type) {
        // A REAL is a DOUBLE PRECISION beside one. Of two texts, the first one says what both are.
        return if (b.column_type == .real and b.modifier.precision == 0) b else withoutLength(a);
    }
    if (isNumber(a.column_type) and isNumber(b.column_type)) {
        for ([_]ColumnType{ .real, .numeric }) |wider| {
            if (a.column_type == wider or b.column_type == wider) return plain(wider);
        }
    }
    if (isMoment(a.column_type) and isMoment(b.column_type)) {
        const has_zone = a.column_type == .timestamptz or b.column_type == .timestamptz;
        return plain(if (has_zone) .timestamptz else .timestamp);
    }
    // Of a CITEXT and a text, both are texts.
    if (a.column_type == .citext and b.column_type == .text) return withoutLength(b);
    // One of them is an INET and the other a CIDR.
    if (network_function.isNetwork(a.column_type) and network_function.isNetwork(b.column_type)) {
        return plain(.inet);
    }
    return a;
}

fn isMoment(column_type: ColumnType) bool {
    return switch (column_type) {
        .date, .timestamp, .timestamptz => true,
        else => false,
    };
}

/// What a function that has a TIMESTAMP and a TIMESTAMPTZ gives for a type. As in PostgreSQL, a
/// DATE is the second one there. A text of the statement is the first one, where PostgreSQL wants a
/// CAST.
fn instantOf(column_type: ColumnType) ColumnType {
    return switch (column_type) {
        .date, .timestamptz => .timestamptz,
        else => .timestamp,
    };
}

fn arithmeticType(op: ast.BinaryOp, a: Target, b: Target) Target {
    const left = a.column_type;
    const right = b.column_type;
    if (a.objectType() != null or b.objectType() != null) return bigint;
    if (isNumber(left) and isNumber(right)) return withoutLimits(common(a, b));
    if (!isTyped(a) and isNumber(right)) return withoutLimits(b);
    if (!isTyped(b) and isNumber(left)) return withoutLimits(a);
    return switch (op) {
        .add => sumType(left, right) orelse sumType(right, left) orelse untyped,
        .subtract => differenceType(left, right),
        .multiply, .divide => {
            return if (isDuration(left) or isDuration(right)) plain(.interval) else untyped;
        },
        else => untyped,
    };
}

/// The function of `pg_trgm` that an operator has, if it can have one. The name is the one that
/// the parser gives the operator.
fn trigramFunction(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "tsquery_phrase")) return "similarity_dist";
    return if (trigram_function.signOf(name) != null) name else null;
}

fn isDocumentOrOpen(target: Target) bool {
    return !isTyped(target) or target.column_type == .json or target.column_type == .jsonb;
}

fn isTextOrOpen(target: Target) bool {
    return !isTyped(target) or target.column_type == .text or target.column_type == .citext;
}

/// The type of a parameter beside a value of a type, as in PostgreSQL. Null for a date plus
/// something, which can be a number or an interval.
fn besideParameter(op: ast.BinaryOp, beside: Target) ?Target {
    const column_type = beside.column_type;
    if (isNumber(column_type)) return withoutLimits(beside);
    if (op != .add and op != .subtract) {
        return if (column_type == .interval and op != .modulo) plain(.real) else null;
    }
    return switch (column_type) {
        .timestamp, .timestamptz, .time => plain(if (op == .add) .interval else column_type),
        .interval => plain(.interval),
        .date => if (op == .add) null else plain(.date),
        else => null,
    };
}

/// The type of `left + right` for a date or a time, and null if only `right + left` tells.
fn sumType(left: ColumnType, right: ColumnType) ?Target {
    return switch (left) {
        .date => switch (right) {
            .integer => plain(.date),
            .time, .interval => plain(.timestamp),
            else => null,
        },
        .timestamp, .timestamptz => plain(left),
        // Beside a text of the statement, which is an interval then.
        .time => if (right == .interval or right == .untyped) plain(.time) else null,
        .interval => if (right == .interval or right == .untyped) plain(.interval) else null,
        else => null,
    };
}

fn differenceType(left: ColumnType, right: ColumnType) Target {
    return switch (left) {
        .date => switch (right) {
            .date, .untyped => integer,
            .integer => plain(.date),
            .timestamp, .timestamptz => plain(.interval),
            .time, .interval => plain(.timestamp),
            else => untyped,
        },
        .timestamp, .timestamptz => switch (right) {
            .date, .timestamp, .timestamptz, .untyped => plain(.interval),
            .time, .interval => plain(left),
            else => untyped,
        },
        .time => if (right == .interval) plain(.time) else plain(.interval),
        .interval => plain(.interval),
        else => switch (right) {
            .date => integer,
            .timestamp, .timestamptz, .time, .interval => plain(.interval),
            else => untyped,
        },
    };
}

fn isDuration(column_type: ColumnType) bool {
    return column_type == .time or column_type == .interval;
}

fn seriesType(arguments: []const Target) Target {
    var target = untyped;
    const numbers = arguments[0..@min(arguments.len, 3)]; // Behind them stands a time zone.
    for (numbers) |argument| target = common(target, withoutLimits(argument));
    if (arguments.len == 4) return plain(.timestamptz);
    return if (isMoment(target.column_type)) plain(instantOf(target.column_type)) else target;
}

fn rowFunctionType(name: []const u8, column: usize, arguments: []const Target) Target {
    const is = std.ascii.eqlIgnoreCase;
    if (is(name, "unnest") and column < arguments.len) {
        const element = elementOf(arguments[column]);
        // An array of arrays does not say what they have.
        return if (element.column_type == .array) untyped else element;
    }
    if (is(name, "generate_series")) return seriesType(arguments);
    return set_function.columnType(name, column) orelse untyped;
}

fn hasReal(types: []const Target) bool {
    return for (types) |own| {
        if (own.column_type == .real) break true;
    } else false;
}

fn exactOrReal(types: []const Target) Target {
    const has_numeric = for (types) |own| {
        if (own.column_type == .numeric) break true;
    } else false;
    return plain(if (has_numeric and !hasReal(types)) .numeric else .real);
}

const Result = union(enum) {
    plain: Target,
    /// NUMERIC if there is one among the arguments and no REAL, otherwise REAL.
    exact_or_real,
    logarithm,
    /// The type of the first argument, or of the second one.
    first,
    second,
    element_of_first,
    /// The type of the first argument, but REAL for an INTEGER. NUMERIC with a number of digits.
    rounded,
    /// REAL and INTERVAL have an average of their own type. The one of other numbers is NUMERIC.
    average,
    /// REAL for a REAL, and an exact number for the others.
    variance,
    /// The sum of a BIGINT is a NUMERIC, and that of the smaller ones a BIGINT.
    sum,
    /// The type that all arguments get.
    common,
    /// A part of a text or of bytes.
    text_or_bytes,
    /// The first JSON or JSONB among the arguments, or else a text.
    document,
    /// A TIMESTAMP, or an INTERVAL if the second argument is a TIME or an INTERVAL.
    truncated,
    /// A time without a zone if the second argument has one, and the other way round.
    in_zone,
    array_of_first,
    text_array,
    integer_array,
    /// Of two arrays, whether they share an element. Of two queries, one that asks for both.
    overlap,
};

fn gives(column_type: ColumnType) Result {
    return .{ .plain = plain(column_type) };
}

const gives_integer: Result = .{ .plain = integer };
const gives_bigint: Result = .{ .plain = bigint };
const gives_short_real: Result = .{ .plain = .{
    .column_type = .real,
    .modifier = .{ .precision = catalog.TypeModifier.real },
} };

/// What a function gives. The ones that give what they find in a text are not here.
const function_results = std.StaticStringMap(Result).initComptime(.{
    // Aggregates and window functions
    .{ "any_value", .first },
    .{ "range_agg", .first },
    .{ "range_intersect_agg", .first },
    .{ "array_agg", .array_of_first },
    .{ "avg", .average },
    .{ "bit_and", .first },
    .{ "bit_or", .first },
    .{ "bit_xor", .first },
    .{ "bool_and", gives(.boolean) },
    .{ "bool_or", gives(.boolean) },
    .{ "corr", gives(.real) },
    .{ "count", gives_bigint },
    .{ "covar_pop", gives(.real) },
    .{ "covar_samp", gives(.real) },
    .{ "cume_dist", gives(.real) },
    .{ "dense_rank", gives_bigint },
    .{ "every", gives(.boolean) },
    .{ "first_value", .first },
    .{ "grouping", gives_integer },
    .{ "json_agg", gives(.json) },
    .{ "json_agg_strict", gives(.json) },
    .{ "json_object_agg", gives(.json) },
    .{ "json_object_agg_strict", gives(.json) },
    .{ "json_object_agg_unique", gives(.json) },
    .{ "json_object_agg_unique_strict", gives(.json) },
    .{ "jsonb_agg", gives(.jsonb) },
    .{ "jsonb_agg_strict", gives(.jsonb) },
    .{ "jsonb_object_agg", gives(.jsonb) },
    .{ "jsonb_object_agg_strict", gives(.jsonb) },
    .{ "jsonb_object_agg_unique", gives(.jsonb) },
    .{ "jsonb_object_agg_unique_strict", gives(.jsonb) },
    .{ "lag", .first },
    .{ "last_value", .first },
    .{ "lead", .first },
    .{ "max", .first },
    .{ "min", .first },
    .{ "nth_value", .first },
    .{ "ntile", gives_integer },
    .{ "percent_rank", gives(.real) },
    .{ "rank", gives_bigint },
    .{ "regr_avgx", gives(.real) },
    .{ "regr_avgy", gives(.real) },
    .{ "regr_count", gives_bigint },
    .{ "regr_intercept", gives(.real) },
    .{ "regr_r2", gives(.real) },
    .{ "regr_slope", gives(.real) },
    .{ "regr_sxx", gives(.real) },
    .{ "regr_sxy", gives(.real) },
    .{ "regr_syy", gives(.real) },
    .{ "row_number", gives_bigint },
    .{ "stddev", .variance },
    .{ "stddev_pop", .variance },
    .{ "stddev_samp", .variance },
    .{ "string_agg", .text_or_bytes },
    .{ "sum", .sum },
    .{ "var_pop", .variance },
    .{ "var_samp", .variance },
    .{ "variance", .variance },
    // One of the arguments
    .{ "coalesce", .common },
    .{ "greatest", .common },
    .{ "least", .common },
    .{ "nullif", .first },
    // Numbers
    .{ "abs", .first },
    .{ "int2shl", .first },
    .{ "int2shr", .first },
    .{ "int4shl", .first },
    .{ "int4shr", .first },
    .{ "acos", gives(.real) },
    .{ "acosd", gives(.real) },
    .{ "acosh", gives(.real) },
    .{ "asin", gives(.real) },
    .{ "asind", gives(.real) },
    .{ "asinh", gives(.real) },
    .{ "atan", gives(.real) },
    .{ "atan2", gives(.real) },
    .{ "atan2d", gives(.real) },
    .{ "atand", gives(.real) },
    .{ "atanh", gives(.real) },
    .{ "cbrt", gives(.real) },
    .{ "ceil", .rounded },
    .{ "ceiling", .rounded },
    .{ "cos", gives(.real) },
    .{ "erf", gives(.real) },
    .{ "erfc", gives(.real) },
    .{ "cosd", gives(.real) },
    .{ "cosh", gives(.real) },
    .{ "cot", gives(.real) },
    .{ "cotd", gives(.real) },
    .{ "degrees", gives(.real) },
    .{ "div", gives(.numeric) },
    .{ "exp", .exact_or_real },
    .{ "factorial", gives(.numeric) },
    .{ "floor", .rounded },
    .{ "gcd", .common },
    .{ "lcm", .common },
    .{ "ln", .exact_or_real },
    .{ "log", .logarithm },
    .{ "log10", .exact_or_real },
    .{ "min_scale", gives_integer },
    .{ "mod", .common },
    .{ "pi", gives(.real) },
    .{ "pow", .exact_or_real },
    .{ "power", .exact_or_real },
    .{ "radians", gives(.real) },
    .{ "round", .rounded },
    .{ "sign", .rounded },
    .{ "scale", gives_integer },
    .{ "sin", gives(.real) },
    .{ "sind", gives(.real) },
    .{ "sinh", gives(.real) },
    .{ "sqrt", .exact_or_real },
    .{ "tan", gives(.real) },
    .{ "tand", gives(.real) },
    .{ "tanh", gives(.real) },
    .{ "to_number", gives(.numeric) },
    .{ "trim_scale", gives(.numeric) },
    .{ "trunc", .rounded },
    .{ "width_bucket", gives_integer },
    // Text
    .{ "ascii", gives_integer },
    .{ "btrim", .text_or_bytes },
    .{ "char_length", gives_integer },
    .{ "character_length", gives_integer },
    .{ "chr", gives(.text) },
    .{ "concat", gives(.text) },
    .{ "concat_ws", gives(.text) },
    .{ "decode", gives(.blob) },
    .{ "encode", gives(.text) },
    .{ "format", gives(.text) },
    .{ "bit_count", gives_bigint },
    .{ "bit_length", gives_integer },
    .{ "get_bit", gives_integer },
    .{ "get_byte", gives_integer },
    .{ "set_bit", gives(.blob) },
    .{ "set_byte", gives(.blob) },
    .{ "sha224", gives(.blob) },
    .{ "sha256", gives(.blob) },
    .{ "sha384", gives(.blob) },
    .{ "sha512", gives(.blob) },
    .{ "hashtext", gives_integer },
    .{ "hashtextextended", gives_bigint },
    .{ "initcap", gives(.text) },
    .{ "left", gives(.text) },
    .{ "length", gives_integer },
    .{ "isempty", gives(.boolean) },
    .{ "lower", gives(.text) },
    .{ "lower_inc", gives(.boolean) },
    .{ "lower_inf", gives(.boolean) },
    .{ "multirange", .first },
    .{ "range_merge", .first },
    .{ "lpad", gives(.text) },
    .{ "ltrim", .text_or_bytes },
    .{ "md5", gives(.text) },
    .{ "octet_length", gives_integer },
    .{ "overlay", .text_or_bytes },
    .{ "parse_ident", .text_array },
    .{ "pg_size_bytes", gives_bigint },
    .{ "quote_ident", gives(.text) },
    .{ "unistr", gives(.text) },
    .{ "quote_literal", gives(.text) },
    .{ "quote_nullable", gives(.text) },
    .{ "regexp_count", gives_integer },
    .{ "regexp_instr", gives_integer },
    .{ "regexp_like", gives(.boolean) },
    .{ "~~ any", gives(.boolean) },
    .{ "~~ all", gives(.boolean) },
    .{ "!~~ any", gives(.boolean) },
    .{ "!~~ all", gives(.boolean) },
    .{ "~~* any", gives(.boolean) },
    .{ "~~* all", gives(.boolean) },
    .{ "!~~* any", gives(.boolean) },
    .{ "!~~* all", gives(.boolean) },
    .{ "~ any", gives(.boolean) },
    .{ "~ all", gives(.boolean) },
    .{ "!~ any", gives(.boolean) },
    .{ "!~ all", gives(.boolean) },
    .{ "~* any", gives(.boolean) },
    .{ "~* all", gives(.boolean) },
    .{ "!~* any", gives(.boolean) },
    .{ "!~* all", gives(.boolean) },
    .{ "regexp_match", .text_array },
    .{ "regexp_split_to_array", .text_array },
    .{ "regexp_replace", gives(.text) },
    .{ "regexp_substr", gives(.text) },
    .{ "repeat", gives(.text) },
    .{ "replace", gives(.text) },
    .{ "reverse", gives(.text) },
    .{ "right", gives(.text) },
    .{ "rpad", gives(.text) },
    .{ "rtrim", .text_or_bytes },
    .{ "split_part", gives(.text) },
    .{ "starts_with", gives(.boolean) },
    .{ "string_to_array", .text_array },
    .{ "strpos", gives_integer },
    .{ "position", gives_integer },
    .{ "like_escape", .text_or_bytes },
    .{ "substr", .text_or_bytes },
    .{ "substring", .text_or_bytes },
    .{ "to_char", gives(.text) },
    .{ "to_hex", gives(.text) },
    .{ "translate", gives(.text) },
    .{ "trim", .text_or_bytes },
    .{ "upper", gives(.text) },
    .{ "upper_inc", gives(.boolean) },
    .{ "upper_inf", gives(.boolean) },
    // Dates and times
    .{ "age", gives(.interval) },
    .{ "clock_timestamp", gives(.timestamptz) },
    .{ "current_date", gives(.date) },
    .{ "current_time", gives(.time) },
    .{ "current_timestamp", gives(.timestamptz) },
    .{ "date_part", gives(.real) },
    .{ "date_trunc", .truncated },
    .{ "date_add", gives(.timestamptz) },
    .{ "date_bin", .truncated },
    .{ "date_subtract", gives(.timestamptz) },
    .{ "isfinite", gives(.boolean) },
    .{ "justify_days", gives(.interval) },
    .{ "justify_hours", gives(.interval) },
    .{ "justify_interval", gives(.interval) },
    .{ "make_interval", gives(.interval) },
    .{ "make_timestamptz", gives(.timestamptz) },
    .{ "extract", gives(.numeric) },
    .{ "localtimestamp", gives(.timestamp) },
    .{ "make_date", gives(.date) },
    .{ "make_time", gives(.time) },
    .{ "make_timestamp", gives(.timestamp) },
    .{ "now", gives(.timestamptz) },
    .{ "overlaps", gives(.boolean) },
    .{ "statement_timestamp", gives(.timestamptz) },
    .{ "transaction_timestamp", gives(.timestamptz) },
    .{ "timezone", .in_zone },
    .{ "to_date", gives(.date) },
    .{ "to_timestamp", gives(.timestamptz) },
    // Networks
    .{ "abbrev", gives(.text) },
    .{ "broadcast", gives(.inet) },
    .{ "family", gives_integer },
    .{ "host", gives(.text) },
    .{ "hostmask", gives(.inet) },
    .{ "inet_merge", gives(.cidr) },
    .{ "inet_same_family", gives(.boolean) },
    .{ "inetand", gives(.inet) },
    .{ "inetmi", gives_bigint },
    .{ "inetmi_int8", gives(.inet) },
    .{ "inetnot", gives(.inet) },
    .{ "inetor", gives(.inet) },
    .{ "inetpl", gives(.inet) },
    .{ "int8pl_inet", gives(.inet) },
    .{ "masklen", gives_integer },
    .{ "netmask", gives(.inet) },
    .{ "network", gives(.cidr) },
    .{ "network_overlap", gives(.boolean) },
    .{ "network_sub", gives(.boolean) },
    .{ "network_subeq", gives(.boolean) },
    .{ "network_sup", gives(.boolean) },
    .{ "network_supeq", gives(.boolean) },
    .{ "set_masklen", .first },
    // Arrays
    .{ "trim_array", .first },
    .{ "array_sample", .first },
    .{ "array_shuffle", .first },
    .{ "array_append", .first },
    .{ "enum_first of", .element_of_first },
    .{ "enum_last of", .element_of_first },
    .{ "enum_range of", .first },
    .{ "arrayoverlap", .overlap },
    .{ "array_cat", .first },
    .{ "array_larger", .first },
    .{ "array_smaller", .first },
    .{ "array_dims", gives(.text) },
    .{ "array_fill", .array_of_first },
    .{ "array_length", gives_integer },
    .{ "array_lower", gives_integer },
    .{ "array_ndims", gives_integer },
    .{ "array_position", gives_integer },
    .{ "array_positions", .integer_array },
    .{ "array_prepend", .second },
    .{ "array_remove", .first },
    .{ "array_replace", .first },
    .{ "array_to_string", gives(.text) },
    .{ "array_upper", gives_integer },
    .{ "cardinality", gives_integer },
    // JSON
    .{ "array_to_json", gives(.json) },
    .{ "json_array_length", gives_integer },
    .{ "json_build_array", gives(.json) },
    .{ "json_build_object", gives(.json) },
    .{ "json_extract_path", gives(.json) },
    .{ "json_extract_path_text", gives(.text) },
    .{ "json_key_exists", gives(.boolean) },
    .{ "json_object", gives(.json) },
    .{ "json_pretty", gives(.text) },
    .{ "row_to_jsonb", gives(.jsonb) },
    .{ "json_query", gives(.jsonb) },
    .{ "json_exists", gives(.boolean) },
    .{ "json_insert", gives(.jsonb) },
    .{ "json_set", gives(.jsonb) },
    .{ "json_strip_nulls", gives(.json) },
    .{ "json_typeof", gives(.text) },
    .{ "json_value", gives(.text) },
    .{ "jsonb_array_length", gives_integer },
    .{ "jsonb_build_array", gives(.jsonb) },
    .{ "jsonb_build_object", gives(.jsonb) },
    .{ "jsonb_exists", gives(.boolean) },
    .{ "jsonb_extract_path", gives(.jsonb) },
    .{ "jsonb_extract_path_text", gives(.text) },
    .{ "jsonb_insert", gives(.jsonb) },
    .{ "jsonb_object", gives(.jsonb) },
    .{ "jsonb_path_exists", gives(.boolean) },
    .{ "jsonb_path_exists_opr", gives(.boolean) },
    .{ "jsonb_path_exists_tz", gives(.boolean) },
    .{ "jsonb_path_match", gives(.boolean) },
    .{ "jsonb_path_match_opr", gives(.boolean) },
    .{ "jsonb_path_match_tz", gives(.boolean) },
    .{ "jsonb_path_query_array", gives(.jsonb) },
    .{ "jsonb_path_query_array_tz", gives(.jsonb) },
    .{ "jsonb_path_query_first", gives(.jsonb) },
    .{ "jsonb_path_query_first_tz", gives(.jsonb) },
    .{ "jsonb_pretty", gives(.text) },
    .{ "jsonb_set", gives(.jsonb) },
    .{ "jsonb_set_lax", gives(.jsonb) },
    .{ "jsonb_strip_nulls", gives(.jsonb) },
    .{ "jsonb_typeof", gives(.text) },
    .{ "row_to_json", gives(.json) },
    .{ "to_json", gives(.json) },
    .{ "to_jsonb", gives(.jsonb) },
    // Search in text
    .{ "array_to_tsvector", gives(.tsvector) },
    .{ "get_current_ts_config", gives(.text) },
    .{ "numnode", gives_integer },
    .{ "phraseto_tsquery", gives(.tsquery) },
    .{ "plainto_tsquery", gives(.tsquery) },
    .{ "querytree", gives(.text) },
    .{ "setweight", gives(.tsvector) },
    .{ "strip", gives(.tsvector) },
    .{ "to_tsquery", gives(.tsquery) },
    .{ "to_tsvector", gives(.tsvector) },
    .{ "ts_delete", gives(.tsvector) },
    .{ "ts_filter", gives(.tsvector) },
    .{ "range_adjacent", gives(.boolean) },
    .{ "range_overleft", gives(.boolean) },
    .{ "range_overright", gives(.boolean) },
    .{ "ts_headline", .document },
    .{ "ts_rank", gives_short_real },
    .{ "ts_rank_cd", gives_short_real },
    .{ "tsquery_and", gives(.tsquery) },
    .{ "tsquery_not", gives(.tsquery) },
    .{ "tsquery_phrase", gives(.tsquery) },
    .{ "tsvector_to_array", .text_array },
    .{ "websearch_to_tsquery", gives(.tsquery) },
    // The database
    .{ "current_database", gives(.text) },
    .{ "current_schema", gives(.text) },
    .{ "current_catalog", gives(.text) },
    .{ "current_role", gives(.text) },
    .{ "current_user", gives(.text) },
    .{ "session_user", gives(.text) },
    .{ "system_user", gives(.text) },
    .{ "gen_random_uuid", gives(.uuid) },
    .{ "num_nonnulls", gives_integer },
    .{ "num_nulls", gives_integer },
    .{ "pg_database_size", gives_bigint },
    .{ "pg_table_size", gives_bigint },
    .{ "pg_total_relation_size", gives_bigint },
    .{ "current_setting", gives(.text) },
    .{ "set_config", gives(.text) },
    .{ "pg_is_in_recovery", gives(.boolean) },
    .{ "currval", gives_bigint },
    .{ "lastval", gives_bigint },
    .{ "nextval", gives_bigint },
    .{ "pg_get_serial_sequence", gives(.text) },
    .{ "setval", gives_bigint },
    .{ "txid_current", gives_bigint },
    .{ "typeof", gives(.text) },
    .{ "version", gives(.text) },
});
