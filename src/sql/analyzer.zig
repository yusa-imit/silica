//! Semantic Analyzer — name resolution and type checking for SQL ASTs.
//!
//! Validates parsed SQL statements against the schema catalog:
//! - Table existence checks for SELECT, INSERT, UPDATE, DELETE
//! - Column reference resolution (unqualified and qualified)
//! - SELECT * and table.* expansion
//! - Type compatibility checking in expressions
//! - Alias resolution in SELECT columns and FROM clauses
//! - Duplicate column/alias detection

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const call_place = @import("call_place.zig");
const Place = call_place.Place;
const cast_failure = @import("cast_failure.zig");
const catalog_mod = @import("catalog.zig");
const executor = @import("executor.zig");
const function_mod = @import("function.zig");
const hidden_column = @import("hidden_column.zig");
const json_fields = @import("json_fields.zig");
const own_function = @import("own_function.zig");
const planner = @import("planner.zig");
const rewrite = @import("rewrite.zig");
const set_function = @import("set_function.zig");
const trigram_function = @import("trigram_function.zig");
const schema_mod = @import("schema.zig");
const system_catalog = @import("system_catalog.zig");
const system_function = @import("system_function.zig");
const with_query = @import("with_query.zig");

const ColumnInfo = catalog_mod.ColumnInfo;
const ColumnType = catalog_mod.ColumnType;
const TableInfo = catalog_mod.TableInfo;
const composite_mod = @import("composite.zig");
const Composite = composite_mod.Composite;
const Target = cast.Target;
const TypeName = cast_failure.TypeName;

// ── Analysis Errors ────────────────────────

pub const AnalysisError = struct {
    message: []const u8,
    kind: ErrorKind,
    /// The part of the statement that is wrong. Empty if it is not one part.
    part: []const u8 = "",
    /// What the user can do about it. Empty if there is nothing to say.
    hint: []const u8 = "",
    /// The call of a function that does not exist, whose message needs the types of its arguments.
    call: ?WrongCall = null,
};

pub const WrongCall = struct {
    is_procedure: bool = false,
    /// There is a function for a CALL, or a procedure for another call.
    is_other_kind: bool = false,
    name: []const u8,
    args: []const *const ast.Expr,
};

pub const ErrorKind = enum {
    table_not_found,
    table_exists,
    column_not_found,
    ambiguous_column,
    duplicate_alias,
    duplicate_column,
    duplicate_window,
    /// No operator for the types of its sides.
    operator_not_found,
    function_not_found,
    /// An aggregate where there are no groups of rows.
    grouping,
    /// A window function where there is no result that it could read.
    windowing,
    /// A function of another kind than the call needs.
    wrong_function,
    type_mismatch,
    column_count_mismatch,
    /// The names in `AS q (a, b)`, if the query has not so many columns.
    too_many_names,
    invalid_expression,
    star_not_allowed,
    not_supported,
    /// A statement would change a table of the system.
    system_table,
    no_rows,

    pub fn sqlstate(self: ErrorKind) *const [5:0]u8 {
        return switch (self) {
            .table_not_found => "42P01",
            .table_exists => "42P07",
            .column_not_found => "42703",
            .ambiguous_column => "42702",
            .duplicate_alias => "42712",
            .duplicate_column => "42701",
            .duplicate_window, .windowing => "42P20",
            .operator_not_found, .function_not_found => "42883",
            .grouping => "42803",
            .wrong_function => "42809",
            .type_mismatch => "42804",
            .column_count_mismatch, .invalid_expression, .star_not_allowed => "42601",
            .too_many_names => "42P10",
            .not_supported => "0A000",
            .system_table => "42501",
            .no_rows => "42809",
        };
    }
};

// ── Resolved Column Info ───────────────────────

/// A column resolved during analysis.
pub const ResolvedColumn = struct {
    table: []const u8,
    column: []const u8,
    column_type: ColumnType,
    /// Without what the catalog keeps apart from the column, see `Analyzer.shownTarget`.
    modifier: catalog_mod.TypeModifier = .{},
    has_modifier: bool = false,
    index: usize,

    fn target(self: *const ResolvedColumn) Target {
        return .{ .column_type = self.column_type, .modifier = self.modifier };
    }
};

// ── Schema Provider ────────────────────────

/// Abstraction over the schema catalog for testability.
/// In production, this wraps Catalog; in tests, uses in-memory tables.
pub const SchemaProvider = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    /// Of whoever asks, if it can borrow a table.
    borrower: ?*ast.AstArena = null,

    const VTable = struct {
        getTable: *const fn (
            ptr: *anyopaque,
            borrower: ?*ast.AstArena,
            allocator: Allocator,
            name: []const u8,
        ) ?TableInfo,
        tableExists: *const fn (ptr: *anyopaque, name: []const u8) bool,
        findRowType: *const fn (ptr: *anyopaque, name: []const u8) ?*const Composite,
        findOther: *const fn (ptr: *anyopaque, name: []const u8) Other,
        findFunction: *const fn (ptr: *anyopaque, name: []const u8, args_count: usize) Found,
        hasFunctionOfRow: *const fn (ptr: *anyopaque, name: []const u8) bool,
        /// The type of a column of a table with all that the catalog knows about it. The names are
        /// of such a column.
        getColumnType: *const fn (ptr: *anyopaque, table: []const u8, column: []const u8) ?Target,
        /// Whether INSTEAD OF triggers of a view do what a statement does.
        hasInstead: *const fn (
            ptr: *anyopaque,
            name: []const u8,
            event: ast.TriggerEvent,
        ) bool = never,
    };

    fn never(_: *anyopaque, _: []const u8, _: ast.TriggerEvent) bool {
        return false;
    }

    pub fn hasInstead(self: SchemaProvider, name: []const u8, event: ast.TriggerEvent) bool {
        return self.vtable.hasInstead(self.ptr, name, event);
    }

    pub fn getColumnType(self: SchemaProvider, table: []const u8, column: []const u8) ?Target {
        return self.vtable.getColumnType(self.ptr, table, column);
    }

    /// `allocator` is one of an arena. The result is there as long as the arena and `borrower` are.
    pub fn getTable(self: SchemaProvider, allocator: Allocator, name: []const u8) ?TableInfo {
        return self.vtable.getTable(self.ptr, self.borrower, allocator, name);
    }

    pub fn tableExists(self: SchemaProvider, name: []const u8) bool {
        return self.vtable.tableExists(self.ptr, name);
    }

    /// The type that the rows of a table have.
    pub fn findRowType(self: SchemaProvider, name: []const u8) ?*const Composite {
        return self.vtable.findRowType(self.ptr, name);
    }

    /// What has the name of a table and is none.
    pub const Other = enum {
        nothing,
        /// An index or a composite type. No query can read these.
        no_rows,
        /// A query can read it, but no statement changes it as a table.
        sequence,
    };

    pub fn findOther(self: SchemaProvider, name: []const u8) Other {
        return self.vtable.findOther(self.ptr, name);
    }

    /// What there is for a call of a function that CREATE FUNCTION or an extension has made.
    pub const Found = enum { nothing, other_arguments, procedure, aggregate, function };

    pub fn findFunction(self: SchemaProvider, name: []const u8, args_count: usize) Found {
        return self.vtable.findFunction(self.ptr, name, args_count);
    }

    /// See `schema.findOfRow`.
    pub fn hasFunctionOfRow(self: SchemaProvider, name: []const u8) bool {
        return self.vtable.hasFunctionOfRow(self.ptr, name);
    }
};

// ── Scope ────────────────────────────

/// A table visible in the current query scope (from FROM/JOIN).
const ScopeTable = struct {
    /// Alias or table name as visible in the query.
    alias: []const u8,
    /// Actual table name in the catalog.
    table_name: []const u8,
    /// Column metadata from the catalog.
    columns: []const ColumnInfo,
    /// The names of columns that USING has put into a table of their own. Only `alias.name` still
    /// means the one of this table.
    shared: []const []const u8 = &.{},
    /// Whether it has the columns of `hidden_column.zig`.
    has_hidden: bool = false,
    /// Whether only `typing.zig` knows all columns.
    is_open: bool = false,

    fn showsAlone(self: *const ScopeTable, column: []const u8) bool {
        for (self.shared) |name| if (std.ascii.eqlIgnoreCase(name, column)) return false;
        return true;
    }
};

// ── Analyzer ───────────────────────────

/// The tables of one query. Queries inside another have a scope of their own.
const Scope = struct {
    /// Where its tables begin in `scope_tables`. They end where the next scope begins.
    start: usize = 0,
    /// True while a query in its FROM is analyzed, which does not see the tables beside it.
    is_hidden: bool = false,
};

/// What a column name stands for.
const Lookup = union(enum) {
    column: ResolvedColumn,
    ambiguous,
    no_column,
    no_table,
};

const Cte = struct {
    name: []const u8,
    columns: []const ColumnInfo,
    /// False for a statement that changes a table and has no RETURNING.
    has_rows: bool = true,
};

/// How deep queries can be inside each other.
const scopes_max = 64;

pub const Analyzer = struct {
    allocator: Allocator,
    schema: SchemaProvider,
    errors: std.ArrayListUnmanaged(AnalysisError),
    /// Something was not looked at, so the statement must not run.
    is_out_of_memory: bool = false,
    /// Whether a table can have a column with values of an enum or of a CHAR, see
    /// `typing.shareTypes`.
    needs_types: bool = false,
    /// Whether the name of a table can stand for a row of it.
    has_rows: bool = true,
    /// The tables of all open scopes, the innermost last.
    scope_tables: std.ArrayListUnmanaged(ScopeTable),
    /// The open scopes, the innermost last. There is always one.
    scopes: [scopes_max]Scope = @splat(.{}),
    scopes_len: usize = 1,
    /// Arena for strings produced during analysis.
    arena: std.heap.ArenaAllocator,
    /// The WITH queries that can be read here, the innermost last.
    ctes: std.ArrayListUnmanaged(Cte) = .empty,
    /// Set while analyzing a MATCH_RECOGNIZE DEFINE/MEASURES expression: the
    /// declared pattern variable names, so `var.column` qualifiers can be
    /// resolved against the underlying source table instead of a table alias.
    mr_pattern_vars: ?[]const []const u8 = null,
    /// Columns of the MATCH_RECOGNIZE source table, used to resolve
    /// `var.column` qualifiers while `mr_pattern_vars` is set. Null when the
    /// source has no known column list (e.g. an unresolved subquery source).
    mr_source_columns: ?[]const ColumnInfo = null,
    /// The clause or the function that is being analyzed, if a function that gives a set of rows
    /// cannot be in it.
    set_place: ?Place = null,

    pub fn init(allocator: Allocator, schema: SchemaProvider) Analyzer {
        return .{
            .allocator = allocator,
            .schema = schema,
            .errors = .empty,
            .scope_tables = .empty,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *Analyzer) void {
        self.errors.deinit(self.allocator);
        self.scope_tables.deinit(self.allocator);
        self.ctes.deinit(self.allocator);
        self.arena.deinit();
    }

    fn addError(self: *Analyzer, kind: ErrorKind, comptime fmt: []const u8, args: anytype) void {
        self.addErrorAt("", kind, fmt, args);
    }

    /// An error that one part of the statement has, such as a name.
    fn addErrorAt(
        self: *Analyzer,
        part: []const u8,
        kind: ErrorKind,
        comptime fmt: []const u8,
        args: anytype,
    ) void {
        const message = std.fmt.allocPrint(self.arena.allocator(), fmt, args) catch
            return self.noteOutOfMemory();
        const err: AnalysisError = .{ .message = message, .kind = kind, .part = part };
        self.errors.append(self.allocator, err) catch self.noteOutOfMemory();
    }

    fn noteOutOfMemory(self: *Analyzer) void {
        self.is_out_of_memory = true;
    }

    fn clearScope(self: *Analyzer) void {
        self.scope_tables.clearRetainingCapacity();
        self.scopes[0] = .{};
        self.scopes_len = 1;
        self.ctes.clearRetainingCapacity();
    }

    /// Begin a query inside the current one. False, with an error, if they are too many.
    fn openScope(self: *Analyzer) bool {
        if (self.scopes_len == scopes_max) {
            const text = "queries are nested deeper than {d} levels";
            self.addError(.invalid_expression, text, .{scopes_max});
            return false;
        }
        self.scopes[self.scopes_len] = .{ .start = self.scope_tables.items.len };
        self.scopes_len += 1;
        return true;
    }

    fn closeScope(self: *Analyzer) void {
        assert(self.scopes_len > 1);
        self.scopes_len -= 1;
        self.scope_tables.shrinkRetainingCapacity(self.scopes[self.scopes_len].start);
    }

    /// The tables of the current query.
    fn currentTables(self: *Analyzer) []ScopeTable {
        return self.scope_tables.items[self.scopes[self.scopes_len - 1].start..];
    }

    fn addToScope(
        self: *Analyzer,
        alias: []const u8,
        table_name: []const u8,
        columns: []const ColumnInfo,
    ) bool {
        for (self.currentTables()) |table| {
            if (!std.mem.eql(u8, table.alias, alias)) continue;
            const text = "table name \"{s}\" specified more than once";
            self.addErrorAt(alias, .duplicate_alias, text, .{alias});
            return false;
        }
        for (columns) |*column| switch (column.column_type) {
            // The columns of `SchemaProvider` do not say what the elements of an array are.
            .@"enum", .array, .record, .untyped => self.needs_types = true,
            // Few operators and functions take these.
            .tsvector, .tsquery, .range, .multirange, .extended => self.needs_types = true,
            // Another text beside one of these changes how the two are compared.
            .citext => self.needs_types = true,
            .text => if (cast.Target.ofColumn(column).hasCharacters()) {
                self.needs_types = true;
            },
            // It is the number of an object or of a row, and a client reads and writes a name for
            // it. A domain looks the same here.
            .integer => if (column.flags.has_modifier) {
                self.needs_types = true;
            },
            else => {},
        };
        self.scope_tables.append(self.allocator, .{
            .alias = alias,
            .table_name = table_name,
            .columns = columns,
        }) catch {
            self.noteOutOfMemory();
            return false;
        };
        return true;
    }

    /// Add a table to the current scope. Returns false if there is no such table, or the alias is
    /// taken.
    fn addTableToScope(self: *Analyzer, table_name: []const u8, alias: ?[]const u8) bool {
        return self.addToScopeFrom(&.{}, table_name, alias);
    }

    /// Adds one of the WITH queries, or else the table with this name.
    fn addToScopeFrom(
        self: *Analyzer,
        ctes: []const Cte,
        table_name: []const u8,
        alias: ?[]const u8,
    ) bool {
        const visible_name = alias orelse table_name;
        var i = ctes.len;
        while (i > 0) {
            i -= 1;
            const cte = ctes[i];
            if (!std.mem.eql(u8, cte.name, table_name)) continue;
            if (!cte.has_rows) {
                const text = "WITH query \"{s}\" does not have a RETURNING clause";
                self.addErrorAt(table_name, .not_supported, text, .{table_name});
                return false;
            }
            return self.addToScope(visible_name, cte.name, cte.columns);
        }
        const table_info = self.schema.getTable(self.allocator, table_name) orelse {
            self.noteMissingTable(table_name);
            return false;
        };
        // A view does not say which of its texts are a CHAR.
        if (table_info.data_root_page_id == 0) self.needs_types = true;
        return self.addStoredToScope(visible_name, &table_info);
    }

    /// Adds a table with its hidden columns, or a view.
    fn addStoredToScope(self: *Analyzer, alias: []const u8, table: *const TableInfo) bool {
        if (!self.addToScope(alias, table.name, table.columns)) return false;
        const added = &self.scope_tables.items[self.scope_tables.items.len - 1];
        added.has_hidden = hidden_column.areIn(table);
        return true;
    }

    fn noteMissingTable(self: *Analyzer, name: []const u8) void {
        if (system_catalog.has(name)) {
            const text = "permission denied: \"{s}\" is a system catalog";
            return self.addErrorAt(name, .system_table, text, .{name});
        }
        const own = schema_mod.ownName(name);
        switch (self.schema.findOther(name)) {
            .no_rows => self.addErrorAt(own, .no_rows, "cannot open relation \"{s}\"", .{own}),
            .sequence => self.addErrorAt(own, .no_rows, "cannot change sequence \"{s}\"", .{own}),
            .nothing => {
                const text = "relation \"{s}\" does not exist";
                const asked = schema_mod.asked(name);
                self.addErrorAt(asked, .table_not_found, text, .{asked});
            },
        }
    }

    fn noteSecondColumn(self: *Analyzer, name: []const u8) void {
        const text = "column \"{s}\" specified more than once";
        self.addErrorAt(name, .duplicate_column, text, .{name});
    }

    fn noteMissingColumn(self: *Analyzer, table: []const u8, column: []const u8) void {
        const text = "column \"{s}\" of relation \"{s}\" does not exist";
        const args = .{ column, schema_mod.ownName(table) };
        self.addErrorAt(column, .column_not_found, text, args);
    }

    /// Register a table function's output columns in scope.
    fn addTableFunctionToScope(self: *Analyzer, ref: *const ast.TableRef) void {
        const call = ref.table_function;
        if (set_function.find(call.name)) |function| {
            if (function.needs_columns and !function.takes(call.args.len)) {
                return self.noteWrongCall(.{ .name = call.name, .args = call.args });
            }
        }
        if (call.columns.len > 0) {
            self.needs_types = true; // As for one in an expression.
            const found = self.schema.findFunction(call.name, call.args.len);
            if (found == .other_arguments or found == .procedure) self.noteWrongCall(.{
                .is_other_kind = found == .procedure,
                .name = call.name,
                .args = call.args,
            });
            if (found == .aggregate) {
                const wrong: call_place.Misplaced = .{ .call = .aggregate, .place = .from };
                self.addErrorAt(call.name, .grouping, "{f}", .{wrong});
            }
            return self.addTableFunctionColumns(&call) catch self.noteOutOfMemory();
        }
        const function = set_function.find(call.name).?; // The parser makes no others.
        // The arrays of `unnest` are side by side.
        const is_unnest = std.ascii.eqlIgnoreCase(call.name, "unnest") and call.args.len > 0;
        if (!function.takes(call.args.len) and !is_unnest) {
            return self.noteWrongCall(.{ .name = call.name, .args = call.args });
        }
        if (is_unnest) {
            const is_done = self.addUnnestColumns(&call) catch return self.noteOutOfMemory();
            if (is_done) return;
        }
        const is_open = is_unnest and for (call.args) |arg| {
            if (self.canHaveRows(arg)) break true;
        } else false;
        self.addTableFunctionColumns(&call) catch self.noteOutOfMemory();
        if (!is_open or self.scope_tables.items.len == 0) return;
        const added = &self.scope_tables.items[self.scope_tables.items.len - 1];
        added.is_open = true;
    }

    /// Whether nobody knows here that a value is no row and has none.
    fn canHaveRows(self: *Analyzer, value: *const ast.Expr) bool {
        const parts = switch (rewrite.bare(value).*) {
            .string_literal, .null_literal => return false,
            .array_constructor => |elements| elements,
            // What the functions of the database give is of the types of their arguments.
            .function_call => |call| parts: {
                const found = self.schema.findFunction(call.name, call.args.len);
                break :parts if (found == .nothing) call.args else return true;
            },
            else => {
                const target = self.shownTarget(value);
                return switch (target.column_type) {
                    .untyped, .record => true,
                    .array => target.modifier.element == .untyped,
                    else => false,
                };
            },
        };
        return for (parts) |part| {
            if (self.canHaveRows(part)) break true;
        } else false;
    }

    /// The fields of rows as columns. False if no array is known to have rows.
    fn addUnnestColumns(
        self: *Analyzer,
        call: *const @FieldType(ast.TableRef, "table_function"),
    ) Allocator.Error!bool {
        const arena = self.arena.allocator();
        const arrays = try arena.alloc(Target, call.args.len);
        for (arrays, call.args) |*array, arg| array.* = self.shownTarget(arg);
        const known = try composite_mod.unnestColumns(arena, arrays, call.column_names) orelse
            return false;
        const has_number = call.with_ordinality;
        const columns = try arena.alloc(ColumnInfo, known.len + @intFromBool(has_number));
        for (columns[0..known.len], known) |*column, *own| column.* = .{
            .name = own.name,
            .column_type = own.type.column_type,
            .flags = .{ .has_modifier = !std.meta.eql(own.type.modifier, .{}) },
            .modifier = own.type.modifier,
        };
        const names = call.column_names;
        if (has_number) columns[known.len] = .{
            .name = if (names.len > known.len) names[known.len] else "ordinality",
            .column_type = .integer,
            .flags = .{},
        };
        self.needs_types = true;
        _ = self.addToScope(call.alias orelse call.name, call.name, columns);
        return true;
    }

    fn addTableFunctionColumns(
        self: *Analyzer,
        call: *const @FieldType(ast.TableRef, "table_function"),
    ) Allocator.Error!void {
        const arena = self.arena.allocator();
        const names = try planner.tableFunctionColumns(arena, .{
            .function_name = call.name,
            .args = call.args,
            .alias = call.alias,
            .with_ordinality = call.with_ordinality,
            .column_names = call.column_names,
            .columns = call.columns,
        });
        const columns = try arena.alloc(ColumnInfo, names.len);
        for (columns, names, 0..) |*column, name, i| {
            const target: cast.Target = if (i < call.columns.len)
                .fromAst(call.columns[i].type.data_type, call.columns[i].type.modifier)
            else
                .{ .column_type = .untyped };
            column.* = .{ .name = name, .column_type = target.column_type, .flags = .{} };
        }
        if (call.with_ordinality) columns[columns.len - 1].column_type = .integer;
        _ = self.addToScope(call.alias orelse call.name, call.name, columns);
    }

    fn addValuesTableToScope(self: *Analyzer, ref: *const ast.TableRef) void {
        const vt = ref.values_table;

        // Determine number of columns from first row
        const n_cols = if (vt.rows.len > 0) vt.rows[0].len else 0;

        const arena = self.arena.allocator();
        const cols = arena.alloc(ColumnInfo, n_cols) catch {
            self.noteOutOfMemory();
            return;
        };

        // Build columns: use provided column_names or generate defaults
        for (0..n_cols) |i| {
            const col_name = if (i < vt.column_names.len)
                vt.column_names[i]
            else
                std.fmt.allocPrint(arena, "column{d}", .{i + 1}) catch {
                    self.noteOutOfMemory();
                    return;
                };

            cols[i] = .{
                .name = col_name,
                .column_type = .untyped, // Each row can have another type here.
                .flags = .{},
            };
        }

        _ = self.addToScope(vt.alias, vt.alias, cols);
    }

    /// Resolve a column reference to the table it belongs to.
    fn resolveColumn(self: *Analyzer, name: ast.Name) ?ResolvedColumn {
        const found = self.findColumn(name);
        if (found != .column and found != .ambiguous and self.isRow(name)) {
            self.needs_types = true; // `typing.zig` puts the columns in its place.
            return null;
        }
        if ((found == .no_column or found == .no_table) and self.isOpen(name.prefix)) {
            self.needs_types = true;
            return null;
        }
        switch (found) {
            .column => |column| {
                // `typing.zig` reads and writes the places of rows.
                if (hidden_column.Column.named(column.column) != null) self.needs_types = true;
                return column;
            },
            .ambiguous => {
                const text = "column reference \"{s}\" is ambiguous";
                self.addErrorAt(name.name, .ambiguous_column, text, .{name.name});
            },
            .no_table => {
                const table = name.prefix.?;
                // `(r).a` for a column `r` that has a row.
                if (name.is_field and self.findColumn(.{ .name = table }) == .column) {
                    self.needs_types = true;
                    return null;
                }
                self.noteMissingEntry(table);
            },
            .no_column => if (name.prefix) |table| {
                // `typing.zig` calls it, or says that the column is missing.
                if (self.has_rows and self.schema.hasFunctionOfRow(name.name)) {
                    self.needs_types = true;
                    return null;
                }
                const text = "column {s}.{s} does not exist";
                self.addErrorAt(table, .column_not_found, text, .{ table, name.name });
            } else {
                const text = "column \"{s}\" does not exist";
                self.addErrorAt(name.name, .column_not_found, text, .{name.name});
            },
        }
        return null;
    }

    /// No table that can be read here has the name.
    fn noteMissingEntry(self: *Analyzer, name: []const u8) void {
        const alias = for (self.scope_tables.items) |*table| {
            if (std.ascii.eqlIgnoreCase(schema_mod.ownName(table.table_name), name)) {
                break table.alias;
            }
        } else {
            const text = "missing FROM-clause entry for table \"{s}\"";
            return self.addErrorAt(name, .table_not_found, text, .{name});
        };
        const text = "invalid reference to FROM-clause entry for table \"{s}\"";
        self.addErrorAt(name, .table_not_found, text, .{name});
        const hint = "Perhaps you meant to reference the table alias \"{s}\".";
        const own = std.fmt.allocPrint(self.arena.allocator(), hint, .{alias}) catch
            return self.noteOutOfMemory();
        self.setHint(own);
    }

    /// The argument of `count(*)`.
    fn isBareStar(expr: *const ast.Expr) bool {
        if (expr.* != .column_ref or expr.column_ref.prefix != null) return false;
        return std.mem.eql(u8, expr.column_ref.name, "*");
    }

    /// Whether `u` or `u.*` stands for a whole row of a table that can be read here.
    fn isRow(self: *const Analyzer, name: ast.Name) bool {
        const is_star = std.mem.eql(u8, name.name, "*");
        const table = if (is_star) name.prefix else if (name.prefix == null) name.name else null;
        const wanted = table orelse return false;
        return self.has_rows and self.findTable(wanted, false) != null;
    }

    /// Whether the table, or without a name any table, can have columns that are not known here.
    fn isOpen(self: *const Analyzer, table: ?[]const u8) bool {
        return self.findTable(table, true) != null;
    }

    /// A table that can be read here.
    fn findTable(self: *const Analyzer, alias: ?[]const u8, is_open: bool) ?*const ScopeTable {
        var end = self.scope_tables.items.len;
        var i = self.scopes_len;
        while (i > 0) {
            i -= 1;
            const scope = self.scopes[i];
            defer end = scope.start;
            if (scope.is_hidden) continue;
            for (self.scope_tables.items[scope.start..end]) |*own| {
                if (is_open and !own.is_open) continue;
                if (alias == null or std.mem.eql(u8, own.alias, alias.?)) return own;
            }
        }
        return null;
    }

    /// Look for a column in the current query, and then in the queries around it.
    fn findColumn(self: *Analyzer, name: ast.Name) Lookup {
        const missing: Lookup = if (name.prefix == null) .no_column else .no_table;
        var end = self.scope_tables.items.len;
        var i = self.scopes_len;
        while (i > 0) {
            i -= 1;
            const scope = self.scopes[i];
            defer end = scope.start;
            if (scope.is_hidden) continue;
            const found = findColumnIn(self.scope_tables.items[scope.start..end], name);
            if (std.meta.activeTag(found) != std.meta.activeTag(missing)) return found;
        }
        return missing;
    }

    fn findColumnIn(tables: []const ScopeTable, name: ast.Name) Lookup {
        var result: Lookup = if (name.prefix == null) .no_column else .no_table;
        for (tables) |table| {
            if (name.prefix) |prefix| {
                if (!std.mem.eql(u8, table.alias, prefix)) continue;
                result = .no_column;
            }
            for (table.columns, 0..) |column, i| {
                if (!std.ascii.eqlIgnoreCase(column.name, name.name)) continue;
                if (name.prefix == null and !table.showsAlone(column.name)) continue;
                if (result == .column) return .ambiguous;
                result = .{ .column = .{
                    .table = table.alias,
                    .column = column.name,
                    .column_type = column.column_type,
                    .modifier = column.modifier,
                    .has_modifier = column.flags.has_modifier,
                    .index = i,
                } };
            }
        }
        if (result == .column) return result;
        return hiddenColumnIn(tables, name) orelse result;
    }

    fn hiddenColumnIn(tables: []const ScopeTable, name: ast.Name) ?Lookup {
        const column = hidden_column.Column.named(name.name) orelse return null;
        var result: ?Lookup = null;
        for (tables) |table| {
            if (!table.has_hidden) continue;
            if (name.prefix) |prefix| if (!std.mem.eql(u8, table.alias, prefix)) continue;
            if (result != null) return .ambiguous;
            const target = column.target();
            result = .{ .column = .{
                .table = table.alias,
                .column = @tagName(column),
                .column_type = target.column_type,
                .modifier = target.modifier,
                .index = table.columns.len + @backingInt(column),
            } };
        }
        return result;
    }

    // ── Statement Analysis ──────────────────────

    /// Analyze a top-level statement.
    pub fn analyze(self: *Analyzer, stmt: ast.Stmt) void {
        self.clearScope();
        self.set_place = switch (stmt) {
            .insert => .values,
            .update, .merge => .update,
            .execute => .execute,
            .call => .call,
            else => .statement,
        };
        switch (stmt) {
            .select => |s| _ = self.analyzeSelect(&s),
            .insert => |s| self.analyzeInsert(&s),
            .update => |s| self.analyzeUpdate(&s),
            .delete => |s| self.analyzeDelete(&s),
            .merge => |s| self.analyzeMerge(&s),
            .create_table => |s| self.analyzeCreateTable(&s),
            .channel, .fetch, .close_cursor => {},
            .declare_cursor => |s| _ = self.analyzeSelect(s.query),
            .set, .show, .reset, .discard => {}, // Config commands need no semantic analysis
            .prepare => |s| self.analyze(s.stmt.*),
            .execute => |s| for (s.arguments) |argument| self.analyzeExpr(argument),
            .deallocate => {},
            .drop_table => |s| self.analyzeDropTable(&s),
            .create_index => |s| self.analyzeCreateIndex(&s),
            .drop_index => {},
            .transaction => {},
            .vacuum, .cluster, .lock => {},
            .analyze => {},
            .create_view => |s| _ = self.analyzeSelect(&s.select),
            .drop_view, .drop_materialized_view, .refresh => {},
            .schema, .extension, .create_type, .alter_type => {},
            .drop_type => {},
            .create_domain => {},
            .alter_domain, .drop_domain, .do_block => {},
            .call => |call| {
                for (call.args) |arg| self.analyzeExpr(arg);
                const count = call.args.len;
                const found = self.schema.findFunction(call.name, count);
                // Also with the name of a built-in function. Beside a function of the user there
                // can be a procedure for other types, and `routine.zig` knows them.
                if (found == .procedure or found == .function) return;
                const is_function = executor.takesArguments(call.name, count) orelse
                    switch (found) {
                        .procedure, .function => unreachable, // SAFETY: see above.
                        .aggregate => true,
                        .nothing, .other_arguments => own_function.isBuiltin(call.name),
                    };
                self.noteWrongCall(.{
                    .is_procedure = true,
                    .is_other_kind = is_function,
                    .name = call.name,
                    .args = call.args,
                });
            },
            .create_function => |s| self.analyzeCreateFunction(&s),
            .alter_function, .drop_function => {}, // See `alter_function.zig` and `routine.zig`.
            .create_trigger => |s| self.analyzeCreateTrigger(&s),
            .drop_trigger => |s| self.analyzeDropTrigger(&s),
            .alter_trigger => |s| self.analyzeAlterTrigger(&s),
            // See `role.zig`, `grant.zig` and `default_privilege.zig`.
            .create_role, .drop_role, .alter_role, .grant, .grant_role => {},
            .default_privileges, .owned, .stored_setting => {},
            .create_policy => |s| self.analyzeCreatePolicy(&s),
            // `policy.alter` looks at it as at one that makes the policy.
            .alter_policy => {},
            .drop_policy => |s| self.analyzeDropPolicy(&s),
            .alter_table => {}, // ALTER TABLE needs no semantic analysis at this stage
            .reindex => {},
            .explain => |s| self.analyze(s.stmt.*),
            .copy => {}, // COPY needs no semantic analysis
            .truncate => {}, // TRUNCATE needs no semantic analysis
            .create_sequence, .alter_sequence, .drop_sequence => {}, // See `sequence.zig`.
            .alter_index, .alter_owner, .comment => {}, // See `relation.zig`.
        }
    }

    /// Analyze an expression that reads a row of a table. `place` is where it stands.
    pub fn analyzeRowExpr(
        self: *Analyzer,
        table: *const TableInfo,
        expr: *const ast.Expr,
        place: Place,
    ) void {
        self.clearScope();
        self.set_place = place;
        // An index does not know that such a row has another value with each new column, and the
        // name would be the old one after a RENAME.
        self.has_rows = false;
        defer self.has_rows = true;
        if (self.addToScope(table.name, table.name, table.columns)) self.analyzeExpr(expr);
    }

    /// Analyze a query in the current scope. Returns its output columns.
    fn analyzeSelect(self: *Analyzer, stmt: *const ast.SelectStmt) []const ColumnInfo {
        return self.analyzeQuery(stmt, null);
    }

    /// `recursive_cte` is the WITH query whose text this is, if it can read its own rows.
    fn analyzeQuery(
        self: *Analyzer,
        stmt: *const ast.SelectStmt,
        recursive_cte: ?*const ast.CteDefinition,
    ) []const ColumnInfo {
        const ctes_len = self.ctes.items.len;
        defer self.ctes.shrinkRetainingCapacity(ctes_len);
        self.analyzeWith(&stmt.with);

        const outer_place = self.set_place;
        defer self.set_place = outer_place;
        // There is one LIMIT for all rows, so it cannot read them. The tables are not there yet.
        assert(self.currentTables().len == 0);
        self.set_place = .limit;
        if (stmt.limit) |limit| self.analyzeExpr(limit);
        self.set_place = .offset;
        if (stmt.offset) |offset| self.analyzeExpr(offset);

        self.analyzeSelectBody(stmt);
        const columns = self.outputColumns(stmt.columns);
        // Its first SELECT gives the columns. The ones after it read them.
        if (recursive_cte) |cte| {
            var inner = cte.*;
            inner.cycle = null; // Its columns are there once the recursion is over.
            self.addCte(&inner, columns);
        }

        var next = stmt.set_operation;
        while (next) |set_operation| : (next = set_operation.right.set_operation) {
            const right = self.analyzeSetOperationSide(set_operation.right);
            if (columns.len == right.len or columns.len == 0 or right.len == 0) continue;
            const text = "each {s} query must have the same number of columns";
            self.addError(.column_count_mismatch, text, .{switch (set_operation.op) {
                .@"union", .union_all => "UNION",
                .intersect, .intersect_all => "INTERSECT",
                .except, .except_all => "EXCEPT",
            }});
        }

        self.set_place = null;
        for (stmt.order_by) |item| {
            if (isOutputName(columns, item.expr)) continue;
            if (stmt.set_operation != null and item.expr.* != .integer_literal) {
                self.addError(
                    .not_supported,
                    "ORDER BY of a set operation needs a column of the result",
                    .{},
                );
                continue;
            }
            self.analyzeExpr(item.expr);
        }
        return columns;
    }

    /// Whether an item of ORDER BY is the name of a column of the result.
    fn isOutputName(columns: []const ColumnInfo, item: *const ast.Expr) bool {
        const expr = rewrite.bare(item);
        if (expr.* != .column_ref or expr.column_ref.prefix != null) return false;
        for (columns) |column| {
            if (std.ascii.eqlIgnoreCase(column.name, expr.column_ref.name)) return true;
        }
        return false;
    }

    /// GROUP BY reads the columns of FROM, and then those of the result.
    fn analyzeGroupKeys(
        self: *Analyzer,
        columns: []const ColumnInfo,
        items: []const *const ast.Expr,
    ) void {
        for (items) |item| {
            const expr = rewrite.bare(item);
            if (expr.* == .column_ref) {
                const found = findColumnIn(self.currentTables(), expr.column_ref);
                if (found == .no_column and isOutputName(columns, expr)) continue;
            }
            self.analyzeExpr(item);
        }
    }

    fn analyzeSetOperationSide(
        self: *Analyzer,
        stmt: *const ast.SelectStmt,
    ) []const ColumnInfo {
        const left = &self.scopes[self.scopes_len - 1];
        assert(!left.is_hidden);
        left.is_hidden = true;
        defer left.is_hidden = false;
        if (!self.openScope()) return &.{};
        defer self.closeScope();
        self.analyzeSelectBody(stmt);
        return self.outputColumns(stmt.columns);
    }

    /// Analyze a query in FROM. It sees the tables beside it only if it is LATERAL.
    fn analyzeFromQuery(
        self: *Analyzer,
        stmt: *const ast.SelectStmt,
        is_lateral: bool,
    ) []const ColumnInfo {
        const outer = &self.scopes[self.scopes_len - 1];
        assert(!outer.is_hidden);
        outer.is_hidden = !is_lateral;
        defer outer.is_hidden = false;
        if (!self.openScope()) return &.{};
        defer self.closeScope();
        return self.analyzeSelect(stmt);
    }

    /// Analyze a query in an expression. It sees everything that the expression sees.
    /// `value IN (SELECT ...)`.
    fn analyzeInSubquery(
        self: *Analyzer,
        value: *const ast.Expr,
        stmt: *const ast.SelectStmt,
    ) void {
        const columns = self.analyzeSubquery(stmt);
        const width: usize = if (value.* == .row_constructor) value.row_constructor.len else 1;
        if (columns.len > 0 and columns.len != width) {
            const amount = if (columns.len > width) "many" else "few";
            const text = "subquery has too {s} columns";
            return self.addError(.column_count_mismatch, text, .{amount});
        }
        if (columns.len == 1) {
            const part = rewrite.nameIn(value) orelse "";
            self.checkComparableTypes(part, value, "=", .ofColumn(&columns[0]));
        }
    }

    const one_column_text = "subquery must return only one column";

    /// `ARRAY(SELECT ...)`. Returns the type of its elements.
    fn analyzeArrayQuery(self: *Analyzer, stmt: *const ast.SelectStmt) Target {
        const columns = self.analyzeSubquery(stmt);
        if (columns.len == 1) return .ofColumn(&columns[0]);
        if (columns.len > 1) {
            self.addError(.column_count_mismatch, one_column_text, .{});
        }
        return .{ .column_type = .untyped };
    }

    fn analyzePlaces(self: *Analyzer, places: []const ast.ArrayPlace) void {
        for (places) |place| {
            if (place.first) |first| self.analyzeExpr(first);
            if (place.last) |last| self.analyzeExpr(last);
        }
    }

    /// `value op ANY (array)` and `value op ALL (SELECT ...)`.
    fn analyzeQuantified(
        self: *Analyzer,
        value: *const ast.Expr,
        op: ast.BinaryOp,
        array: *const ast.Expr,
    ) void {
        self.analyzeExpr(value);
        if (array.* != .array_subquery) return self.analyzeExpr(array);
        const element = self.analyzeArrayQuery(array.array_subquery);
        const part = rewrite.nameIn(value) orelse "";
        self.checkComparableTypes(part, value, op.sign(), element);
    }

    fn analyzeSubquery(self: *Analyzer, stmt: *const ast.SelectStmt) []const ColumnInfo {
        if (!self.openScope()) return &.{};
        defer self.closeScope();
        return self.analyzeSelect(stmt);
    }

    /// Analyze the body of a SELECT (FROM, JOINs, columns, WHERE, GROUP BY, HAVING).
    fn analyzeSelectBody(self: *Analyzer, stmt: *const ast.SelectStmt) void {
        self.set_place = .from;
        // Resolve FROM clause first (builds scope)
        if (stmt.from) |from| self.analyzeJoins(from, stmt.joins);

        self.set_place = null;
        // Resolve SELECT columns
        for (stmt.columns) |col| {
            switch (col) {
                .all_columns => {
                    // * requires at least one table in scope
                    if (self.currentTables().len == 0) {
                        const text = "SELECT * with no tables specified is not valid";
                        self.addError(.star_not_allowed, text, .{});
                    }
                },
                .table_all_columns => |tbl| {
                    // table.* — verify the table is in scope
                    var found = false;
                    for (self.currentTables()) |st| {
                        if (std.mem.eql(u8, st.alias, tbl)) {
                            found = true;
                            break;
                        }
                    }
                    if (!found and !self.isRowStar(col)) self.noteMissingEntry(tbl);
                },
                .expr => |e| {
                    self.analyzeExpr(e.value);
                },
            }
        }

        // WHERE
        self.set_place = .where;
        if (stmt.where) |where| self.analyzeCondition(where, "WHERE");
        self.set_place = null;

        const columns = self.outputColumns(stmt.columns);
        for (stmt.distinct_on) |expr| if (!isOutputName(columns, expr)) self.analyzeExpr(expr);

        // GROUP BY
        self.analyzeGroupKeys(columns, stmt.group_by);
        for (stmt.grouping_sets orelse &.{}) |keys| self.analyzeGroupKeys(columns, keys);

        // HAVING
        self.set_place = .having;
        if (stmt.having) |having| self.analyzeCondition(having, "HAVING");

        self.set_place = .window;
        // WINDOW clause — validate definitions and resolve references
        for (stmt.window_defs, 0..) |def, i| {
            // Check for duplicate window names
            for (stmt.window_defs[0..i]) |prev| {
                if (std.ascii.eqlIgnoreCase(def.name, prev.name)) {
                    const text = "window \"{s}\" is already defined";
                    self.addErrorAt(def.name, .duplicate_window, text, .{def.name});
                    break;
                }
            }
            // Analyze expressions in the window definition
            for (def.partition_by) |pb| self.analyzeExpr(pb);
            for (def.order_by) |ob| self.analyzeExpr(ob.expr);
            self.analyzeFrame(def.frame);
        }
    }

    fn analyzeJoins(
        self: *Analyzer,
        first: *const ast.TableRef,
        joins: []const ast.JoinClause,
    ) void {
        const start = self.scope_tables.items.len;
        self.resolveTableRef(first);
        for (joins) |join| {
            const middle = self.scope_tables.items.len;
            self.resolveTableRef(join.table);
            if (join.on_condition) |condition| {
                const place = self.set_place;
                self.set_place = .join;
                defer self.set_place = place;
                self.analyzeCondition(condition, "JOIN/ON");
            }
            if (join.using) |using| self.shareColumns(using, start, middle);
        }
    }

    /// Gives the columns that a JOIN makes one a table of their own. The left side begins at
    /// `start` in `scope_tables`, and the right one at `middle`.
    fn shareColumns(self: *Analyzer, using: ast.Using, start: usize, middle: usize) void {
        self.addSharedColumns(using, start, middle) catch self.noteOutOfMemory();
    }

    fn addSharedColumns(
        self: *Analyzer,
        using: ast.Using,
        start: usize,
        middle: usize,
    ) Allocator.Error!void {
        const arena = self.arena.allocator();
        const left = self.scope_tables.items[start..middle];
        const right = self.scope_tables.items[middle..];
        var names: std.ArrayList([]const u8) = .empty;
        if (using.columns) |given| {
            try names.appendSlice(arena, given);
        } else for (left) |table| for (table.columns) |column| {
            if (!table.showsAlone(column.name)) continue;
            if (findShared(right, column.name) == .no_column) continue;
            try names.append(arena, column.name);
        };

        var columns: std.ArrayList(ColumnInfo) = .empty;
        for (names.items, 0..) |name, i| {
            for (names.items[0..i]) |other| if (std.ascii.eqlIgnoreCase(name, other)) {
                if (using.columns == null) break; // Twice in the left side, which is told below.
                const text = "column name \"{s}\" appears more than once in USING clause";
                return self.addErrorAt(name, .duplicate_column, text, .{name});
            };
            const a = self.columnToShare(left, name, "left") orelse return;
            const b = self.columnToShare(right, name, "right") orelse return;
            const is_mixed = (a.column_type == .citext) != (b.column_type == .citext);
            const is_open = a.column_type == .untyped or b.column_type == .untyped;
            // PostgreSQL would compare a CITEXT and a text as two texts, which no cast says here.
            const is_known = is_mixed and !is_open;
            if (is_known or !a.column_type.isComparableWith(b.column_type)) {
                self.noteMissingOperator(name, "=", a.target(), b.target());
            }
            try columns.append(arena, .{
                .name = a.column,
                .column_type = if (a.column_type == b.column_type) a.column_type else .untyped,
                .flags = .{},
            });
        }
        for (self.scope_tables.items[start..]) |*table| {
            table.shared = try std.mem.concat(arena, []const u8, &.{ table.shared, names.items });
        }
        if (using.alias) |alias| {
            if (!self.addToScope(alias, "", &.{})) return;
            _ = self.scope_tables.pop();
        }
        try self.scope_tables.insert(self.allocator, start, .{
            .alias = using.alias orelse "",
            .table_name = "",
            .columns = columns.items,
        });
    }

    fn findShared(tables: []const ScopeTable, name: []const u8) Lookup {
        return findColumnIn(tables, .{ .name = name });
    }

    fn columnToShare(
        self: *Analyzer,
        tables: []const ScopeTable,
        name: []const u8,
        comptime side: []const u8,
    ) ?ResolvedColumn {
        switch (findShared(tables, name)) {
            .column => |column| return column,
            .ambiguous => {
                const text = "common column name \"{s}\" appears more than once in " ++ side ++
                    " table";
                self.addErrorAt(name, .ambiguous_column, text, .{name});
            },
            else => {
                const text = "column \"{s}\" specified in USING clause does not exist in " ++
                    side ++ " table";
                self.addErrorAt(name, .column_not_found, text, .{name});
            },
        }
        return null;
    }

    /// The columns that a SELECT gives, with the tables of its FROM in the current scope.
    fn outputColumns(self: *Analyzer, items: []const ast.ResultColumn) []const ColumnInfo {
        const arena = self.arena.allocator();
        var columns = std.ArrayListUnmanaged(ColumnInfo).empty;
        for (items) |item| {
            if (self.fieldsOfStar(item)) |fields| {
                for (fields) |*field| columns.append(arena, .{
                    .name = field.name,
                    .column_type = field.type.column_type,
                    .modifier = field.type.modifier,
                    .flags = .{},
                }) catch return &.{};
                continue;
            }
            switch (item) {
                .all_columns => for (self.currentTables()) |table| for (table.columns) |column| {
                    if (!table.showsAlone(column.name)) continue;
                    columns.append(arena, column) catch return &.{};
                },
                .table_all_columns => |name| for (self.currentTables()) |table| {
                    if (!std.mem.eql(u8, table.alias, name)) continue;
                    columns.appendSlice(arena, table.columns) catch return &.{};
                },
                .expr => |e| columns.append(arena, .{
                    .name = e.alias orelse ast.outputName(e.value),
                    .column_type = self.typeOf(e.value),
                    .modifier = self.targetOf(e.value).modifier,
                    .flags = .{},
                }) catch return &.{},
            }
        }
        return columns.items;
    }

    /// The fields that `(p.home).*` stands for, or `(home).*` where no table has the name.
    fn fieldsOfStar(self: *Analyzer, item: ast.ResultColumn) ?[]const Composite.Field {
        const target = switch (item) {
            .all_columns => return null,
            .table_all_columns => |name| target: {
                for (self.currentTables()) |table| {
                    if (std.mem.eql(u8, table.alias, name)) return null;
                }
                break :target self.shownTarget(&.{ .column_ref = .{ .name = name } });
            },
            .expr => |output| target: {
                const is_star = output.value.* == .field and
                    std.mem.eql(u8, output.value.field.name, "*");
                if (!is_star) return null;
                break :target self.shownTarget(output.value.field.row);
            },
        };
        const composite = target.modifier.composite orelse return null;
        return if (target.column_type == .record) composite.fields else null;
    }

    /// Whether the name before the star is that of a column whose values are rows.
    fn isRowStar(self: *Analyzer, item: ast.ResultColumn) bool {
        if (self.fieldsOfStar(item) == null) return false;
        self.needs_types = true;
        return true;
    }

    /// The type of `(row).name`, if the type of the row says it.
    fn fieldTarget(self: *Analyzer, row: *const ast.Expr, name: []const u8) Target {
        const unknown: Target = .{ .column_type = .untyped };
        const target = self.shownTarget(row);
        const composite = target.modifier.composite orelse return unknown;
        if (target.column_type != .record) return unknown;
        return composite.fields[composite.indexOf(name) orelse return unknown].type;
    }

    /// The type of an expression, and `.untyped` if only its value tells.
    fn typeOf(self: *Analyzer, expr: *const ast.Expr) ColumnType {
        return self.targetOf(expr).column_type;
    }

    /// The type of an expression with its size, which tells an INTEGER from a BIGINT.
    fn targetOf(self: *Analyzer, expr: *const ast.Expr) Target {
        return switch (expr.*) {
            .column_ref => |name| switch (self.findColumn(name)) {
                .column => |column| column.target(),
                .no_table => if (name.is_field)
                    self.fieldTarget(&.{ .column_ref = .{ .name = name.prefix.? } }, name.name)
                else
                    self.rowTarget(name),
                else => self.rowTarget(name),
            },
            .field => |field| self.fieldTarget(field.row, field.name),
            .array_subscript => |part| target: {
                const array = self.shownTarget(part.array);
                const is_known = array.column_type == .array and array.modifier.composite != null;
                break :target if (is_known) array.element() else .{ .column_type = .untyped };
            },
            .integer_literal => |number| cast_failure.typeOf(.{ .integer = number }),
            .cast => |conversion| .fromAst(conversion.target_type, conversion.modifier),
            .array_constructor => |elements| target: {
                if (elements.len == 0) break :target .{ .column_type = .array };
                const element = self.shownTarget(elements[0]);
                const is_known = switch (element.column_type) {
                    .untyped, .array => false,
                    else => element.modifier.domain == null,
                };
                if (!is_known) break :target .{ .column_type = .array };
                break :target element.arrayOf();
            },
            .function_call => |*call| self.jsonRowTarget(call) orelse
                .{ .column_type = self.plainTypeOf(expr) },
            .paren => |inner| self.targetOf(inner),
            else => .{ .column_type = self.plainTypeOf(expr) },
        };
    }

    fn rowTarget(self: *const Analyzer, name: ast.Name) Target {
        if (!self.isRow(name)) return .{ .column_type = .untyped };
        const is_star = std.mem.eql(u8, name.name, "*");
        const table = self.findTable(if (is_star) name.prefix else name.name, false).?;
        if (table.has_hidden) if (self.schema.findRowType(table.table_name)) |row| {
            return row.target();
        };
        return .{ .column_type = .record };
    }

    /// The type of what a function of `json_fields.zig` gives, which its first argument has.
    fn jsonRowTarget(self: *Analyzer, call: *const @FieldType(ast.Expr, "function_call")) ?Target {
        const function = json_fields.Function.find(call.name) orelse return null;
        if (call.args.len == 0) return null;
        const row = self.shownTarget(call.args[0]);
        if (row.column_type != .record) return null;
        return if (function.is_set) row.arrayOf() else row;
    }

    /// The type of an expression for a message. It asks the catalog what tells a REAL from a
    /// DOUBLE PRECISION, and a VARCHAR from a TEXT.
    fn shownTarget(self: *Analyzer, expr: *const ast.Expr) Target {
        const target = self.targetOf(expr);
        const bare = rewrite.bare(expr);
        if (bare.* != .column_ref) return target;
        const column = switch (self.findColumn(bare.column_ref)) {
            .column => |column| column,
            else => return target,
        };
        if (!column.has_modifier) return target;
        const relation = for (self.scope_tables.items) |*table| {
            if (std.mem.eql(u8, table.alias, column.table)) break table.table_name;
        } else return target;
        return self.schema.getColumnType(relation, column.column) orelse target;
    }

    fn plainTypeOf(self: *Analyzer, expr: *const ast.Expr) ColumnType {
        return switch (expr.*) {
            .float_literal => .real,
            .numeric_literal => .numeric,
            .blob_literal => .blob,
            .extended_literal => .extended,
            .unary_op => |operation| switch (operation.op) {
                .not => .boolean,
                else => self.typeOf(operation.operand),
            },
            .binary_op => |operation| switch (operation.op) {
                .@"and",
                .@"or",
                .equal,
                .not_equal,
                .less_than,
                .greater_than,
                .less_than_or_equal,
                .greater_than_or_equal,
                => .boolean,
                else => .untyped,
            },
            .boolean_literal,
            .between,
            .in_list,
            .is_null,
            .is_distinct_from,
            .is_json,
            .like,
            .any,
            .all,
            .exists,
            => .boolean,
            // A text of the statement takes the type that the place needs.
            else => .untyped,
        };
    }

    /// A comparison of two types that have no order between them is an error, as in PostgreSQL.
    fn checkComparable(
        self: *Analyzer,
        left: *const ast.Expr,
        sign: []const u8,
        right: *const ast.Expr,
    ) void {
        if (self.typeOf(left).isComparableWith(self.typeOf(right))) return;
        const part = rewrite.nameIn(left) orelse rewrite.nameIn(right) orelse "";
        self.noteMissingOperator(part, sign, self.shownTarget(left), self.shownTarget(right));
    }

    fn checkComparableTypes(
        self: *Analyzer,
        part: []const u8,
        left: *const ast.Expr,
        sign: []const u8,
        right: Target,
    ) void {
        if (self.typeOf(left).isComparableWith(right.column_type)) return;
        self.noteMissingOperator(part, sign, self.shownTarget(left), right);
    }

    fn noteMissingOperator(
        self: *Analyzer,
        part: []const u8,
        sign: []const u8,
        left: Target,
        right: Target,
    ) void {
        const names: [2]TypeName = .{ .{ .target = left }, .{ .target = right } };
        const text = cast_failure.missing_operator_text;
        self.addErrorAt(part, .operator_not_found, text, .{ names[0], sign, names[1] });
        self.setHint(cast_failure.missing_operator_hint);
    }

    /// For the last error.
    fn setHint(self: *Analyzer, hint: []const u8) void {
        if (self.is_out_of_memory) return;
        self.errors.items[self.errors.items.len - 1].hint = hint;
    }

    /// An expression that selects rows. `place` is where it stands, for a message.
    fn analyzeCondition(self: *Analyzer, condition: *const ast.Expr, place: []const u8) void {
        self.analyzeExpr(condition);
        self.checkCondition(condition, place);
    }

    /// `WHERE id = 1 OR 2` is an error, as in PostgreSQL. A text of the statement can be a BOOLEAN.
    fn checkCondition(self: *Analyzer, condition: *const ast.Expr, place: []const u8) void {
        const column_type = self.typeOf(condition);
        if (column_type == .boolean or column_type == .untyped) return;
        const name: TypeName = .{ .target = self.shownTarget(condition) };
        const text = "argument of {s} must be type boolean, not type {f}";
        const part = rewrite.nameIn(condition) orelse "";
        self.addErrorAt(part, .type_mismatch, text, .{ place, name });
    }

    fn analyzeInsert(self: *Analyzer, stmt: *const ast.InsertStmt) void {
        self.analyzeWith(&stmt.with);
        // Check table exists
        if (!self.schema.tableExists(stmt.table)) {
            self.noteMissingTable(stmt.table);
            return;
        }

        const table_info = self.schema.getTable(self.allocator, stmt.table) orelse return;

        self.analyzeNewRows(stmt.table, &table_info, stmt.columns, stmt.values);
        if (stmt.query) |query| {
            if (!self.openScope()) return;
            defer self.closeScope();
            const columns = self.analyzeSelect(query);
            if (columns.len > 0) self.checkValueCount(&table_info, stmt.columns, columns.len);
        }
        const name = stmt.alias orelse stmt.table;
        if (!self.addStoredToScope(name, &table_info)) return;
        if (stmt.on_conflict) |clause| self.analyzeOnConflict(stmt, &table_info, clause);
        self.analyzeReturning(stmt.returning);
    }

    fn analyzeOnConflict(
        self: *Analyzer,
        stmt: *const ast.InsertStmt,
        table: *const TableInfo,
        clause: *const ast.OnConflictClause,
    ) void {
        // A column without a table means the row that is there, as in SQLite. PostgreSQL does not
        // take it. So the new row is in a scope around that one.
        if (!self.openScope()) return;
        defer self.closeScope();
        if (!self.addToScope("excluded", stmt.table, table.columns)) return;
        if (!self.openScope()) return;
        defer self.closeScope();
        if (!self.addStoredToScope(stmt.alias orelse stmt.table, table)) return;
        self.analyzeAssignments(stmt.table, table, clause.assignments);
        if (clause.where) |where| self.analyzeChanged(where);
    }

    /// Which rows a statement changes.
    fn analyzeChanged(self: *Analyzer, where: *const ast.Expr) void {
        const place = self.set_place;
        defer self.set_place = place;
        self.set_place = .where;
        self.analyzeCondition(where, "WHERE");
    }

    /// The rows that INSERT or MERGE adds to a table.
    fn analyzeNewRows(
        self: *Analyzer,
        table_name: []const u8,
        table: *const TableInfo,
        columns: ?[]const []const u8,
        rows: []const []const *const ast.Expr,
    ) void {
        // Validate column names if specified
        if (columns) |cols| {
            for (cols, 0..) |col_name, i| {
                for (cols[0..i]) |name_before| {
                    if (!std.ascii.eqlIgnoreCase(name_before, col_name)) continue;
                    // One is enough, and a list of thousands would have millions.
                    return self.noteSecondColumn(col_name);
                }
                var found = false;
                for (table.columns) |tc| {
                    if (std.ascii.eqlIgnoreCase(tc.name, col_name)) {
                        found = true;
                        break;
                    }
                }
                if (!found) self.noteMissingColumn(table_name, col_name);
            }
        }

        for (rows) |row| {
            if (row.len != rows[0].len) {
                const text = "the rows of VALUES differ in length";
                return self.addError(.column_count_mismatch, text, .{});
            }
            self.checkValueCount(table, columns, row.len);
            for (row) |value| self.analyzeExpr(value);
        }
    }

    /// A new row has a value for each column that is named. Without names, the columns that fill
    /// themselves can be left out, or if none of these comes before the last value, all behind it.
    fn checkValueCount(
        self: *Analyzer,
        table: *const TableInfo,
        columns: ?[]const []const u8,
        count: usize,
    ) void {
        const wanted = if (columns) |names| names.len else table.columns.len;
        if (count == wanted) return;
        if (columns == null) {
            var own_count: usize = 0;
            var plain_count: usize = wanted;
            for (table.columns, 0..) |column, place| {
                const fills_itself = column.isSerial() or column.flags.is_generated;
                own_count += @intFromBool(!fills_itself);
                if (fills_itself) plain_count = @min(plain_count, place);
            }
            // More than that are for the columns in their order again.
            const is_enough = count >= own_count and count < wanted;
            if (is_enough or count <= plain_count) return;
        }
        const text = if (count > wanted)
            "INSERT has more expressions than target columns"
        else
            "INSERT has more target columns than expressions";
        self.addError(.column_count_mismatch, "{s}", .{text});
    }

    /// The names in RETURNING. The table that changes is in scope.
    fn analyzeReturning(self: *Analyzer, returning: ?[]const ast.ResultColumn) void {
        const place = self.set_place;
        defer self.set_place = place;
        self.set_place = .returning;
        for (returning orelse return) |column| switch (column) {
            .all_columns => {},
            .table_all_columns => |name| {
                for (self.currentTables()) |table| {
                    if (std.mem.eql(u8, table.alias, name)) break;
                } else if (!self.isRowStar(column)) self.noteMissingEntry(name);
            },
            .expr => |e| self.analyzeExpr(e.value),
        };
    }

    fn analyzeUpdate(self: *Analyzer, stmt: *const ast.UpdateStmt) void {
        self.analyzeWith(&stmt.with);
        if (!self.addTarget(stmt.table, stmt.alias, stmt.from)) return;

        const table_info = self.schema.getTable(self.allocator, stmt.table) orelse return;

        self.analyzeAssignments(stmt.table, &table_info, stmt.assignments);
        if (stmt.where) |where| self.analyzeChanged(where);
        self.analyzeReturning(stmt.returning);
    }

    /// The table that an UPDATE or a DELETE changes, and the ones beside it, which do not see it.
    fn addTarget(
        self: *Analyzer,
        table: []const u8,
        alias: ?[]const u8,
        beside: ?ast.JoinedTables,
    ) bool {
        if (!self.schema.tableExists(table)) {
            self.noteMissingTable(table);
            return false;
        }
        if (beside) |tables| self.analyzeJoinedTables(tables);
        return self.addTableToScope(table, alias);
    }

    /// SET of an UPDATE or a MERGE.
    fn analyzeAssignments(
        self: *Analyzer,
        table_name: []const u8,
        table: *const TableInfo,
        assignments: []const ast.Assignment,
    ) void {
        for (assignments, 0..) |assignment, i| {
            for (assignments[0..i]) |before| {
                if (!std.ascii.eqlIgnoreCase(before.column, assignment.column)) continue;
                const text = "multiple assignments to same column \"{s}\"";
                const column = assignment.column;
                self.addErrorAt(column, .invalid_expression, text, .{column});
            }
            const found = for (table.columns) |*column| {
                if (std.ascii.eqlIgnoreCase(column.name, assignment.column)) break column;
            } else null;
            const value = assignment.value;
            // A part of a column that is not there would be one more error.
            const is_part = found == null and value.* == .part_change;
            self.analyzeExpr(if (is_part) value.part_change.value else value);
            const column = found orelse {
                self.noteMissingTarget(table_name, assignment.column);
                continue;
            };
            self.checkAssignable(table_name, column, assignment.value);
        }
    }

    fn noteMissingTarget(self: *Analyzer, table: []const u8, name: []const u8) void {
        if (hidden_column.Column.named(name) == null) return self.noteMissingColumn(table, name);
        const text = "cannot assign to system column \"{s}\"";
        self.addErrorAt(name, .not_supported, text, .{name});
    }

    /// A value whose type is never one for the column is an error also if there are no rows.
    fn checkAssignable(
        self: *Analyzer,
        table: []const u8,
        column: *const ColumnInfo,
        value: *const ast.Expr,
    ) void {
        if (value.* == .part_change) return; // `typing.zig` knows more about the parts.
        const from = self.shownTarget(value);
        // The text of another column can be the text of a number.
        const is_text = from.column_type == .text or from.column_type == .citext;
        const wanted = if (column.flags.has_modifier)
            self.schema.getColumnType(table, column.name) orelse Target.ofColumn(column)
        else
            Target.ofColumn(column);
        if (is_text or cast.isAssignable(from, wanted)) return;
        const wanted_name: TypeName = .{ .target = wanted };
        const own_name: TypeName = .{ .target = from };
        const part = rewrite.nameIn(value) orelse column.name;
        self.addErrorAt(part, .type_mismatch, cast_failure.wrong_column_text, .{
            column.name, wanted_name, own_name,
        });
        self.setHint(cast_failure.wrong_column_hint);
    }

    fn analyzeDelete(self: *Analyzer, stmt: *const ast.DeleteStmt) void {
        self.analyzeWith(&stmt.with);
        if (!self.addTarget(stmt.table, stmt.alias, stmt.using)) return;
        if (stmt.where) |where| self.analyzeChanged(where);
        self.analyzeReturning(stmt.returning);
    }

    fn analyzeMerge(self: *Analyzer, stmt: *const ast.MergeStmt) void {
        self.analyzeWith(&stmt.with);
        if (!self.schema.tableExists(stmt.target)) {
            self.noteMissingTable(stmt.target);
            return;
        }
        const target = self.schema.getTable(self.allocator, stmt.target) orelse return;
        // The source does not see the target.
        const errors_len = self.errors.items.len;
        self.resolveTableRef(stmt.source);
        // Without the source, every name of it would be one more error.
        if (self.errors.items.len > errors_len) return;
        if (!self.addTableToScope(stmt.target, stmt.target_alias)) return;
        self.set_place = .join;
        self.analyzeCondition(stmt.on, "JOIN/ON");

        const tables = self.allocator.dupe(ScopeTable, self.currentTables()) catch return;
        defer self.allocator.free(tables);
        const source_len = tables.len - 1;
        for (stmt.when_clauses) |clause| {
            // A clause for rows without a partner sees one of the tables alone.
            const visible = switch (clause.condition) {
                .matched => tables,
                .not_matched => tables[0..source_len],
                .not_matched_source => tables[source_len..],
            };
            self.scope_tables.shrinkRetainingCapacity(self.scopes[self.scopes_len - 1].start);
            self.scope_tables.appendSliceAssumeCapacity(visible);
            self.set_place = .merge_when;
            if (clause.extra_cond) |condition| self.analyzeCondition(condition, "WHEN");
            self.set_place = if (clause.action == .insert) .values else .update;
            switch (clause.action) {
                .nothing, .delete => {},
                .update => |update| {
                    self.analyzeAssignments(stmt.target, &target, update.assignments);
                },
                .insert => |insert| {
                    const rows = [_][]const *const ast.Expr{insert.values};
                    self.analyzeNewRows(stmt.target, &target, insert.columns, &rows);
                },
            }
        }
    }

    fn analyzeCreateTable(self: *Analyzer, stmt: *const ast.CreateTableStmt) void {
        // Check for duplicate column names
        for (stmt.columns, 0..) |col, i| {
            if (hidden_column.Column.named(col.name) != null) {
                const text = "column name \"{s}\" conflicts with a system column name";
                return self.addErrorAt(col.name, .duplicate_column, text, .{col.name});
            }
            for (stmt.columns[i + 1 ..]) |other| {
                if (std.ascii.eqlIgnoreCase(col.name, other.name)) {
                    return self.noteSecondColumn(other.name);
                }
            }
        }

        // Validate table constraint column references
        for (stmt.table_constraints) |tc| {
            switch (tc.rule) {
                .primary_key, .unique => |key| {
                    const lists = [_][]const []const u8{ key.columns, key.index.included_columns };
                    for (lists) |names| for (names) |name| {
                        if (columnExistsInDef(stmt.columns, name)) continue;
                        const text = "column \"{s}\" named in key does not exist";
                        self.addErrorAt(name, .column_not_found, text, .{name});
                    };
                },
                .check => {}, // See `table_rules.zig`.
                .foreign_key => {}, // See `foreign_key.zig`.
                .exclusion => {}, // See `exclusion.zig`.
            }
        }

        // Check that table doesn't already exist (unless IF NOT EXISTS)
        const is_there = self.schema.tableExists(stmt.name) or system_catalog.has(stmt.name);
        if (is_there and !stmt.if_not_exists) {
            const text = "relation \"{s}\" already exists";
            const name = schema_mod.ownName(stmt.name);
            self.addErrorAt(name, .table_exists, text, .{name});
        }
    }

    fn analyzeDropTable(self: *Analyzer, stmt: *const ast.DropStmt) void {
        if (stmt.if_exists) return;
        for (stmt.names) |name| if (!self.schema.tableExists(name)) self.noteMissingTable(name);
    }

    fn analyzeCreateIndex(self: *Analyzer, stmt: *const ast.CreateIndexStmt) void {
        if (!self.schema.tableExists(stmt.table)) {
            self.noteMissingTable(stmt.table);
            return;
        }

        const table = self.schema.getTable(self.allocator, stmt.table) orelse return;
        _ = self.addToScope(stmt.table, stmt.table, table.columns);

        for (stmt.columns) |*column| self.analyzeExpr(column.expr);
        if (stmt.condition) |condition| self.analyzeExpr(condition.expr);
    }

    fn analyzeCreateFunction(self: *Analyzer, stmt: *const ast.CreateFunctionStmt) void {
        // Validate function name is not empty
        if (stmt.name.len == 0) {
            self.addError(.invalid_expression, "function name cannot be empty", .{});
            return;
        }

        // Note: We don't validate if function already exists here (unless or_replace=false)
        // The catalog layer will handle existence checks during execution
    }

    // ── Trigger Analysis ───────────────────────

    fn analyzeCreateTrigger(self: *Analyzer, stmt: *const ast.CreateTriggerStmt) void {
        // Validate trigger name is not empty
        if (stmt.name.len == 0) {
            self.addError(.invalid_expression, "trigger name cannot be empty", .{});
        }

        // Validate table name is not empty
        if (stmt.table_name.len == 0) {
            self.addError(.invalid_expression, "table name cannot be empty for trigger", .{});
        }

        // Validate UPDATE OF columns (only valid for UPDATE events)
        if (stmt.update_columns.len > 0) {
            if (!stmt.events.contains(.update)) {
                self.addError(
                    .invalid_expression,
                    "OF column_list is only allowed for UPDATE triggers",
                    .{},
                );
            }

            // Check for duplicate column names
            for (stmt.update_columns, 0..) |col, i| {
                if (col.len == 0) {
                    self.addError(
                        .invalid_expression,
                        "column name cannot be empty in UPDATE OF clause",
                        .{},
                    );
                }
                for (stmt.update_columns[i + 1 ..]) |other| {
                    if (std.ascii.eqlIgnoreCase(col, other)) {
                        self.addError(
                            .duplicate_alias,
                            "duplicate column in UPDATE OF: '{s}'",
                            .{col},
                        );
                        break;
                    }
                }
            }
        }

        // Validate WHEN condition if present
        if (stmt.when_condition) |cond| {
            self.analyzeCondition(cond, "WHEN");
        }

        // Note: Body syntax validation is deferred to executor
        // An empty string here would parse successfully but fail at execution time

        // Note: We don't validate if the table exists here — the catalog will handle that
    }

    fn analyzeDropTrigger(self: *Analyzer, stmt: *const ast.DropTriggerStmt) void {
        // Validate trigger name is not empty
        if (stmt.name.len == 0) {
            self.addError(.invalid_expression, "trigger name cannot be empty", .{});
        }

        // Note: table_name is optional in DROP TRIGGER (some DBs require it)
        // The catalog layer will handle existence checks during execution
    }

    fn analyzeAlterTrigger(self: *Analyzer, stmt: *const ast.AlterTriggerStmt) void {
        // Validate trigger name is not empty
        if (stmt.name.len == 0) {
            self.addError(.invalid_expression, "trigger name cannot be empty", .{});
        }

        // Note: table_name is optional for ALTER TRIGGER
        // The catalog layer will handle existence checks during execution
    }

    // ── Role Management Validation ───────────────────

    // ── Row-Level Security Validation ──────────────────

    fn analyzeCreatePolicy(self: *Analyzer, stmt: *const ast.CreatePolicyStmt) void {
        // Validate policy name is not empty
        if (stmt.policy_name.len == 0) {
            self.addError(.invalid_expression, "policy name cannot be empty", .{});
        }

        // Validate table name is not empty
        if (stmt.table_name.len == 0) {
            self.addError(.invalid_expression, "table name cannot be empty for policy", .{});
        }

        // Validate command-specific clause requirements
        switch (stmt.command) {
            .select, .delete => {
                // SELECT/DELETE can only have USING clause
                if (stmt.with_check_expr != null) {
                    self.addError(
                        .invalid_expression,
                        "WITH CHECK cannot be applied to SELECT or DELETE",
                        .{},
                    );
                }
                // USING clause is optional (defaults to true if omitted)
            },
            .insert => {
                // INSERT can only have WITH CHECK clause
                if (stmt.using_expr != null) {
                    self.addError(
                        .invalid_expression,
                        "only WITH CHECK expression allowed for INSERT",
                        .{},
                    );
                }
                // WITH CHECK clause is optional (defaults to true if omitted)
            },
            .update => {
                // UPDATE can have both USING and WITH CHECK
                // Both are optional (default to true if omitted)
            },
            .all => {
                // ALL command can have both clauses
            },
        }

        // The conditions read a row of the table.
        const table = self.schema.getTable(self.allocator, stmt.table_name) orelse {
            return self.noteMissingTable(stmt.table_name);
        };
        if (!self.addToScope(stmt.table_name, stmt.table_name, table.columns)) return;
        if (stmt.using_expr) |*expr| self.analyzeCondition(expr, "POLICY");
        if (stmt.with_check_expr) |*expr| self.analyzeCondition(expr, "POLICY");
    }

    fn analyzeDropPolicy(self: *Analyzer, stmt: *const ast.DropPolicyStmt) void {
        // Validate policy name is not empty
        if (stmt.policy_name.len == 0) {
            self.addError(.invalid_expression, "policy name cannot be empty", .{});
        }

        // Validate table name is not empty
        if (stmt.table_name.len == 0) {
            self.addError(.invalid_expression, "table name cannot be empty for DROP POLICY", .{});
        }

        // Note: Policy existence is checked at catalog layer (IF EXISTS handled there)
    }

    // ── WITH ───────────────────────────

    /// Lets the statement behind it read the queries of `with`, until `ctes` gets shorter again.
    fn analyzeWith(self: *Analyzer, with: *const ast.With) void {
        for (with.queries, 0..) |*cte, i| {
            for (with.queries[0..i]) |other| if (std.mem.eql(u8, cte.name, other.name)) {
                const text = "WITH query name \"{s}\" specified more than once";
                self.addErrorAt(cte.name, .duplicate_alias, text, .{cte.name});
            };
            self.analyzeCte(cte, with.is_recursive);
        }
    }

    fn analyzeCte(self: *Analyzer, cte: *const ast.CteDefinition, is_recursive: bool) void {
        const columns = columns: {
            if (!self.openScope()) return;
            defer self.closeScope();
            const reads_itself = is_recursive and with_query.readsItself(cte);
            if (reads_itself) if (with_query.mistake(cte)) |text| {
                const format = "WITH query \"{s}\": {s}";
                self.addErrorAt(cte.name, .invalid_expression, format, .{ cte.name, text });
            };
            if (cte.cycle != null and !reads_itself) {
                self.addError(.invalid_expression, "CYCLE needs a query that reads itself", .{});
            }
            break :columns switch (cte.body) {
                .select => |select| self.analyzeQuery(select, if (reads_itself) cte else null),
                .change => |change| self.analyzeChange(change),
            };
        };
        self.addCte(cte, columns);
    }

    /// An INSERT, an UPDATE or a DELETE inside WITH. Returns what its RETURNING gives.
    fn analyzeChange(self: *Analyzer, change: *const ast.Stmt) []const ColumnInfo {
        const ctes_len = self.ctes.items.len;
        defer self.ctes.shrinkRetainingCapacity(ctes_len);
        switch (change.*) {
            .insert => |*insert| self.analyzeInsert(insert),
            .update => |*update| self.analyzeUpdate(update),
            .delete => |*delete| self.analyzeDelete(delete),
            else => unreachable, // SAFETY: the parser lets no other statement in.
        }
        return self.outputColumns(change.returning() orelse return &.{});
    }

    /// Let the queries that follow read a WITH query. `columns` are those of its SELECT.
    fn addCte(
        self: *Analyzer,
        cte: *const ast.CteDefinition,
        columns: []const ColumnInfo,
    ) void {
        const arena = self.arena.allocator();
        if (cte.column_names.len > columns.len and columns.len > 0) {
            const text = "WITH query \"{s}\" has {d} columns available but {d} columns specified";
            const args = .{ cte.name, columns.len, cte.column_names.len };
            self.addErrorAt(cte.name, .too_many_names, text, args);
        }
        const cycle_count = if (cte.cycle) |cycle| cycle.columnCount() else 0;
        const has_rows = cte.body != .change or cte.body.change.returning() != null;
        const result = arena.alloc(ColumnInfo, columns.len + cycle_count) catch return;
        for (result[0..columns.len], columns, 0..) |*to, column, i| to.* = .{
            .name = if (i < cte.column_names.len) cte.column_names[i] else column.name,
            .column_type = column.column_type,
            .modifier = column.modifier,
            .flags = .{},
        };
        if (cte.cycle) |cycle| {
            self.checkCycle(cte, &cycle, result[0..columns.len]);
            result[columns.len] = .{
                .name = cycle.cycle_column,
                .column_type = .untyped,
                .flags = .{},
            };
            if (cycle.path_column) |path| {
                result[columns.len + 1] = .{ .name = path, .column_type = .array, .flags = .{} };
            }
        }
        const added: Cte = .{ .name = cte.name, .columns = result, .has_rows = has_rows };
        self.ctes.append(self.allocator, added) catch self.noteOutOfMemory();
    }

    fn checkCycle(
        self: *Analyzer,
        cte: *const ast.CteDefinition,
        cycle: *const ast.CycleClause,
        columns: []const ColumnInfo,
    ) void {
        for (cycle.columns) |name| {
            if (hasColumn(columns, name)) continue;
            const text = "WITH query \"{s}\" has no column \"{s}\" for CYCLE";
            self.addErrorAt(name, .column_not_found, text, .{ cte.name, name });
        }
        for ([_]?[]const u8{ cycle.cycle_column, cycle.path_column }) |new| {
            const name = new orelse continue;
            if (!hasColumn(columns, name)) continue;
            const text = "WITH query \"{s}\" has a column \"{s}\" already";
            self.addErrorAt(name, .duplicate_column, text, .{ cte.name, name });
        }
    }

    fn hasColumn(columns: []const ColumnInfo, name: []const u8) bool {
        for (columns) |column| if (std.ascii.eqlIgnoreCase(column.name, name)) return true;
        return false;
    }

    /// The columns of a query in FROM with the names of `(SELECT ...) AS q (a, b)`.
    fn renamed(
        self: *Analyzer,
        columns: []const ColumnInfo,
        table: []const u8,
        names: []const []const u8,
    ) []const ColumnInfo {
        if (names.len == 0 or columns.len == 0) return columns;
        if (names.len > columns.len) {
            const text = "table \"{s}\" has {d} columns available but {d} columns specified";
            const args = .{ table, columns.len, names.len };
            self.addErrorAt(table, .too_many_names, text, args);
        }
        const result = self.arena.allocator().dupe(ColumnInfo, columns) catch {
            self.noteOutOfMemory();
            return columns;
        };
        for (result, 0..) |*column, i| if (i < names.len) {
            column.name = names[i];
        };
        return result;
    }

    // ── Table Reference Resolution ───────────────────

    fn resolveTableRef(self: *Analyzer, ref: *const ast.TableRef) void {
        switch (ref.*) {
            .table_name => |tn| {
                const with: []const Cte = if (tn.is_in_schema) &.{} else self.ctes.items;
                _ = self.addToScopeFrom(with, tn.name, tn.alias);
            },
            .subquery => |query| {
                const own = self.analyzeFromQuery(query.select, query.is_lateral);
                if (query.names_all and own.len > 0 and own.len != query.column_names.len) {
                    const text = "number of columns does not match number of values";
                    return self.addError(.column_count_mismatch, text, .{});
                }
                const columns = self.renamed(own, query.alias, query.column_names);
                _ = self.addToScope(query.alias, query.alias, columns);
            },
            .table_function => |tf| {
                // Table functions (e.g., unnest) produce rows, analyze args
                for (tf.args) |arg| {
                    self.analyzeExpr(arg);
                }
                // Register table function columns in scope
                self.addTableFunctionToScope(ref);
            },
            .values_table => |vt| {
                {
                    const scope = &self.scopes[self.scopes_len - 1];
                    scope.is_hidden = !vt.is_lateral;
                    defer scope.is_hidden = false;
                    const place = self.set_place;
                    self.set_place = if (vt.is_lateral) place else .values;
                    defer self.set_place = place;
                    for (vt.rows) |row| {
                        for (row) |expr| self.analyzeExpr(expr);
                        if (row.len == vt.rows[0].len) continue;
                        const text = "VALUES lists must all be the same length";
                        self.addError(.column_count_mismatch, text, .{});
                    }
                }
                self.addValuesTableToScope(ref);
            },
            .match_recognize => |mr| {
                // Resolve the underlying source first so its columns are in
                // scope for PARTITION BY/ORDER BY, and so we can capture its
                // column list for var.column qualifier resolution below.
                const before_len = self.scope_tables.items.len;
                self.resolveTableRef(mr.source);
                const source_columns: ?[]const ColumnInfo =
                    if (self.scope_tables.items.len > before_len)
                        self.scope_tables.items[self.scope_tables.items.len - 1].columns
                    else
                        // e.g. subquery source: not registered in scope, skip column validation
                        null;

                if (mr.spec.order_by.len == 0) {
                    self.addError(
                        .invalid_expression,
                        "MATCH_RECOGNIZE requires an ORDER BY clause",
                        .{},
                    );
                }

                var pattern_vars = std.ArrayListUnmanaged([]const u8).empty;
                defer pattern_vars.deinit(self.allocator);
                self.collectPatternVariables(mr.spec.pattern, &pattern_vars);

                for (mr.spec.define) |def| {
                    if (!containsIgnoreCase(pattern_vars.items, def.variable)) {
                        self.addErrorAt(
                            def.variable,
                            .invalid_expression,
                            "DEFINE variable \"{s}\" does not appear in PATTERN",
                            .{def.variable},
                        );
                    }
                }

                // DEFINE/MEASURES expressions get pattern-variable-aware column
                // resolution and are allowed to use PREV/NEXT/FIRST/LAST/
                // MATCH_NUMBER/CLASSIFIER.
                self.mr_pattern_vars = pattern_vars.items;
                self.mr_source_columns = source_columns;
                for (mr.spec.define) |def| self.analyzeCondition(def.condition, "DEFINE");
                for (mr.spec.measures) |m| self.analyzeExpr(m.expr);
                self.mr_pattern_vars = null;
                self.mr_source_columns = null;

                // PARTITION BY/ORDER BY reference the source table's columns
                // directly (not pattern-variable-qualified).
                for (mr.spec.partition_by) |e| self.analyzeExpr(e);
                for (mr.spec.order_by) |ob| self.analyzeExpr(ob.expr);

                // Register MEASURES aliases as resolvable columns on this FROM item so the
                // outer SELECT/WHERE can reference them (e.g. `MEASURES FIRST(A.price) AS
                // first_price` makes `first_price` a real output column of MATCH_RECOGNIZE,
                // not of the underlying table). Source table columns stay in scope too since
                // ALL ROWS PER MATCH passes them through; ONE ROW PER MATCH's narrower
                // restriction to only PARTITION BY + MEASURES columns is enforced by the
                // executor, not here.
                if (mr.spec.measures.len > 0 and self.scope_tables.items.len > before_len) {
                    const scope_idx = self.scope_tables.items.len - 1;
                    const existing = self.scope_tables.items[scope_idx].columns;
                    const arena = self.arena.allocator();
                    const combined = arena.alloc(
                        ColumnInfo,
                        existing.len + mr.spec.measures.len,
                    ) catch {
                        self.noteOutOfMemory();
                        return;
                    };
                    @memcpy(combined[0..existing.len], existing);
                    for (mr.spec.measures, 0..) |m, i| {
                        combined[existing.len + i] = .{
                            .name = m.alias,
                            .column_type = .untyped,
                            .flags = .{},
                        };
                    }
                    self.scope_tables.items[scope_idx].columns = combined;
                }
            },
            .joined => |joined| self.analyzeJoinedTables(joined),
        }
    }

    /// The conditions in here do not see the tables of FROM before them. A LATERAL table does.
    fn analyzeJoinedTables(self: *Analyzer, joined: ast.JoinedTables) void {
        const start = self.scope_tables.items.len;
        self.resolveTableRef(joined.first);
        for (joined.joins) |join| {
            const middle = self.scope_tables.items.len;
            self.resolveTableRef(join.table);
            if (join.using) |using| self.shareColumns(using, start, middle);
            const condition = join.on_condition orelse continue;
            const around = &self.scopes[self.scopes_len - 1];
            if (!self.openScope()) return;
            defer self.scopes_len -= 1; // The tables stay.
            self.scopes[self.scopes_len - 1].start = start;
            around.is_hidden = true;
            defer around.is_hidden = false;
            self.analyzeCondition(condition, "JOIN/ON");
        }
    }

    /// Walk a MATCH_RECOGNIZE PATTERN tree, collecting the distinct (case-insensitive)
    /// pattern variable names it references.
    fn collectPatternVariables(
        self: *Analyzer,
        node: *const ast.PatternNode,
        out: *std.ArrayListUnmanaged([]const u8),
    ) void {
        switch (node.*) {
            .variable => |v| {
                if (!containsIgnoreCase(out.items, v)) {
                    out.append(self.allocator, v) catch {};
                }
            },
            .concat => |nodes| for (nodes) |n| self.collectPatternVariables(n, out),
            .alternation => |nodes| for (nodes) |n| self.collectPatternVariables(n, out),
            .group => |inner| self.collectPatternVariables(inner, out),
            .quantified => |q| self.collectPatternVariables(q.node, out),
        }
    }

    fn containsIgnoreCase(list: []const []const u8, name: []const u8) bool {
        for (list) |item| {
            if (std.ascii.eqlIgnoreCase(item, name)) return true;
        }
        return false;
    }

    /// True for the SQL:2016 MATCH_RECOGNIZE navigation/context functions,
    /// which are only meaningful inside a MATCH_RECOGNIZE DEFINE/MEASURES expression.
    fn isMatchRecognizeNavFunction(name: []const u8) bool {
        return std.ascii.eqlIgnoreCase(name, "prev") or
            std.ascii.eqlIgnoreCase(name, "next") or
            std.ascii.eqlIgnoreCase(name, "first") or
            std.ascii.eqlIgnoreCase(name, "last") or
            std.ascii.eqlIgnoreCase(name, "match_number") or
            std.ascii.eqlIgnoreCase(name, "classifier");
    }

    /// Resolve `name.prefix.?.name` where `name.prefix` is a MATCH_RECOGNIZE
    /// pattern variable (not a table alias) against `mr_source_columns`.
    fn resolveMatchRecognizeColumn(self: *Analyzer, name: ast.Name) void {
        // unknown schema (e.g. subquery source): accept without validation
        const cols = self.mr_source_columns orelse return;
        for (cols) |col| {
            if (std.ascii.eqlIgnoreCase(col.name, name.name)) return;
        }
        const variable = name.prefix.?;
        const text = "column {s}.{s} does not exist";
        self.addErrorAt(variable, .column_not_found, text, .{ variable, name.name });
    }

    // ── Expression Analysis ──────────────────────

    fn analyzeExpr(self: *Analyzer, expr: *const ast.Expr) void {
        switch (expr.*) {
            .integer_literal,
            .float_literal,
            .numeric_literal,
            .string_literal,
            .blob_literal,
            .extended_literal,
            .boolean_literal,
            .null_literal,
            .column_default,
            => {},
            .column_ref => |name| {
                var resolved_as_pattern_var = false;
                if (self.mr_pattern_vars) |pvars| {
                    if (name.prefix) |prefix| {
                        if (containsIgnoreCase(pvars, prefix)) {
                            self.resolveMatchRecognizeColumn(name);
                            resolved_as_pattern_var = true;
                        }
                    }
                }
                if (!resolved_as_pattern_var) _ = self.resolveColumn(name);
            },
            .unary_op => |u| {
                self.analyzeExpr(u.operand);
                if (u.op == .not) self.checkCondition(u.operand, "NOT");
            },
            .binary_op => |b| {
                self.analyzeExpr(b.left);
                self.analyzeExpr(b.right);
                switch (b.op) {
                    .equal,
                    .not_equal,
                    .less_than,
                    .greater_than,
                    .less_than_or_equal,
                    .greater_than_or_equal,
                    => self.checkComparable(b.left, b.op.sign(), b.right),
                    .@"and", .@"or" => {
                        const place = if (b.op == .@"and") "AND" else "OR";
                        self.checkCondition(b.left, place);
                        self.checkCondition(b.right, place);
                    },
                    .add, .subtract, .multiply, .divide, .modulo => {
                        self.checkArithmetic(b.op, b.left, b.right);
                    },
                    else => {},
                }
            },
            .function_call => |f| {
                const is_trigram = f.is_operator and trigram_function.signOf(f.name) != null;
                if (is_trigram) {
                    // `typing.zig` knows whether the database has it.
                } else if (!isMatchRecognizeNavFunction(f.name)) {
                    self.checkFunction(f.name, f.written orelse f.name, f.args);
                    self.checkAdded(&f);
                    self.checkKind(&f);
                    if (f.is_set) self.checkPlace(.set, f.name);
                } else if (self.mr_pattern_vars == null) {
                    self.addErrorAt(
                        f.name,
                        .invalid_expression,
                        "{s}() can only be used inside a MATCH_RECOGNIZE clause",
                        .{f.name},
                    );
                }
                const place = self.set_place;
                self.set_place = place orelse if (std.ascii.eqlIgnoreCase(f.name, "coalesce"))
                    .coalesce
                else if (planner.aggregateOf(&f) != null)
                    .aggregate
                else
                    null;
                defer self.set_place = place;
                for (f.args) |arg| {
                    if (!isBareStar(arg)) self.analyzeExpr(arg);
                }
                for (f.order_by) |item| self.analyzeExpr(item.expr);
                if (f.filter_clause) |condition| self.analyzeFilter(condition);
            },
            .between => |b| {
                self.analyzeExpr(b.expr);
                self.analyzeExpr(b.low);
                self.analyzeExpr(b.high);
                self.checkComparable(b.expr, ">=", b.low);
                self.checkComparable(b.expr, "<=", b.high);
            },
            .in_list => |il| {
                self.analyzeExpr(il.expr);
                if (il.list.len == 1 and il.list[0].* == .subquery) {
                    return self.analyzeInSubquery(il.expr, il.list[0].subquery);
                }
                for (il.list) |item| {
                    self.analyzeExpr(item);
                    self.checkComparable(il.expr, "=", item);
                }
            },
            .is_null => |isn| {
                self.analyzeExpr(isn.expr);
            },
            .is_distinct_from => |idf| {
                self.analyzeExpr(idf.left);
                self.analyzeExpr(idf.right);
                self.checkComparable(idf.left, "=", idf.right);
            },
            .is_json => |ij| {
                self.analyzeExpr(ij.expr);
            },
            .like => |l| {
                self.analyzeExpr(l.expr);
                self.analyzeExpr(l.pattern);
                const is_fit = isText(self.typeOf(l.expr)) and isText(self.typeOf(l.pattern));
                const both_blob = self.typeOf(l.expr) == .blob and self.typeOf(l.pattern) != .text;
                if (is_fit or both_blob or l.similar) return;
                const sign: []const u8 = if (l.ilike)
                    if (l.negated) "!~~*" else "~~*"
                else if (l.negated) "!~~" else "~~";
                const part = rewrite.nameIn(l.expr) orelse "";
                const left = self.shownTarget(l.expr);
                self.noteMissingOperator(part, sign, left, self.shownTarget(l.pattern));
            },
            .case_expr => |c| {
                const place = self.set_place;
                self.set_place = place orelse .case;
                defer self.set_place = place;
                if (c.operand) |op| self.analyzeExpr(op);
                for (c.when_clauses) |wc| {
                    self.analyzeExpr(wc.condition);
                    if (c.operand) |operand| {
                        self.checkComparable(operand, "=", wc.condition);
                    } else self.checkCondition(wc.condition, "CASE/WHEN");
                    self.analyzeExpr(wc.result);
                }
                if (c.else_expr) |el| self.analyzeExpr(el);
            },
            .cast => |ca| {
                self.analyzeExpr(ca.expr);
            },
            .paren => |p| {
                self.analyzeExpr(p);
            },
            .window_function => |wf| {
                self.checkPlace(.window, wf.name);
                self.checkWindowFunction(wf.name, wf.args);
                const place = self.set_place;
                self.set_place = place orelse .window_function;
                defer self.set_place = place;
                for (wf.args) |arg| {
                    if (!isBareStar(arg)) self.analyzeExpr(arg);
                }
                self.set_place = place orelse .window;
                for (wf.partition_by) |pb| self.analyzeExpr(pb);
                for (wf.order_by) |ob| self.analyzeExpr(ob.expr);
                self.analyzeFrame(wf.frame);
                if (wf.filter_clause) |condition| self.analyzeFilter(condition);
            },
            .array_constructor => |elements| {
                for (elements) |elem| self.analyzeExpr(elem);
            },
            .array_subscript => |sub| {
                self.analyzeExpr(sub.array);
                self.analyzePlaces(sub.places);
            },
            .part_change => |change| {
                self.needs_types = true; // A JSONB changes in another way.
                self.analyzeExpr(change.whole);
                for (change.steps) |step| switch (step) {
                    .field => {},
                    .elements, .keys, .key => |places| self.analyzePlaces(places),
                };
                self.analyzeExpr(change.value);
            },
            .any => |any| self.analyzeQuantified(any.expr, any.op, any.array),
            .all => |all| self.analyzeQuantified(all.expr, all.op, all.array),
            .subquery => |query| {
                const columns = self.analyzeSubquery(query);
                if (columns.len > 1) {
                    self.addError(.column_count_mismatch, one_column_text, .{});
                }
            },
            .array_subquery => |query| _ = self.analyzeArrayQuery(query),
            .exists => |exists| _ = self.analyzeSubquery(exists.subquery),
            .ordered_set_agg => |osa| {
                self.checkOrderedSet(&osa);
                const place = self.set_place;
                self.set_place = place orelse .aggregate;
                defer self.set_place = place;
                // Analyze arguments and ORDER BY expressions
                for (osa.args) |arg| self.analyzeExpr(arg);
                for (osa.order_by) |ob| self.analyzeExpr(ob.expr);
                if (osa.filter_clause) |condition| self.analyzeFilter(condition);
            },
            .row_constructor => |elements| {
                for (elements) |elem| self.analyzeExpr(elem);
            },
            .record => |record| for (record.values) |value| self.analyzeExpr(value),
            .field => |field| {
                self.needs_types = true;
                self.analyzeExpr(field.row);
            },
            .bind_parameter => {},
        }
    }

    /// Which rows an aggregate reads.
    fn analyzeFilter(self: *Analyzer, condition: *const ast.Expr) void {
        const place = self.set_place;
        defer self.set_place = place;
        self.set_place = .filter;
        self.analyzeCondition(condition, "FILTER");
    }

    /// `Typing` adds an argument to a few calls. A statement cannot give it.
    fn checkAdded(self: *Analyzer, call: *const @FieldType(ast.Expr, "function_call")) void {
        if (call.written != null) return; // `Typing` has been there.
        const function = system_function.find(call.name) orelse return;
        const count = call.args.len;
        if (!function.takesCount(count) or function.takesWritten(count)) return;
        self.noteWrongCall(.{ .name = call.name, .args = call.args });
    }

    /// Refuse a function that does not exist, also if there is no row that would call it.
    /// `written` is how the statement names the function, which an error repeats.
    fn checkFunction(
        self: *Analyzer,
        name: []const u8,
        written: []const u8,
        args: []const *const ast.Expr,
    ) void {
        const has_star = args.len == 1 and isBareStar(args[0]);
        const count = if (has_star) 0 else args.len;
        const wrong: WrongCall = .{ .name = written, .args = args[0..count] };
        if (planner.aggFuncFromName(name)) |function| {
            self.checkPlace(.aggregate, written);
            return self.checkAggregate(function, wrong, has_star);
        }
        if (set_function.find(name)) |function| {
            if (self.set_place != null) return self.checkPlace(.set, written);
            if (!function.takes(count)) return self.noteWrongCall(wrong);
            if (!function.needs_columns) return;
            const text = "function returning record called in context that cannot accept type " ++
                "record";
            return self.addErrorAt(written, .not_supported, text, .{});
        }
        if (executor.takesArguments(name, count)) |is_fit| {
            if (!is_fit) return self.noteWrongCall(wrong);
        } else switch (self.schema.findFunction(name, count)) {
            // Its result can be a `regclass`, and a client gets the name of the table.
            .function => self.needs_types = true,
            .aggregate => {
                self.needs_types = true;
                return self.checkPlace(.aggregate, written);
            },
            .other_arguments => return self.noteWrongCall(wrong),
            .procedure => {
                var other = wrong;
                other.is_other_kind = true;
                return self.noteWrongCall(other);
            },
            .nothing => {
                const function = planner.WindowFunc.fromName(name) orelse
                    return self.noteWrongCall(wrong);
                if (self.lacksOrder(name, count)) return;
                if (!function.takesCount(count)) return self.noteWrongCall(wrong);
                const text = "window function {s} requires an OVER clause";
                return self.addErrorAt(name, .wrong_function, text, .{name});
            },
        }
        if (!has_star) return;
        const text = "{s}(*) specified, but {s} is not an aggregate function";
        self.addErrorAt(written, .wrong_function, text, .{ written, written });
    }

    /// The arguments of an aggregate without WITHIN GROUP.
    fn checkAggregate(
        self: *Analyzer,
        function: planner.AggFunc,
        call: WrongCall,
        has_star: bool,
    ) void {
        if (function == .grouping) return; // `select_plan.zig` knows the keys.
        if (call.args.len > 0) if (function.takesDirect(call.args.len - 1, 1)) |is_right| {
            if (!is_right) return self.noteWrongCall(call);
            const text = "WITHIN GROUP is required for ordered-set aggregate {s}";
            return self.addErrorAt(call.name, .wrong_function, text, .{call.name});
        };
        if (has_star and function == .count) return;
        if (call.args.len != function.argsLen()) self.noteWrongCall(call);
    }

    /// PostgreSQL looks for a function that takes the arguments and what is in WITHIN GROUP.
    fn checkOrderedSet(
        self: *Analyzer,
        call: *const @FieldType(ast.Expr, "ordered_set_agg"),
    ) void {
        self.checkPlace(.aggregate, call.name);
        // `rank('2')` compares a number with those that WITHIN GROUP orders.
        self.needs_types = true;
        const function = planner.orderedSetFromName(call.name);
        const is_right = if (function) |own|
            own.takesDirect(call.args.len, call.order_by.len)
        else
            null;
        if (is_right == true) return;
        const args = self.arena.allocator().alloc(
            *const ast.Expr,
            call.args.len + call.order_by.len,
        ) catch return self.noteOutOfMemory();
        @memcpy(args[0..call.args.len], call.args);
        for (args[call.args.len..], call.order_by) |*to, item| to.* = item.expr;
        const errors_len = self.errors.items.len;
        if (is_right == null) {
            self.checkFunction(call.name, call.name, args);
        } else self.noteWrongCall(.{ .name = call.name, .args = args });
        if (self.errors.items.len > errors_len) return;
        const text = "{s} is not an ordered-set aggregate, so it cannot have WITHIN GROUP";
        self.addErrorAt(call.name, .wrong_function, text, .{call.name});
    }

    /// Only an aggregate reads rows that a call can choose or sort.
    fn checkKind(self: *Analyzer, call: *const @FieldType(ast.Expr, "function_call")) void {
        if (planner.aggregateOf(call) != null) return;
        const what = if (call.distinct)
            "DISTINCT"
        else if (call.order_by.len > 0)
            "ORDER BY"
        else if (call.filter_clause != null)
            "FILTER"
        else
            return;
        const name = call.written orelse call.name;
        const text = "{s} specified, but {s} is not an aggregate function";
        self.addErrorAt(name, .wrong_function, text, .{ what, name });
    }

    /// Refuse `rank(2)`, which needs WITHIN GROUP. `rank()` is another function.
    fn lacksOrder(self: *Analyzer, name: []const u8, args_len: usize) bool {
        if (args_len == 0 or planner.orderedSetFromName(name) == null) return false;
        const text = "WITHIN GROUP is required for ordered-set aggregate {s}";
        self.addErrorAt(name, .wrong_function, text, .{name});
        return true;
    }

    fn checkWindowFunction(
        self: *Analyzer,
        name: []const u8,
        args: []const *const ast.Expr,
    ) void {
        const has_star = args.len == 1 and isBareStar(args[0]);
        const count = if (has_star) 0 else args.len;
        const wrong: WrongCall = .{ .name = name, .args = args[0..count] };
        if (planner.aggFuncFromName(name)) |function| {
            if (function != .grouping) return self.checkAggregate(function, wrong, has_star);
        }
        const is_own_aggregate = self.schema.findFunction(name, count) == .aggregate;
        if (planner.WindowFunc.fromName(name)) |function| if (!is_own_aggregate) {
            if (self.lacksOrder(name, count)) return;
            if (!function.takesCount(count)) self.noteWrongCall(wrong);
            return;
        };
        const errors_len = self.errors.items.len;
        const is_builtin = own_function.isBuiltin(name);
        if (!is_builtin and is_own_aggregate) {
            self.needs_types = true;
            return;
        }
        if (set_function.find(name) == null) self.checkFunction(name, name, args);
        if (self.errors.items.len > errors_len) return;
        const text = "OVER specified, but {s} is not a window function nor an aggregate function";
        self.addErrorAt(name, .wrong_function, text, .{name});
    }

    /// The message gets the types of the arguments in `Database.checkAnalysis`.
    fn noteWrongCall(self: *Analyzer, call: WrongCall) void {
        const kind = if (call.is_procedure) "procedure" else "function";
        const name = schema_mod.asked(call.name);
        self.addErrorAt(name, .function_not_found, "{s} {s} does not exist", .{ kind, name });
        if (self.is_out_of_memory) return;
        self.errors.items[self.errors.items.len - 1].call = call;
    }

    /// Refuse a call that cannot be in this place.
    fn checkPlace(self: *Analyzer, call: call_place.Call, name: []const u8) void {
        const place = self.set_place orelse return;
        if (!place.refuses(call)) return;
        const misplaced: call_place.Misplaced = .{ .call = call, .place = place };
        const kind: ErrorKind = if (std.mem.eql(u8, misplaced.sqlstate(), "42P20"))
            .windowing
        else if (call == .set)
            .not_supported
        else
            .grouping;
        self.addErrorAt(name, kind, "{f}", .{misplaced});
        self.setHint(misplaced.hint());
    }

    fn checkArithmetic(
        self: *Analyzer,
        op: ast.BinaryOp,
        left: *const ast.Expr,
        right: *const ast.Expr,
    ) void {
        const a = self.typeOf(left);
        const b = self.typeOf(right);
        // `document - 'key'` leaves out a part.
        if (a == .json or a == .jsonb or a == .array or a == .extended) return;
        // `typing.zig` knows whether the texts can be compared.
        if (op == .modulo and isText(a) and isText(b)) return;
        if (!isNeverComputed(a) and !isNeverComputed(b)) return;
        const part = rewrite.nameIn(left) orelse rewrite.nameIn(right) orelse "";
        self.noteMissingOperator(part, op.sign(), self.shownTarget(left), self.shownTarget(right));
    }

    fn isText(column_type: ColumnType) bool {
        return switch (column_type) {
            .text, .citext, .untyped => true,
            else => false,
        };
    }

    /// Whether + - * / and % have no result for the type, whatever is on the other side.
    fn isNeverComputed(column_type: ColumnType) bool {
        return switch (column_type) {
            .text, .citext, .boolean, .blob, .uuid => true,
            else => false,
        };
    }

    fn analyzeFrame(self: *Analyzer, frame: ?*const ast.WindowFrameSpec) void {
        const spec = frame orelse return;
        for ([_]ast.WindowFrameBound{ spec.start, spec.end }) |bound| {
            const offset = bound.offset() orelse continue;
            self.needs_types = true; // '1 day' has the type that the order asks for.
            self.analyzeExpr(offset);
        }
    }

    // ── Helpers ──────────────────────────

    fn columnExistsInDef(columns: []const ast.ColumnDef, name: []const u8) bool {
        for (columns) |col| {
            if (std.ascii.eqlIgnoreCase(col.name, name)) return true;
        }
        return false;
    }

    pub fn hasErrors(self: *const Analyzer) bool {
        return self.errors.items.len > 0 or self.is_out_of_memory;
    }
};

// ── In-Memory Schema Provider for Testing ─────────────────

pub const MemorySchema = struct {
    tables: std.StringHashMapUnmanaged(TableInfo),
    allocator: Allocator,

    pub fn init(allocator: Allocator) MemorySchema {
        return .{
            .tables = .{},
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *MemorySchema) void {
        self.tables.deinit(self.allocator);
    }

    pub fn addTable(self: *MemorySchema, name: []const u8, columns: []const ColumnInfo) void {
        self.tables.put(self.allocator, name, .{
            .name = name,
            .columns = columns,
            .constraints = &.{},
        }) catch {};
    }

    pub fn provider(self: *MemorySchema) SchemaProvider {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &.{
                .getTable = memoryGetTable,
                .getColumnType = memoryGetColumnType,
                .findOther = memoryFindOther,
                .findRowType = memoryFindRowType,
                .tableExists = memoryTableExists,
                .findFunction = memoryFindFunction,
                .hasFunctionOfRow = memoryHasFunctionOfRow,
            },
        };
    }

    fn memoryGetColumnType(_: *anyopaque, _: []const u8, _: []const u8) ?Target {
        return null;
    }

    fn memoryGetTable(
        ptr: *anyopaque,
        _: ?*ast.AstArena,
        _: Allocator,
        name: []const u8,
    ) ?TableInfo {
        const self: *MemorySchema = @ptrCast(@alignCast(ptr));
        return self.tables.get(name);
    }

    fn memoryFindFunction(_: *anyopaque, _: []const u8, _: usize) SchemaProvider.Found {
        return .nothing;
    }

    fn memoryHasFunctionOfRow(_: *anyopaque, _: []const u8) bool {
        return false;
    }

    fn memoryFindOther(_: *anyopaque, _: []const u8) SchemaProvider.Other {
        return .nothing;
    }

    fn memoryFindRowType(_: *anyopaque, _: []const u8) ?*const Composite {
        return null;
    }

    fn memoryTableExists(ptr: *anyopaque, name: []const u8) bool {
        const self: *MemorySchema = @ptrCast(@alignCast(ptr));
        return self.tables.contains(name);
    }
};

// ── Tests ────────────────────────────

fn parseAndAnalyze(allocator: Allocator, sql: []const u8, schema: SchemaProvider) !Analyzer {
    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();

    var parser = @import("parser.zig").Parser.init(
        allocator,
        sql,
        &arena,
    ) catch return error.ParseFailed;
    defer parser.deinit();

    const stmt = parser.parseStatement() catch return error.ParseFailed;
    if (stmt == null) return error.ParseFailed;

    var analyzer = Analyzer.init(allocator, schema);
    analyzer.analyze(stmt.?);
    return analyzer;
}

test "SELECT * FROM existing table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(allocator, "SELECT * FROM users;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "SELECT from non-existent table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "SELECT * FROM ghost;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    // Expect table_not_found error (may also get star_not_allowed since scope is empty)
    var found_table_error = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .table_not_found) found_table_error = true;
    }
    try std.testing.expect(found_table_error);
}

test "SELECT with qualified column reference" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT users.id, users.name FROM users;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "SELECT with unknown column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(allocator, "SELECT age FROM users;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.column_not_found, analyzer.errors.items[0].kind);
}

test "SELECT with ambiguous column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("orders", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "total", .column_type = .real, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id FROM users INNER JOIN orders ON users.id = orders.id;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    // "id" is ambiguous between users and orders
    var found_ambiguous = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .ambiguous_column) found_ambiguous = true;
    }
    try std.testing.expect(found_ambiguous);
}

test "SELECT with table alias" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT u.id, u.name FROM users u;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "SELECT * without FROM" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "SELECT *;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.star_not_allowed, analyzer.errors.items[0].kind);
}

test "INSERT with correct column count" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "INSERT INTO users VALUES (1, 'alice');",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "INSERT with wrong column count" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "INSERT INTO users VALUES (1, 'a', 2);",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.column_count_mismatch, analyzer.errors.items[0].kind);
}

test "INSERT into non-existent table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "INSERT INTO ghost VALUES (1);",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.table_not_found, analyzer.errors.items[0].kind);
}

test "INSERT with named columns" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
        .{ .name = "email", .column_type = .text, .flags = .{} },
    });

    // Valid subset
    var a1 = try parseAndAnalyze(
        allocator,
        "INSERT INTO users (id, name) VALUES (1, 'alice');",
        schema.provider(),
    );
    defer a1.deinit();
    try std.testing.expect(!a1.hasErrors());

    // Unknown column
    var a2 = try parseAndAnalyze(
        allocator,
        "INSERT INTO users (id, age) VALUES (1, 25);",
        schema.provider(),
    );
    defer a2.deinit();
    try std.testing.expect(a2.hasErrors());
    try std.testing.expectEqual(ErrorKind.column_not_found, a2.errors.items[0].kind);
}

test "UPDATE with valid columns" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "UPDATE users SET name = 'bob' WHERE id = 1;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "UPDATE with unknown column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(allocator, "UPDATE users SET age = 25;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.column_not_found, analyzer.errors.items[0].kind);
}

test "DELETE with valid table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "DELETE FROM users WHERE id = 1;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "DELETE from non-existent table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "DELETE FROM ghost;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.table_not_found, analyzer.errors.items[0].kind);
}

test "CREATE TABLE duplicate columns" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TABLE t (a INTEGER, b TEXT, a REAL);",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.duplicate_column, analyzer.errors.items[0].kind);
}

test "CREATE TABLE already exists" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TABLE users (id INTEGER);",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
}

test "CREATE TABLE IF NOT EXISTS suppresses error" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TABLE IF NOT EXISTS users (id INTEGER);",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP TABLE non-existent" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "DROP TABLE ghost;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.table_not_found, analyzer.errors.items[0].kind);
}

test "DROP TABLE IF EXISTS suppresses error" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "DROP TABLE IF EXISTS ghost;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "SELECT with WHERE column check" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    // Valid WHERE column
    var a1 = try parseAndAnalyze(
        allocator,
        "SELECT name FROM users WHERE id > 5;",
        schema.provider(),
    );
    defer a1.deinit();
    try std.testing.expect(!a1.hasErrors());

    // Invalid WHERE column
    var a2 = try parseAndAnalyze(
        allocator,
        "SELECT name FROM users WHERE age > 5;",
        schema.provider(),
    );
    defer a2.deinit();
    try std.testing.expect(a2.hasErrors());
}

test "SELECT with JOIN" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("orders", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "user_id", .column_type = .integer, .flags = .{} },
        .{ .name = "total", .column_type = .real, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT users.name, orders.total FROM users INNER JOIN orders ON users.id = " ++
            "orders.user_id;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "MemorySchema basic operations" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    try std.testing.expect(!schema.provider().tableExists("users"));

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    try std.testing.expect(schema.provider().tableExists("users"));
    try std.testing.expect(!schema.provider().tableExists("orders"));

    const info = schema.provider().getTable(allocator, "users");
    try std.testing.expect(info != null);
    try std.testing.expectEqualStrings("users", info.?.name);
    try std.testing.expectEqual(@as(usize, 1), info.?.columns.len);
}

test "SELECT with expressions" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "a", .column_type = .integer, .flags = .{} },
        .{ .name = "b", .column_type = .integer, .flags = .{} },
    });

    // Arithmetic expressions
    var a1 = try parseAndAnalyze(allocator, "SELECT a + b FROM t;", schema.provider());
    defer a1.deinit();
    try std.testing.expect(!a1.hasErrors());

    // Function call
    var a2 = try parseAndAnalyze(allocator, "SELECT COUNT(a) FROM t;", schema.provider());
    defer a2.deinit();
    try std.testing.expect(!a2.hasErrors());
}

test "SELECT with ORDER BY and LIMIT" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT name FROM users ORDER BY id DESC LIMIT 10;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "SELECT literal expression without FROM" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "SELECT 1 + 2;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "table.* with valid table alias" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(allocator, "SELECT u.* FROM users u;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "table.* with invalid alias" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(allocator, "SELECT x.* FROM users;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.table_not_found, analyzer.errors.items[0].kind);
}

// ── CTE Analysis Tests ───────────────────────

test "CTE: simple CTE passes analysis" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH vals AS (SELECT 1) SELECT * FROM vals;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CTE: CTE with column aliases" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH cte(x, y) AS (SELECT 1, 2) SELECT x, y FROM cte;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CTE: multiple CTEs" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CTE: CTE referencing real table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH active AS (SELECT id, name FROM users) SELECT * FROM active;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CTE: non-existent CTE reference fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH a AS (SELECT 1) SELECT * FROM nonexistent;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.table_not_found, analyzer.errors.items[0].kind);
}

// ── Set Operation Analysis Tests ────────────────────

test "set op: UNION with matching column count passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "label", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id, name FROM t1 UNION SELECT id, label FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: UNION ALL passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t1", &.{
        .{ .name = "a", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "b", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT a FROM t1 UNION ALL SELECT b FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: INTERSECT passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id FROM t1 INTERSECT SELECT id FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: EXCEPT passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id FROM t1 EXCEPT SELECT id FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: mismatched column count fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id, name FROM t1 UNION SELECT id FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_mismatch = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_count_mismatch) found_mismatch = true;
    }
    try std.testing.expect(found_mismatch);
}

test "set op: with CTE passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH cte AS (SELECT 1 AS x) SELECT x FROM cte UNION SELECT x FROM cte;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: chained UNION passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t3", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id FROM t1 UNION SELECT id FROM t2 UNION SELECT id FROM t3;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: chained with mismatched columns in third query fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t3", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id FROM t1 UNION SELECT id FROM t2 UNION SELECT id, name FROM t3;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_mismatch = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_count_mismatch) found_mismatch = true;
    }
    try std.testing.expect(found_mismatch);
}

test "set op: SELECT * with matching columns passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "x", .column_type = .integer, .flags = .{} },
        .{ .name = "y", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t1 UNION SELECT * FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: SELECT * with different column counts fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "x", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t1 UNION SELECT * FROM t2;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
}

test "set op: with ORDER BY on compound result passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("t2", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT id FROM t1 UNION SELECT id FROM t2 ORDER BY id;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: CTE accessible on both sides" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("t1", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH vals AS (SELECT 1 AS x) SELECT x FROM vals UNION ALL SELECT x FROM vals;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "set op: multiple CTEs with set operation" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "WITH a AS (SELECT 1 AS x), b AS (SELECT 2 AS y) SELECT x FROM a UNION SELECT y FROM b;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE FUNCTION: valid scalar function passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE FUNCTION add(x INTEGER, y INTEGER) RETURNS INTEGER LANGUAGE sql AS 'RETURN x " ++
            "+ y;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE FUNCTION: valid table return function passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE FUNCTION get_users() RETURNS TABLE (id INTEGER, name TEXT) LANGUAGE sql AS " ++
            "'SELECT id, name FROM users;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE FUNCTION: valid setof return function passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE FUNCTION generate_series(start INTEGER, stop INTEGER) RETURNS SETOF INTEGER " ++
            "LANGUAGE sql AS 'RETURN start;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP FUNCTION: valid drop passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "DROP FUNCTION add;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP FUNCTION: with overload resolution passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "DROP FUNCTION add(INTEGER, INTEGER);",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

// ── Trigger Analysis Tests ──────────────────────

test "CREATE TRIGGER: valid trigger passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER audit_insert AFTER INSERT ON users FOR EACH ROW AS 'INSERT INTO " ++
            "audit VALUES (NEW.id);';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE TRIGGER: empty trigger name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER \"\" AFTER INSERT ON users AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "CREATE TRIGGER: empty table name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER t AFTER INSERT ON \"\" AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "CREATE TRIGGER: valid UPDATE OF passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER t AFTER UPDATE OF name ON users AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    // This should pass — UPDATE OF is valid for UPDATE events
    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE TRIGGER: empty column in UPDATE OF fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER t AFTER UPDATE OF \"\" ON users AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "CREATE TRIGGER: duplicate columns in UPDATE OF fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER t AFTER UPDATE OF name, name ON users AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_duplicate = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .duplicate_alias) found_duplicate = true;
    }
    try std.testing.expect(found_duplicate);
}

test "CREATE TRIGGER: body validation" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    // Non-empty body should pass basic validation
    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER t AFTER INSERT ON users AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    // Analyzer checks for empty strings, but parser handles empty string literals differently
    // For now, we accept any string literal that parses successfully
    // Empty body validation can be enhanced in the executor phase
    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE TRIGGER: WHEN condition basic validation" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
    });

    // WHEN condition with simple expression (no NEW/OLD references for now)
    var analyzer = try parseAndAnalyze(
        allocator,
        "CREATE TRIGGER t AFTER INSERT ON users FOR EACH ROW WHEN (1 > 0) AS 'SELECT 1;';",
        schema.provider(),
    );
    defer analyzer.deinit();

    // Basic WHEN condition should parse and analyze successfully
    // Note: Full NEW/OLD validation requires trigger execution context (beyond analyzer scope)
    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP TRIGGER: valid drop passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "DROP TRIGGER audit_insert;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP TRIGGER: with table name passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "DROP TRIGGER audit_insert ON users;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP TRIGGER: empty name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "DROP TRIGGER \"\";", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "ALTER TRIGGER: ENABLE passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "ALTER TRIGGER audit_insert ENABLE;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "ALTER TRIGGER: DISABLE passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(
        allocator,
        "ALTER TRIGGER audit_insert DISABLE;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "ALTER TRIGGER: empty name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    var analyzer = try parseAndAnalyze(allocator, "ALTER TRIGGER \"\" ENABLE;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

// ── Role Management Tests ──────────────────────

// ── Row-Level Security (RLS) Tests ───────────────────

test "CREATE POLICY: valid permissive SELECT policy passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("documents", &.{.{ .name = "id", .column_type = .integer, .flags = .{} }});

    const using_expr = ast.Expr{ .boolean_literal = true };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "select_policy",
        .table_name = "documents",
        .policy_type = .permissive,
        .command = .select,
        .using_expr = using_expr,
        .with_check_expr = null,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE POLICY: valid restrictive UPDATE policy with both clauses passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("posts", &.{.{ .name = "id", .column_type = .integer, .flags = .{} }});

    const using_expr = ast.Expr{ .boolean_literal = true };
    const check_expr = ast.Expr{ .boolean_literal = false };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "update_policy",
        .table_name = "posts",
        .policy_type = .restrictive,
        .command = .update,
        .using_expr = using_expr,
        .with_check_expr = check_expr,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE POLICY: valid INSERT policy with WITH CHECK clause passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("users", &.{.{ .name = "id", .column_type = .integer, .flags = .{} }});

    const check_expr = ast.Expr{ .boolean_literal = true };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "insert_check",
        .table_name = "users",
        .command = .insert,
        .using_expr = null,
        .with_check_expr = check_expr,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(!analyzer.hasErrors());
}

test "CREATE POLICY: empty policy name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "", // Empty!
        .table_name = "documents",
        .command = .select,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

test "CREATE POLICY: empty table name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const stmt = ast.CreatePolicyStmt{
        .policy_name = "valid_policy",
        .table_name = "", // Empty!
        .command = .delete,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

test "CREATE POLICY: SELECT with WITH CHECK clause fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const check_expr = ast.Expr{ .boolean_literal = true };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "bad_select",
        .table_name = "data",
        .command = .select,
        .using_expr = null,
        .with_check_expr = check_expr, // Invalid for SELECT!
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

test "CREATE POLICY: DELETE with WITH CHECK clause fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const check_expr = ast.Expr{ .boolean_literal = true };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "bad_delete",
        .table_name = "logs",
        .command = .delete,
        .using_expr = null,
        .with_check_expr = check_expr, // Invalid for DELETE!
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

test "CREATE POLICY: INSERT with USING clause fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const using_expr = ast.Expr{ .boolean_literal = true };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "bad_insert",
        .table_name = "records",
        .command = .insert,
        .using_expr = using_expr, // Invalid for INSERT!
        .with_check_expr = null,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

test "CREATE POLICY: ALL command with both clauses passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();
    schema.addTable("everything", &.{.{ .name = "id", .column_type = .integer, .flags = .{} }});

    const using_expr = ast.Expr{ .boolean_literal = true };
    const check_expr = ast.Expr{ .boolean_literal = false };
    const stmt = ast.CreatePolicyStmt{
        .policy_name = "all_policy",
        .table_name = "everything",
        .command = .all,
        .using_expr = using_expr,
        .with_check_expr = check_expr,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeCreatePolicy(&stmt);
    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP POLICY: valid drop passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const stmt = ast.DropPolicyStmt{
        .policy_name = "old_policy",
        .table_name = "accounts",
        .if_exists = false,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeDropPolicy(&stmt);
    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP POLICY: valid drop with IF EXISTS passes" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const stmt = ast.DropPolicyStmt{
        .policy_name = "maybe_policy",
        .table_name = "logs",
        .if_exists = true,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeDropPolicy(&stmt);
    try std.testing.expect(!analyzer.hasErrors());
}

test "DROP POLICY: empty policy name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const stmt = ast.DropPolicyStmt{
        .policy_name = "", // Empty!
        .table_name = "data",
        .if_exists = false,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeDropPolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

test "DROP POLICY: empty table name fails" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    const stmt = ast.DropPolicyStmt{
        .policy_name = "valid_policy",
        .table_name = "", // Empty!
        .if_exists = true,
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyzeDropPolicy(&stmt);
    try std.testing.expect(analyzer.hasErrors());
}

// ── MERGE Statement Analysis Tests ───────────────────

test "MERGE with nonexistent target table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    // Build a simple MERGE statement with nonexistent target
    const on_expr = ast.Expr{ .integer_literal = 1 };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .delete,
    };

    const stmt = ast.MergeStmt{
        .target = "nonexistent", // Doesn't exist!
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(analyzer.hasErrors());
    try std.testing.expectEqual(ErrorKind.table_not_found, analyzer.errors.items[0].kind);
}

test "MERGE with nonexistent source table" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .integer_literal = 1 };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "nonexistent", .alias = null }, // Doesn't exist!
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .delete,
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(analyzer.hasErrors());
    var found_table_error = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .table_not_found) found_table_error = true;
    }
    try std.testing.expect(found_table_error);
}

test "MERGE ON condition with nonexistent column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    // ON condition references nonexistent column
    const on_expr = ast.Expr{
        .column_ref = .{ .name = "nonexistent", .prefix = null },
    };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .delete,
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(analyzer.hasErrors());
    var found_col_error = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_not_found) found_col_error = true;
    }
    try std.testing.expect(found_col_error);
}

test "MERGE with valid target, source, and ON condition" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "value", .column_type = .text, .flags = .{} },
    });

    // ON target.id = source.id (valid columns)
    const on_expr = ast.Expr{
        .binary_op = .{
            .op = .equal,
            .left = &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "target" } },
            .right = &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "source" } },
        },
    };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = "source" },
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .delete,
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = "target",
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(!analyzer.hasErrors());
}

test "MERGE WHEN MATCHED THEN UPDATE with nonexistent column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .integer_literal = 1 };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };

    // UPDATE tries to set nonexistent column
    const val_expr = ast.Expr{ .string_literal = "new_value" };
    const assign = ast.Assignment{
        .column = "nonexistent", // Column doesn't exist in target!
        .value = &val_expr,
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .{ .update = .{ .assignments = &.{assign} } },
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(analyzer.hasErrors());
    var found_col_error = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_not_found) found_col_error = true;
    }
    try std.testing.expect(found_col_error);
}

test "MERGE WHEN MATCHED THEN UPDATE with valid column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "status", .column_type = .text, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .boolean_literal = true };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };

    // UPDATE sets valid column
    const val_expr = ast.Expr{ .string_literal = "active" };
    const assign = ast.Assignment{
        .column = "status", // Valid column in target
        .value = &val_expr,
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .{ .update = .{ .assignments = &.{assign} } },
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(!analyzer.hasErrors());
}

test "MERGE WHEN NOT MATCHED THEN INSERT with nonexistent column" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .integer_literal = 1 };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };

    // INSERT tries to insert into nonexistent column
    const val_expr = ast.Expr{ .integer_literal = 42 };
    const when_clause = ast.MergeWhenClause{
        .condition = .not_matched,
        .action = .{
            .insert = .{
                .columns = &.{"nonexistent"}, // Column doesn't exist!
                .values = &.{&val_expr},
            },
        },
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(analyzer.hasErrors());
    var found_col_error = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_not_found) found_col_error = true;
    }
    try std.testing.expect(found_col_error);
}

test "MERGE WHEN NOT MATCHED THEN INSERT with valid columns and matching value count" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .boolean_literal = true };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };

    // INSERT with valid columns and matching value count
    const val1 = ast.Expr{ .integer_literal = 100 };
    const val2 = ast.Expr{ .string_literal = "alice" };
    const when_clause = ast.MergeWhenClause{
        .condition = .not_matched,
        .action = .{
            .insert = .{
                .columns = &.{ "id", "name" },
                .values = &.{ &val1, &val2 },
            },
        },
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(!analyzer.hasErrors());
}

test "MERGE WHEN NOT MATCHED THEN INSERT with mismatched value count" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "name", .column_type = .text, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .integer_literal = 1 };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };

    // INSERT has 2 columns but only 1 value
    const val1 = ast.Expr{ .integer_literal = 100 };
    const when_clause = ast.MergeWhenClause{
        .condition = .not_matched,
        .action = .{
            .insert = .{
                .columns = &.{ "id", "name" }, // 2 columns
                .values = &.{&val1}, // Only 1 value!
            },
        },
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(analyzer.hasErrors());
    var found_mismatch = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_count_mismatch) found_mismatch = true;
    }
    try std.testing.expect(found_mismatch);
}

test "MERGE WHEN MATCHED THEN DELETE with valid tables" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("source", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    const on_expr = ast.Expr{ .boolean_literal = true };
    const merge_source = ast.TableRef{
        .table_name = .{ .name = "source", .alias = null },
    };

    // DELETE action (no column validation needed)
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .delete,
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    analyzer.analyze(.{ .merge = stmt });
    try std.testing.expect(!analyzer.hasErrors());
}

test "MERGE with subquery source does not crash" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("target", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
    });

    // Create a simple SELECT statement for the subquery
    const select_col = ast.ResultColumn{ .expr = .{
        .value = &ast.Expr{ .integer_literal = 1 },
        .alias = null,
    } };
    const select_stmt = ast.SelectStmt{
        .distinct = false,
        .columns = &.{select_col},
        .from = null,
        .joins = &.{},
        .where = null,
        .group_by = &.{},
        .having = null,
        .window_defs = &.{},
        .order_by = &.{},
        .limit = null,
        .offset = null,
        .set_operation = null,
    };

    const on_expr = ast.Expr{ .integer_literal = 1 };
    const merge_source = ast.TableRef{
        .subquery = .{
            .select = &select_stmt,
            .alias = "src",
        },
    };
    const when_clause = ast.MergeWhenClause{
        .condition = .matched,
        .action = .delete,
    };

    const stmt = ast.MergeStmt{
        .target = "target",
        .target_alias = null,
        .source = &merge_source,
        .on = &on_expr,
        .when_clauses = &.{when_clause},
    };

    var analyzer = Analyzer.init(allocator, schema.provider());
    defer analyzer.deinit();

    // Should not crash/panic
    analyzer.analyze(.{ .merge = stmt });
    // We just verify it doesn't crash; error status doesn't matter for subquery test
    _ = analyzer.hasErrors();
}

// ── MATCH_RECOGNIZE Phase 2 Tests (Semantic Validation) ────────────

test "MATCH_RECOGNIZE: valid full clause with ORDER BY, PATTERN, DEFINE produces no errors" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY id MEASURES price AS m1 PATTERN (A B+) " ++
            "DEFINE B AS B.price > 100) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "MATCH_RECOGNIZE: missing ORDER BY produces invalid_expression error" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (MEASURES price AS m1 PATTERN (A B+) DEFINE B AS " ++
            "B.price > 100) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "MATCH_RECOGNIZE: DEFINE variable not used in PATTERN produces invalid_expression error" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY id PATTERN (A B+) DEFINE B AS B.price > " ++
            "100, Z AS Z.price > 50) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "MATCH_RECOGNIZE: PATTERN variable with no DEFINE entry is valid" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY id PATTERN (A B+) DEFINE B AS B.price > " ++
            "100) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "MATCH_RECOGNIZE: DEFINE unknown column via pattern variable qualifier is column_not_found" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY id PATTERN (A B+) DEFINE B AS " ++
            "B.nonexistent_col > 0) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_not_found = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_not_found) found_not_found = true;
    }
    try std.testing.expect(found_not_found);
}

test "MATCH_RECOGNIZE: DEFINE valid column via pattern variable qualifier produces no errors" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY id PATTERN (A B+) DEFINE B AS B.price > " ++
            "0) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(!analyzer.hasErrors());
}

test "PREV used outside MATCH_RECOGNIZE produces invalid_expression error" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(allocator, "SELECT PREV(id) FROM t;", schema.provider());
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_invalid = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .invalid_expression) found_invalid = true;
    }
    try std.testing.expect(found_invalid);
}

test "MATCH_RECOGNIZE: PARTITION BY unknown column produces column_not_found" {
    const allocator = std.testing.allocator;
    var schema = MemorySchema.init(allocator);
    defer schema.deinit();

    schema.addTable("t", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{} },
        .{ .name = "price", .column_type = .integer, .flags = .{} },
    });

    var analyzer = try parseAndAnalyze(
        allocator,
        "SELECT * FROM t MATCH_RECOGNIZE (PARTITION BY nonexistent_col ORDER BY id PATTERN " ++
            "(A+) DEFINE A AS A.price > 0) AS mr;",
        schema.provider(),
    );
    defer analyzer.deinit();

    try std.testing.expect(analyzer.hasErrors());
    var found_not_found = false;
    for (analyzer.errors.items) |err| {
        if (err.kind == .column_not_found) found_not_found = true;
    }
    try std.testing.expect(found_not_found);
}
