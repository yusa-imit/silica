//! A database as SQL text that makes it again.
//!
//! The text is a backup, and the way from one version to another. So nothing is left out without a
//! word: what the text cannot hold is an error, or a comment in it.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const TypeModifier = catalog.TypeModifier;
const sequence = @import("sequence.zig");
const Sequence = sequence.Sequence;
const extension = @import("extension.zig");
const schema_mod = @import("schema.zig");
const sequence_text = @import("sequence_text.zig");
const table_record = @import("table_record.zig");
const text_style = @import("text_style.zig");
const overload = @import("overload.zig");
const own_cast = @import("own_cast.zig");
const graph_entries = @import("graph_entries.zig");
const own_function = @import("own_function.zig");
const partition_dump = @import("partition_dump.zig");
const polymorphic = @import("polymorphic.zig");
const privilege_dump = @import("privilege_dump.zig");
const relation = @import("relation.zig");
const temporary = @import("temporary.zig");
const domain_mod = @import("domain.zig");
const Composite = @import("composite.zig").Composite;
const Domain = domain_mod.Domain;
const engine = @import("engine.zig");
const rewrite = @import("rewrite.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const stored_setting = @import("stored_setting.zig");
const stored_text = @import("stored_text.zig");
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const view_text = @import("view_text.zig");
const tokenizer = @import("tokenizer.zig");
const typing = @import("typing.zig");
const Value = @import("executor.zig").Value;

const Catalog = catalog.Catalog;
const ColumnInfo = catalog.ColumnInfo;
const Database = engine.Database;
const Constraint = catalog.Constraint;
const constraint_mod = @import("constraint.zig");
const TableInfo = catalog.TableInfo;

pub const Dump = struct {
    db: *Database,
    out: *Writer,
    arena: std.heap.ArenaAllocator,
    /// What was written last, for the message of an error.
    object: []const u8 = "",
    /// The sequences that columns number their rows with. They come with their tables.
    column_sequences: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// The views that nobody can read any more. An earlier version let the tables of a view go.
    broken_views: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// The views of extensions.
    brought_views: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// The tables or views, and the functions with their rows, that are not in the text yet.
    tables_left: std.StringArrayHashMapUnmanaged(void) = .empty,
    views_left: std.StringArrayHashMapUnmanaged(*const relation.View) = .empty,
    functions_left: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// The number of roles whose password is not in the text.
    passwords_left_out: u32 = 0,

    pub fn init(db: *Database, out: *Writer) Dump {
        return .{ .db = db, .out = out, .arena = .init(db.allocator) };
    }

    pub fn deinit(self: *Dump) void {
        self.arena.deinit();
    }

    /// Write everything. The text ends with COMMIT only if all of it is there.
    pub fn writeDatabase(self: *Dump) anyerror!void {
        const fixed: text_style.Fixed = .begin();
        defer fixed.end();
        const exclusive = self.db.acquire();
        defer exclusive.release();
        const tables = try self.tableEntries();
        const views = try self.viewsInOrder();
        const sequences = try self.loneSequences();
        try self.out.writeAll("-- Silica database dump\n");
        if (tables.len == 0) try self.out.writeAll("-- No tables found.\n");
        try self.out.writeAll("BEGIN TRANSACTION;\n");
        for (std.enums.values(Catalog.EntryKind)) |kind| switch (kind) {
            .schema => for (try self.entries(kind)) |entry| try self.writeSchemaOf(entry.name),
            .extension => for (try self.entries(kind)) |entry| {
                try self.out.writeAll("CREATE EXTENSION IF NOT EXISTS ");
                try self.writeName(entry.name);
                const schema = extension.schemaIn(entry.value);
                if (!std.mem.eql(u8, schema, schema_mod.public)) {
                    try self.out.writeAll(" WITH SCHEMA ");
                    try self.writeName(schema);
                }
                try self.out.writeAll(";\n");
            },
            .type => for (try self.entries(kind)) |entry| try self.writeEnumType(entry.name),
            .domain => try self.writeTypes(),
            .composite => {}, // They come among the domains.
            .index => {}, // They come with their tables.
            .role => for (try self.entries(kind)) |entry| {
                self.object = entry.name;
                try privilege_dump.writeRole(self, entry.name);
            },
            .role_member => try privilege_dump.writeMembers(self),
            .setting => try privilege_dump.writeSettings(self),
            .sequence => for (sequences) |*lone| try self.writeSequence(lone),
            .function => {
                const functions = try self.entries(kind);
                // PostgreSQL looks for the tables in the body of a function, and they come later.
                const no_check = "SET LOCAL check_function_bodies = false;\n";
                if (functions.len > 0) try self.out.writeAll(no_check);
                // An aggregate comes after the functions that it calls.
                for ([_]bool{ false, true }) |is_wanted| for (functions) |entry| {
                    if (try self.neededBy(entry.name) != null) continue;
                    const function = try self.db.catalog.getFunction(entry.name);
                    if ((function.aggregate != null) != is_wanted) continue;
                    try self.writeFunction(entry.name);
                };
                for (try self.domains()) |domain| try self.writeLaterParts(domain);
            },
            .cast => try self.writeCastsOfTexts(.of_types),
            .table => {
                const arena = self.arena.allocator();
                for (tables) |entry| try self.tables_left.put(arena, entry.name, {});
                for (try self.entries(.function)) |entry| {
                    const has_rows = try self.neededBy(entry.name) == .table;
                    if (has_rows) try self.functions_left.put(arena, entry.name, {});
                }
                for (tables) |entry| try self.writeTableInOrder(entry.name);
                try partition_dump.writeAll(self, tables);
                for (tables) |entry| try self.writeLateConstraints(entry.name);
                for (try self.domains()) |domain| try self.writeNotValidChecks(domain);
                for (sequences) |*lone| try self.writeOwner(lone);
                for (try self.entries(.function)) |entry| {
                    try self.writeFunctionInOrder(entry.name);
                }
            },
            .view => {
                const arena = self.arena.allocator();
                for (views) |*view| try self.views_left.put(arena, view.name, view);
                for (try self.entries(.function)) |entry| {
                    const has_rows = try self.neededBy(entry.name) == .view;
                    if (has_rows) try self.functions_left.put(arena, entry.name, {});
                }
                for (views) |*view| try self.writeViewInOrder(view.name);
                for (try self.entries(.function)) |entry| {
                    try self.writeFunctionInOrder(entry.name);
                }
                try self.writeCastsOfTexts(.of_rows);
            },
            .permission => {
                try privilege_dump.writeOwners(self);
                try privilege_dump.writeLists(self);
                try privilege_dump.writeDefaults(self);
            },
            // Only after all rows, because they apply to INSERT.
            .policy => for (tables) |entry| try self.writePolicies(entry.name),
            .row_security => for (tables) |entry| try self.writeRowSecurity(entry.name),
            .trigger => {
                try self.writeTriggers();
                try partition_dump.writeDisabled(self, tables);
            },
            .comment => try self.writeComments(),
            // Only now, as a view can call a function that reads any of the tables.
            .materialized_view => for (views) |*view| {
                const is_there = !self.broken_views.contains(view.name);
                if (view.kind != .view and is_there) try self.writeRefresh(view.name);
            },
            // The table writes them.
            .column_default,
            .column_generated,
            .column_check,
            .column_modifier,
            .column_sequence,
            .column_numbers,
            .partitions,
            => {},
            // ANALYZE makes the first again, and nothing temporary is in a dump.
            .statistics, .on_commit => {},
        };
        try self.out.writeAll("\nCOMMIT;\n");
    }

    /// Write the statements that make a table without its rows.
    pub fn writeSchema(self: *Dump, name: []const u8) anyerror!void {
        const fixed: text_style.Fixed = .begin();
        defer fixed.end();
        const exclusive = self.db.acquire();
        defer exclusive.release();
        const table = try self.db.catalog.getTable(name);
        defer table.deinit(self.db.allocator);
        if (table.isView()) {
            try self.writeMaterializedView(name);
        } else {
            try self.writeDefinition(&table, table.constraints);
            try self.writeIndexes(&table, .with_partitions);
            try partition_dump.writeAttach(self, &table);
        }
        try self.writeCommentsOf(&table);
    }

    /// Without what is temporary, which goes with its session.
    fn entries(self: *Dump, kind: Catalog.EntryKind) ![]const Catalog.Entry {
        const arena = self.arena.allocator();
        var lasting: std.ArrayList(Catalog.Entry) = .empty;
        for (try self.db.catalog.listEntries(arena, kind)) |entry| {
            const is_temporary = if (kind == .schema)
                temporary.isSchema(entry.name)
            else
                temporary.isName(entry.name);
            if (!is_temporary) try lasting.append(arena, entry);
        }
        return lasting.items;
    }

    fn tableEntries(self: *Dump) ![]const Catalog.Entry {
        var tables: std.ArrayList(Catalog.Entry) = .empty;
        for (try self.entries(.table)) |entry| {
            const is_view = try self.db.catalog.hasEntry(.materialized_view, entry.name);
            if (!is_view) try tables.append(self.arena.allocator(), entry);
        }
        return tables.items;
    }

    pub fn leavesOut(self: *const Dump, view: []const u8) bool {
        return self.broken_views.contains(view) or self.brought_views.contains(view);
    }

    fn viewsInOrder(self: *Dump) ![]const relation.View {
        const arena = self.arena.allocator();
        var tree: ast.AstArena = .init(arena); // Goes with the arena.
        var lasting: std.ArrayList(relation.View) = .empty;
        for (try relation.viewsInOrder(self.db, &tree)) |view| {
            if (temporary.isName(view.name)) continue;
            // CREATE EXTENSION makes them.
            const is_brought = try extension.ofView(&self.db.catalog, view.name) != null;
            if (is_brought) {
                try self.brought_views.put(arena, view.name, {});
            } else try lasting.append(arena, view);
        }
        return lasting.items;
    }

    // ── Tables ──

    /// Writes a table that is not there yet. A default or a check can name the type of the rows of
    /// another table, and call a function that takes or gives them. These come first.
    fn writeTableInOrder(self: *Dump, name: []const u8) anyerror!void {
        if (!self.tables_left.swapRemove(name)) return;
        for (try stored_text.ofTable(&self.db.catalog, self.arena.allocator(), name)) |*text| {
            try self.writeNeeded(text);
        }
        try self.writeTable(name);
    }

    fn writeFunctionInOrder(self: *Dump, name: []const u8) anyerror!void {
        if (!self.functions_left.swapRemove(name)) return;
        const function = try self.db.catalog.getFunction(name);
        for (function.declared) |*parameter| {
            const type_name = parameter.type.modifier.typeName();
            try self.writeTableInOrder(type_name);
            try self.writeViewInOrder(type_name);
            if (parameter.default_sql.len > 0) try self.writeNeeded(&.{
                .sql = parameter.default_sql,
                .is_expression = true,
                .owner = .{ .function = name },
            });
        }
        const result = switch (function.result.kind) {
            .row => |table| table,
            .value => |target| target.modifier.typeName(),
            .record, .nothing, .trigger => "",
        };
        try self.writeTableInOrder(result);
        try self.writeViewInOrder(result);
        if (function.aggregate) |*own| {
            for ([_][]const u8{ own.step, own.final }) |other| {
                try self.writeFunctionInOrder(other);
            }
        }
        try self.writeFunction(name);
    }

    /// As `writeTableInOrder`. A function can take the rows of a view, and another view call it.
    fn writeViewInOrder(self: *Dump, name: []const u8) anyerror!void {
        const found = self.views_left.fetchSwapRemove(name) orelse return;
        const view = found.value;
        // `viewsInOrder` has seen to the rest.
        if (self.functions_left.count() > 0) if (view.query) |query| {
            const arena = self.arena.allocator();
            for (try arena.dupe([]const u8, self.views_left.keys())) |other| {
                if (view.needs(other)) try self.writeViewInOrder(other);
            }
            var names: std.ArrayList([]const u8) = .empty;
            const called: Called = .{ .arena = arena, .names = &names };
            if (rewrite.any(called, *const ast.SelectStmt, query)) return error.OutOfMemory;
            for (names.items) |function| try self.writeFunctionsNamed(function);
        };
        if (!try self.isReadable(name)) return self.writeBrokenView(view);
        if (view.kind == .view) return self.writeView(name);
        return self.writeMaterializedView(name);
    }

    fn writeFunctionsNamed(self: *Dump, name: []const u8) anyerror!void {
        for (try overload.all(&self.db.catalog, self.arena.allocator(), name)) |function| {
            try self.writeFunctionInOrder(function.keptName());
        }
    }

    fn writeNeeded(self: *Dump, text: *const stored_text.StoredText) anyerror!void {
        const arena = self.arena.allocator();
        var tree: ast.AstArena = .init(arena); // Goes with the arena.
        const parsed = try stored_text.parse(&self.db.catalog, &tree, text) orelse return;
        for (parsed.parts.types.items) |own| try self.writeTableInOrder(own.text);
        if (parsed.root != .expr) return;
        var names: std.ArrayList([]const u8) = .empty;
        const called: Called = .{ .arena = arena, .names = &names };
        if (rewrite.any(called, *const ast.Expr, parsed.root.expr)) return error.OutOfMemory;
        for (names.items) |name| try self.writeFunctionsNamed(name);
    }

    /// Notes the functions that somebody calls. It holds only if there is no memory.
    const Called = struct {
        arena: Allocator,
        names: *std.ArrayList([]const u8),

        pub const enters_queries = true;

        pub fn holds(self: Called, expr: *const ast.Expr) ?bool {
            return switch (expr.*) {
                inline .function_call, .window_function => |*call| self.note(call.name),
                else => null,
            };
        }

        pub fn holdsForTable(self: Called, table: *const ast.TableRef) ?bool {
            return if (table.* == .table_function) self.note(table.table_function.name) else null;
        }

        fn note(self: Called, name: []const u8) ?bool {
            self.names.append(self.arena, name) catch return true;
            return null;
        }
    };

    fn writeTable(self: *Dump, name: []const u8) anyerror!void {
        self.object = name;
        const table = try self.db.catalog.getTable(name);
        defer table.deinit(self.db.allocator);
        try self.out.writeAll("\n");
        var early = table;
        early.columns = try self.withoutLateDefaults(&table);
        try self.writeDefinition(&early, try self.withoutLate(&table));
        try self.writeRows(&table);
        if (!table.isPartitioned()) try self.writeIndexes(&table, .with_partitions);
        try self.writeSequences(&table);
    }

    /// Whether the constraint comes behind all rows of all tables: a row can name one that comes
    /// after it, or be older than a constraint that is NOT VALID.
    fn isLate(constraint: *const Constraint) bool {
        return switch (constraint.rule) {
            .foreign_key, .exclusion => true,
            .primary_key, .unique, .check => constraint.flags.is_not_valid,
        };
    }

    /// Whether the DEFAULT comes behind all tables, because it takes numbers from a sequence that
    /// comes with one of them.
    fn hasLateDefault(self: *const Dump, column: *const ColumnInfo) bool {
        if (column.default_expr.len == 0) return false;
        for (self.column_sequences.keys()) |name| {
            if (sequence_text.names(column.default_expr, name)) return true;
        }
        return false;
    }

    fn withoutLateDefaults(
        self: *Dump,
        table: *const TableInfo,
    ) Allocator.Error![]const ColumnInfo {
        const columns = try self.arena.allocator().dupe(ColumnInfo, table.columns);
        for (columns) |*column| {
            if (!self.hasLateDefault(column)) continue;
            column.default_expr = "";
            column.flags.has_default = false;
        }
        return columns;
    }

    fn withoutLate(
        self: *Dump,
        table: *const TableInfo,
    ) ![]const Constraint {
        var constraints: std.ArrayList(Constraint) = .empty;
        for (table.constraints) |constraint| {
            if (isLate(&constraint)) continue;
            const is_key = constraint.hasIndex();
            if (is_key and try partition_dump.makes(self, table, &constraint)) continue;
            try constraints.append(self.arena.allocator(), constraint);
        }
        return constraints.items;
    }

    fn writeLateConstraints(self: *Dump, name: []const u8) anyerror!void {
        self.object = name;
        const table = try self.db.catalog.getTable(name);
        defer table.deinit(self.db.allocator);
        for (table.columns) |*column| {
            if (!self.hasLateDefault(column)) continue;
            try self.writeAlterColumn(&table, column);
            try self.writeExpression("SET DEFAULT ", column.default_expr, ";\n");
        }
        for (table.constraints) |*constraint| {
            if (!isLate(constraint)) continue;
            if (try partition_dump.makes(self, &table, constraint)) continue;
            try self.out.writeAll("ALTER TABLE ");
            try self.writeFullName(table.name);
            try self.out.writeAll(" ADD");
            try self.writeConstraint(&table, constraint);
            try self.out.writeAll(";\n");
        }
    }

    fn writeForeignKey(self: *Dump, key: *const catalog.ForeignKey) !void {
        try self.out.writeAll(" FOREIGN KEY ");
        try self.writeNames(key.columns);
        try self.out.writeAll(" REFERENCES ");
        try self.writeFullName(key.parent);
        try self.out.writeAll(" ");
        try self.writeNames(key.parent_columns);
        if (key.is_full) try self.out.writeAll(" MATCH FULL");
        const events = [_][]const u8{ "DELETE", "UPDATE" };
        for (events, [_]ast.ForeignKeyAction{ key.on_delete, key.on_update }) |event, action| {
            const text = switch (action) {
                .no_action => continue,
                .restrict => "RESTRICT",
                .cascade => "CASCADE",
                .set_null => "SET NULL",
                .set_default => "SET DEFAULT",
            };
            try self.out.print(" ON {s} {s}", .{ event, text });
            const has_columns = event[0] == 'D' and key.cleared_columns.len > 0;
            if (has_columns) {
                try self.out.writeAll(" ");
                try self.writeNames(key.cleared_columns);
            }
        }
    }

    fn writeDefinition(
        self: *Dump,
        table: *const TableInfo,
        constraints: []const Constraint,
    ) !void {
        const is_temporary = temporary.isName(table.name);
        try self.out.writeAll(if (is_temporary) "CREATE TEMP TABLE " else "CREATE TABLE ");
        try self.writeFullName(table.name);
        try self.out.writeAll(" (\n");
        var rest: []const Constraint = constraints;
        for (table.columns, 1..) |*column, number| {
            rest = try self.writeColumn(table, column, rest);
            const is_last = number == table.columns.len and rest.len == 0;
            try self.out.writeAll(if (is_last) "\n" else ",\n");
        }
        for (rest, 1..) |*constraint, number| {
            try self.out.writeAll(" ");
            try self.writeConstraint(table, constraint);
            try self.out.writeAll(if (number == rest.len) "\n" else ",\n");
        }
        try self.out.writeAll(")");
        try partition_dump.writeKey(self, table);
        try self.out.writeAll(";\n");
        for (table.columns) |*column| {
            if (column.flags.autoincrement and !column.flags.not_null) {
                try self.writeAlterColumn(table, column);
                try self.out.writeAll("DROP NOT NULL;\n");
            }
        }
    }

    /// With a blank before it. The name is there if it is not the one that a new database would
    /// give.
    pub fn writeConstraint(
        self: *Dump,
        table: *const TableInfo,
        constraint: *const Constraint,
    ) !void {
        try self.writeConstraintName(table, constraint);
        switch (constraint.rule) {
            .primary_key => try self.out.writeAll(" PRIMARY KEY "),
            .unique => {
                try self.out.writeAll(" UNIQUE ");
                const index = table.keyIndexOf(constraint);
                if (index.are_nulls_equal) try self.out.writeAll("NULLS NOT DISTINCT ");
            },
            .check => |sql| try self.writeExpression(" CHECK (", sql, ")"),
            .foreign_key => |*key| try self.writeForeignKey(key),
            .exclusion => |signs| try self.writeExclusion(table, constraint, signs),
        }
        if (constraint.keyColumns()) |names| {
            try self.writeNames(names);
            try self.writeIncluded(table.keyIndexOf(constraint).included_columns);
        }
        try self.writeFlags(constraint.flags);
    }

    fn writeFlags(self: *Dump, flags: ast.ConstraintFlags) !void {
        if (flags.is_deferrable) try self.out.writeAll(" DEFERRABLE");
        if (flags.is_deferred) try self.out.writeAll(" INITIALLY DEFERRED");
        if (flags.is_not_valid) try self.out.writeAll(" NOT VALID");
    }

    fn writeConstraintName(
        self: *Dump,
        table: *const TableInfo,
        constraint: *const Constraint,
    ) !void {
        const arena = self.arena.allocator();
        const made = try constraint_mod.madeName(arena, table, constraint, 0);
        if (std.mem.eql(u8, constraint.name, made)) return;
        try self.out.writeAll(" CONSTRAINT ");
        try self.writeName(constraint.name);
    }

    /// Whether the constraint is of this kind and can stand behind the column.
    fn isBehind(
        table: *const TableInfo,
        column: *const ColumnInfo,
        constraints: []const Constraint,
        kind: std.meta.Tag(Constraint.Rule),
    ) bool {
        if (constraints.len == 0 or constraints[0].rule != kind) return false;
        if (constraints[0].flags.is_not_valid) return false; // PostgreSQL does not take it there.
        const only = switch (constraints[0].rule) {
            .primary_key, .unique => |names| only: {
                const index = table.keyIndexOf(&constraints[0]);
                if (names.len > 1 or index.included_columns.len > 0) return false;
                break :only names[0];
            },
            .check => |sql| constraint_mod.onlyColumn(table, sql),
            .foreign_key, .exclusion => return false,
        };
        return std.ascii.eqlIgnoreCase(only, column.name);
    }

    /// Writes a column with the constraints that can stand behind it, as long as these come first,
    /// so that they keep their order. Returns the others.
    pub fn writeColumn(
        self: *Dump,
        table: *const TableInfo,
        column: *const ColumnInfo,
        constraints: []const Constraint,
    ) ![]const Constraint {
        const flags = column.flags;
        const has_key = isBehind(table, column, constraints, .primary_key);
        const is_identity = column.numbering.identity != null;
        const is_serial = flags.autoincrement and !has_key and !is_identity;
        var rest = constraints;
        const lost = [_]struct { bool, []const u8 }{
            .{ flags.has_default and column.default_expr.len == 0, "DEFAULT" },
            .{ flags.old_check, "CHECK" },
            .{ flags.is_generated and column.generated_expr.len == 0, "GENERATED" },
        };
        for (lost) |clause| if (clause[0]) try self.out.print(
            "  -- An earlier version of Silica lost the {s} of the next column.\n",
            .{clause[1]},
        );

        try self.out.writeAll("  ");
        try self.writeName(column.name);
        if (is_serial) {
            try self.out.writeAll(switch (sequence.typeFor(.ofColumn(column))) {
                .smallint => " SMALLSERIAL",
                .integer => " SERIAL",
                .bigint => " BIGSERIAL",
            });
        } else if (column.column_type != .untyped) {
            try self.out.writeAll(" ");
            try writeType(self.out, .ofColumn(column));
        }
        if (is_identity) try self.writeIdentity(table, column);
        if (has_key) {
            try self.writeConstraintName(table, &rest[0]);
            try self.out.writeAll(" PRIMARY KEY");
            if (flags.autoincrement and !is_identity) try self.out.writeAll(" AUTOINCREMENT");
            try self.writeFlags(rest[0].flags);
            rest = rest[1..];
        }
        const says_not_null = flags.not_null and !has_key and !flags.autoincrement;
        if (says_not_null) try self.out.writeAll(" NOT NULL");
        while (isBehind(table, column, rest, .unique)) : (rest = rest[1..]) {
            try self.writeConstraintName(table, &rest[0]);
            try self.out.writeAll(" UNIQUE");
            const index = table.keyIndexOf(&rest[0]);
            if (index.are_nulls_equal) try self.out.writeAll(" NULLS NOT DISTINCT");
            try self.writeFlags(rest[0].flags);
        }
        if (standsAlone(column.default_expr)) {
            try self.writeExpression(" DEFAULT ", column.default_expr, "");
        } else {
            try self.writeExpression(" DEFAULT (", column.default_expr, ")");
        }
        while (isBehind(table, column, rest, .check)) : (rest = rest[1..]) {
            try self.writeConstraint(table, &rest[0]);
        }
        try self.writeExpression(" GENERATED ALWAYS AS (", column.generated_expr, ") STORED");
        return rest;
    }

    /// `scope` says whether an index of a partitioned table makes those of the partitions too.
    pub fn writeIndexes(
        self: *Dump,
        table: *const TableInfo,
        scope: enum { with_partitions, without_partitions },
    ) !void {
        for (table.indexLists()) |indexes| for (indexes) |index| {
            // PRIMARY KEY and UNIQUE make theirs.
            if (table.isOfConstraint(&index)) continue;
            try self.out.writeAll(if (index.is_unique) "CREATE UNIQUE INDEX " else "CREATE INDEX ");
            try self.writeName(schema_mod.ownName(index.index_name));
            try self.out.writeAll(if (scope == .without_partitions) " ON ONLY " else " ON ");
            try self.writeFullName(table.name);
            if (index.index_type != .btree) {
                try self.out.writeAll(" USING ");
                try writeUpper(self.out, @tagName(index.index_type));
            }
            try self.out.writeAll(" ");
            try self.writeIndexParts(table, &index, null);
            if (index.are_nulls_equal) try self.out.writeAll(" NULLS NOT DISTINCT");
            try self.writeGraphOptions(&index);
            try self.writeExpression(" WHERE ", index.condition, "");
            try self.out.writeAll(";\n");
        };
    }

    fn writeGraphOptions(self: *Dump, index: *const catalog.IndexInfo) !void {
        if (index.entries() != .graph or index.isIdle()) return;
        try graph_entries.writeOptions(self.out, try graph_entries.optionsOf(self.db.pages, index));
    }

    /// `signs` are the operators of an EXCLUDE.
    pub fn writeIndexParts(
        self: *Dump,
        table: *const TableInfo,
        index: *const catalog.IndexInfo,
        signs: ?[]const []const u8,
    ) !void {
        try self.out.writeAll("(");
        for (0..index.columnCount()) |i| {
            if (i > 0) try self.out.writeAll(", ");
            switch (index.partAt(i)) {
                .column => |place| try self.writeName(table.columns[place].name),
                // `a AT TIME ZONE 'UTC'` is a call too, and has no parentheses of its own.
                .expression => |sql| if (standsAlone(sql) or standsAlone(argumentsOf(sql)))
                    try self.writeExpression("", sql, "")
                else
                    try self.writeExpression("(", sql, ")"),
            }
            if (index.classAt(i)) |class| try self.out.print(" {s}", .{class});
            try self.out.print("{f}", .{index.orderAt(i)});
            if (signs) |texts| try self.out.print(" WITH {s}", .{texts[i]});
        }
        try self.out.writeAll(")");
        try self.writeIncluded(index.included_columns);
    }

    fn writeIncluded(self: *Dump, names: []const []const u8) !void {
        if (names.len == 0) return;
        try self.out.writeAll(" INCLUDE ");
        try self.writeNames(names);
    }

    fn writeExclusion(
        self: *Dump,
        table: *const TableInfo,
        constraint: *const Constraint,
        signs: []const []const u8,
    ) !void {
        const index = table.indexOf(constraint) orelse return error.InvalidSchemaData;
        try self.out.writeAll(" EXCLUDE USING ");
        try writeUpper(self.out, @tagName(index.index_type));
        try self.out.writeAll(" ");
        try self.writeIndexParts(table, index, signs);
        try self.writeExpression(" WHERE (", index.condition, ")");
    }

    // ── Comments ──

    fn writeComments(self: *Dump) anyerror!void {
        const comments = try self.entries(.comment);
        if (comments.len == 0) return; // Saves a look at each column.
        for (try self.entries(.table)) |entry| {
            if (self.leavesOut(entry.name)) continue;
            self.object = entry.name;
            const table = try self.db.catalog.getTable(entry.name);
            defer table.deinit(self.db.allocator);
            try self.writeCommentsOf(&table);
        }
        for (try self.entries(.view)) |entry| {
            if (self.leavesOut(entry.name)) continue;
            self.object = entry.name;
            try self.writeComment("VIEW", entry.name, "");
            var arena: ast.AstArena = .init(self.db.allocator);
            defer arena.deinit();
            const columns = try typing.columnsOfView(&arena, self.db.typeSource(), entry.name);
            for (columns) |*column| try self.writeComment("COLUMN", entry.name, column.name);
        }
        for (try self.entries(.sequence)) |entry| {
            try self.writeComment("SEQUENCE", entry.name, "");
        }
        for (comments) |entry| {
            const described = Catalog.Described.ofPlace(entry.name) orelse continue;
            if (temporary.isName(described.name) or temporary.isName(described.owner)) continue;
            self.object = described.name;
            try self.writeDescription(&described);
        }
    }

    fn writeDescription(self: *Dump, described: *const Catalog.Described) !void {
        const own = &self.db.catalog;
        const name = described.name;
        const text = try own.descriptionOf(self.arena.allocator(), described) orelse return;
        try self.out.print("COMMENT ON {s} ", .{switch (described.kind) {
            .function => function: {
                const function = try own.getFunction(name);
                if (function.aggregate != null) break :function "AGGREGATE";
                break :function if (function.is_procedure) "PROCEDURE" else "FUNCTION";
            },
            .type => if (try own.domainExists(name)) "DOMAIN" else "TYPE",
            .constraint, .domain_check => "CONSTRAINT",
            .trigger => "TRIGGER",
            .policy => "POLICY",
            .extension => "EXTENSION",
            .schema => "SCHEMA",
            .cast => "CAST",
        }});
        switch (described.kind) {
            .cast => {
                const found = try own_cast.ofEntry(own, self.arena.allocator(), name);
                try self.writeCastTypes(found orelse return error.InvalidSchemaData);
            },
            .function => {
                const function = try own.getFunction(name);
                if (function.aggregate != null) {
                    try self.writeFullName(name);
                    if (function.parameters.len == 0) try self.out.writeAll("(*)");
                    if (function.parameters.len > 0) try self.writeParameterTypes(function);
                } else try self.writeFunctionName(name);
            },
            .type => try self.writeFullName(name),
            else => try self.writeName(name),
        }
        if (described.owner.len > 0) {
            const is_of_domain = described.kind == .domain_check;
            try self.out.writeAll(if (is_of_domain) " ON DOMAIN " else " ON ");
            try self.writeFullName(described.owner);
        }
        try self.writeCommentText(text);
    }

    fn writeCommentText(self: *Dump, text: []const u8) !void {
        try self.out.writeAll(" IS ");
        try self.writeText(text);
        try self.out.writeAll(";\n");
    }

    fn writeCommentsOf(self: *Dump, table: *const TableInfo) !void {
        const kind = if (table.isView()) "MATERIALIZED VIEW" else "TABLE";
        try self.writeComment(kind, table.name, "");
        for (table.columns) |*column| try self.writeComment("COLUMN", table.name, column.name);
        for (table.indexLists()) |indexes| {
            for (indexes) |*index| try self.writeComment("INDEX", index.index_name, "");
        }
    }

    fn writeComment(
        self: *Dump,
        kind: []const u8,
        name: []const u8,
        column: []const u8,
    ) !void {
        const gpa = self.arena.allocator();
        const text = try self.db.catalog.getComment(gpa, name, column) orelse return;
        try self.out.print("COMMENT ON {s} ", .{kind});
        try self.writeFullName(name);
        if (column.len > 0) {
            try self.out.writeAll(".");
            try self.writeName(column);
        }
        try self.writeCommentText(text);
    }

    // ── Sequences ──

    /// The sequences that no column numbers its rows with.
    fn loneSequences(self: *Dump) ![]const LoneSequence {
        const arena = self.arena.allocator();
        for (try self.entries(.table)) |entry| {
            // The table itself says later what is wrong with it.
            const table = self.db.catalog.getTable(entry.name) catch continue;
            defer table.deinit(self.db.allocator);
            for (table.columns) |*column| {
                const name = column.numbering.sequence;
                if (name.len == 0) continue;
                try self.column_sequences.put(arena, try arena.dupe(u8, name), {});
            }
        }
        var lone: std.ArrayList(LoneSequence) = .empty;
        for (try sequence.list(self.db, arena)) |found| {
            if (self.column_sequences.contains(found.name)) continue;
            if (temporary.isName(found.name)) continue;
            try lone.append(arena, .{ .name = found.name, .sequence = found.sequence });
        }
        return lone.items;
    }

    const LoneSequence = struct { name: []const u8, sequence: Sequence };

    fn writeSequence(self: *Dump, lone: *const LoneSequence) !void {
        self.object = lone.name;
        try self.out.writeAll("CREATE SEQUENCE ");
        try self.writeFullName(lone.name);
        for (try self.optionsOf(&lone.sequence, .bigint)) |option| {
            try self.out.print(" {s}", .{option});
        }
        try self.out.writeAll(";\n");
        const restart = try self.restartOf(lone.name, &lone.sequence) orelse return;
        if (restart == .setval) return self.out.writeAll(restart.setval);
        try self.out.writeAll("ALTER SEQUENCE ");
        try self.writeFullName(lone.name);
        try self.out.print(" RESTART WITH {d};\n", .{restart.with});
    }

    fn writeOwner(self: *Dump, lone: *const LoneSequence) !void {
        const owner = lone.sequence.owner orelse return;
        try self.out.writeAll("ALTER SEQUENCE ");
        try self.writeFullName(lone.name);
        try self.out.writeAll(" OWNED BY ");
        try self.writeFullName(owner.table);
        try self.out.writeAll(".");
        try self.writeName(owner.column);
        try self.out.writeAll(";\n");
    }

    /// What the sequence has beside the type and the increment that it would not have by itself.
    fn optionsOf(
        self: *Dump,
        own: *const Sequence,
        /// The type that it has if nobody says which.
        usual_type: ast.SequenceType,
    ) ![]const []const u8 {
        const gpa = self.arena.allocator();
        const plain = sequence.plain(own.type, own.increment);
        var options: std.ArrayList([]const u8) = .empty;
        if (own.type != usual_type) {
            try options.append(gpa, try std.fmt.allocPrint(gpa, "AS {t}", .{own.type}));
        }
        const start = if (own.increment > 0) own.min else own.max;
        const numbers = [_]struct { []const u8, i64, i64 }{
            .{ "INCREMENT BY", own.increment, 1 },
            .{ "MINVALUE", own.min, plain.min },
            .{ "MAXVALUE", own.max, plain.max },
            .{ "START WITH", own.start, start },
        };
        for (numbers) |number| {
            const text, const value, const usual = number;
            if (value == usual) continue;
            try options.append(gpa, try std.fmt.allocPrint(gpa, "{s} {d}", .{ text, value }));
        }
        if (own.cycles) try options.append(gpa, "CYCLE");
        return options.items;
    }

    fn hasRows(self: *Dump, table: *const TableInfo) !bool {
        var scan: Database.RowScan = undefined;
        try scan.init(self.db, table);
        defer scan.deinit();
        return try scan.next() != null;
    }

    const Restart = union(enum) {
        with: i64,
        /// There is no number left.
        setval: []const u8,
    };

    /// Where the sequence has to go on. Null if it is at its start.
    fn restartOf(self: *Dump, name: []const u8, own: *const Sequence) !?Restart {
        if (own.next()) |next| {
            const is_at_start = !own.is_called and next == own.start;
            return if (is_at_start) null else .{ .with = next };
        }
        const gpa = self.arena.allocator();
        const text = try sequence_text.quoted(gpa, name);
        const literal = try std.mem.replaceOwned(u8, gpa, text, "'", "''");
        const setval = "SELECT setval('{s}', {d});\n";
        return .{ .setval = try std.fmt.allocPrint(gpa, setval, .{ literal, own.last }) };
    }

    fn writeIdentity(self: *Dump, table: *const TableInfo, column: *const ColumnInfo) !void {
        const gpa = self.arena.allocator();
        const found = try sequence.peek(self.db, gpa, table, column);
        try self.out.writeAll(switch (column.numbering.identity.?) {
            .always => " GENERATED ALWAYS AS IDENTITY",
            .by_default => " GENERATED BY DEFAULT AS IDENTITY",
        });
        const usual = try sequence.madeName(gpa, table.name, column.name, 0);
        const has_usual_name = std.mem.eql(u8, usual, found.name);
        const options = try self.optionsOf(&found.sequence, sequence.typeFor(.ofColumn(column)));
        if (has_usual_name and options.len == 0) return;
        try self.out.writeAll(" (");
        if (!has_usual_name) {
            try self.out.writeAll("SEQUENCE NAME ");
            try self.writeFullName(found.name);
        }
        for (options, 0..) |option, i| {
            if (i > 0 or !has_usual_name) try self.out.writeAll(" ");
            try self.out.writeAll(option);
        }
        try self.out.writeAll(")");
    }

    /// The rows advance the sequences of the columns, but not beyond rows that are deleted. The
    /// definition of a SERIAL column has no room for more than the type.
    fn writeSequences(self: *Dump, table: *const TableInfo) !void {
        const gpa = self.arena.allocator();
        for (table.columns) |*column| {
            if (!column.flags.autoincrement) continue;
            const found = try sequence.peek(self.db, gpa, table, column);
            const restart = try self.restartOf(found.name, &found.sequence);
            const with: ?i64 = if (restart) |how| if (how == .with) how.with else null else null;
            const is_serial = column.numbering.identity == null;
            const usual = try sequence.madeName(gpa, table.name, column.name, 0);
            const has_other_name = is_serial and !std.mem.eql(u8, usual, found.name);
            const usual_type = sequence.typeFor(.ofColumn(column));
            const options: []const []const u8 =
                if (is_serial) try self.optionsOf(&found.sequence, usual_type) else &.{};
            // The rows have advanced it.
            const is_moved = is_serial and restart == null and try self.hasRows(table);
            if (with != null or has_other_name or options.len > 0 or is_moved) {
                try self.writeAlterColumn(table, column);
                if (has_other_name) {
                    try self.out.writeAll("SET SEQUENCE NAME ");
                    try self.writeFullName(found.name);
                    try self.out.writeAll(" ");
                }
                for (options) |option| try self.out.print("SET {s} ", .{option});
                try self.out.print("RESTART WITH {d};\n", .{with orelse found.sequence.start});
            }
            if (restart) |how| if (how == .setval) try self.out.writeAll(how.setval);
        }
    }

    fn writeAlterColumn(self: *Dump, table: *const TableInfo, column: *const ColumnInfo) !void {
        try self.out.writeAll("ALTER TABLE ");
        try self.writeFullName(table.name);
        try self.out.writeAll(" ALTER COLUMN ");
        try self.writeName(column.name);
        try self.out.writeAll(" ");
    }

    // ── Rows ──

    fn writeRows(self: *Dump, table: *const TableInfo) !void {
        var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
        defer arena.deinit();
        var scan: Database.RowScan = undefined;
        try scan.init(self.db, table);
        defer scan.deinit();
        while (try scan.next()) |row| {
            _ = arena.reset(.retain_capacity);
            try self.writeRow(arena.allocator(), table, row.values);
        }
    }

    fn writeRow(self: *Dump, gpa: Allocator, table: *const TableInfo, values: []const Value) !void {
        assert(values.len == table.columns.len);
        var names: std.ArrayList([]const u8) = .empty;
        for (table.columns) |*column| {
            if (!column.flags.is_generated) try names.append(gpa, column.name);
        }
        try self.out.writeAll("INSERT INTO ");
        try self.writeFullName(table.name);
        if (names.items.len == 0) return self.out.writeAll(" DEFAULT VALUES;\n");
        if (names.items.len < values.len) {
            try self.out.writeAll(" ");
            try self.writeNames(names.items);
        }
        for (table.columns) |*column| if (column.numbering.identity == .always) {
            try self.out.writeAll(" OVERRIDING SYSTEM VALUE");
            break;
        };
        try self.out.writeAll(" VALUES (");
        var is_first = true;
        for (table.columns, values) |*column, value| {
            if (column.flags.is_generated) continue;
            if (!is_first) try self.out.writeAll(", ");
            is_first = false;
            errdefer self.object = std.fmt.allocPrint(
                self.arena.allocator(),
                "{s}.{s}",
                .{ table.name, column.name },
            ) catch table.name;
            try self.writeColumnValue(gpa, column, value);
        }
        try self.out.writeAll(");\n");
    }

    /// Write a value that takes its type from the column.
    fn writeColumnValue(
        self: *Dump,
        gpa: Allocator,
        column: *const ColumnInfo,
        value: Value,
    ) !void {
        const has_type = column.column_type != .untyped and
            (column.column_type != .array or column.modifier.element != .untyped);
        if (!has_type) return self.writeValue(gpa, value);

        // A file of an earlier version can hold values that the column does not take.
        if (!cast.isOfType(value, column.column_type)) return error.TypeMismatch;
        if (value == .null_value) return self.out.writeAll("NULL");
        const text = try cast.format(gpa, value);
        if (column.flags.has_modifier) {
            const kept = try cast.cast(gpa, value, .ofColumn(column), .assignment);
            const kept_text = try cast.format(gpa, kept);
            if (!std.mem.eql(u8, text, kept_text)) return error.ValueOutOfRange;
        }
        switch (value) {
            .integer, .boolean, .blob => try self.writeValue(gpa, value),
            else => try self.writeText(text),
        }
    }

    /// Write a value with its type.
    fn writeValue(self: *Dump, gpa: Allocator, value: Value) anyerror!void {
        switch (value) {
            .null_value => try self.out.writeAll("NULL"),
            .boolean => |boolean| try self.out.writeAll(if (boolean) "TRUE" else "FALSE"),
            .text => |text| try self.writeText(text),
            .blob => |bytes| try self.out.print("X'{X}'", .{bytes}),
            .integer => |integer| {
                // Without its sign, the lowest number is too big for an integer.
                if (integer == std.math.minInt(i64)) return self.writeCast(gpa, value);
                try self.out.print("{d}", .{integer});
            },
            .array => |elements| {
                if (elements.len == 0) return self.out.writeAll("CAST('{}' AS ARRAY)");
                try self.out.writeAll("ARRAY[");
                for (elements, 0..) |element, i| {
                    if (i > 0) try self.out.writeAll(", ");
                    try self.writeValue(gpa, element);
                }
                try self.out.writeAll("]");
            },
            else => try self.writeCast(gpa, value),
        }
    }

    fn writeCast(self: *Dump, gpa: Allocator, value: Value) !void {
        try self.out.writeAll("CAST(");
        try self.writeText(try cast.format(gpa, value));
        try self.out.writeAll(" AS ");
        try writeType(self.out, .{ .column_type = cast.typeOf(value) });
        try self.out.writeAll(")");
    }

    // ── Other objects ──

    fn writeEnumType(self: *Dump, name: []const u8) !void {
        self.object = name;
        const enumeration = try self.db.catalog.getEnumType(name);
        try self.out.writeAll("\nCREATE TYPE ");
        try self.writeFullName(name);
        try self.out.writeAll(" AS ENUM (");
        for (enumeration.labels, 0..) |label, i| {
            if (i > 0) try self.out.writeAll(", ");
            try self.writeText(label.text);
        }
        try self.out.writeAll(");\n");
    }

    /// The domains and the composite types, each after what it is made of.
    fn writeTypes(self: *Dump) !void {
        var done: std.StringHashMapUnmanaged(void) = .empty;
        for (try self.domains()) |domain| try self.writeWithParts(&done, domain.target());
        for (try self.entries(.composite)) |entry| {
            self.object = entry.name;
            const composite = try self.db.catalog.findComposite(entry.name) orelse continue;
            try self.writeWithParts(&done, composite.target());
        }
    }

    fn writeWithParts(
        self: *Dump,
        done: *std.StringHashMapUnmanaged(void),
        target: cast.Target,
    ) anyerror!void {
        const modifier = &target.modifier;
        if (modifier.domain == null and modifier.composite == null) return;
        const known = try done.getOrPut(self.arena.allocator(), modifier.typeName());
        if (known.found_existing) return;
        if (modifier.domain) |domain| {
            try self.writeWithParts(done, domain.base);
            return self.writeDomain(domain);
        }
        const composite = modifier.composite.?;
        for (composite.fields) |*field| try self.writeWithParts(done, field.type);
        try self.writeComposite(composite);
    }

    fn writeComposite(self: *Dump, composite: *const Composite) !void {
        self.object = composite.name;
        try self.out.writeAll("\nCREATE TYPE ");
        try self.writeFullName(composite.name);
        try self.out.writeAll(" AS (");
        for (composite.fields, 0..) |*field, i| {
            if (i > 0) try self.out.writeAll(", ");
            try self.writeName(field.name);
            try self.out.writeAll(" ");
            try writeType(self.out, field.type);
        }
        try self.out.writeAll(");\n");
        for (composite.fields) |*field| {
            try self.writeComment("COLUMN", composite.name, field.name);
        }
    }

    /// The domains, each after the one that it is made of.
    fn domains(self: *Dump) ![]const *const Domain {
        const gpa = self.arena.allocator();
        var found: std.ArrayList(*const Domain) = .empty;
        for (try self.entries(.domain)) |entry| {
            self.object = entry.name;
            const domain = try self.db.catalog.findDomain(entry.name) orelse continue;
            try addDomain(gpa, &found, domain);
        }
        return found.items;
    }

    fn addDomain(
        gpa: Allocator,
        found: *std.ArrayList(*const Domain),
        domain: *const Domain,
    ) Allocator.Error!void {
        for (found.items) |other| if (other == domain) return;
        if (domain.parent()) |parent| try addDomain(gpa, found, parent);
        try found.append(gpa, domain);
    }

    fn writeDomain(self: *Dump, domain: *const Domain) !void {
        self.object = domain.name;
        try self.out.writeAll("\nCREATE DOMAIN ");
        try self.writeFullName(domain.name);
        try self.out.writeAll(" AS ");
        try writeType(self.out, domain.base);
        if (!try self.comesLater(domain.default_sql, .default)) {
            try self.writeExpression(" DEFAULT ", domain.default_sql, "");
        }
        if (domain.is_not_null) try self.out.writeAll(" NOT NULL");
        for (domain.checks) |*check| {
            if (check.is_not_valid or try self.comesLater(check.sql, .check)) continue;
            try self.out.writeAll(" ");
            try self.writeDomainCheck(check);
        }
        try self.out.writeAll(";\n");
    }

    fn writeDomainCheck(self: *Dump, check: *const domain_mod.Check) !void {
        try self.out.writeAll("CONSTRAINT ");
        try self.writeName(check.name);
        try self.writeExpression(" CHECK (", check.sql, ")");
    }

    /// Whether a part of a domain needs something that the dump has only after the domains.
    fn comesLater(self: *Dump, sql: []const u8, part: enum { default, check }) !bool {
        if (sql.len == 0) return false;
        const gpa = self.arena.allocator();
        var tree: ast.AstArena = .init(gpa); // Goes with the arena.
        const parsed = try stored_text.parse(&self.db.catalog, &tree, &.{
            .sql = sql,
            .is_expression = true,
            .owner = .{ .domain_default = "" },
        }) orelse return error.InvalidSchemaData;
        for (parsed.parts.types.items) |own| {
            if (try self.db.catalog.domainExists(own.text)) return true;
        }
        const calls: Calls = .{ .catalog = &self.db.catalog, .counts_all = part == .default };
        return rewrite.any(calls, *const ast.Expr, parsed.root.expr);
    }

    /// Whether an expression calls a function: any at all, because `nextval` needs a sequence, or
    /// only one that CREATE FUNCTION has made.
    const Calls = struct {
        catalog: *Catalog,
        counts_all: bool,

        pub const enters_queries = false;

        pub fn holds(self: Calls, expr: *const ast.Expr) ?bool {
            if (expr.* != .function_call) return null;
            if (self.counts_all) return true;
            const is_own = self.catalog.callsFunction(expr.function_call.name) catch true;
            return if (is_own) true else null;
        }
    };

    fn writeLaterParts(self: *Dump, domain: *const Domain) !void {
        self.object = domain.name;
        if (try self.comesLater(domain.default_sql, .default)) {
            try self.writeAlterDomain(domain);
            try self.writeExpression("SET DEFAULT ", domain.default_sql, ";\n");
        }
        for (domain.checks) |*check| {
            if (check.is_not_valid or !try self.comesLater(check.sql, .check)) continue;
            try self.writeAlterDomain(domain);
            try self.out.writeAll("ADD ");
            try self.writeDomainCheck(check);
            try self.out.writeAll(";\n");
        }
    }

    /// Only after all rows, because these can break them.
    fn writeNotValidChecks(self: *Dump, domain: *const Domain) !void {
        self.object = domain.name;
        for (domain.checks) |*check| {
            if (!check.is_not_valid) continue;
            try self.writeAlterDomain(domain);
            try self.out.writeAll("ADD ");
            try self.writeDomainCheck(check);
            try self.out.writeAll(" NOT VALID;\n");
        }
    }

    fn writeAlterDomain(self: *Dump, domain: *const Domain) !void {
        try self.out.writeAll("\nALTER DOMAIN ");
        try self.writeFullName(domain.name);
        try self.out.writeAll(" ");
    }

    fn writeFunction(self: *Dump, name: []const u8) !void {
        try self.out.writeAll("\n");
        try self.writeFunctionStatement(name);
        try self.out.writeAll(";\n");
        for (try own_cast.all(&self.db.catalog, self.arena.allocator())) |own| {
            if (own.method != .function or !std.mem.eql(u8, own.function, name)) continue;
            try self.writeOwnCast(own);
        }
    }

    /// The casts without a function: those of types that are there from the start, or those of the
    /// rows of tables and views.
    fn writeCastsOfTexts(self: *Dump, which: enum { of_types, of_rows }) !void {
        for (try own_cast.all(&self.db.catalog, self.arena.allocator())) |own| {
            if (own.method == .function) continue;
            const has_rows = for ([_]cast.Target{ own.source, own.target }) |target| {
                const type_name = target.modifier.typeName();
                const kind = try relation.kindOf(self.db, type_name) orelse continue;
                if (kind != .@"composite type") break true;
            } else false;
            if (has_rows == (which == .of_rows)) try self.writeOwnCast(own);
        }
    }

    fn writeOwnCast(self: *Dump, own: *const own_cast.Cast) !void {
        try self.out.writeAll("\nCREATE CAST ");
        try self.writeCastTypes(own);
        switch (own.method) {
            .binary => try self.out.writeAll(" WITHOUT FUNCTION"),
            .text => try self.out.writeAll(" WITH INOUT"),
            .function => {
                try self.out.writeAll(" WITH FUNCTION ");
                try self.writeFunctionName(own.function);
            },
        }
        try self.out.writeAll(switch (own.context) {
            .explicit => ";\n",
            .assignment => " AS ASSIGNMENT;\n",
            .implicit => " AS IMPLICIT;\n",
        });
    }

    fn writeCastTypes(self: *Dump, own: *const own_cast.Cast) !void {
        try self.out.writeAll("(");
        try writeType(self.out, own.source);
        try self.out.writeAll(" AS ");
        try writeType(self.out, own.target);
        try self.out.writeAll(")");
    }

    const Needed = enum { table, view };

    /// The kind of what has the rows that a function takes or gives. It has to be there first.
    fn neededBy(self: *Dump, name: []const u8) !?Needed {
        self.object = name;
        const function = try self.db.catalog.getFunction(name);
        var needs_table = false;
        if (function.aggregate) |*own| for ([_][]const u8{ own.step, own.final }) |other| {
            if (!try self.db.catalog.hasEntry(.function, other)) continue;
            // The state is among what it takes. SAFETY: no aggregate calls another.
            const needed = try @as(anyerror!?Needed, self.neededBy(other)) orelse continue;
            if (needed == .view) return .view;
            needs_table = true;
        };
        for (function.declared) |*parameter| {
            const row = parameter.type.modifier.composite orelse continue;
            if (!row.is_of_table) continue;
            if (try self.isView(row.name)) return .view;
            needs_table = true;
        }
        const table = switch (function.result.kind) {
            .row => |own| own,
            .value => |own| if (own.modifier.composite) |row| row.name else "",
            .record, .nothing, .trigger => "",
        };
        const is_type = table.len == 0 or try self.db.catalog.hasEntry(.composite, table);
        if (is_type) return if (needs_table) .table else null;
        return if (try self.isView(table)) .view else .table;
    }

    fn isView(self: *Dump, name: []const u8) !bool {
        return try self.db.catalog.hasEntry(.materialized_view, name) or
            try self.db.catalog.viewExists(name);
    }

    /// ` SET name TO value` for a text of `stored_setting.zig`.
    pub fn writeSetting(self: *Dump, text: []const u8) !void {
        const setting = stored_setting.split(text);
        try self.out.writeAll(" SET ");
        try stored_setting.writeName(self.out, setting.name);
        try self.out.writeAll(" TO ");
        // The names of a path have their quotes. An empty one is no name in a statement.
        const is_path = std.mem.eql(u8, setting.name, "search_path") and setting.value.len > 0;
        if (is_path) return self.out.writeAll(setting.value);
        try self.writeText(setting.value);
    }

    pub fn writeFunctionStatement(self: *Dump, name: []const u8) !void {
        self.object = name;
        const function = try self.db.catalog.getFunction(name);
        if (function.aggregate) |*aggregate| return self.writeAggregate(function, aggregate);
        const word = if (function.is_procedure) "PROCEDURE" else "FUNCTION";
        try self.out.print("CREATE {s} ", .{word});
        try self.writeFullName(name);
        var count = function.declared.len;
        while (count > 0 and function.declared[count - 1].mode == .table) count -= 1;
        try self.writeParameters("(", function.declared[0..count]);
        if (!function.is_procedure) try self.writeReturns(function, function.declared[count..]);
        try self.out.writeAll(" LANGUAGE ");
        try self.writeName(function.language_name);
        if (!function.is_procedure) try self.out.writeAll(switch (function.volatility) {
            .immutable => " IMMUTABLE",
            .stable => " STABLE",
            .vol => " VOLATILE",
        });
        if (function.is_strict) try self.out.writeAll(" STRICT");
        if (function.is_definer) try self.out.writeAll(" SECURITY DEFINER");
        for (function.settings) |setting| try self.writeSetting(setting);
        try self.out.writeAll(" AS ");
        // The names in the text of another language are not those of a statement.
        const is_sql = function.language == .sql;
        try self.writeText(if (is_sql) try self.withQuotes(function.body) else function.body);
    }

    fn writeAggregate(
        self: *Dump,
        function: *const StoredFunction,
        aggregate: *const StoredFunction.Aggregate,
    ) !void {
        try self.out.writeAll("CREATE AGGREGATE ");
        try self.writeFullName(function.name);
        if (function.declared.len == 0) {
            try self.out.writeAll("(*)");
        } else try self.writeParameters("(", function.declared);
        try self.out.writeAll(" (SFUNC = ");
        try self.writeFunctionAlone(aggregate.step);
        try self.out.writeAll(", STYPE = ");
        try writeType(self.out, aggregate.state);
        if (aggregate.final.len > 0) {
            try self.out.writeAll(", FINALFUNC = ");
            try self.writeFunctionAlone(aggregate.final);
        }
        if (aggregate.has_extra) try self.out.writeAll(", FINALFUNC_EXTRA");
        if (aggregate.final_changes != .none) {
            try self.out.print(", FINALFUNC_MODIFY = {s}", .{aggregate.final_changes.word()});
        }
        if (aggregate.initial) |text| {
            try self.out.writeAll(", INITCOND = ");
            try self.writeText(text);
        }
        for (aggregate.others) |*option| {
            try self.out.writeAll(", ");
            try writeUpper(self.out, option.name);
            if (option.value.len > 0) try self.out.print(" = {s}", .{option.value});
        }
        try self.out.writeAll(")");
    }

    /// The name of a function that an aggregate calls. Its types say which one it is.
    fn writeFunctionAlone(self: *Dump, full: []const u8) !void {
        if (own_function.isBuiltin(full)) return self.out.writeAll(full);
        return self.writeFullName(full);
    }

    fn writeReturns(
        self: *Dump,
        function: *const StoredFunction,
        columns: []const stored_function.Parameter,
    ) !void {
        try self.out.writeAll(" RETURNS ");
        if (columns.len > 0) return self.writeParameters("TABLE (", columns);
        if (function.result.is_set) try self.out.writeAll("SETOF ");
        switch (function.result.kind) {
            .value => |target| try writeType(self.out, target),
            .row => |table| try self.writeFullName(table),
            .record, .trigger => |_, tag| try self.out.writeAll(@tagName(tag)),
            .nothing => try self.out.writeAll("void"),
        }
    }

    fn writeParameters(
        self: *Dump,
        start: []const u8,
        parameters: []const stored_function.Parameter,
    ) !void {
        try self.out.writeAll(start);
        for (parameters, 0..) |*parameter, i| {
            if (i > 0) try self.out.writeAll(", ");
            try self.out.writeAll(switch (parameter.mode) {
                .in, .table => "",
                .out => "OUT ",
                .inout => "INOUT ",
                .variadic => "VARIADIC ",
            });
            if (parameter.name.len > 0) {
                try self.writeName(parameter.name);
                try self.out.writeAll(" ");
            }
            try writeType(self.out, parameter.type);
            try self.writeExpression(" DEFAULT ", parameter.default_sql, "");
        }
        try self.out.writeAll(")");
    }

    fn isReadable(self: *Dump, name: []const u8) !bool {
        var arena: ast.AstArena = .init(self.db.allocator);
        defer arena.deinit();
        const query = try self.db.catalog.viewQuery(&arena, name) orelse return false;
        self.db.checkStatement(.{ .select = query.* }) catch |err|
            return if (err == error.OutOfMemory) err else false;
        return true;
    }

    /// CREATE VIEW would refuse it, so it becomes a comment.
    fn writeBrokenView(self: *Dump, view: *const relation.View) !void {
        self.object = view.name;
        const gpa = self.arena.allocator();
        try self.broken_views.put(gpa, view.name, {});
        const kind = if (view.kind == .view) "view" else "materialized view";
        try self.out.print("\n-- Left out the {s} {f}, which cannot be read any more:\n", .{
            kind,
            schema_mod.shown(view.name),
        });
        const sql = try view_text.textOf(&self.db.catalog, gpa, view);
        var lines = std.mem.splitScalar(u8, sql, '\n');
        while (lines.next()) |line| try self.out.print("-- {s}\n", .{line});
    }

    fn writeView(self: *Dump, name: []const u8) !void {
        self.object = name;
        const info = try self.db.catalog.getView(name);
        defer info.deinit();
        try self.out.writeAll("\nCREATE VIEW ");
        try self.writeFullName(name);
        if (info.column_names.len > 0) {
            try self.out.writeAll(" ");
            try self.writeNames(info.column_names);
        }
        try self.writeViewOptions(info.options);
        try self.out.writeAll(" AS ");
        const query = try self.withQuotes(view_text.queryOf(info.sql, info.options));
        try self.out.writeAll(query);
        // The query can end with a comment.
        if (std.mem.find(u8, query, "--") != null) try self.out.writeAll("\n");
        try self.out.writeAll(switch (info.options.check) {
            .none => ";\n",
            .local => " WITH LOCAL CHECK OPTION;\n",
            .cascaded => " WITH CASCADED CHECK OPTION;\n",
        });
        for (try self.db.catalog.viewDefaults(self.arena.allocator(), name)) |default| {
            try self.out.writeAll("ALTER VIEW ");
            try self.writeFullName(name);
            try self.out.writeAll(" ALTER COLUMN ");
            try self.writeName(default.name);
            try self.writeExpression(" SET DEFAULT ", default.value, ";\n");
        }
    }

    fn writeViewOptions(self: *Dump, options: ast.ViewOptions) !void {
        var start: []const u8 = " WITH (";
        inline for (.{ "security_barrier", "security_invoker" }) |name| {
            const choice = @field(options, name);
            if (choice != .usual) {
                try self.out.print("{s}{s} = {}", .{ start, name, choice == .on });
                start = ", ";
            }
        }
        if (start.len == 2) try self.out.writeAll(")");
    }

    /// Without its rows: `writeRefresh` is for these.
    fn writeMaterializedView(self: *Dump, name: []const u8) !void {
        self.object = name;
        const gpa = self.arena.allocator();
        const table = try self.db.catalog.getTable(name);
        defer table.deinit(self.db.allocator);
        const query = try self.db.catalog.getEntry(gpa, .materialized_view, name);
        const names = try gpa.alloc([]const u8, table.columns.len);
        for (names, table.columns) |*column_name, *column| column_name.* = column.name;
        try self.out.writeAll("\nCREATE MATERIALIZED VIEW ");
        try self.writeFullName(name);
        try self.out.writeAll(" ");
        try self.writeNames(names);
        try self.out.writeAll(" AS ");
        try self.out.writeAll(try self.withQuotes(query orelse return error.InvalidSchemaData));
        // The query can end with a comment.
        try self.out.writeAll("\nWITH NO DATA;\n");
        try self.writeIndexes(&table, .with_partitions);
    }

    fn writeRefresh(self: *Dump, name: []const u8) !void {
        self.object = name;
        const table = try self.db.catalog.getTable(name);
        defer table.deinit(self.db.allocator);
        if (!table.is_filled.?) return;
        try self.out.writeAll("REFRESH MATERIALIZED VIEW ");
        try self.writeFullName(name);
        try self.out.writeAll(";\n");
    }

    fn writePolicies(self: *Dump, table: []const u8) !void {
        self.object = table;
        const arena = self.arena.allocator();
        for (try self.db.catalog.policiesOf(arena, table)) |*info| {
            try self.out.writeAll("\nCREATE POLICY ");
            try self.writeName(info.policy_name);
            try self.out.writeAll(" ON ");
            try self.writeFullName(table);
            try self.out.writeAll(" AS ");
            try writeUpper(self.out, @tagName(info.policy_type));
            try self.out.writeAll(" FOR ");
            try writeUpper(self.out, @tagName(info.command));
            for (info.roles, 0..) |name, i| {
                try self.out.writeAll(if (i == 0) " TO " else ", ");
                try self.writeName(name);
            }
            try self.writeExpression(" USING (", info.using_expr orelse "", ")");
            try self.writeExpression(" WITH CHECK (", info.with_check_expr orelse "", ")");
            try self.out.writeAll(";\n");
        }
    }

    fn writeRowSecurity(self: *Dump, table: []const u8) !void {
        if (!try self.db.catalog.isRLSEnabled(table)) return;
        try self.out.writeAll("ALTER TABLE ");
        try self.writeFullName(table);
        try self.out.writeAll(" ENABLE ROW LEVEL SECURITY;\n");
    }

    /// Triggers come last, so that they do not run for the rows of the dump.
    fn writeTriggers(self: *Dump) !void {
        for (try self.db.catalog.listTriggers(self.arena.allocator())) |trigger| {
            if (temporary.isName(trigger.table)) continue;
            self.object = trigger.name;
            try self.out.writeAll("\n");
            const has_target = try self.db.catalog.tableExists(trigger.table) or
                try self.db.catalog.viewExists(trigger.table);
            if (!has_target or self.leavesOut(trigger.table)) {
                // DROP TABLE of an earlier version kept them.
                try self.out.writeAll("-- Left out a trigger of a table that is not there.\n");
                continue;
            }
            try self.writeTriggerStatement(trigger, null);
            try self.out.writeAll(";\n");
            if (!trigger.is_enabled) try self.writeDisabled(trigger.table, trigger.name);
        }
    }

    pub fn writeDisabled(self: *Dump, table: []const u8, trigger: []const u8) !void {
        try self.out.writeAll("ALTER TABLE ");
        try self.writeFullName(table);
        try self.out.writeAll(" DISABLE TRIGGER ");
        try self.writeName(trigger);
        try self.out.writeAll(";\n");
    }

    /// How somebody with another `search_path` names what a trigger names.
    pub const TriggerNames = struct {
        table: []const u8,
        function: []const u8,
        /// The table behind FROM.
        from: []const u8,
    };

    /// All of it, as PostgreSQL shows it.
    fn writeTriggerConstraint(
        self: *Dump,
        constraint: *const ast.TriggerConstraint,
        from: []const u8,
        is_written: bool,
    ) !void {
        if (from.len > 0) {
            try self.out.writeAll(" FROM ");
            if (is_written) try self.out.writeAll(from) else try self.writeFullName(from);
        }
        const flags = constraint.flags;
        try self.out.writeAll(if (flags.is_deferrable) " DEFERRABLE" else " NOT DEFERRABLE");
        try self.out.writeAll(" INITIALLY ");
        try self.out.writeAll(if (flags.is_deferred) "DEFERRED" else "IMMEDIATE");
    }

    pub fn writeTriggerStatement(
        self: *Dump,
        trigger: *const StoredTrigger,
        shown: ?TriggerNames,
    ) !void {
        try self.out.writeAll(if (trigger.constraint == null)
            "CREATE TRIGGER "
        else
            "CREATE CONSTRAINT TRIGGER ");
        try self.writeName(trigger.name);
        try self.out.writeAll(switch (trigger.timing) {
            .before => " BEFORE",
            .after => " AFTER",
            .instead_of => " INSTEAD OF",
        });
        // The order of PostgreSQL.
        var separator: []const u8 = " ";
        for ([_]ast.TriggerEvent{ .insert, .delete, .update, .truncate }) |event| {
            if (!trigger.events.contains(event)) continue;
            try self.out.writeAll(separator);
            separator = " OR ";
            try writeUpper(self.out, @tagName(event));
            if (event == .update) for (trigger.update_columns, 0..) |column, i| {
                try self.out.writeAll(if (i == 0) " OF " else ", ");
                try self.writeName(column);
            };
        }
        try self.out.writeAll(" ON ");
        if (shown) |names|
            try self.out.writeAll(names.table)
        else
            try self.writeFullName(trigger.table);
        if (trigger.constraint) |*constraint| {
            const from = if (shown) |names| names.from else constraint.from;
            try self.writeTriggerConstraint(constraint, from, shown != null);
        }
        if (!trigger.transition.isEmpty()) try self.out.writeAll(" REFERENCING");
        for ([_][]const u8{ " OLD TABLE AS ", " NEW TABLE AS " }, [_][]const u8{
            trigger.transition.old,
            trigger.transition.new,
        }) |words, name| if (name.len > 0) {
            try self.out.writeAll(words);
            try self.writeName(name);
        };
        try self.out.writeAll(" FOR EACH ");
        try writeUpper(self.out, @tagName(trigger.level));
        try self.writeExpression(" WHEN (", trigger.when_sql, ")");
        switch (trigger.action) {
            .statements => |sql| {
                try self.out.writeAll(" AS ");
                try self.writeText(try self.withQuotes(sql));
            },
            .function => |*call| {
                try self.out.writeAll(" EXECUTE FUNCTION ");
                if (shown) |names|
                    try self.out.writeAll(names.function)
                else
                    try self.writeFullName(call.name);
                try self.out.writeAll("(");
                for (call.arguments, 0..) |argument, i| {
                    if (i > 0) try self.out.writeAll(", ");
                    try self.writeText(argument);
                }
                try self.out.writeAll(")");
            },
        }
    }

    // ── Parts of statements ──

    /// Write the source of an expression, or nothing if there is none.
    pub fn writeExpression(
        self: *Dump,
        before: []const u8,
        sql: []const u8,
        after: []const u8,
    ) !void {
        if (sql.len == 0) return;
        try self.out.writeAll(before);
        try self.out.writeAll(try self.withQuotes(sql));
        // The source can end with a comment.
        if (std.mem.findLast(u8, sql, "--")) |comment| {
            if (std.mem.findScalar(u8, sql[comment..], '\n') == null) try self.out.writeAll("\n");
        }
        try self.out.writeAll(after);
    }

    /// A text of the catalog for a new database, which reads names without quotes in small letters.
    /// This one can be of Silica 2.0, see `FileInfo.folds_names`.
    fn withQuotes(self: *Dump, sql: []const u8) ![]const u8 {
        if (try self.db.catalog.foldsNames()) return sql;
        const arena = self.arena.allocator();
        var text: std.ArrayList(u8) = .empty;
        var tokens: tokenizer.Tokenizer = .init(sql);
        var written: usize = 0;
        while (true) {
            const token = tokens.next();
            if (token.type == .eof) break;
            const name = token.lexeme(sql);
            if (token.type != .identifier or !tokenizer.hasCapital(name)) continue;
            if (!try self.db.catalog.hasName(name)) continue;
            try text.print(arena, "{s}\"{s}\"", .{ sql[written..token.start], name });
            written = token.start + token.len;
        }
        try text.appendSlice(arena, sql[written..]);
        return text.items;
    }

    fn writeNames(self: *Dump, names: []const []const u8) !void {
        assert(names.len > 0);
        try self.out.writeAll("(");
        for (names, 0..) |name, i| {
            if (i > 0) try self.out.writeAll(", ");
            try self.writeName(name);
        }
        try self.out.writeAll(")");
    }

    /// Every database has `public` from the start.
    fn writeSchemaOf(self: *Dump, entry: []const u8) !void {
        const is_public = std.mem.eql(u8, entry, schema_mod.public);
        try self.out.writeAll(if (is_public) "DROP SCHEMA " else "CREATE SCHEMA ");
        try self.writeName(entry);
        try self.out.writeAll(";\n");
    }

    pub fn writeName(self: *Dump, name: []const u8) !void {
        return tokenizer.writeName(self.out, name);
    }

    /// The name of something that is in a schema.
    pub fn writeFullName(self: *Dump, full: []const u8) !void {
        const place = try schema_mod.placeOf(&self.db.catalog, full);
        return self.out.print("{f}", .{schema_mod.Shown{ .name = place }});
    }

    /// With the types of the parameters if others have the same name.
    pub fn writeFunctionName(self: *Dump, full: []const u8) !void {
        try self.writeFullName(full);
        const own = &self.db.catalog;
        const others = try own.overloadsOf(self.arena.allocator(), overload.nameOf(full));
        if (others.len > 0) return self.writeParameterTypes(try own.getFunction(full));
    }

    fn writeParameterTypes(self: *Dump, function: *const StoredFunction) !void {
        try self.out.writeAll("(");
        for (function.arguments(), 0..) |*parameter, i| {
            if (i > 0) try self.out.writeAll(", ");
            try writeType(self.out, parameter.type);
        }
        try self.out.writeAll(")");
    }

    pub fn writeText(self: *Dump, text: []const u8) !void {
        return writeLiteral(self.out, text);
    }
};

/// A type as SQL has it.
pub fn typeText(gpa: Allocator, column_type: cast.Target) Allocator.Error![]const u8 {
    var out: Writer.Allocating = .init(gpa);
    writeType(&out.writer, column_type) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

fn writeType(out: *Writer, target: cast.Target) Writer.Error!void {
    const modifier = target.modifier;
    if (modifier.domain) |domain| return schema_mod.shown(domain.name).format(out);
    switch (target.column_type) {
        .array => {
            if (modifier.element == .untyped) return out.writeAll("ARRAY");
            assert(modifier.element != .array);
            try writeType(out, .{ .column_type = modifier.element, .modifier = modifier });
            try out.writeAll("[]");
        },
        .text => {
            try out.writeAll(switch (modifier.precision) {
                0 => "TEXT",
                TypeModifier.varchar => "VARCHAR",
                // CHAR without a length is CHAR(1).
                TypeModifier.character => if (modifier.length > 0) "CHAR" else "BPCHAR",
                TypeModifier.name => "NAME",
                TypeModifier.code => "\"char\"",
                TypeModifier.place => "TID",
                TypeModifier.cursor => "REFCURSOR",
                else => unreachable,
            });
            if (modifier.length > 0) try out.print("({d})", .{modifier.length});
        },
        .real => {
            const is_real = modifier.precision == TypeModifier.real;
            try out.writeAll(if (is_real) "REAL" else "DOUBLE PRECISION");
        },
        .numeric => {
            try out.writeAll("NUMERIC");
            if (modifier.precision == 0) return;
            try out.print("({d}, {d})", .{ modifier.precision, modifier.scale });
        },
        .time, .timestamp, .timestamptz, .interval => |found| {
            try writeUpper(out, @tagName(found));
            if (found == .interval) if (modifier.range()) |range| try range.write(out);
            if (modifier.hasDigits()) try out.print("({d})", .{modifier.scale});
        },
        .@"enum" => try schema_mod.shown(modifier.enumeration.?.name).format(out),
        .record => if (modifier.composite) |composite|
            try schema_mod.shown(composite.name).format(out)
        else
            try out.writeAll("RECORD"),
        .integer => if (target.objectType()) |object| {
            try writeUpper(out, @tagName(object));
        } else {
            try out.writeAll(integerName(modifier.precision));
        },
        .range => try writeUpper(out, target.rangeKind().?.name()),
        .multirange => try writeUpper(out, target.rangeKind().?.multirangeName()),
        .extended => {
            const kind = target.extendedKind().?;
            if (kind == .varbit) {
                try out.writeAll("BIT VARYING");
            } else if (kind == .bit and modifier.length == 0) {
                try out.writeAll("\"bit\""); // One without a limit. `BIT` has the length 1.
            } else {
                try writeUpper(out, kind.name());
            }
            if (modifier.length > 0) try out.print("({d})", .{modifier.length});
        },
        // Of a function, or a NULL without a type.
        .untyped => {
            const kind = polymorphic.Kind.of(target);
            try out.writeAll(if (kind) |found| found.name() else "UNKNOWN");
        },
        else => |found| try writeUpper(out, @tagName(found)),
    }
}

/// The name of the type for whole numbers with so many bytes, where 0 stands for the most.
pub fn integerName(bytes: u16) []const u8 {
    return switch (bytes) {
        0 => "BIGINT",
        2 => "SMALLINT",
        4 => "INTEGER",
        else => unreachable,
    };
}

/// A text as a statement has it, in quotes.
pub fn quotedText(gpa: Allocator, text: []const u8) Allocator.Error![]const u8 {
    var out: Writer.Allocating = .init(gpa);
    writeLiteral(&out.writer, text) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

fn writeLiteral(out: *Writer, text: []const u8) Writer.Error!void {
    try out.writeAll("'");
    var parts = std.mem.splitScalar(u8, text, '\'');
    try out.writeAll(parts.first());
    while (parts.next()) |part| {
        try out.writeAll("''");
        try out.writeAll(part);
    }
    try out.writeAll("'");
}

fn writeUpper(out: *Writer, text: []const u8) Writer.Error!void {
    for (text) |byte| try out.writeByte(std.ascii.toUpper(byte));
}

/// Whether an expression is one token or stands in parentheses.
fn standsAlone(sql: []const u8) bool {
    var tokens: tokenizer.Tokenizer = .init(sql);
    var depth: u32 = 0;
    var count: u32 = 0;
    while (true) : (count += 1) {
        const token = tokens.next();
        if (token.type == .eof) return count > 0;
        if (count > 0 and depth == 0) return false;
        switch (token.type) {
            .left_paren => depth += 1,
            .right_paren => depth -|= 1,
            else => {},
        }
    }
}

/// What stands behind the name of a function in the text of a call. Empty if it does not begin
/// with a name.
fn argumentsOf(sql: []const u8) []const u8 {
    var tokens: tokenizer.Tokenizer = .init(sql);
    while (true) {
        _ = tokens.next(); // The name, or the schema.
        const next = tokens.next();
        switch (next.type) {
            .dot => {},
            .left_paren => return sql[next.start..],
            else => return "",
        }
    }
}

// ── Tests ──

const testing = std.testing;

fn openTest() !Database {
    return Database.open(testing.io, testing.allocator, ":memory:", .{});
}

/// Run a text with many statements.
fn load(db: *Database, text: []const u8) !void {
    var tokens: tokenizer.Tokenizer = .init(text);
    var start: usize = 0;
    while (true) {
        const token = tokens.next();
        if (token.type == .eof) break;
        if (token.type != .semicolon) continue;
        // A view keeps its statement as it is, with the blanks around it.
        var result = try db.exec(std.mem.trim(u8, text[start..token.start], " \n"));
        result.close(testing.allocator);
        start = token.start + 1;
    }
    try testing.expectEqualStrings("", std.mem.trim(u8, text[start..], " \n"));
}

fn dumpText(db: *Database) ![]u8 {
    var text: Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var dump: Dump = .init(db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    return text.toOwnedSlice();
}

/// Both catalogs have the same objects with the same definitions. Only the pages differ, the IDs of
/// sequences and how these say which number is next, and the order of the constraints and indexes,
/// which are new behind ALTER TABLE.
fn expectSameCatalog(a: *Database, b: *Database) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (std.enums.values(Catalog.EntryKind)) |kind| {
        const entries_a = try a.catalog.listEntries(arena, kind);
        const entries_b = try b.catalog.listEntries(arena, kind);
        try testing.expectEqual(entries_a.len, entries_b.len);
        for (entries_a, entries_b) |entry_a, entry_b| {
            try testing.expectEqualStrings(entry_a.name, entry_b.name);
            if (kind == .sequence) {
                var numbers = try sequence.Sequence.read(entry_a.value);
                const other = try sequence.Sequence.read(entry_b.value);
                try testing.expectEqual(numbers.next(), other.next());
                numbers.id = other.id;
                numbers.last = other.last;
                numbers.is_called = other.is_called;
                try testing.expectEqualStrings(try numbers.write(arena), entry_b.value);
                continue;
            } else if (kind != .table) {
                try testing.expectEqualStrings(entry_a.value, entry_b.value);
                continue;
            }
            var table_a = try table_record.read(arena, entry_a.name, entry_a.value);
            var table_b = try table_record.read(arena, entry_b.name, entry_b.value);
            for ([_]*TableInfo{ &table_a, &table_b }) |table| {
                table.data_root_page_id = 0;
                const indexes = try arena.dupe(catalog.IndexInfo, table.indexes);
                for (indexes) |*index| index.root_page_id = 0;
                table.indexes = indexes;
                sortByName(catalog.IndexInfo, "index_name", indexes);
                const constraints = try arena.dupe(catalog.Constraint, table.constraints);
                table.constraints = constraints;
                sortByName(catalog.Constraint, "name", constraints);
            }
            try testing.expectEqualDeep(table_a, table_b);
        }
    }
}

fn sortByName(comptime T: type, comptime field: []const u8, items: []T) void {
    std.mem.sort(T, items, {}, struct {
        fn isBefore(_: void, a: T, b: T) bool {
            return std.mem.lessThan(u8, @field(a, field), @field(b, field));
        }
    }.isBefore);
}

/// Load the dump of a database into an empty one, and compare the two.
fn expectRoundTrip(statements: []const u8) !void {
    var original = try openTest();
    defer original.close();
    try load(&original, statements);
    const text = try dumpText(&original);
    defer testing.allocator.free(text);

    var copy = try openTest();
    defer copy.close();
    try load(&copy, text);
    try expectSameCatalog(&original, &copy);
    const text_of_copy = try dumpText(&copy);
    defer testing.allocator.free(text_of_copy);
    try testing.expectEqualStrings(text, text_of_copy);
}

test "a dump has the ranges of columns, domains and functions" {
    try expectRoundTrip(
        \\CREATE DOMAIN hours AS INT4RANGE CHECK (VALUE <@ '[0,24)');
        \\CREATE TABLE t (
        \\  id INTEGER PRIMARY KEY, open hours DEFAULT '[9,17)',
        \\  during TSTZRANGE CHECK (NOT isempty(during)), days DATERANGE[],
        \\  free NUMMULTIRANGE DEFAULT '{[1,2.5)}'
        \\);
        \\INSERT INTO t VALUES
        \\  (1, '[8,12]', '[2024-01-01 10:00+00,)', '{"[2024-01-01,2024-01-05)",NULL}', '{}');
        \\INSERT INTO t (id) VALUES (2);
        \\CREATE INDEX by_time ON t (during, lower(open));
        \\CREATE FUNCTION length(r INT4RANGE) RETURNS INTEGER LANGUAGE sql
        \\  AS 'SELECT upper(r) - lower(r)';
        \\CREATE VIEW v AS
        \\  SELECT id, open * '[10,20)'::INT4RANGE AS late FROM t WHERE open -|- '[17,18)';
    );
}

test "a dump makes the constraints that keep ranges apart again" {
    try expectRoundTrip(
        \\CREATE TABLE stays (
        \\  id INTEGER PRIMARY KEY, room INTEGER, during TSRANGE, cancelled BOOLEAN,
        \\  EXCLUDE USING gist (room WITH =, during WITH &&) WHERE (NOT cancelled),
        \\  CONSTRAINT "one Name" EXCLUDE (lower(room::text) WITH =) DEFERRABLE INITIALLY DEFERRED,
        \\  EXCLUDE USING gist (id WITH =, room WITH <>) INCLUDE (cancelled)
        \\);
        \\INSERT INTO stays VALUES (1, 1, '[2024-01-01,2024-01-03)'), (2, 2, NULL);
    );
}

test "a dump makes the extensions before what needs them" {
    try expectRoundTrip(
        \\CREATE EXTENSION pgcrypto;
        \\CREATE EXTENSION "uuid-ossp";
        \\COMMENT ON EXTENSION "uuid-ossp" IS 'for old keys';
        \\CREATE DOMAIN sum AS BYTEA CHECK (value <> digest('', 'md5'));
        \\CREATE TABLE a (id UUID DEFAULT (uuid_generate_v4()), of_text sum, word TEXT);
        \\CREATE INDEX by_digest ON a (digest(word, 'sha256'));
        \\CREATE VIEW v AS SELECT encode(hmac(word, 'key', 'sha1'), 'hex') AS code FROM a;
    );
}

test "a dump makes texts without case again" {
    try expectRoundTrip(
        \\CREATE EXTENSION citext;
        \\CREATE DOMAIN mail AS CITEXT CHECK (value ~ '@');
        \\CREATE TABLE a (id CITEXT PRIMARY KEY, tags CITEXT[] DEFAULT '{A}', of_domain mail,
        \\  word CITEXT DEFAULT 'It''s' CHECK (word <> 'NO'));
        \\CREATE INDEX by_word ON a (word) WHERE word <> 'none';
        \\CREATE VIEW v AS SELECT id FROM a WHERE word = 'it''s' AND id <> 'x'::citext;
        \\CREATE FUNCTION f(a CITEXT, b CITEXT[]) RETURNS CITEXT LANGUAGE sql AS 'SELECT a';
        \\INSERT INTO a (id, of_domain) VALUES ('Ab', 'C@d');
        \\
    );
}

test "a dump has a view before the functions with its rows, and them before their views" {
    try expectRoundTrip(
        \\CREATE TABLE a (id INTEGER PRIMARY KEY, name TEXT);
        \\CREATE VIEW z AS SELECT id, name, length(name) AS size FROM a;
        \\CREATE FUNCTION label(r z) RETURNS TEXT LANGUAGE sql AS 'SELECT r.name || r.size';
        \\CREATE FUNCTION label(r z, more TEXT) RETURNS TEXT LANGUAGE sql AS 'SELECT more';
        \\CREATE VIEW b AS SELECT z.label, label(z, 'x') AS other FROM z;
        \\CREATE FUNCTION rows_of_b(least INTEGER) RETURNS SETOF b LANGUAGE sql AS 'TABLE b';
        \\CREATE MATERIALIZED VIEW aa AS SELECT label, 1 AS one FROM rows_of_b(3);
        \\CREATE FUNCTION one(aa[]) RETURNS INTEGER LANGUAGE sql AS 'SELECT 1';
        \\CREATE VIEW a0 AS SELECT one(ARRAY[aa]) FROM aa;
        \\CREATE VIEW a1 AS SELECT NULL::z IS NULL AS nothing;
        \\INSERT INTO a VALUES (1, 'x'), (2, 'yy');
        \\
    );
}

test "a dump makes hstore columns, their functions and indexes again" {
    try expectRoundTrip(
        \\CREATE EXTENSION hstore;
        \\CREATE TABLE a (id INTEGER PRIMARY KEY, h HSTORE DEFAULT '' NOT NULL, list HSTORE[],
        \\  kind TEXT GENERATED ALWAYS AS (h -> 'kind') STORED, CHECK (h ? 'kind' OR id > 0));
        \\CREATE INDEX of_pairs ON a USING gin (h);
        \\CREATE INDEX ON a USING gin (h gin_hstore_ops);
        \\CREATE INDEX ON a USING gist (h);
        \\CREATE INDEX ON a ((h -> 'kind')) WHERE h ?& ARRAY['kind', 'name'];
        \\CREATE UNIQUE INDEX ON a (h);
        \\CREATE VIEW b AS SELECT id, h['name'] AS name, akeys(h) AS keys, h - 'kind'::text AS rest,
        \\  h @> '"a b"=>"c\"d", e=>NULL'::hstore AS has FROM a;
        \\CREATE VIEW c AS SELECT a.id, p.key, p.value FROM a, each(a.h) p;
        \\CREATE FUNCTION f(a HSTORE, b HSTORE[]) RETURNS HSTORE LANGUAGE sql AS 'SELECT a || b[1]';
        \\INSERT INTO a VALUES (1, 'kind=>x, "na me"=>"q\"''\\ ", e=>NULL',
        \\  ARRAY['a=>1'::hstore, NULL]);
        \\
    );
}

test "a dump makes aggregates again, behind what they call" {
    try expectRoundTrip(
        \\CREATE SCHEMA s1;
        \\CREATE TABLE z (id INTEGER, name TEXT);
        \\CREATE TYPE pair AS (a INTEGER, b TEXT);
        \\CREATE FUNCTION s1.z_step(pair, INTEGER) RETURNS pair LANGUAGE sql
        \\  AS 'SELECT ROW(coalesce(($1).a, 0) + $2, ($1).b)::pair';
        \\CREATE FUNCTION s1.z_end(pair) RETURNS TEXT LANGUAGE sql AS 'SELECT ($1).a::text';
        \\CREATE AGGREGATE s1.pairs(INTEGER)
        \\  (SFUNC = s1.z_step, STYPE = pair, FINALFUNC = s1.z_end, INITCOND = '(1,"x''y")');
        \\CREATE FUNCTION last_of(z, z) RETURNS z LANGUAGE sql AS 'SELECT $2';
        \\CREATE AGGREGATE last_of(z) (SFUNC = last_of, STYPE = z);
        \\CREATE AGGREGATE rows_of(*) (SFUNC = int8inc, STYPE = BIGINT, INITCOND = 0);
        \\CREATE AGGREGATE list_of(VARIADIC TEXT[])
        \\  (SFUNC = array_cat, STYPE = TEXT[], SSPACE = 32, PARALLEL = safe);
        \\CREATE AGGREGATE every_one(anycompatible) (SFUNC = array_append,
        \\  STYPE = anycompatiblearray, INITCOND = '{}', FINALFUNC_MODIFY = read_only);
        \\CREATE VIEW sums AS SELECT s1.pairs(id) AS p, rows_of(*) AS n FROM z;
        \\CREATE VIEW running AS SELECT id, rows_of(*) OVER (ORDER BY id) AS n FROM z;
        \\CREATE FUNCTION a_step(TEXT, INTEGER) RETURNS TEXT LANGUAGE sql AS 'SELECT $1 || $2';
        \\CREATE FUNCTION z_extra(TEXT, INTEGER) RETURNS TEXT LANGUAGE sql AS 'SELECT $1';
        \\CREATE AGGREGATE b_text(n INTEGER) (SFUNC = a_step, STYPE = TEXT, FINALFUNC = z_extra,
        \\  FINALFUNC_EXTRA, FINALFUNC_MODIFY = shareable);
        \\COMMENT ON AGGREGATE rows_of(*) IS 'counts';
        \\COMMENT ON AGGREGATE s1.pairs(INTEGER) IS 'it''s';
    );
}

test "a dump makes strings of bits again" {
    try expectRoundTrip(
        \\CREATE DOMAIN nibble AS BIT(4) CHECK (VALUE <> B'0000');
        \\CREATE TABLE a (id INTEGER PRIMARY KEY, one BIT, b BIT(4) DEFAULT B'0101',
        \\  v BIT VARYING(6) DEFAULT '01', w VARBIT CHECK (w <> B'1'), n nibble, l BIT(2)[],
        \\  t INTEGER GENERATED ALWAYS AS (b::integer) STORED);
        \\CREATE INDEX ON a (b, v);
        \\CREATE INDEX ON a (id) WHERE (b & B'0001') = B'0001';
        \\CREATE VIEW ones AS SELECT id, ~b AS other, w || '1'::bit(1) AS more
        \\  FROM a WHERE one = '1';
        \\CREATE FUNCTION mask(b BIT, n INTEGER) RETURNS BIT LANGUAGE sql AS 'SELECT b << n';
        \\INSERT INTO a VALUES (1, '1', B'1000', '', NULL, '0001', '{01,10}');
        \\INSERT INTO a (id, w) VALUES (2, B'1010101010101');
    );
}

test "a dump makes vectors and their indexes again" {
    try expectRoundTrip(
        \\CREATE EXTENSION vector;
        \\CREATE TABLE a (id INTEGER PRIMARY KEY, v VECTOR(3) DEFAULT '[0,0,1]', h HALFVEC(2),
        \\  any_length VECTOR, list VECTOR(2)[], CHECK (v <-> '[0,0,0]' < 100), day DATE);
        \\CREATE INDEX near ON a USING hnsw (v vector_l2_ops) WITH (m = 8);
        \\CREATE INDEX ON a USING ivfflat (h halfvec_cosine_ops);
        \\CREATE INDEX ON a USING hnsw ((any_length::vector(3)) vector_ip_ops) WHERE id > 5;
        \\CREATE INDEX of_day ON a USING brin (day, id int4_bloom_ops);
        \\CREATE UNIQUE INDEX ON a (v);
        \\COMMENT ON INDEX near IS 'for similar ones';
        \\CREATE VIEW b AS SELECT id, v <=> '[1,1,1]'::vector AS far, sum(h) OVER () FROM a;
        \\CREATE FUNCTION f(a VECTOR, b HALFVEC[]) RETURNS VECTOR LANGUAGE sql AS 'SELECT a';
        \\CREATE MATERIALIZED VIEW c AS SELECT avg(v) AS v FROM a;
        \\CREATE INDEX ON c USING hnsw ((v::vector(3)) vector_l2_ops);
        \\INSERT INTO a VALUES (1, '[1,2.5,-3e-7]', '[0.1,2]', '[1,2,3,4]', '{"[1,2]",NULL}');
        \\
    );
}

test "a dump makes constraints and indexes of several columns again" {
    try expectRoundTrip(
        \\CREATE TABLE t (a INTEGER CHECK (a > 0) CHECK (a < 9), b TEXT UNIQUE, c DATE,
        \\  PRIMARY KEY (c, a), UNIQUE (b, c), CHECK (a <> 5 OR b LIKE 'it''s%'));
        \\CREATE INDEX by_b ON t (b, a) INCLUDE (c);
        \\CREATE UNIQUE INDEX "by c" ON t USING HASH (c, b, a);
        \\INSERT INTO t VALUES (1, 'x', '2024-01-01'), (5, 'it''s', '2024-01-01');
        \\
    );
}

test "a dump makes indexes of expressions again" {
    try expectRoundTrip(
        \\CREATE TABLE t (a TIMESTAMPTZ, b TEXT, n INTEGER);
        \\CREATE INDEX ON t ((a AT TIME ZONE 'Asia/Seoul'));
        \\CREATE INDEX ON t ((timezone('UTC', a) AT TIME ZONE lower('UTC')), (b || 'x') DESC);
        \\CREATE INDEX ON t (public.lower(b), (trim(BOTH 'x' FROM b)), ((n)), (-n), (n::text));
        \\CREATE TABLE days (a TIMESTAMPTZ) PARTITION BY RANGE ((a AT TIME ZONE 'UTC'));
        \\
    );
}

test "a dump says what the index of a key has besides its columns" {
    try expectRoundTrip(
        \\CREATE TABLE t (id SERIAL, a INTEGER UNIQUE NULLS NOT DISTINCT, b INTEGER UNIQUE,
        \\  "C c" TEXT CONSTRAINT one UNIQUE NULLS NOT DISTINCT DEFERRABLE,
        \\  PRIMARY KEY (id) INCLUDE (a, "C c"), UNIQUE NULLS NOT DISTINCT (a, b),
        \\  CONSTRAINT two UNIQUE NULLS NOT DISTINCT (b) INCLUDE (b, "C c") INITIALLY DEFERRED);
        \\CREATE UNIQUE INDEX i ON t (b, a) INCLUDE (id) NULLS NOT DISTINCT WHERE a > 3;
        \\INSERT INTO t (a, b) VALUES (1, 1);
        \\CREATE TABLE p (a INTEGER, b TEXT, UNIQUE NULLS NOT DISTINCT (a) INCLUDE (b))
        \\  PARTITION BY LIST (a);
        \\CREATE TABLE p1 PARTITION OF p FOR VALUES IN (1, NULL);
        \\INSERT INTO p VALUES (NULL, 'x'), (1, 'y');
    );
}

test "a dump has the options of a view" {
    const statements =
        \\CREATE TABLE t (a INTEGER);
        \\CREATE VIEW v WITH (security_invoker) AS SELECT a FROM t WHERE a > 0;
        \\CREATE VIEW w WITH (security_barrier = off, check_option = local) AS SELECT a FROM v;
        \\ALTER VIEW w SET (security_invoker = 0);
    ;
    try expectRoundTrip(statements);
    var db = try openTest();
    defer db.close();
    try load(&db, statements);
    const text = try dumpText(&db);
    defer testing.allocator.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    for ([_][]const u8{
        "v WITH (security_invoker = true) AS SELECT a FROM t WHERE a > 0;",
        "w WITH (security_barrier = false, security_invoker = false) AS SELECT a FROM v WITH LOCAL",
    }) |part| try testing.expect(std.mem.find(u8, text, part) != null);
}

test "a dump makes indexes with expressions and conditions again" {
    try expectRoundTrip(
        \\CREATE TABLE t (a INTEGER, "B b" TEXT, c JSONB, d BOOLEAN);
        \\CREATE UNIQUE INDEX i ON t (lower("B b"), a DESC, (a + 1) NULLS FIRST)
        \\  INCLUDE (d) WHERE t.d;
        \\CREATE INDEX "by words" ON t USING gin (string_to_array("B b", ' '));
        \\CREATE INDEX ON t USING gin (c jsonb_path_ops) WHERE a > 3 AND "B b" LIKE 'it''s%';
        \\INSERT INTO t VALUES (1, 'x y', '{}', true), (1, 'X Y', '{}', false);
        \\ALTER TABLE t RENAME TO "The table";
    );
}

test "a dump keeps the names of constraints" {
    try expectRoundTrip(
        \\CREATE TABLE t (a INTEGER CONSTRAINT "The key" PRIMARY KEY, b INTEGER,
        \\  CONSTRAINT pair UNIQUE (a, b), CONSTRAINT small CHECK (b < 9), CHECK (b > 0));
        \\CREATE TABLE u (a INTEGER CONSTRAINT up REFERENCES t, b INTEGER REFERENCES t);
        \\INSERT INTO t VALUES (1, 2);
        \\INSERT INTO u VALUES (1, 1);
        \\ALTER TABLE t RENAME TO s;
        \\ALTER TABLE s ADD CHECK (a > 0);
        \\ALTER TABLE s ADD UNIQUE (b);
        \\ALTER TABLE s DROP CONSTRAINT pair;
        \\ALTER TABLE u ADD PRIMARY KEY (b);
        \\ALTER TABLE u RENAME CONSTRAINT u_pkey TO by_b;
    );
}

test "a dump says when constraints are checked" {
    try expectRoundTrip(
        \\CREATE TABLE p (id INTEGER PRIMARY KEY);
        \\CREATE TABLE c (a INTEGER REFERENCES p DEFERRABLE,
        \\  b INTEGER REFERENCES p INITIALLY DEFERRED, d INTEGER,
        \\  CONSTRAINT "both" FOREIGN KEY (a) REFERENCES p ON DELETE CASCADE DEFERRABLE);
        \\INSERT INTO p VALUES (1);
        \\INSERT INTO c VALUES (1, 1, -1);
        \\ALTER TABLE c ADD CHECK (d > 0) NOT VALID, ADD CONSTRAINT late CHECK (d > 1) NOT VALID,
        \\  ADD FOREIGN KEY (d) REFERENCES p DEFERRABLE INITIALLY DEFERRED NOT VALID;
        \\CREATE TABLE k (a INTEGER PRIMARY KEY DEFERRABLE, b INTEGER UNIQUE INITIALLY DEFERRED,
        \\  d INTEGER, UNIQUE (b), UNIQUE (b, d) DEFERRABLE,
        \\  CONSTRAINT named UNIQUE (d) DEFERRABLE);
        \\ALTER TABLE k ADD CONSTRAINT late UNIQUE (d, b) DEFERRABLE INITIALLY DEFERRED;
    );
}

test "a dump makes columns that got another type again" {
    try expectRoundTrip(
        \\CREATE TABLE t (a INTEGER DEFAULT 1 + 1, b TEXT DEFAULT 'x', c REAL DEFAULT 1,
        \\  d INTEGER GENERATED ALWAYS AS (length(b) + 1) STORED, e NUMERIC(5, 2) UNIQUE);
        \\INSERT INTO t (e) VALUES (1.25), (NULL);
        \\ALTER TABLE t ALTER a TYPE VARCHAR(7), ALTER c TYPE NUMERIC(4, 1), ALTER d TYPE TEXT,
        \\  ALTER e TYPE TEXT, ADD COLUMN f TIMESTAMP(3) DEFAULT '2024-01-02 03:04:05';
        \\ALTER TABLE t ALTER e TYPE NUMERIC USING e::NUMERIC, ALTER f TYPE TIMESTAMPTZ(0);
        \\INSERT INTO t (e) VALUES (7);
    );
}

test "a dump makes enum types and their columns again" {
    try expectRoundTrip(
        \\CREATE TYPE mood AS ENUM ('sad', 'it''s ok');
        \\CREATE TYPE "Two words" AS ENUM ('A', '');
        \\CREATE TYPE nothing AS ENUM ();
        \\CREATE TABLE t (id INTEGER, m mood DEFAULT 'sad' CHECK (m <> 'it''s ok') UNIQUE,
        \\  k "Two words"[] DEFAULT (ARRAY['A', '']::"Two words"[]), n nothing,
        \\  o mood GENERATED ALWAYS AS (CASE WHEN id = 1 THEN 'sad' ELSE m END) STORED);
        \\INSERT INTO t (id) VALUES (1), (2) ON CONFLICT DO NOTHING;
        \\INSERT INTO t (id, m, k) VALUES (3, NULL, '{NULL,"",A}'), (4, NULL, '{}');
        \\CREATE INDEX i ON t (o, m);
        \\CREATE VIEW v AS SELECT id, m = 'sad' AS is_sad FROM t WHERE k <> '{}';
        \\CREATE FUNCTION f(n INTEGER) RETURNS TEXT LANGUAGE sql
        \\  AS 'SELECT m::text FROM t WHERE id = n AND m = ''sad''';
        \\CREATE TRIGGER note AFTER INSERT ON t FOR EACH ROW WHEN (NEW.m = 'sad')
        \\  AS 'INSERT INTO t VALUES (NEW.id + 10, ''it''''s ok'')';
    );
}

test "a dump says which columns a foreign key clears" {
    try expectRoundTrip(
        \\CREATE TABLE a (x INTEGER, y INTEGER, PRIMARY KEY (x, y));
        \\CREATE TABLE b (
        \\  x INTEGER, y INTEGER DEFAULT 1, FOREIGN KEY (x, y) REFERENCES a ON DELETE SET NULL (y),
        \\  CONSTRAINT other FOREIGN KEY (x, y) REFERENCES a ON DELETE SET DEFAULT (y, x)
        \\);
    );
}

test "a dump makes foreign keys again" {
    try expectRoundTrip(
        \\CREATE TABLE z_parent (id INTEGER, k TEXT, PRIMARY KEY (id, k));
        \\CREATE TABLE a_child (k TEXT, id INTEGER DEFAULT 1, UNIQUE (id),
        \\  FOREIGN KEY (id, k) REFERENCES z_parent ON DELETE CASCADE ON UPDATE SET DEFAULT);
        \\INSERT INTO z_parent VALUES (1, 'x'), (2, 'y');
        \\INSERT INTO a_child VALUES ('y', 2), (NULL, 5);
        \\CREATE TABLE tree (id INTEGER PRIMARY KEY,
        \\  "up to" INTEGER REFERENCES tree ON DELETE SET NULL);
        \\INSERT INTO tree VALUES (1, 3), (2, NULL), (3, 1);
        \\CREATE TABLE "Left" (id INTEGER, other INTEGER);
        \\CREATE UNIQUE INDEX left_id ON "Left" (id);
        \\CREATE TABLE "Right" (id INTEGER PRIMARY KEY,
        \\  other INTEGER REFERENCES "Left" (id) ON UPDATE RESTRICT);
        \\ALTER TABLE "Left" ADD CONSTRAINT back FOREIGN KEY (other) REFERENCES "Right";
        \\INSERT INTO "Left" VALUES (1, NULL);
        \\INSERT INTO "Right" VALUES (1, 1);
        \\UPDATE "Left" SET other = 1;
    );
}

test "a dump makes values of all types again" {
    try expectRoundTrip(
        \\CREATE TABLE every (i BIGINT, r REAL, t TEXT, b BLOB, o BOOLEAN, d DATE, m TIME,
        \\  s TIMESTAMP, v INTERVAL, n NUMERIC, u UUID, j JSON, jb JSONB, tv TSVECTOR, tq TSQUERY);
        \\INSERT INTO every VALUES (-9223372036854775807 - 1, 1e300, 'it''s; -- "not" a comment
        \\second line', X'00FF27', TRUE, '2024-02-29', '23:59:59.123456', '1999-12-31 23:59:59.5',
        \\  '1 year 2 months -3 days 04:05:06.7', '-0.00100',
        \\  'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '{"a": [1, "x''y"]}', '{"b":null}',
        \\  'fat cat''s', 'fat & cat');
        \\INSERT INTO every (r, n, d) VALUES
        \\  ('NaN', 12345678901234567890123456789012345678, '0001-01-01'),
        \\  ('-Infinity', 0.00000000000000000000000000000000000001, '9999-12-31'),
        \\  (0.1, '1.50', NULL);
        \\INSERT INTO every (t) VALUES (''), (' '), ('NULL'), ('é 한글');
        \\CREATE TABLE limits (v VARCHAR(5), n NUMERIC(10, 2), a INTEGER[], b VARCHAR(3)[],
        \\  c TEXT[], f ARRAY);
        \\INSERT INTO limits VALUES ('abcde', 12345678.9, '{1,NULL,-3}', '{abc,"a,b"}',
        \\  '{"NULL",NULL,"","a\"b"}', ARRAY[1, 2]);
        \\INSERT INTO limits (f) VALUES (ARRAY['1', '2']), ('{}');
        \\CREATE TABLE times (z TIMESTAMPTZ, a TIMESTAMPTZ(0), b TIMESTAMP(3), c TIME(6),
        \\  d INTERVAL(1), e TIMESTAMPTZ(2)[]);
        \\INSERT INTO times VALUES ('2024-02-29 08:59:59.123456+09', '1999-12-31 23:59:59.5',
        \\  '0044-03-15 10:00:00.0004 BC', '10:00:00.5', '1 day 00:00:01.25',
        \\  '{"2024-01-01 00:00:00.126",NULL}');
        \\CREATE TABLE anything (x);
        \\INSERT INTO anything VALUES (1), (1.5), ('1'), (NULL), (X'01'), (FALSE),
        \\  (ARRAY['a', 'b']), (CAST('2024-01-31' AS DATE)),
        \\  (CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ)),
        \\  (CAST('1.50' AS NUMERIC)), (CAST('1 day' AS INTERVAL)),
        \\  (CAST('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11' AS UUID)),
        \\  (CAST(-9223372036854775808 AS BIGINT));
    );
}

test "a dump makes domains again" {
    try expectRoundTrip(
        \\CREATE TYPE mood AS ENUM ('sad', 'ok');
        \\CREATE SEQUENCE numbers;
        \\CREATE FUNCTION is_even(n INTEGER) RETURNS BOOLEAN LANGUAGE sql
        \\  AS 'SELECT n % 2 = 0';
        \\CREATE DOMAIN "Part" AS INTEGER CHECK (VALUE > 0) NOT NULL;
        \\CREATE DOMAIN a AS "Part" DEFAULT 7 CONSTRAINT "Small" CHECK (VALUE < 100);
        \\CREATE DOMAIN good AS mood CHECK (VALUE <> 'sad'::mood);
        \\CREATE DOMAIN price AS NUMERIC(8, 2) DEFAULT 1.5;
        \\CREATE DOMAIN tags AS VARCHAR(5)[] CHECK (cardinality(VALUE) < 3 -- a comment
        \\  );
        \\CREATE DOMAIN even AS INTEGER CHECK (is_even(VALUE)) CHECK (VALUE::a < 50);
        \\CREATE DOMAIN number AS BIGINT DEFAULT nextval('numbers');
        \\CREATE TABLE t (id number, a a, "b b" "Part" DEFAULT 5, m good, p price, g tags,
        \\  e even);
        \\INSERT INTO t (m, g, e) VALUES ('ok', '{x}', 4), (NULL, NULL, 6);
        \\ALTER DOMAIN price ADD CONSTRAINT high CHECK (VALUE > 100) NOT VALID;
        \\CREATE VIEW v AS SELECT id, 5::a AS five FROM t;
    );
}

test "a dump makes the definitions of tables again" {
    try expectRoundTrip(
        \\CREATE TABLE rules (id INTEGER PRIMARY KEY AUTOINCREMENT,
        \\  code TEXT NOT NULL UNIQUE DEFAULT 'none',
        \\  "Odd name" INTEGER DEFAULT (1 + 2) CHECK ("Odd name" > 0 -- a comment
        \\  ), "select" TEXT, twice INTEGER GENERATED ALWAYS AS ("Odd name" * 2) STORED,
        \\  made TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        \\INSERT INTO rules (code, "select") VALUES ('a', 'x'), ('b', 'y'), ('c', 'z');
        \\DELETE FROM rules WHERE code = 'c';
        \\CREATE INDEX rules_select ON rules ("select");
        \\CREATE TABLE "Two words" (a SERIAL, b INTEGER, c INTEGER, UNIQUE (b, c),
        \\  PRIMARY KEY (a, b));
        \\INSERT INTO "Two words" (b, c) VALUES (1, 2), (3, 4);
        \\CREATE UNIQUE INDEX two_c ON "Two words" (c) INCLUDE (b);
        \\CREATE INDEX two_b ON "Two words" USING HASH (b);
        \\CREATE TABLE only_generated (g INTEGER GENERATED ALWAYS AS (1) STORED);
        \\INSERT INTO only_generated DEFAULT VALUES;
        \\CREATE TABLE numbers (n SMALLSERIAL, last BIGSERIAL, i SERIAL);
        \\ALTER TABLE numbers ALTER COLUMN n DROP NOT NULL;
        \\INSERT INTO numbers VALUES (7, 9223372036854775807, 2147483647);
        \\DELETE FROM numbers WHERE n = 7;
        \\INSERT INTO numbers VALUES (1, 9223372036854775807, 2147483647);
    );
}

test "a dump makes the sequences and identity columns again" {
    try expectRoundTrip(
        \\CREATE SEQUENCE alone;
        \\CREATE SEQUENCE "Odd one" AS smallint INCREMENT BY -3 MAXVALUE 50 START WITH 40 CYCLE;
        \\SELECT nextval('"Odd one"');
        \\SELECT nextval('"Odd one"');
        \\CREATE SEQUENCE full_one MAXVALUE 2;
        \\SELECT setval('full_one', 2);
        \\CREATE SEQUENCE restarted;
        \\SELECT setval('restarted', 9, false);
        \\CREATE TABLE a (id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY, x TEXT);
        \\INSERT INTO a (x) VALUES ('a'), ('b'), ('c');
        \\DELETE FROM a WHERE id = 3;
        \\CREATE TABLE b (id INTEGER GENERATED BY DEFAULT AS IDENTITY
        \\  (START WITH 10 INCREMENT BY 10 MAXVALUE 30 CYCLE),
        \\  n INTEGER DEFAULT (nextval('alone')));
        \\INSERT INTO b VALUES (DEFAULT, 5), (1000, DEFAULT);
        \\CREATE TABLE c (id SERIAL, n SERIAL, d INTEGER);
        \\INSERT INTO c (d) VALUES (1), (2);
        \\ALTER SEQUENCE c_id_seq RENAME TO "C numbers";
        \\ALTER SEQUENCE c_n_seq INCREMENT BY 2 MAXVALUE 100;
        \\ALTER SEQUENCE alone OWNED BY c.d;
        \\ALTER TABLE c RENAME TO d;
        \\CREATE TABLE c (id SERIAL);
        \\CREATE SEQUENCE e_id_seq;
        \\CREATE TABLE e (id SERIAL);
        \\CREATE TABLE f (id INTEGER GENERATED ALWAYS AS IDENTITY (MAXVALUE 2));
        \\INSERT INTO f DEFAULT VALUES;
        \\INSERT INTO f DEFAULT VALUES;
        \\CREATE TABLE g (id SERIAL);
        \\ALTER TABLE g ALTER COLUMN id DROP DEFAULT;
    );
}

test "a dump keeps the comments" {
    try expectRoundTrip(
        \\CREATE TABLE z (id SERIAL PRIMARY KEY, "Two words" TEXT DEFAULT 'x');
        \\CREATE INDEX i ON z ("Two words");
        \\CREATE VIEW v AS SELECT id FROM z;
        \\CREATE SEQUENCE s;
        \\COMMENT ON TABLE z IS 'it''s; the
        \\table';
        \\COMMENT ON COLUMN z."Two words" IS 'words';
        \\COMMENT ON INDEX i IS 'index';
        \\COMMENT ON INDEX z_pkey IS 'key';
        \\COMMENT ON VIEW v IS 'view';
        \\COMMENT ON SEQUENCE s IS 'sequence';
        \\COMMENT ON SEQUENCE z_id_seq IS 'numbers';
        \\CREATE TABLE a (LIKE z INCLUDING ALL);
        \\CREATE TABLE "only" (LIKE a INCLUDING ALL EXCLUDING COMMENTS);
        \\INSERT INTO a DEFAULT VALUES;
        \\INSERT INTO z DEFAULT VALUES;
        \\
    );
}

test "a dump makes the composite types again, each after the ones inside it" {
    try expectRoundTrip(
        \\CREATE TYPE z_mood AS ENUM ('sad', 'it''s ok');
        \\CREATE TYPE spot AS (lat REAL, "Long" DOUBLE PRECISION);
        \\CREATE TYPE address AS (street VARCHAR(20), "the city" TEXT, at spot, spots spot[],
        \\  mood z_mood, price NUMERIC(6,2));
        \\CREATE DOMAIN home AS address CHECK ((VALUE)."the city" <> 'nowhere');
        \\CREATE FUNCTION city(a address) RETURNS TEXT LANGUAGE sql AS 'SELECT a."the city"';
        \\CREATE FUNCTION homes() RETURNS SETOF address LANGUAGE sql AS 'SELECT a FROM p';
        \\CREATE TABLE p (id INTEGER PRIMARY KEY,
        \\  a address DEFAULT '(d,e,,,sad,1)',
        \\  others address[], h home, UNIQUE (a), CHECK ((a).price > 0));
        \\CREATE INDEX by_city ON p (((a)."the city"));
        \\CREATE VIEW v AS SELECT id, (a).*, (a).at.lat AS x FROM p;
        \\COMMENT ON TYPE address IS 'where';
        \\COMMENT ON COLUMN address."the city" IS 'its name';
        \\INSERT INTO p (id) VALUES (1);
        \\INSERT INTO p VALUES
        \\  (2, ROW('it''s, "here"', ' b\', ROW(1.5, -2), '{"(1,2)",NULL}', 'it''s ok', 5),
        \\  ARRAY[ROW('', NULL, NULL, '{}', NULL, 0.5)::address, NULL], '(a,b,,,,)'),
        \\  (3, NULL, '{}', NULL);
        \\
    );
}

test "a dump keeps the comments on what is no relation" {
    try expectRoundTrip(
        \\CREATE TABLE "a b" (id INTEGER CONSTRAINT "c d" CHECK (id > 0));
        \\CREATE TABLE other (LIKE "a b" INCLUDING ALL);
        \\CREATE TYPE mood AS ENUM ('sad', 'ok');
        \\CREATE DOMAIN whole AS INTEGER CONSTRAINT positive CHECK (VALUE > 0);
        \\CREATE FUNCTION f(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x';
        \\CREATE PROCEDURE p(x INTEGER) LANGUAGE sql AS 'SELECT x';
        \\CREATE TRIGGER note AFTER INSERT ON "a b" FOR EACH ROW AS 'SELECT 1';
        \\CREATE POLICY mine ON "a b" USING (id = 1);
        \\COMMENT ON CONSTRAINT "c d" ON "a b" IS 'it''s a constraint';
        \\COMMENT ON TYPE mood IS 'type';
        \\COMMENT ON DOMAIN whole IS 'domain';
        \\COMMENT ON CONSTRAINT positive ON DOMAIN whole IS 'check';
        \\COMMENT ON FUNCTION f(INTEGER) IS 'function';
        \\COMMENT ON PROCEDURE p IS 'procedure';
        \\COMMENT ON TRIGGER note ON "a b" IS 'trigger';
        \\COMMENT ON POLICY mine ON "a b" IS 'policy';
        \\
    );
}

test "a dump makes everything beside the tables again" {
    try expectRoundTrip(
        \\CREATE TYPE mood AS ENUM ('sad', 'it''s ok');
        \\CREATE DOMAIN whole AS INTEGER;
        \\CREATE ROLE reader WITH LOGIN VALID UNTIL '2030-01-01';
        \\CREATE ROLE boss WITH NOLOGIN SUPERUSER CREATEDB;
        \\GRANT reader TO boss WITH ADMIN OPTION;
        \\CREATE FUNCTION twice(x INTEGER) RETURNS INTEGER LANGUAGE sql IMMUTABLE AS 'SELECT x * 2';
        \\CREATE FUNCTION pairs() RETURNS TABLE (a INTEGER, b TEXT) LANGUAGE sql STABLE
        \\  AS 'SELECT 1, ''one; two''';
        \\CREATE TABLE seen (what TEXT);
        \\CREATE TABLE guarded (id INTEGER, owner TEXT);
        \\INSERT INTO guarded VALUES (1, 'me'), (2, 'you');
        \\CREATE VIEW z_view (n, m) AS SELECT id, owner FROM guarded WHERE id > 0 -- the end
        \\;
        \\CREATE VIEW a_view AS SELECT * FROM z_view;
        \\CREATE POLICY mine ON guarded FOR SELECT USING (owner = 'me');
        \\CREATE POLICY no_you ON guarded AS RESTRICTIVE FOR INSERT WITH CHECK (owner <> 'you');
        \\CREATE POLICY "for some" ON guarded FOR DELETE TO reader, boss USING (id > 1);
        \\ALTER TABLE guarded ENABLE ROW LEVEL SECURITY;
        \\CREATE TRIGGER note AFTER INSERT ON guarded FOR EACH ROW WHEN (NEW.id > 1)
        \\  AS 'INSERT INTO seen VALUES (''new''); ';
        \\CREATE TRIGGER off BEFORE UPDATE OF id, owner ON guarded FOR EACH STATEMENT
        \\  AS 'INSERT INTO seen VALUES (''off'')';
        \\ALTER TRIGGER off DISABLE;
        \\GRANT SELECT, INSERT ON TABLE guarded TO reader;
        \\GRANT ALL ON TABLE seen TO boss WITH GRANT OPTION;
    );
}

test "a dump makes the settings of roles again" {
    try expectRoundTrip(
        \\CREATE ROLE "Ann B";
        \\ALTER ROLE "Ann B" SET search_path TO app, "My app";
        \\ALTER ROLE "Ann B" SET role = 'x''y';
        \\ALTER ROLE "Ann B" IN DATABASE silica SET app.user_id = '5=6';
        \\ALTER ROLE ALL SET datestyle = ISO, MDY;
        \\ALTER DATABASE silica SET search_path = '';
        \\ALTER DATABASE silica SET statement_timeout = 5000;
    );
}

test "a dump makes roles and privileges again" {
    try expectRoundTrip(
        \\CREATE ROLE reader;
        \\CREATE ROLE "g odd" LOGIN REPLICATION BYPASSRLS CONNECTION LIMIT 4 VALID UNTIL
        \\  '2030-01-01';
        \\CREATE ROLE late VALID UNTIL 'infinity' NOINHERIT;
        \\GRANT reader TO "g odd" WITH ADMIN OPTION;
        \\GRANT reader TO CURRENT_USER;
        \\CREATE SCHEMA app;
        \\CREATE TABLE t (id serial, name text, "My col" int);
        \\CREATE TABLE app.t (id int);
        \\CREATE VIEW v AS SELECT 1 AS x;
        \\CREATE FUNCTION f(int) RETURNS int LANGUAGE sql AS 'SELECT 1';
        \\CREATE PROCEDURE p() LANGUAGE sql AS 'SELECT 1';
        \\CREATE TYPE mood AS ENUM ('a');
        \\CREATE DOMAIN whole AS int;
        \\CREATE SEQUENCE s;
        \\GRANT SELECT, INSERT ON t TO reader;
        \\GRANT UPDATE ON t TO reader WITH GRANT OPTION;
        \\GRANT ALL ON app.t TO "g odd";
        \\GRANT SELECT (name), INSERT (name, "My col") ON t TO late;
        \\REVOKE DELETE ON t FROM CURRENT_USER;
        \\GRANT SELECT ON v TO PUBLIC;
        \\GRANT USAGE ON SEQUENCE s, t_id_seq TO reader;
        \\REVOKE ALL ON FUNCTION f FROM PUBLIC;
        \\GRANT EXECUTE ON PROCEDURE p TO reader WITH GRANT OPTION;
        \\REVOKE USAGE ON TYPE mood FROM PUBLIC;
        \\GRANT USAGE ON DOMAIN whole TO reader;
        \\GRANT USAGE ON SCHEMA app TO reader;
        \\GRANT CREATE ON SCHEMA public TO PUBLIC;
        \\REVOKE CONNECT ON DATABASE silica FROM PUBLIC;
        \\GRANT CREATE, TEMP ON DATABASE silica TO reader;
        \\REVOKE USAGE ON LANGUAGE plpgsql FROM PUBLIC;
        \\GRANT CREATE ON TABLESPACE pg_default TO reader;
        \\ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO reader;
        \\ALTER DEFAULT PRIVILEGES FOR ROLE "g odd" IN SCHEMA app GRANT ALL ON SEQUENCES
        \\  TO reader WITH GRANT OPTION;
        \\ALTER DEFAULT PRIVILEGES REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
    );
}

test "a dump gives everything its owner again" {
    try expectRoundTrip(
        \\CREATE ROLE ann;
        \\CREATE ROLE "b b";
        \\CREATE TABLE t (id SERIAL PRIMARY KEY, n INTEGER, z INTEGER);
        \\CREATE SEQUENCE a_seq OWNED BY t.n;
        \\CREATE SEQUENCE lone;
        \\CREATE VIEW v AS SELECT id FROM t;
        \\CREATE MATERIALIZED VIEW m AS SELECT id FROM t;
        \\CREATE SCHEMA app AUTHORIZATION ann;
        \\CREATE TABLE app."T x" (id INTEGER);
        \\CREATE TYPE mood AS ENUM ('a');
        \\CREATE TYPE pair AS (a INTEGER);
        \\CREATE DOMAIN app.small AS INTEGER;
        \\CREATE FUNCTION f(INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT $1';
        \\CREATE PROCEDURE p() LANGUAGE sql AS 'SELECT 1';
        \\ALTER TABLE t OWNER TO ann;
        \\ALTER TABLE lone OWNER TO ann;
        \\ALTER VIEW v OWNER TO "b b";
        \\ALTER MATERIALIZED VIEW m OWNER TO ann;
        \\ALTER TABLE app."T x" OWNER TO "b b";
        \\ALTER TYPE mood OWNER TO ann;
        \\ALTER TYPE pair OWNER TO "b b";
        \\ALTER DOMAIN app.small OWNER TO ann;
        \\ALTER FUNCTION f OWNER TO ann;
        \\ALTER PROCEDURE p OWNER TO "b b";
        \\ALTER SCHEMA public OWNER TO ann;
        \\GRANT SELECT ON t TO "b b";
        \\REVOKE DELETE ON t FROM ann;
        \\GRANT UPDATE (id) ON t TO "b b" WITH GRANT OPTION;
        \\GRANT ALL ON FUNCTION f TO "b b";
        \\
    );
}

test "what GRANT has given goes with the table" {
    var db = try openTest();
    defer db.close();
    try load(&db,
        \\CREATE ROLE reader;
        \\CREATE TABLE a (id INTEGER);
        \\CREATE TABLE b (id INTEGER);
        \\CREATE VIEW v AS SELECT 1 AS one;
        \\GRANT SELECT ON a TO reader;
        \\GRANT INSERT ON b TO reader;
        \\GRANT SELECT (id) ON b TO reader;
        \\GRANT SELECT ON v TO reader;
        \\DROP TABLE a;
        \\DROP VIEW v;
        \\ALTER TABLE b RENAME TO c;
        \\CREATE TABLE a (id INTEGER);
        \\CREATE TABLE b (id INTEGER);
        \\CREATE TABLE v (id INTEGER);
    );
    const text = try dumpText(&db);
    defer testing.allocator.free(text);
    try testing.expectEqual(2, std.mem.count(u8, text, "GRANT"));
    try testing.expect(std.mem.find(u8, text, "GRANT INSERT ON TABLE c TO reader;") != null);
    try testing.expect(std.mem.find(u8, text, "GRANT SELECT (id) ON TABLE c TO reader;") != null);
}

test "a dump makes functions that give rows, and those that name tables, again" {
    try expectRoundTrip(
        \\CREATE TABLE a (id INTEGER PRIMARY KEY, name TEXT);
        \\CREATE FUNCTION all_of(INOUT x INTEGER, OUT y TEXT, VARIADIC z INTEGER[] DEFAULT '{}')
        \\  LANGUAGE sql AS $$SELECT x, 'y'$$;
        \\CREATE FUNCTION names(first INTEGER) RETURNS TABLE (id INTEGER, "The Name" TEXT)
        \\  LANGUAGE sql AS $$SELECT id, name FROM a WHERE id >= first$$;
        \\CREATE FUNCTION last_a() RETURNS SETOF a LANGUAGE plpgsql AS $$DECLARE last a%ROWTYPE;
        \\  BEGIN SELECT * INTO last FROM a ORDER BY id DESC LIMIT 1; RETURN NEXT last; END$$;
        \\CREATE FUNCTION next_id() RETURNS INTEGER LANGUAGE plpgsql AS $$DECLARE last a.id%TYPE;
        \\  BEGIN SELECT max(id) INTO last FROM a; RETURN last + 1; END$$;
        \\CREATE FUNCTION any_rows() RETURNS SETOF record LANGUAGE sql AS 'SELECT 1, 2';
        \\CREATE VIEW v AS SELECT (last_a()).name;
    );
}

test "a dump makes what takes and gives the rows of tables again" {
    try expectRoundTrip(
        \\CREATE TABLE zoo (id INTEGER PRIMARY KEY, name TEXT);
        \\CREATE TABLE animals (id INTEGER, zoo INTEGER REFERENCES zoo (id));
        \\CREATE FUNCTION label(z zoo) RETURNS TEXT LANGUAGE sql AS 'SELECT z.name || ''!''';
        \\CREATE FUNCTION all_of(z zoo[], n INTEGER DEFAULT 1) RETURNS SETOF animals LANGUAGE sql
        \\    AS 'SELECT a.* FROM animals a, unnest(z) u WHERE u.id = a.zoo';
        \\CREATE VIEW labels AS SELECT label(z) AS label, NULL::animals AS animal FROM zoo z;
        \\CREATE TABLE cages (id INTEGER, note TEXT CHECK (note <> label(ROW(1, 'x')::zoo)),
        \\    first TEXT DEFAULT ((jsonb_populate_record(NULL::zoo, '{"name": "z"}')).name));
        \\INSERT INTO zoo VALUES (1, 'a');
        \\INSERT INTO animals VALUES (5, 1);
        \\INSERT INTO cages (id, note) VALUES (1, 'n');
    );
}

test "a dump makes schemas and what is in them again" {
    try expectRoundTrip(
        \\CREATE SCHEMA app;
        \\CREATE SCHEMA "My App";
        \\COMMENT ON SCHEMA app IS 'the app';
        \\CREATE EXTENSION pgcrypto WITH SCHEMA app;
        \\CREATE TYPE app.mood AS ENUM ('sad', 'ok');
        \\CREATE DOMAIN app.small AS INTEGER DEFAULT 3 CHECK (VALUE < 100);
        \\CREATE DOMAIN app.smaller AS app.small;
        \\CREATE SEQUENCE app.free START 5;
        \\CREATE TABLE app.users (id SERIAL PRIMARY KEY, name TEXT UNIQUE,
        \\  m app.mood DEFAULT 'ok', n app.small CHECK (n < 50),
        \\  f INTEGER DEFAULT (nextval('app.free')), i INTEGER GENERATED ALWAYS AS IDENTITY);
        \\CREATE TABLE app.posts (id INTEGER PRIMARY KEY, u INTEGER REFERENCES app.users,
        \\  n INTEGER, moods app.mood[]);
        \\CREATE TABLE posts (id INTEGER PRIMARY KEY, u INTEGER REFERENCES app.users);
        \\CREATE TABLE "My App"."T b" ("a.b" INTEGER, CONSTRAINT "c.d" CHECK ("a.b" > 0));
        \\CREATE INDEX "e.f" ON app.posts (u) WHERE n > 1;
        \\CREATE VIEW app.names AS SELECT u.name, p.id
        \\  FROM app.users u JOIN app.posts p ON p.u = u.id;
        \\CREATE FUNCTION app.same(x app.mood) RETURNS app.mood LANGUAGE sql AS 'SELECT x';
        \\CREATE FUNCTION app.everyone() RETURNS SETOF app.users LANGUAGE sql
        \\  AS 'SELECT * FROM app.users';
        \\CREATE FUNCTION app.note() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER
        \\  SET search_path TO app, public
        \\  AS $$BEGIN RETURN new; END$$;
        \\CREATE PROCEDURE app.work() LANGUAGE plpgsql SET "TimeZone" TO 'Asia/Seoul'
        \\  SET foo.bar TO 'it''s' SET search_path TO '' SET work_mem TO '8MB'
        \\  AS $$BEGIN END$$;
        \\CREATE TRIGGER note BEFORE INSERT ON app.users FOR EACH ROW EXECUTE FUNCTION app.note();
        \\CREATE POLICY some ON app.posts USING (n > 0);
        \\INSERT INTO app.users (name) VALUES ('kim'), ('lee');
        \\INSERT INTO app.posts VALUES (1, 1, 2, '{sad,ok}');
        \\INSERT INTO posts VALUES (7, 2);
        \\INSERT INTO "My App"."T b" VALUES (4);
        \\CREATE ROLE reader;
        \\GRANT SELECT ON TABLE app.users TO reader;
    );
}

test "a dump makes what found something in another schema again" {
    try expectRoundTrip(
        \\CREATE SCHEMA app;
        \\SET search_path = app, public;
        \\CREATE TYPE mood AS ENUM ('sad', 'ok');
        \\CREATE SEQUENCE nums;
        \\CREATE FUNCTION low(t TEXT) RETURNS TEXT LANGUAGE sql IMMUTABLE AS 'SELECT lower(t)';
        \\CREATE TABLE users (id INTEGER DEFAULT (nextval('nums')), name TEXT,
        \\  m mood DEFAULT 'ok',
        \\  l TEXT GENERATED ALWAYS AS (low(name)) STORED, CHECK (low(name) <> 'root'));
        \\CREATE INDEX ON users (low(name)) WHERE m = 'ok'::mood;
        \\CREATE VIEW users_too AS WITH u AS (SELECT * FROM users) SELECT low(name) FROM u;
        \\CREATE POLICY fine ON users USING (m = 'ok'::mood);
        \\CREATE TABLE public.users (id INTEGER DEFAULT (nextval('nums')));
        \\SET search_path = public;
        \\INSERT INTO app.users (name) VALUES ('Kim');
        \\INSERT INTO users DEFAULT VALUES;
    );
}

test "a dump has no `public` if the database has none" {
    try expectRoundTrip(
        \\DROP SCHEMA public;
        \\CREATE SCHEMA app;
        \\CREATE TABLE app.users (id INTEGER);
    );
}

test "a dump leaves out the password of a role, and says so" {
    var db = try openTest();
    defer db.close();
    try load(&db, "CREATE ROLE reader WITH LOGIN PASSWORD 'secret';");
    var text: Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var dump: Dump = .init(&db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    try testing.expectEqual(1, dump.passwords_left_out);
    try testing.expect(std.mem.find(u8, text.written(), "secret") == null);
    try testing.expect(std.mem.find(u8, text.written(), "password of the next role") != null);
}

test "a dump fails for a value that its column does not take" {
    var db = try openTest();
    defer db.close();
    try load(&db, "CREATE TABLE t (id INTEGER, v); INSERT INTO t VALUES (1, 'abc');");
    // As a file of v1.0.x can have it.
    const table = try db.catalog.getTable("t");
    defer table.deinit(testing.allocator);
    var columns: [2]ColumnInfo = table.columns[0..2].*;
    columns[1].column_type = .integer;
    var altered = table;
    altered.columns = &columns;
    try db.beginWriting();
    try db.catalog.replaceTable(&altered);
    try db.commitTransaction();

    var text: Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var dump: Dump = .init(&db, &text.writer);
    defer dump.deinit();
    try testing.expectError(error.TypeMismatch, dump.writeDatabase());
    try testing.expectEqualStrings("t.v", dump.object);
    try testing.expect(std.mem.find(u8, text.written(), "COMMIT") == null);
}

test "a dump of partitions gives them again" {
    try expectRoundTrip(
        \\CREATE TABLE city (id INTEGER PRIMARY KEY);
        \\INSERT INTO city VALUES (1), (2);
        \\CREATE TABLE m (id SERIAL, at DATE NOT NULL, name TEXT DEFAULT 'none', city INTEGER
        \\  REFERENCES city, PRIMARY KEY (id, at), CONSTRAINT pos CHECK (id > 0)) PARTITION BY
        \\  RANGE (at);
        \\CREATE TABLE m1 PARTITION OF m FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
        \\CREATE TABLE m2 PARTITION OF m FOR VALUES FROM ('2025-01-01') TO (MAXVALUE) PARTITION
        \\  BY LIST (id);
        \\CREATE TABLE m2a PARTITION OF m2 FOR VALUES IN (2, 8);
        \\CREATE TABLE m2b PARTITION OF m2 DEFAULT;
        \\CREATE INDEX by_name ON m (name DESC);
        \\CREATE INDEX lone ON ONLY m (city);
        \\CREATE INDEX of_one ON m1 (city);
        \\ALTER TABLE m1 ADD CHECK (length(name) < 100);
        \\ALTER TABLE m1 ALTER COLUMN name SET DEFAULT 'it''s';
        \\INSERT INTO m (at, name, city) VALUES ('2024-02-03', 'a', 1), ('2025-03-04', 'b', 2),
        \\  ('2026-05-05', 'c', NULL);
        \\CREATE TABLE h (id BIGINT, x TEXT) PARTITION BY HASH (id);
        \\CREATE TABLE h0 PARTITION OF h FOR VALUES WITH (MODULUS 1, REMAINDER 0);
        \\INSERT INTO h VALUES (1, 'x');
        \\CREATE TABLE names_m (id INTEGER, at DATE, FOREIGN KEY (id, at) REFERENCES m);
        \\INSERT INTO names_m VALUES (1, '2024-02-03');
        \\CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END';
        \\CREATE TRIGGER t BEFORE INSERT ON m FOR EACH ROW EXECUTE FUNCTION f();
        \\ALTER TABLE m2 DISABLE TRIGGER t;
        \\CREATE VIEW only_m AS SELECT m.id FROM ONLY m;
    );
}

test "triggers with tables, constraint triggers, and those of a view" {
    try expectRoundTrip(
        \\CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
        \\CREATE TABLE other (id INTEGER);
        \\CREATE VIEW v AS SELECT t.id, name FROM t JOIN other ON other.id = t.id;
        \\CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END';
        \\CREATE TRIGGER a AFTER UPDATE ON t REFERENCING OLD TABLE AS "old rows"
        \\  NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION f();
        \\CREATE CONSTRAINT TRIGGER b AFTER INSERT OR UPDATE OF name ON t FROM other
        \\  DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.id > 1) EXECUTE FUNCTION f('x');
        \\CREATE CONSTRAINT TRIGGER c AFTER DELETE ON t FOR EACH ROW EXECUTE FUNCTION f();
        \\CREATE TRIGGER d INSTEAD OF INSERT OR DELETE ON v FOR EACH ROW EXECUTE FUNCTION f();
        \\INSERT INTO t VALUES (1, 'x');
    );
}

test "triggers with functions that nobody has to write" {
    try expectRoundTrip(
        \\CREATE SCHEMA ext;
        \\CREATE EXTENSION moddatetime SCHEMA ext;
        \\CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, words TSVECTOR, at TIMESTAMP);
        \\CREATE TRIGGER a BEFORE UPDATE ON t FOR EACH ROW EXECUTE FUNCTION ext.moddatetime(at);
        \\CREATE TRIGGER b BEFORE INSERT OR UPDATE ON t FOR EACH ROW
        \\  EXECUTE FUNCTION tsvector_update_trigger(words, 'pg_catalog.simple', name);
    );
}
