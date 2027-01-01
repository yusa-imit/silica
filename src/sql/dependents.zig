//! What needs a type or a function: columns, domains, and the texts that the catalog keeps, such as
//! the query of a view, the DEFAULT of a column or the condition of an index. DROP has to ask.

const std = @import("std");
const Allocator = std.mem.Allocator;

const alter_table = @import("alter_table.zig");
const ast = @import("ast.zig");
const column_names = @import("column_names.zig");
const extension = @import("extension.zig");
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const domain_type = @import("domain_type.zig");
const Composite = composite_mod.Composite;
const composite_mod = @import("composite.zig");
const composite_type = @import("composite_type.zig");
const Domain = @import("domain.zig").Domain;
const hasInside = composite_mod.hasInside;
const hasName = @import("foreign_key.zig").hasTable;
const notice = @import("notice.zig");
const overload = @import("overload.zig");
const own_cast = @import("own_cast.zig");
const plpgsql = @import("plpgsql.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const stored_text = @import("stored_text.zig");
const Change = stored_text.Change;
const StoredText = stored_text.StoredText;
const system_operators = @import("system_operators.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const Target = @import("cast.zig").Target;
const trigram_function = @import("trigram_function.zig");
const typing = @import("typing.zig");

pub const UsingColumn = struct {
    table: []const u8,
    name: []const u8,
    is_array: bool,
    is_generated: bool,
    /// The generated columns of other types that read it.
    readers: []const []const u8,
};

/// What a column has of a type.
const Part = enum {
    /// It was made with the name of the type.
    name,
    /// Its values are some of the type, or have some inside, also by way of a domain.
    values,
};

/// The columns of a type, those of one table after each other.
pub fn columnsOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    part: Part,
) EngineError![]const UsingColumn {
    var columns: std.ArrayList(UsingColumn) = .empty;
    const tables = db.catalog.listTables(arena) catch |err| return Database.catalogError(err);
    for (tables) |table_name| {
        const table = db.catalog.getTable(table_name) catch |err| switch (err) {
            error.InvalidSchemaData => continue, // Nobody can read a damaged table.
            else => return Database.catalogError(err),
        };
        defer table.deinit(db.allocator);
        for (table.columns) |*column| {
            const own = switch (part) {
                .name => typeNameOf(.ofColumn(column)),
                .values => "",
            };
            const has_values = part == .values and hasInside(.ofColumn(column), name);
            if (!has_values and !std.mem.eql(u8, own, name)) continue;
            try columns.append(arena, .{
                .table = table_name,
                .name = try arena.dupe(u8, column.name),
                .is_array = column.column_type == .array,
                .is_generated = column.flags.is_generated,
                .readers = try readersOf(arena, &table, column.name, name),
            });
        }
    }
    return columns.items;
}

/// The generated columns that read a column and are of another type than the one with the name.
fn readersOf(
    arena: Allocator,
    table: *const TableInfo,
    read: []const u8,
    type_name: []const u8,
) Allocator.Error![]const []const u8 {
    var readers: std.ArrayList([]const u8) = .empty;
    for (table.columns) |*column| {
        if (!column_names.isIn(column.generated_expr, read)) continue;
        if (std.mem.eql(u8, typeNameOf(.ofColumn(column)), type_name)) continue;
        try readers.append(arena, try arena.dupe(u8, column.name));
    }
    return readers.items;
}

/// The name of a type that a DROP can remove, or an empty text.
fn typeNameOf(target: Target) []const u8 {
    const name = target.modifier.typeName();
    return if (name.len == 0) target.nameInExtension() orelse name else name;
}

/// The domains whose base is the type with the name.
pub fn domainsOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
) EngineError![]const *const Domain {
    var domains: std.ArrayList(*const Domain) = .empty;
    const entries = db.catalog.listEntries(arena, .domain) catch |err|
        return Database.catalogError(err);
    for (entries) |entry| {
        const found = db.catalog.findDomain(entry.name) catch |err| switch (err) {
            error.InvalidSchemaData => continue,
            else => return Database.catalogError(err),
        };
        const domain = found orelse continue;
        if (!std.mem.eql(u8, typeNameOf(domain.base), name)) continue;
        try domains.append(arena, domain);
    }
    return domains.items;
}

/// The composite types with a field of the type with the name.
pub fn compositesOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
) EngineError![]const *const Composite {
    var found: std.ArrayList(*const Composite) = .empty;
    const entries = db.catalog.listEntries(arena, .composite) catch |err|
        return Database.catalogError(err);
    for (entries) |entry| {
        const own = db.catalog.findComposite(entry.name) catch |err| switch (err) {
            error.InvalidSchemaData => continue,
            else => return Database.catalogError(err),
        };
        const composite = own orelse continue;
        for (composite.fields) |*field| {
            if (!std.mem.eql(u8, typeNameOf(field.type), name)) continue;
            try found.append(arena, composite);
            break;
        }
    }
    return found.items;
}

pub fn allTexts(db: *Database, arena: Allocator) EngineError![]const StoredText {
    return stored_text.all(&db.catalog, arena) catch |err| Database.catalogError(err);
}

/// What needs the objects that a DROP removes. It goes with them, or the DROP is refused.
pub const Dependents = struct {
    db: *Database,
    arena: *ast.AstArena,
    /// The types themselves, and the domains that are made of them.
    types: std.ArrayList([]const u8) = .empty,
    columns: std.ArrayList(UsingColumn) = .empty,
    /// Fields of composite types.
    fields: std.ArrayList(Field) = .empty,
    /// The functions that the DROP names. None of them keeps another one.
    functions: []const []const u8 = &.{},
    texts: std.ArrayList(stored_text.Owner) = .empty,
    /// The names of the entries of casts, see `own_cast.zig`.
    casts: std.ArrayList([]const u8) = .empty,
    reasons: std.ArrayList([]const u8) = .empty,

    pub const Field = struct { of: []const u8, name: []const u8 };

    pub fn isEmpty(self: *const Dependents) bool {
        return self.reasons.items.len == 0;
    }

    pub fn addOfType(self: *Dependents, name: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        for (try domainsOf(self.db, gpa, name)) |domain| try self.addDomain(domain.name, name);
        for (try columnsOf(self.db, gpa, name, .name)) |column| {
            if (try self.isOfView(&column)) {
                const owner: stored_text.Owner = .{ .materialized_view = column.table };
                try self.addTypedText(owner, name);
                continue;
            }
            try self.columns.append(gpa, column);
            const text = "column {s} of table {s} depends on type {s}{s}";
            const suffix = if (column.is_array) "[]" else "";
            const args = .{ column.name, column.table, name, suffix };
            try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, text, args));
            for (column.readers) |reader| try self.addReader(&column, reader);
        }
        for (try compositesOf(self.db, gpa, name)) |composite| {
            if (!hasName(self.types.items, composite.name)) try self.addFields(composite, name);
        }
        for (try allTexts(self.db, gpa)) |*text| {
            const parsed = try stored_text.parse(&self.db.catalog, self.arena, text) orelse
                continue;
            const names_it = for (parsed.parts.types.items) |part| {
                if (std.mem.eql(u8, part.text, name)) break true;
            } else false;
            if (!names_it) continue;
            if (text.owner == .domain_default) {
                try self.addDomain(text.owner.domain_default, name);
                continue;
            }
            if (text.owner.domainName()) |own| if (hasName(self.types.items, own)) continue;
            try self.addTypedText(text.owner, name);
        }
        for (try own_cast.usersOf(self.db, gpa, .{ .type = name })) |own| {
            const shown = try std.fmt.allocPrint(gpa, "{f}", .{schema.shown(name)});
            try self.addCast(own, "type", shown);
        }
    }

    fn addCast(
        self: *Dependents,
        own: *const own_cast.Cast,
        comptime kind: []const u8,
        needed: []const u8,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        const entry = try own_cast.entryName(gpa, own.source, own.target);
        if (hasName(self.casts.items, entry)) return;
        try self.casts.append(gpa, entry);
        const reason = "{f} depends on " ++ kind ++ " {s}";
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, .{ own, needed }));
        try self.addTextsWith(own);
    }

    /// The texts with a value that the cast changes. Only the types tell which ones do.
    pub fn addTextsWith(self: *Dependents, own: *const own_cast.Cast) EngineError!void {
        const gpa = self.arena.allocator();
        const entry = try own_cast.entryName(gpa, own.source, own.target);
        for (try allTexts(self.db, gpa)) |*text| {
            if (text.owner == .function and !text.is_expression) continue;
            const is_known = for (self.texts.items) |known| {
                if (std.meta.eql(known, text.owner)) break true;
            } else false;
            if (is_known) continue;
            const parsed = try stored_text.parse(&self.db.catalog, self.arena, text) orelse
                continue;
            var uses: typing.Uses = .{};
            var source = self.db.typeSource();
            source.uses = &uses;
            try read(self.db, self.arena, text, &parsed, source);
            const has_it = for (uses.casts.items) |used| {
                const name = try own_cast.entryName(gpa, used.source, used.target);
                if (std.mem.eql(u8, name, entry)) break true;
            } else false;
            if (!has_it) continue;
            try self.texts.append(gpa, text.owner);
            const reason = "{f} depends on {f}";
            try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, .{ text.owner, own }));
        }
    }

    /// The casts that call a function. `sign` is the function as PostgreSQL shows it.
    pub fn addCastsOf(self: *Dependents, name: []const u8, sign: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        for (try own_cast.usersOf(self.db, gpa, .{ .function = name })) |own| {
            try self.addCast(own, "function", sign);
        }
    }

    /// The fields of a composite type that are of the type with the name.
    fn addFields(
        self: *Dependents,
        composite: *const Composite,
        name: []const u8,
    ) Allocator.Error!void {
        const gpa = self.arena.allocator();
        for (composite.fields) |*field| {
            if (!std.mem.eql(u8, typeNameOf(field.type), name)) continue;
            try self.fields.append(gpa, .{ .of = composite.name, .name = field.name });
            const text = "column {s} of composite type {s} depends on type {s}{s}";
            const suffix = if (field.type.column_type == .array) "[]" else "";
            const args = .{ field.name, composite.name, name, suffix };
            try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, text, args));
        }
    }

    /// Adds a generated column that reads `column`.
    fn addReader(
        self: *Dependents,
        column: *const UsingColumn,
        reader: []const u8,
    ) Allocator.Error!void {
        for (self.columns.items) |*other| {
            if (!std.mem.eql(u8, other.table, column.table)) continue;
            if (std.mem.eql(u8, other.name, reader)) return;
        }
        const gpa = self.arena.allocator();
        try self.columns.append(gpa, .{
            .table = column.table,
            .name = reader,
            .is_array = false,
            .is_generated = true,
            .readers = &.{},
        });
        const text = "column {s} of table {s} depends on column {s} of table {s}";
        const args = .{ reader, column.table, column.name, column.table };
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, text, args));
    }

    /// Such a view cannot lose a column.
    fn isOfView(self: *Dependents, column: *const UsingColumn) EngineError!bool {
        return self.db.catalog.hasEntry(.materialized_view, column.table) catch |err|
            return Database.catalogError(err);
    }

    /// `f(integer,text)`
    fn signOf(self: *Dependents, name: []const u8) EngineError![]const u8 {
        const gpa = self.arena.allocator();
        const shown = try std.fmt.allocPrint(gpa, "{f}", .{schema.shown(name)});
        const function = self.db.catalog.getFunction(name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else shown;
        return plpgsql.signOf(gpa, shown, function.arguments());
    }

    fn addTypedText(
        self: *Dependents,
        owner: stored_text.Owner,
        name: []const u8,
    ) EngineError!void {
        if (self.hasText(owner)) return;
        const gpa = self.arena.allocator();
        try self.texts.append(gpa, owner);
        const reason = "{s} depends on type {f}";
        if (owner != .function) {
            const args = .{ try std.fmt.allocPrint(gpa, "{f}", .{owner}), schema.shown(name) };
            return self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, args));
        }
        const sign = try self.signOf(owner.function);
        const shown = try std.fmt.allocPrint(gpa, "function {s}", .{sign});
        const args = .{ shown, schema.shown(name) };
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, args));
        try self.addCallsOf(owner.function, sign);
        try self.addCastsOf(owner.function, sign);
    }

    /// A domain that needs the type with the name.
    fn addDomain(self: *Dependents, domain: []const u8, name: []const u8) EngineError!void {
        if (hasName(self.types.items, domain)) return;
        const gpa = self.arena.allocator();
        try self.types.append(gpa, domain);
        const reason = "type {s} depends on type {s}";
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, .{ domain, name }));
        try self.addOfType(domain);
    }

    /// The texts that call a function. `sign` is the function as PostgreSQL shows it.
    ///
    /// What the statements of another function call counts for nothing, as in PostgreSQL, which
    /// does not read them either.
    pub fn addCallsOf(self: *Dependents, name: []const u8, sign: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        for (try allTexts(self.db, gpa)) |*text| {
            if (text.owner == .function and !text.is_expression) continue;
            const parsed = try stored_text.parse(&self.db.catalog, self.arena, text) orelse
                continue;
            if (try callsIt(self.db, self.arena, text, &parsed, name)) {
                try self.addText(text.owner, sign);
            }
        }
    }

    fn callsIt(
        db: *Database,
        arena: *ast.AstArena,
        text: *const StoredText,
        parsed: *const stored_text.Parsed,
        name: []const u8,
    ) EngineError!bool {
        var is_open = false;
        const search: Calls = .{ .name = name, .is_open = &is_open };
        const is_found = switch (parsed.root) {
            .expr => |expr| rewrite.any(search, *const ast.Expr, expr),
            .stmts => |stmts| rewrite.any(search, []const ast.Stmt, stmts),
        };
        if (is_found or !is_open) return is_found;
        return for (try callsIn(db, arena, text, parsed)) |*call| {
            if (std.mem.eql(u8, call.function, name)) break true;
        } else false;
    }

    /// The functions of a user that a text calls.
    pub fn callsIn(
        db: *Database,
        arena: *ast.AstArena,
        text: *const StoredText,
        parsed: *const stored_text.Parsed,
    ) EngineError![]const typing.Uses.Call {
        var uses: typing.Uses = .{};
        var source = db.typeSource();
        source.uses = &uses;
        try read(db, arena, text, parsed, source);
        return uses.calls.items;
    }

    const Calls = struct {
        /// The one in the catalog.
        name: []const u8,
        /// Gets true for a call that means one of several functions with the name.
        is_open: *bool,

        pub const enters_queries = true;

        pub fn holds(self: Calls, expr: *const ast.Expr) ?bool {
            return switch (expr.*) {
                inline .function_call, .window_function => |*call| self.isIt(
                    call.name,
                    call.overload,
                ),
                else => null,
            };
        }

        pub fn holdsForTable(self: Calls, table: *const ast.TableRef) ?bool {
            return switch (table.*) {
                .table_function => |*call| self.isIt(call.name, call.overload),
                else => null,
            };
        }

        fn isIt(self: Calls, called: []const u8, chosen: ast.Overload) ?bool {
            if (!std.ascii.eqlIgnoreCase(called, overload.nameOf(self.name))) return null;
            if (chosen == .open) self.is_open.* = true;
            const is_it = chosen != .open and
                std.ascii.eqlIgnoreCase(chosen.nameFor(called), self.name);
            return if (is_it) true else null;
        }
    };

    pub fn addText(self: *Dependents, owner: stored_text.Owner, sign: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        if (self.hasText(owner)) return;
        if (owner == .function and hasName(self.functions, owner.function)) return;
        try self.texts.append(gpa, owner);
        const own = if (owner == .function)
            try std.fmt.allocPrint(gpa, "function {s}", .{try self.signOf(owner.function)})
        else
            try std.fmt.allocPrint(gpa, "{f}", .{owner});
        const reason = "{s} depends on function {s}";
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, .{ own, sign }));
    }

    /// The texts with an operator of `pg_trgm`. Only the types tell what `%` and `<->` are.
    pub fn addOperatorsOf(self: *Dependents) EngineError!void {
        const gpa = self.arena.allocator();
        for (try allTexts(self.db, gpa)) |*text| {
            if (std.mem.findAny(u8, text.sql, "%<") == null) continue;
            const parsed = try stored_text.parse(&self.db.catalog, self.arena, text) orelse
                continue;
            var operators: std.ArrayList([]const u8) = .empty;
            var source = self.db.typeSource();
            source.operators = &operators;
            try read(self.db, self.arena, text, &parsed, source);
            for (operators.items) |name| {
                const sign = trigram_function.signOf(name).?;
                const reason = "{f} depends on operator {s}(text,text)";
                try self.texts.append(gpa, text.owner);
                const args = .{ text.owner, sign };
                try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, args));
                break;
            }
        }
    }

    /// The texts that read a field of a composite type.
    pub fn addUsesOf(self: *Dependents, composite: []const u8, name: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        for (try allTexts(self.db, gpa)) |*text| {
            const reading = try fieldsIn(self.db, self.arena, text, name) orelse continue;
            for (reading.fields) |*field| {
                if (!std.mem.eql(u8, field.of, composite)) continue;
                if (!std.mem.eql(u8, field.name, name)) continue;
                try self.texts.append(gpa, text.owner);
                const reason = "{f} depends on column {s} of composite type {s}";
                const args = .{ text.owner, name, composite };
                try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, args));
                break;
            }
        }
    }

    pub const FieldReading = struct {
        parsed: stored_text.Parsed,
        fields: []const typing.Uses.Field,
    };

    /// The fields that a text reads. Null if nothing in it can be the one with the name.
    pub fn fieldsIn(
        db: *Database,
        arena: *ast.AstArena,
        text: *const StoredText,
        name: []const u8,
    ) EngineError!?FieldReading {
        // As in PostgreSQL, nobody looks into the statements of a function.
        if (text.owner == .function and !text.is_expression) return null;
        const parsed = try stored_text.parse(&db.catalog, arena, text) orelse return null;
        const is_there = for (parsed.parts.columns.items) |*part| {
            if (std.mem.eql(u8, part.text, name)) break true;
        } else false;
        if (!is_there) return null;
        var uses: typing.Uses = .{};
        var source = db.typeSource();
        source.uses = &uses;
        try read(db, arena, text, &parsed, source);
        return .{ .parsed = parsed, .fields = uses.fields.items };
    }

    /// Goes through the types of a text for what `source` notes, as far as somebody can still read
    /// it.
    fn read(
        db: *Database,
        arena: *ast.AstArena,
        text: *const StoredText,
        parsed: *const stored_text.Parsed,
        source: typing.Source,
    ) EngineError!void {
        const found = switch (parsed.root) {
            .expr => |expr| found: {
                const place = placeOf(text.owner);
                const table = if (place) |own| try db.openTable(own.table) else null;
                defer if (table) |*own| own.deinit(db.allocator);
                const columns = if (table) |*own|
                    try db.rowColumns(arena.allocator(), own, place.?.row_names)
                else
                    try valueOf(db, arena, text.owner);
                break :found typing.noteIn(arena, source, expr, columns);
            },
            .stmts => |stmts| found: {
                if (stmts.len != 1) return;
                const query: ast.Stmt = switch (stmts[0]) {
                    .create_view => |*view| .{ .select = view.select },
                    .select => stmts[0],
                    else => return,
                };
                break :found typing.noteOf(arena, source, query);
            },
        };
        found catch |err| if (err == error.OutOfMemory) return error.OutOfMemory;
    }

    /// The table that an expression can read, if there is one.
    fn placeOf(
        owner: stored_text.Owner,
    ) ?struct { table: []const u8, row_names: []const []const u8 = &.{} } {
        return switch (owner) {
            .default, .generated, .check, .policy => |of| .{ .table = of.table },
            .index => |of| .{ .table = of.table },
            .partition_key => |of| .{ .table = of.table },
            .trigger => |trigger| .{ .table = trigger.table, .row_names = &.{ "new", "old" } },
            .view, .view_default, .materialized_view => null,
            .function, .domain_default, .domain_check => null,
        };
    }

    /// What the condition of a domain reads.
    fn valueOf(
        db: *Database,
        arena: *ast.AstArena,
        owner: stored_text.Owner,
    ) EngineError![]const typing.Column {
        if (owner != .domain_check) return &.{};
        const found = db.catalog.findDomain(owner.domain_check.domain) catch |err|
            return Database.catalogError(err);
        const column = domain_type.valueColumn((found orelse return &.{}).base);
        const table = domain_type.tableOf(&.{column});
        return db.rowColumns(arena.allocator(), &table, &.{});
    }

    /// The indexes with an operator class of an extension.
    pub fn addIndexesOf(self: *Dependents, wanted: []const u8) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        const tables = db.catalog.listTables(gpa) catch |err| return Database.catalogError(err);
        for (tables) |table_name| {
            const table = try db.openTable(table_name);
            defer table.deinit(db.allocator);
            for (table.indexLists()) |indexes| for (indexes) |*index| for (index.classes) |name| {
                if (self.hasIndex(index.index_name)) break;
                const class = system_operators.find(index.index_type, name) orelse continue;
                if (!std.mem.eql(u8, class.extension orelse continue, wanted)) continue;
                const owner: stored_text.Owner = .{ .index = .{
                    .table = table_name,
                    .name = try gpa.dupe(u8, index.index_name),
                    .expression = null,
                } };
                const reason = "{f} depends on operator class {s} for access method {t}";
                const args = .{ owner, class.name, class.method };
                try self.texts.append(gpa, owner);
                try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, args));
                break;
            };
        }
    }

    fn hasIndex(self: *const Dependents, name: []const u8) bool {
        return for (self.texts.items) |owner| {
            if (owner == .index and std.mem.eql(u8, owner.index.name, name)) break true;
        } else false;
    }

    fn hasText(self: *const Dependents, owner: stored_text.Owner) bool {
        return for (self.texts.items) |known| {
            if (std.meta.eql(known, owner)) break true;
            if (known != .materialized_view or owner != .materialized_view) continue;
            if (std.mem.eql(u8, known.materialized_view, owner.materialized_view)) break true;
            // An index has several texts, its expressions and its condition.
        } else owner == .index and self.hasIndex(owner.index.name);
    }

    /// `kind` and `names` are what the statement names.
    pub fn dropOrRefuse(
        self: *Dependents,
        kind: []const u8,
        names: []const []const u8,
        is_cascade: bool,
    ) EngineError!void {
        if (self.reasons.items.len == 0) return;
        if (!is_cascade) return self.refuse(kind, names);
        try self.tell();
        try self.drop();
    }

    fn refuse(self: *Dependents, kind: []const u8, names: []const []const u8) EngineError {
        const db = self.db;
        const code = EngineError.DependentObjects;
        const one = "cannot drop {s} {s}" ++ relation.others_depend ++ "it";
        const several = "cannot drop desired object(s)" ++ relation.others_depend ++ "them";
        const err = if (names.len == 1)
            db.fail(code, names[0], one, .{ kind, names[0] })
        else
            db.fail(code, "", several, .{});
        try relation.explain(db, self.arena.allocator(), self.reasons.items);
        return err;
    }

    fn tell(self: *Dependents) EngineError!void {
        for (self.reasons.items) |reason| {
            const what = reason[0..std.mem.findLast(u8, reason, " depends on ").?];
            try notice.tellCascade(self.db, what);
        }
    }

    pub fn drop(self: *Dependents) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        var working: std.ArrayList([]const u8) = .empty;
        for (try relation.viewsOf(db, self.arena)) |*view| {
            if (try self.canRead(view.name)) try working.append(gpa, view.name);
        }

        for (self.casts.items) |name| own_cast.forget(&db.catalog, name) catch |err|
            return Database.catalogError(err);

        var gone: std.ArrayList([]const u8) = .empty;
        for (self.texts.items) |owner| switch (owner) {
            .view, .materialized_view => |name| {
                if (!hasName(gone.items, name)) try gone.append(gpa, name);
            },
            else => try self.dropOwner(owner),
        };
        try relation.dropViews(db, self.arena, gone.items);
        // A generated column can read one of the others, but no other generated one.
        for ([_]bool{ true, false }) |is_generated| for (self.columns.items) |column| {
            if (column.is_generated != is_generated) continue;
            try self.dropColumn(column.table, column.name);
        };

        for (self.fields.items) |*field| {
            try composite_type.dropField(db, self.arena, field.of, field.name);
        }

        // The views that read one of the columns.
        gone.clearRetainingCapacity();
        for (working.items) |view| {
            const is_there = try relation.kindOf(db, view) != null;
            if (is_there and !try self.canRead(view)) try gone.append(gpa, view);
        }
        try relation.dropViews(db, self.arena, gone.items);
    }

    fn canRead(self: *Dependents, view: []const u8) EngineError!bool {
        const query = self.db.catalog.viewQuery(self.arena, view) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        const stmt: ast.Stmt = .{ .select = (query orelse return false).* };
        _ = self.db.typedStatement(self.arena, stmt) catch |err|
            return if (err == error.OutOfMemory) err else false;
        return true;
    }

    fn dropColumn(self: *Dependents, table_name: []const u8, name: []const u8) EngineError!void {
        const table = try self.db.openTable(table_name);
        defer table.deinit(self.db.allocator);
        const part: ast.DroppedPart = .{ .name = name, .if_exists = true, .cascade = true };
        try alter_table.dropColumn(self.db, self.arena, &table, &part);
    }

    fn dropOwner(self: *Dependents, owner: stored_text.Owner) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        switch (owner) {
            .generated => |of| try self.dropColumn(of.table, of.name),
            .check => |of| {
                const table = try db.openTable(of.table);
                defer table.deinit(db.allocator);
                try constraint_mod.drop(db, gpa, &table, &.{ .name = of.name, .if_exists = true });
            },
            .index => |of| {
                const names = &[_][]const u8{of.name};
                try relation.dropIndexes(db, gpa, &.{ .names = names, .if_exists = true });
            },
            .partition_key => |of| {
                const names = &[_][]const u8{of.table};
                const stmt: ast.DropStmt = .{ .names = names, .if_exists = true, .cascade = true };
                try relation.drop(db, self.arena, .table, &stmt);
            },
            .default, .view_default, .domain_check, .domain_default => {
                stored_text.replace(&db.catalog, gpa, owner, "") catch |err|
                    return Database.catalogError(err);
            },
            .policy => |of| db.catalog.dropPolicy(of.table, of.name, true) catch |err|
                return Database.catalogError(err),
            .trigger => |trigger| db.catalog.dropTrigger(trigger) catch |err|
                return Database.catalogError(err),
            .function => |name| db.catalog.dropFunction(name, true) catch |err|
                return Database.catalogError(err),
            // SAFETY: `drop` has the views together.
            .view, .materialized_view => unreachable,
        }
    }
};

/// Changes parts of a text that the catalog keeps.
pub fn replaceParts(
    db: *Database,
    arena: Allocator,
    text: *const StoredText,
    changes: []Change,
) EngineError!void {
    if (changes.len == 0) return;
    switch (text.owner) {
        .policy, .trigger, .function => {
            const why = "{f} has the old name in its text, so it has to be dropped first";
            return db.refuse("2BP01", "", why, .{text.owner});
        },
        else => {},
    }
    const sql = try stored_text.changed(arena, text.sql, changes);
    stored_text.replace(&db.catalog, arena, text.owner, sql) catch |err|
        return Database.catalogError(err);
}
