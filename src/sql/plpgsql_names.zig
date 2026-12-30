//! Finds the variables in the SQL of a function in PL/pgSQL.
//!
//! A name in SQL is a column if one of the tables has it, and a variable otherwise. If both have
//! it, the statement is refused, as in PostgreSQL. A name that stands for a variable gets a name
//! that nothing else can have. The value of an expression is then computed over a row that has
//! these names, and a statement gets the values themselves in their places, so that it can find
//! its rows in an index.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const Target = cast.Target;
const Composite = @import("composite.zig").Composite;
const TypeModifier = @import("catalog.zig").TypeModifier;
const cursor = @import("cursor.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const parser_mod = @import("parser.zig");
const Parser = parser_mod.Parser;
const rewrite = @import("rewrite.zig");
const slot_mark = @import("select_plan.zig").slot_mark;
const system_function = @import("system_function.zig");
const tree = @import("plpgsql_tree.zig");
const typing = @import("typing.zig");

/// A variable that SQL reads.
pub const Use = struct {
    /// Its place in the body.
    variable: u32,
    /// The column, or null for the record as a whole and for what is no record.
    field: ?u32 = null,
    type: Target,
    /// Those of the record as a whole.
    columns: ?[]const typing.Column = null,
};

/// SQL whose variables are found.
pub const Found = struct {
    code: Code,
    /// The variables in the order of their names here.
    uses: []const Use,
    names: []const []const u8,
    /// The function that gives the text of an expression whose value is the number of an object,
    /// such as a table.
    text_function: ?[]const u8 = null,

    pub const Code = union(enum) {
        expr: *const Expr,
        /// A record as a whole.
        record: u32,
        statement: ast.Stmt,
    };
};

/// What a variable is now.
pub const Known = union(enum) {
    plain: Target,
    /// The columns of a record, or null if it has none yet.
    record: ?[]const typing.Column,
};

pub const Finder = struct {
    db: *Database,
    arena: *ast.AstArena,
    body: *const tree.Body,
    /// By the places of the variables.
    known: []const Known,
    /// The composite types of those that are records with one, by the places too.
    row_types: []const ?*const Composite,
    /// How many of the first variables are parameters, which have a number too.
    parameter_count: usize,
    sql: *const tree.Sql,
    /// The names of the trigger for the rows of its statement.
    transition: ast.TransitionNames,
    items: std.ArrayList(typing.Variables.Variable) = .empty,
    /// For each of `items`.
    uses: std.ArrayList(Use) = .empty,

    pub const Error = EngineError;
    pub const enters_queries = true;

    pub fn find(self: *Finder) EngineError!Found {
        const gpa = self.arena.allocator();
        const parsed = try self.parse();
        try self.addVariables();
        if (parsed == .expr) if (self.recordNamed(rewrite.bare(parsed.expr))) |variable| {
            return .{ .code = .{ .record = variable }, .uses = &.{}, .names = &.{} };
        };

        // What needs the columns of a record gets them.
        const whole: Found.Code = switch (parsed) {
            .expr => |given| .{ .expr = try self.expr(given) },
            .statement => |stmt| .{ .statement = try rewrite.map(gpa, self, ast.Stmt, stmt) },
            .record => unreachable, // `parse` gives none.
        };
        var variables: typing.Variables = .{
            .arena = gpa,
            .items = self.items.items,
            .conflict = self.body.conflict,
        };
        const source = self.db.typeSource();
        const search = switch (whole) {
            .expr => |given| typing.findVariables(
                self.arena,
                source,
                .{ .expr = given },
                &variables,
            ),
            .statement => |stmt| typing.findVariables(
                self.arena,
                source,
                .{ .statement = stmt },
                &variables,
            ),
            .record => unreachable,
        };
        search catch |err| return self.typingError(err, variables.wrong_name);

        var renamer: Renamer = .{ .finder = self, .variables = &variables };
        const code: Found.Code = switch (whole) {
            .expr => |given| .{ .expr = try renamer.expr(given) },
            .statement => |stmt| .{ .statement = try rewrite.map(gpa, &renamer, ast.Stmt, stmt) },
            .record => unreachable,
        };
        const found: Found = .{
            .code = code,
            .uses = renamer.uses.items,
            .names = renamer.names.items,
        };
        return if (code == .expr) self.withTypes(found) else found;
    }

    fn typingError(self: *Finder, err: typing.Error, name: []const u8) EngineError {
        if (err != error.AmbiguousVariable) return self.db.typingError(err);
        const refused = "column reference \"{s}\" is ambiguous";
        const failed = self.db.refuse("42702", "", refused, .{name});
        const text = "It could refer to either a PL/pgSQL variable or a table column.";
        self.db.detail.explain(text, .{});
        return failed;
    }

    /// Reads the tokens again, with the types that are there now.
    fn parse(self: *Finder) EngineError!Found.Code {
        const gpa = self.arena.allocator();
        var parser: Parser = .{
            .source = self.body.source,
            .folded = null,
            .written = self.body.source,
            .tokens = self.sql.tokens,
            .pos = 0,
            .arena = self.arena,
            .infra_alloc = gpa,
            .errors = .empty,
            .bind_param_index = 0,
            .uses_numbered_params = false,
            .catalog = &self.db.catalog,
            .path = self.db.catalog.path,
            .transition = self.transition,
        };
        return self.parseCode(&parser) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const why = try parser.failure(gpa);
            const failed = EngineError.ParseError;
            self.db.detail.set(failed, why.sqlstate, null, "{s}", .{why.message});
            return failed;
        };
    }

    fn parseCode(self: *Finder, parser: *Parser) Parser.Error!Found.Code {
        switch (self.sql.kind) {
            .expression => return .{ .expr = try parser.parseExpr(0) },
            .query => {
                const gpa = self.arena.allocator();
                const select = try gpa.create(ast.SelectStmt);
                select.* = try parser.parseSelect();
                const given = try gpa.create(Expr);
                given.* = .{ .subquery = select };
                return .{ .expr = given };
            },
            .statement => return .{ .statement = (try parser.parseStatement()).? },
        }
    }

    /// The types that go together in an expression, as `typing.shareTypes` has them for a
    /// statement when it runs.
    fn withTypes(self: *Finder, found: Found) EngineError!Found {
        const columns = try variableColumns(self.arena.allocator(), &found);
        const source = self.db.typeSource();
        const typed = typing.shareTypesIn(self.arena, source, found.code.expr, columns) catch |err|
            return self.db.typingError(err);
        // What is wrong with it is an error once it runs.
        const own = typing.typeWith(self.arena, source, typed, columns) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else null;
        return .{
            .code = .{ .expr = typed },
            .uses = found.uses,
            .names = found.names,
            .text_function = if (own) |target| system_function.textFunction(target) else null,
        };
    }

    // ── Variables ──

    fn addVariables(self: *Finder) Allocator.Error!void {
        const gpa = self.arena.allocator();
        var next: ?*const tree.Scope = self.sql.scope;
        while (next) |scope| : (next = scope.outer) {
            var i = scope.names.items.len;
            while (i > 0) {
                i -= 1;
                const own = &scope.names.items[i];
                switch (self.known[own.variable]) {
                    .plain => |target| {
                        try self.add(scope.label, own.name, .{
                            .variable = own.variable,
                            .type = target,
                        });
                    },
                    .record => |columns| {
                        try self.addRecord(scope.label, own.name, own.variable, columns);
                    },
                }
            }
        }
        for (0..self.parameter_count) |i| {
            const name = try numberName(gpa, i);
            switch (self.known[i]) {
                .plain => |target| {
                    try self.add("", name, .{ .variable = @intCast(i), .type = target });
                },
                .record => |columns| try self.addRecord("", name, @intCast(i), columns),
            }
        }
    }

    fn addRecord(
        self: *Finder,
        label: []const u8,
        name: []const u8,
        variable: u32,
        columns: ?[]const typing.Column,
    ) Allocator.Error!void {
        const gpa = self.arena.allocator();
        const own: Target = .{
            .column_type = .record,
            .modifier = .{ .composite = self.row_types[variable] },
        };
        const whole: Use = .{ .variable = variable, .type = own, .columns = columns };
        try self.add(label, name, whole);
        for (columns orelse &.{}, 0..) |*column, field| {
            try self.items.append(gpa, .{
                .qualifier = name,
                .name = column.name,
                .is_field = true,
                .type = column.type,
            });
            try self.uses.append(gpa, .{
                .variable = variable,
                .field = @intCast(field),
                .type = column.type,
            });
        }
    }

    fn add(self: *Finder, label: []const u8, name: []const u8, use: Use) Allocator.Error!void {
        const gpa = self.arena.allocator();
        try self.items.append(gpa, .{ .qualifier = label, .name = name, .type = use.type });
        try self.uses.append(gpa, use);
    }

    /// The name of a parameter by its number, `$1`.
    fn numberName(arena: Allocator, index: usize) Allocator.Error![]const u8 {
        return std.fmt.allocPrint(arena, "${d}", .{index + 1});
    }

    /// The record that an expression names, or null for anything else.
    fn recordNamed(self: *const Finder, value: *const Expr) ?u32 {
        if (self.recordStar(value)) |variable| return variable;
        if (value.* != .column_ref or value.column_ref.prefix != null) return null;
        return self.recordCalled(value.column_ref.name);
    }

    /// The record of `record.*`.
    fn recordStar(self: *const Finder, value: *const Expr) ?u32 {
        if (value.* != .column_ref) return null;
        const name = value.column_ref;
        if (!std.mem.eql(u8, name.name, "*")) return null;
        return self.recordCalled(name.prefix orelse return null);
    }

    fn columnsOf(self: *Finder, variable: u32) EngineError![]const typing.Column {
        if (self.known[variable].record) |columns| return columns;
        const name = self.body.variables[variable].name;
        const failed = self.db.refuse("55000", "", "record \"{s}\" is not assigned yet", .{name});
        const text = "The tuple structure of a not-yet-assigned record is indeterminate.";
        self.db.detail.explain(text, .{});
        return failed;
    }

    // ── Records as a whole ──

    /// The columns of a record as expressions.
    fn fieldsOf(self: *Finder, variable: u32) EngineError![]const *const Expr {
        const gpa = self.arena.allocator();
        const columns = try self.columnsOf(variable);
        const fields = try gpa.alloc(*const Expr, columns.len);
        for (fields, columns) |*field, *column| {
            const own = try gpa.create(Expr);
            const record = self.body.variables[variable].name;
            own.* = .{ .column_ref = .{ .prefix = record, .name = column.name } };
            field.* = own;
        }
        return fields;
    }

    pub fn expr(self: *Finder, from: *const Expr) EngineError!*const Expr {
        const gpa = self.arena.allocator();
        const to = try gpa.create(Expr);
        if (self.recordStar(from)) |variable| {
            // `NEW.*` is `NEW` where one value stands.
            to.* = .{ .column_ref = .{ .name = self.body.variables[variable].name } };
            return to;
        }
        switch (from.*) {
            .bind_parameter => |i| {
                if (i >= self.parameter_count) {
                    return self.db.refuse("42P02", "", "there is no parameter ${d}", .{i + 1});
                }
                to.* = .{ .column_ref = .{ .name = try numberName(gpa, i) } };
                return to;
            },
            // `($1).city`
            .field => |field| if (field.row.* == .bind_parameter) {
                const i = field.row.bind_parameter;
                if (i < self.parameter_count and self.known[i] == .record) {
                    to.* = .{ .column_ref = .{
                        .prefix = try numberName(gpa, i),
                        .name = field.name,
                        .is_field = true,
                    } };
                    return to;
                }
            },
            .function_call => |*call| if (try self.cursorNamed(from)) |variable| {
                const arguments = try gpa.dupe(*const Expr, call.args);
                arguments[0] = variable;
                to.* = from.*;
                to.function_call.args = arguments;
                return to;
            },
            .row_constructor => |fields| if (try self.rowOfValues(fields)) |all| {
                to.* = .{ .row_constructor = all };
                return to;
            },
            // The elements of TG_ARGV begin at 0.
            .array_subscript => |subscript| if (isArguments(subscript.array)) {
                const places = try gpa.dupe(ast.ArrayPlace, subscript.places);
                for (places) |*place| {
                    if (place.first) |first| place.first = try self.afterOne(first);
                    if (place.last) |last| place.last = try self.afterOne(last);
                }
                to.* = .{ .array_subscript = .{ .array = subscript.array, .places = places } };
                return to;
            },
            else => {},
        }
        return rewrite.children(gpa, self, from);
    }

    /// What stands for the name in WHERE CURRENT OF if that is a variable. It is one also where a
    /// column has the name.
    fn cursorNamed(self: *Finder, call: *const Expr) Allocator.Error!?*const Expr {
        const name = cursor.nameIn(call) orelse return null;
        const variable = self.sql.scope.find("", name) orelse return null;
        const known = self.known[variable];
        const is_cursor = known == .plain and known.plain.column_type == .text and
            known.plain.modifier.precision == TypeModifier.cursor;
        if (!is_cursor) return null;
        const gpa = self.arena.allocator();
        const own_name = try std.fmt.allocPrint(gpa, "\x01cursor {s}", .{name});
        try self.add("", own_name, .{ .variable = variable, .type = known.plain });
        const reference = try gpa.create(Expr);
        reference.* = .{ .column_ref = .{ .name = own_name } };
        return reference;
    }

    /// `place + 1`
    fn afterOne(self: *Finder, place: *const Expr) EngineError!*const Expr {
        const gpa = self.arena.allocator();
        const one = try gpa.create(Expr);
        one.* = .{ .integer_literal = 1 };
        const sum = try gpa.create(Expr);
        sum.* = .{ .binary_op = .{ .op = .add, .left = try self.expr(place), .right = one } };
        return sum;
    }

    fn isArguments(value: *const Expr) bool {
        return value.* == .column_ref and value.column_ref.prefix == null and
            std.ascii.eqlIgnoreCase(value.column_ref.name, "tg_argv");
    }

    /// `VALUES (1, NEW.*)` and `ROW(NEW.*)` have the columns of the record. Null if none of the
    /// values is like that.
    pub fn rowOfValues(
        self: *Finder,
        values: []const *const Expr,
    ) EngineError!?[]const *const Expr {
        const has_record = for (values) |value| {
            if (self.recordStar(value) != null) break true;
        } else false;
        if (!has_record) return null;
        const gpa = self.arena.allocator();
        var list: std.ArrayList(*const Expr) = .empty;
        for (values) |value| {
            if (self.recordStar(value)) |variable| {
                try list.appendSlice(gpa, try self.fieldsOf(variable));
            } else try list.append(gpa, try self.expr(value));
        }
        return list.items;
    }

    /// `SELECT NEW.*` has the columns of the record.
    pub fn resultColumns(
        self: *Finder,
        items: []const ast.ResultColumn,
    ) EngineError!?[]const ast.ResultColumn {
        const has_record = for (items) |item| {
            if (item == .table_all_columns and self.isRecord(item.table_all_columns)) break true;
        } else false;
        if (!has_record) return null;
        const gpa = self.arena.allocator();
        var list: std.ArrayList(ast.ResultColumn) = .empty;
        for (items) |item| {
            if (item == .table_all_columns) if (self.recordCalled(item.table_all_columns)) |own| {
                for (try self.fieldsOf(own)) |field| try list.append(gpa, .{
                    .expr = .{ .value = field, .alias = field.column_ref.name },
                });
                continue;
            };
            try list.append(gpa, try rewrite.map(gpa, self, ast.ResultColumn, item));
        }
        return list.items;
    }

    fn isRecord(self: *const Finder, name: []const u8) bool {
        return self.recordCalled(name) != null;
    }

    fn recordCalled(self: *const Finder, name: []const u8) ?u32 {
        const variable = self.sql.scope.find("", name) orelse return null;
        return if (self.known[variable] == .record) variable else null;
    }
};

/// Gives the variables their names.
const Renamer = struct {
    finder: *Finder,
    variables: *const typing.Variables,
    uses: std.ArrayList(Use) = .empty,
    names: std.ArrayList([]const u8) = .empty,

    pub const Error = EngineError;
    pub const enters_queries = true;

    pub fn expr(self: *Renamer, from: *const Expr) EngineError!*const Expr {
        const finder = self.finder;
        const gpa = finder.arena.allocator();
        const place = self.variables.uses.get(from) orelse {
            try self.checkField(from);
            return rewrite.children(gpa, self, from);
        };
        const use = finder.uses.items[place];
        const index = for (self.uses.items, 0..) |*known, i| {
            if (known.variable == use.variable and std.meta.eql(known.field, use.field)) break i;
        } else index: {
            try self.uses.append(gpa, use);
            const number = self.names.items.len;
            const name = try std.fmt.allocPrint(gpa, .{slot_mark} ++ "v{d}", .{number});
            try self.names.append(gpa, name);
            break :index self.names.items.len - 1;
        };
        const to = try gpa.create(Expr);
        to.* = .{ .column_ref = .{ .name = self.names.items[index] } };
        return to;
    }

    /// A name behind that of a record has to be one of its columns.
    fn checkField(self: *Renamer, from: *const Expr) EngineError!void {
        if (from.* != .column_ref) return;
        const record = from.column_ref.prefix orelse return;
        const variable = self.finder.recordCalled(record) orelse return;
        _ = try self.finder.columnsOf(variable);
        const text = "record \"{s}\" has no field \"{s}\"";
        return self.finder.db.refuse("42703", "", text, .{ record, from.column_ref.name });
    }

    pub fn resultColumn(
        self: *Renamer,
        from: ast.ResultColumn,
        copy: ast.ResultColumn,
    ) ast.ResultColumn {
        _ = self;
        return withName(from, copy);
    }
};

/// A result has the name of what the statement says, and not of the value in its place.
fn withName(from: ast.ResultColumn, copy: ast.ResultColumn) ast.ResultColumn {
    if (from != .expr or from.expr.alias != null) return copy;
    const name = ast.outputName(from.expr.value);
    if (std.mem.eql(u8, name, ast.outputName(copy.expr.value))) return copy;
    return .{ .expr = .{ .value = copy.expr.value, .alias = name } };
}

/// The variables that something names, as columns that it can read.
fn variableColumns(arena: Allocator, found: *const Found) Allocator.Error![]const typing.Column {
    const columns = try arena.alloc(typing.Column, found.uses.len);
    for (columns, found.uses, found.names) |*column, *use, name| {
        column.* = .{ .name = name, .type = use.type, .fields = use.columns };
    }
    return columns;
}

/// The type of the value that an expression has given. The value alone does not tell whether it is
/// an INTEGER or a BIGINT.
pub fn typeOf(
    db: *Database,
    arena: *ast.AstArena,
    found: *const Found,
    value: Value,
) Allocator.Error!Target {
    if (value == .@"enum") return .{ .column_type = .text };
    const own: Target = .ofValue(value);
    if (found.code != .expr) return own;
    const columns = try variableColumns(arena.allocator(), found);
    const known = typing.typeWith(arena, db.typeSource(), found.code.expr, columns) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else own;
    return if (known.column_type == own.column_type) known else own;
}

/// Writes values in the places of variables.
pub const Values = struct {
    arena: Allocator,
    uses: []const Use,
    names: []const []const u8,
    values: []const Value,

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    fn valueOf(self: *Values, value: Value, use: *const Use) Allocator.Error!Expr {
        const columns = use.columns orelse &.{};
        const has_types = value == .record and use.type.modifier.composite == null and
            columns.len == value.record.values.len;
        if (!has_types) return cast.variableToExpr(self.arena, value, use.type);
        const fields = try self.arena.alloc(*const Expr, columns.len);
        for (fields, value.record.values, columns) |*field, own, *column| {
            const to = try self.arena.create(Expr);
            to.* = try cast.variableToExpr(self.arena, own, column.type);
            field.* = to;
        }
        return .{ .record = .{ .names = value.record.names, .values = fields } };
    }

    pub fn expr(self: *Values, from: *const Expr) Allocator.Error!*const Expr {
        if (from.* == .column_ref) for (self.names, 0..) |name, i| {
            if (from.column_ref.name.ptr != name.ptr) continue;
            const to = try self.arena.create(Expr);
            to.* = try self.valueOf(self.values[i], &self.uses[i]);
            return to;
        };
        return rewrite.children(self.arena, self, from);
    }

    pub fn resultColumn(
        self: *Values,
        from: ast.ResultColumn,
        copy: ast.ResultColumn,
    ) ast.ResultColumn {
        _ = self;
        return withName(from, copy);
    }
};

/// The parameters of a text that EXECUTE runs, as values.
pub const Arguments = struct {
    arena: Allocator,
    values: []const Value,
    types: []const Target,
    has_missing: bool = false,

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    pub fn expr(self: *Arguments, from: *const Expr) Allocator.Error!*const Expr {
        if (from.* != .bind_parameter) return rewrite.children(self.arena, self, from);
        const i = from.bind_parameter;
        if (i >= self.values.len) {
            self.has_missing = true;
            return from;
        }
        const to = try self.arena.create(Expr);
        to.* = try cast.variableToExpr(self.arena, self.values[i], self.types[i]);
        return to;
    }
};
