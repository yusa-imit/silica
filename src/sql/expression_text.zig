//! An expression as EXPLAIN shows it: `((age > 25) AND (name ~~ 'a%'))`. PostgreSQL writes its
//! expressions that way, with each operator in parentheses.

const std = @import("std");
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const extended = @import("extended.zig");
const cursor = @import("cursor.zig");
const json_constructor = @import("json_constructor.zig");
const json_path_function = @import("json_path_function.zig");
const pattern_list = @import("pattern_list.zig");
const point = @import("point.zig");
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const select_plan = @import("select_plan.zig");
const system_types = @import("system_types.zig");
const tokenizer = @import("tokenizer.zig");
const trigram_function = @import("trigram_function.zig");
const vector_function = @import("vector_function.zig");

pub const Error = Writer.Error;

/// Writes expressions. `context` knows the names that the plan has made up, and the queries.
pub const Printer = struct {
    out: *Writer,
    columns: Columns = .{},
    context: ?Context = null,

    /// Which columns have their table before them.
    pub const Columns = struct {
        shows: enum { none, others, all } = .none,
        /// The table of the columns that are written without one.
        table: ?[]const u8 = null,
        /// What to write for `table`, if it is something else.
        shown: ?[]const u8 = null,

        fn tableFor(self: Columns, prefix: ?[]const u8) ?[]const u8 {
            const table = schema.ownName(prefix orelse self.table orelse return null);
            const is_own = std.mem.eql(u8, table, self.table orelse "");
            return switch (self.shows) {
                .none => null,
                .others => if (is_own) null else table,
                .all => if (is_own) self.shown orelse table else table,
            };
        }
    };

    /// Whether a query stands for one value, or for a list of them.
    pub const QueryUse = union(enum) {
        value,
        /// Those of IN.
        list: Needle,
    };

    /// What IN looks for, and the table of the columns that are written without one.
    pub const Needle = struct { expr: *const Expr, table: ?[]const u8 };

    pub const Context = struct {
        ptr: *anyopaque,
        /// What a column stands for that the plan has made, such as the result of `count(*)`.
        slotText: *const fn (ptr: *anyopaque, name: []const u8) ?[]const u8,
        /// Writes how the plan calls a query inside an expression.
        queryText: *const fn (
            ptr: *anyopaque,
            out: *Writer,
            query: *const ast.SelectStmt,
            use: QueryUse,
        ) Error!void,
    };

    pub fn write(self: *const Printer, expr: *const Expr) Error!void {
        const out = self.out;
        switch (expr.*) {
            .integer_literal => |value| try self.number(value),
            .float_literal => |value| try self.number(value),
            .numeric_literal => |digits| try out.writeAll(digits),
            .string_literal => |text| try self.literal(text),
            .blob_literal => |bytes| try out.print("'\\x{x}'::bytea", .{bytes}),
            .extended_literal => |bytes| {
                const kind = extended.Kind.ofValue(bytes);
                const name = if (kind == .bit) "\"bit\"" else kind.name(); // `BIT` has a length.
                try out.print("'{f}'::{s}", .{ extended.Text{ .value = bytes }, name });
            },
            .boolean_literal => |value| try out.writeAll(if (value) "true" else "false"),
            .null_literal => try out.writeAll("NULL"),
            .column_default => try out.writeAll("DEFAULT"),
            .bind_parameter => |index| try out.print("${d}", .{index + 1}),
            .column_ref => |name| try self.column(name),
            .paren => |inner| try self.write(inner),
            .field => |field| {
                try out.writeAll("(");
                try self.write(field.row);
                try out.writeAll(").");
                try tokenizer.writeName(out, field.name);
            },
            .unary_op => |unary| {
                try out.writeAll(switch (unary.op) {
                    .negate => "(- ",
                    .not => "(NOT ",
                    .bitwise_not => "(~ ",
                });
                try self.write(unary.operand);
                try out.writeAll(")");
            },
            .binary_op => |binary| switch (binary.op) {
                .equal => {
                    const name = cursor.nameIn(binary.right) orelse
                        return self.operator(binary.left, binary.op.sign(), binary.right);
                    try out.print("CURRENT OF {s}", .{name});
                },
                .@"and", .@"or" => {
                    try out.writeAll("(");
                    try self.chain(expr, binary.op);
                    try out.writeAll(")");
                },
                else => try self.operator(binary.left, binary.op.sign(), binary.right),
            },
            .is_null => |is| {
                try out.writeAll("(");
                try self.write(is.expr);
                try out.writeAll(if (is.negated) " IS NOT NULL)" else " IS NULL)");
            },
            .is_distinct_from => |is| {
                if (is.is_truth) {
                    try out.writeAll("(");
                    try self.write(is.left);
                    return out.print(" {s})", .{is.truth()});
                }
                if (is.negated) try out.writeAll("(NOT ");
                try self.operator(is.left, "IS DISTINCT FROM", is.right);
                if (is.negated) try out.writeAll(")");
            },
            .is_json => |is| {
                try out.writeAll("(");
                try self.write(is.expr);
                try out.writeAll(if (is.negated) " IS NOT JSON" else " IS JSON");
                if (is.json_type != .value) try self.upper(@tagName(is.json_type));
                if (is.has_unique_keys) try out.writeAll(" WITH UNIQUE KEYS");
                try out.writeAll(")");
            },
            .like => |like| {
                const sign = if (like.similar)
                    if (like.negated) "!~" else "~"
                else if (like.ilike)
                    if (like.negated) "!~~*" else "~~*"
                else if (like.negated) "!~~" else "~~";
                try self.operator(like.expr, sign, like.pattern);
            },
            .between => |between| {
                try out.writeAll("(");
                try self.operator(between.expr, if (between.negated) "<" else ">=", between.low);
                try out.writeAll(if (between.negated) " OR " else " AND ");
                try self.operator(between.expr, if (between.negated) ">" else "<=", between.high);
                try out.writeAll(")");
            },
            .in_list => |in| try self.list(in.expr, in.list, in.negated),
            .any => |any| try self.quantified(any.expr, any.op.sign(), "ANY", any.array),
            .all => |all| try self.quantified(all.expr, all.op.sign(), "ALL", all.array),
            .case_expr => |*case| try self.caseOf(case),
            .cast => |conversion| {
                const target: cast.Target =
                    .fromAst(conversion.target_type, conversion.modifier);
                const inner = rewrite.bare(conversion.expr);
                if (inner.* == .string_literal) {
                    try self.literal(inner.string_literal);
                } else if (inner.* == .integer_literal and inner.integer_literal >= 0) {
                    // A constant of the type, such as an argument of EXECUTE.
                    const constant = inner.integer_literal;
                    const is_plain = system_types.numberOf(target) == system_types.int4;
                    if (is_plain) return out.print("{d}", .{constant});
                    try out.print("'{d}'", .{constant});
                } else {
                    try out.writeAll("(");
                    try self.write(inner);
                    try out.writeAll(")");
                }
                try out.print("::{f}", .{cast_failure.TypeName{ .target = target }});
            },
            .subquery, .array_subquery => |query| {
                if (expr.* == .array_subquery) try out.writeAll("ARRAY");
                try self.queryName(query, .value);
            },
            .exists => |exists| {
                if (exists.negated) try out.writeAll("(NOT ");
                try self.queryName(exists.subquery, .value);
                if (exists.negated) try out.writeAll(")");
            },
            .function_call => |*call| {
                if (pattern_list.ofFunction(call.name)) |found| {
                    const sign, const quantifier = found;
                    const word = if (quantifier == .any) "ANY" else "ALL";
                    return self.quantified(call.args[0], @tagName(sign), word, call.args[1]);
                }
                if (call.is_operator) if (signOf(call.name, call.args.len)) |sign| {
                    return self.operator(call.args[0], sign, call.args[1]);
                };
                if (try json_constructor.write(self, expr)) return self.filter(call.filter_clause);
                if (inputType(call.name)) |type_name| {
                    try self.write(call.args[0]);
                    return out.print("::{s}", .{type_name});
                }
                try self.functionName(schema.ownName(call.written orelse call.name));
                if (call.distinct) try out.writeAll("DISTINCT ");
                try self.items(call.args);
                if (call.order_by.len > 0) {
                    try out.writeAll(" ORDER BY ");
                    try self.order(call.order_by);
                }
                try out.writeAll(")");
                try self.filter(call.filter_clause);
            },
            .ordered_set_agg => |*call| {
                try out.print("{s}(", .{call.name});
                try self.items(call.args);
                try out.writeAll(") WITHIN GROUP (ORDER BY ");
                try self.order(call.order_by);
                try out.writeAll(")");
                try self.filter(call.filter_clause);
            },
            .window_function => |*call| {
                if (!try json_constructor.write(self, expr)) {
                    try out.print("{s}(", .{call.name});
                    if (call.distinct) try out.writeAll("DISTINCT ");
                    try self.items(call.args);
                    try out.writeAll(")");
                }
                try self.filter(call.filter_clause);
                try out.writeAll(" OVER (?)");
            },
            .array_constructor => |values| try self.arrayOf(values),
            .array_subscript => |subscript| {
                const is_name = subscript.array.* == .column_ref;
                if (!is_name) try out.writeAll("(");
                try self.write(subscript.array);
                if (!is_name) try out.writeAll(")");
                try self.arrayPlaces(subscript.places);
            },
            .part_change => |change| {
                try self.write(change.whole);
                for (change.steps) |step| switch (step) {
                    .field => |*field| try out.print(".{s}", .{field.name}),
                    .elements, .keys, .key => |places| try self.arrayPlaces(places),
                };
                try out.writeAll(" := ");
                try self.write(change.value);
            },
            .row_constructor => |values| {
                try out.writeAll("ROW(");
                try self.items(values);
                try out.writeAll(")");
            },
            .record => |record| {
                try out.writeAll("ROW(");
                try self.items(record.values);
                try out.writeAll(")");
            },
        }
    }

    pub fn items(self: *const Printer, exprs: []const *const Expr) Error!void {
        for (exprs, 0..) |expr, i| {
            if (i > 0) try self.out.writeAll(", ");
            try self.write(expr);
        }
    }

    pub fn order(self: *const Printer, keys: []const ast.OrderByItem) Error!void {
        for (keys, 0..) |*key, i| {
            if (i > 0) try self.out.writeAll(", ");
            try self.sortKey(key);
        }
    }

    /// `(lower(name)) DESC NULLS LAST`. An operator below has computed what is no column, and
    /// PostgreSQL has parentheses around that.
    pub fn sortKey(self: *const Printer, key: *const ast.OrderByItem) Error!void {
        const expr = rewrite.bare(key.expr);
        const is_column = self.isColumn(expr);
        if (!is_column) try self.out.writeAll("(");
        try self.write(expr);
        if (!is_column) try self.out.writeAll(")");
        if (key.direction == .desc) try self.out.writeAll(" DESC");
        const nulls = key.nulls orelse return;
        const usual: ast.NullsOrder = if (key.direction == .desc) .first else .last;
        if (nulls == usual) return;
        try self.out.writeAll(if (nulls == .first) " NULLS FIRST" else " NULLS LAST");
    }

    /// Whether it is a column, or one of the plan that stands for a column.
    fn isColumn(self: *const Printer, expr: *const Expr) bool {
        if (expr.* != .column_ref) return false;
        const name = expr.column_ref.name;
        if (!select_plan.isSlot(name)) return true;
        const context = self.context orelse return false;
        const text = context.slotText(context.ptr, name) orelse return true;
        return for (text) |byte| {
            if (!std.ascii.isAlphanumeric(byte) and byte != '_' and byte != '.') break false;
        } else true;
    }

    fn filter(self: *const Printer, condition: ?*const Expr) Error!void {
        const expr = condition orelse return;
        try self.out.writeAll(" FILTER (WHERE ");
        try self.write(expr);
        try self.out.writeAll(")");
    }

    fn number(self: *const Printer, value: anytype) Error!void {
        if (value >= 0) return self.out.print("{d}", .{value});
        const type_name = if (@TypeOf(value) == f64) "double precision" else "integer";
        try self.out.print("'{d}'::{s}", .{ value, type_name });
    }

    fn literal(self: *const Printer, text: []const u8) Error!void {
        try self.out.writeAll("'");
        var rest = text;
        while (std.mem.findScalar(u8, rest, '\'')) |place| {
            try self.out.print("{s}''", .{rest[0..place]});
            rest = rest[place + 1 ..];
        }
        try self.out.print("{s}'", .{rest});
    }

    fn upper(self: *const Printer, word: []const u8) Error!void {
        try self.out.writeAll(" ");
        for (word) |letter| try self.out.writeByte(std.ascii.toUpper(letter));
    }

    fn column(self: *const Printer, name: ast.Name) Error!void {
        if (select_plan.isSlot(name.name)) {
            const context = self.context orelse return self.out.writeAll("?");
            return self.out.writeAll(context.slotText(context.ptr, name.name) orelse "?");
        }
        if (self.columns.tableFor(name.prefix)) |table| {
            const is_excluded = std.mem.eql(u8, table, "excluded"); // A word of its own here.
            if (is_excluded) {
                try self.out.writeAll(table);
            } else try tokenizer.writeName(self.out, table);
            try self.out.writeAll(".");
        }
        if (std.mem.eql(u8, name.name, "*")) return self.out.writeAll("*");
        try tokenizer.writeName(self.out, name.name);
    }

    fn operator(
        self: *const Printer,
        left: *const Expr,
        sign: []const u8,
        right: *const Expr,
    ) Error!void {
        try self.out.writeAll("(");
        try self.write(left);
        try self.out.print(" {s} ", .{sign});
        try self.write(right);
        try self.out.writeAll(")");
    }

    /// `a AND b AND c` without parentheses inside.
    fn chain(self: *const Printer, expr: *const Expr, op: ast.BinaryOp) Error!void {
        const inner = rewrite.bare(expr);
        if (inner.* != .binary_op or inner.binary_op.op != op) return self.write(inner);
        try self.chain(inner.binary_op.left, op);
        try self.out.print(" {s} ", .{op.sign()});
        try self.chain(inner.binary_op.right, op);
    }

    /// `(id = ANY ('{1,2,3}'::integer[]))`
    fn list(
        self: *const Printer,
        expr: *const Expr,
        values: []const *const Expr,
        is_negated: bool,
    ) Error!void {
        if (values.len == 1 and values[0].* == .subquery) {
            if (is_negated) try self.out.writeAll("(NOT ");
            const needle: Needle = .{ .expr = expr, .table = self.columns.table };
            try self.queryName(values[0].subquery, .{ .list = needle });
            if (is_negated) try self.out.writeAll(")");
            return;
        }
        if (values.len == 1) return self.operator(expr, if (is_negated) "<>" else "=", values[0]);
        try self.out.writeAll("(");
        try self.write(expr);
        try self.out.writeAll(if (is_negated) " <> ALL (" else " = ANY (");
        try self.arrayOf(values);
        try self.out.writeAll("))");
    }

    fn arrayPlaces(self: *const Printer, places: []const ast.ArrayPlace) Error!void {
        const has_slice = for (places) |place| {
            if (place.is_slice) break true;
        } else false;
        for (places) |place| {
            try self.out.writeAll("[");
            if (place.first) |first| try self.write(first);
            // Beside a slice, `[2]` is `[1:2]`.
            if (has_slice and !place.is_slice) try self.out.writeAll("1");
            if (has_slice) try self.out.writeAll(":");
            if (place.last) |last| try self.write(last);
            try self.out.writeAll("]");
        }
    }

    /// `'{1,2,3}'::integer[]`, or `ARRAY[a, (b + 1)]`
    fn arrayOf(self: *const Printer, values: []const *const Expr) Error!void {
        const has_numbers = for (values) |value| {
            if (value.* != .integer_literal) break false;
        } else values.len > 0;
        if (!has_numbers) {
            try self.out.writeAll("ARRAY[");
            try self.items(values);
            return self.out.writeAll("]");
        }
        try self.out.writeAll("'{");
        for (values, 0..) |value, i| {
            if (i > 0) try self.out.writeAll(",");
            try self.out.print("{d}", .{value.integer_literal});
        }
        try self.out.writeAll("}'::integer[]");
    }

    /// PostgreSQL has a syntax of its own for some, and shows these in capital letters.
    fn functionName(self: *const Printer, name: []const u8) Error!void {
        const is_syntax = for ([_][]const u8{ "coalesce", "greatest", "least", "nullif" }) |known| {
            if (std.ascii.eqlIgnoreCase(name, known)) break true;
        } else false;
        for (name) |letter| {
            try self.out.writeByte(if (is_syntax) std.ascii.toUpper(letter) else letter);
        }
        try self.out.writeAll("(");
    }

    fn quantified(
        self: *const Printer,
        expr: *const Expr,
        sign: []const u8,
        word: []const u8,
        array: *const Expr,
    ) Error!void {
        try self.out.writeAll("(");
        try self.write(expr);
        try self.out.print(" {s} {s} (", .{ sign, word });
        try self.write(array);
        try self.out.writeAll("))");
    }

    fn caseOf(self: *const Printer, case: anytype) Error!void {
        try self.out.writeAll("CASE");
        if (case.operand) |operand| {
            try self.out.writeAll(" ");
            try self.write(operand);
        }
        for (case.when_clauses) |*clause| {
            try self.out.writeAll(" WHEN ");
            try self.write(clause.condition);
            try self.out.writeAll(" THEN ");
            try self.write(clause.result);
        }
        if (case.else_expr) |value| {
            try self.out.writeAll(" ELSE ");
            try self.write(value);
        }
        try self.out.writeAll(" END");
    }

    fn queryName(self: *const Printer, query: *const ast.SelectStmt, use: QueryUse) Error!void {
        const context = self.context orelse return self.out.writeAll("(SubPlan)");
        try context.queryText(context.ptr, self.out, query, use);
    }
};

/// The type whose texts a function reads: `regclass` for `regclassin`.
fn inputType(name: []const u8) ?[]const u8 {
    const type_name = std.mem.cutSuffix(u8, name, "in") orelse return null;
    const is_object = std.mem.startsWith(u8, type_name, "reg");
    return if (is_object or std.mem.eql(u8, type_name, "tid")) type_name else null;
}

/// The operator that a function stands for. Null if the call has to be shown.
fn signOf(name: []const u8, argument_count: usize) ?[]const u8 {
    const signs = [_]struct { []const u8, []const u8 }{
        .{ "array_append", "||" },
        .{ "array_prepend", "||" },
        .{ "array_cat", "||" },
        .{ "arrayoverlap", "&&" },
        .{ "power", "^" },
        .{ "starts_with", "^@" },
        .{ "tsquery_phrase", "<->" },
        .{ point.distance_function, "<->" },
        .{ point.same_function, "~=" },
        .{ "network_subeq", "<<=" },
        .{ "network_supeq", ">>=" },
        .{ json_path_function.exists_operator, "@?" },
    };
    if (std.mem.eql(u8, name, "regexp_like")) return if (argument_count == 2) "~" else "~*";
    if (argument_count != 2) return null;
    for (signs) |pair| if (std.mem.eql(u8, pair[0], name)) return pair[1];
    return trigram_function.signOf(name) orelse vector_function.signOfDistance(name);
}
