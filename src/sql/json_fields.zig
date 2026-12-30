//! `jsonb_populate_record(NULL::users, '{"id": 5}')`: rows of a type from JSON objects, or from
//! values of the type `hstore`. The reader of the objects is that of `json_record.zig` too.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const array_part = @import("array_part.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Catalog = @import("catalog.zig").Catalog;
const Composite = @import("composite.zig").Composite;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Row = executor.Row;
const SubqueryEvaluator = executor.SubqueryEvaluator;
const Value = executor.Value;
const hstore = @import("hstore.zig");
const hstore_function = @import("hstore_function.zig");
const json = @import("json.zig");
const json_function = @import("json_function.zig");
const reason = @import("reason.zig");

pub const Function = struct {
    is_jsonb: bool = false,
    /// Whether the fields come from an `hstore`, and not from a document.
    is_hstore: bool = false,
    /// Whether the document is a list of objects. The function gives an array then, and the parser
    /// has put `unnest` around it.
    is_set: bool = false,

    pub fn find(name: []const u8) ?Function {
        return functions.get(name);
    }

    /// The type of the second argument.
    pub fn source(self: Function) Target {
        if (self.is_hstore) return hstore_function.own;
        return .{ .column_type = if (self.is_jsonb) .jsonb else .json };
    }
};

const functions = std.StaticStringMapWithEql(
    Function,
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "json_populate_record", Function{ .is_jsonb = false } },
    .{ "jsonb_populate_record", Function{ .is_jsonb = true } },
    .{ "json_populate_recordset of", Function{ .is_jsonb = false, .is_set = true } },
    .{ "jsonb_populate_recordset of", Function{ .is_jsonb = true, .is_set = true } },
    .{ "populate_record of hstore", Function{ .is_hstore = true } },
});

const Call = @FieldType(ast.Expr, "function_call");

/// The value of a call. `gpa` owns it.
pub fn evaluate(
    io: Io,
    gpa: Allocator,
    call: *const Call,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const function = Function.find(call.name).?;
    // `typing.zig` has found the type of the first argument.
    const composite = call.row_type orelse return error.TypeError;
    const base = try executor.evalExpr(io, arena, call.args[0], row, catalog);
    const given = try executor.evalExpr(io, arena, call.args[1], row, catalog);
    const known: ?[]const Value = if (base == .record) base.record.values else null;
    var reader: Reader = .{ .arena = arena, .catalog = catalog, .is_jsonb = function.is_jsonb };
    if (function.is_hstore) {
        const pairs = try cast.cast(arena, given, hstore_function.own, .assignment);
        if (pairs == .null_value) return base.dupe(gpa);
        return (try reader.fromPairs(composite, &.of(pairs.extended), known)).dupe(gpa);
    }
    const document = try json_function.documentAs(arena, given, function.is_jsonb);
    if (document == .null_value) return if (function.is_set) .null_value else base.dupe(gpa);
    const text = try json_function.documentOf(document);
    if (!function.is_set) return (try reader.fromObject(composite, text, known)).dupe(gpa);

    const own_name = std.mem.cutSuffix(u8, call.name, " of").?;
    const list = try objectsOf(arena, own_name, text, function.is_jsonb);
    const rows = try arena.alloc(Value, list.len);
    for (rows, list) |*to, object| to.* = try reader.fromObject(composite, object, known);
    const all: Value = .{ .array = rows };
    return all.dupe(gpa);
}

/// The objects of a list. `name` is the function for an error.
pub fn objectsOf(
    arena: Allocator,
    name: []const u8,
    document: []const u8,
    is_jsonb: bool,
) EvalError![]const []const u8 {
    const kind = json.kindOf(document);
    if (kind != .array) {
        const shown = if (is_jsonb)
            "a non-array"
        else if (kind == .object) "an object" else "a scalar";
        const text = "cannot call {s} on {s}";
        return reason.give(error.InvalidValue, "22023", text, .{ name, shown });
    }
    const objects = try arena.alloc([]const u8, json.count(document));
    var items: json.Items = .init(document);
    for (objects) |*object| {
        // SAFETY: `count` has found as many.
        object.* = items.next() orelse unreachable;
        if (json.kindOf(object.*) == .object) continue;
        const text = "argument of {s} must be an array of objects";
        return reason.give(error.InvalidValue, "22023", text, .{name});
    }
    return objects;
}

/// Makes values of columns from parts of a document. The arena owns them.
pub const Reader = struct {
    arena: Allocator,
    catalog: ?*Catalog,
    is_jsonb: bool,
    /// The key whose value is read, for an error.
    key: []const u8 = "",

    fn fromObject(
        self: *Reader,
        composite: *const Composite,
        document: []const u8,
        base: ?[]const Value,
    ) EvalError!Value {
        const values = try self.rowOf(composite.fields, document, base);
        return .{ .record = .{ .names = composite.names, .values = values } };
    }

    /// The value of a field is what its text means for its type.
    fn fromPairs(
        self: *Reader,
        composite: *const Composite,
        pairs: *const hstore.Pairs,
        base: ?[]const Value,
    ) EvalError!Value {
        const values = try self.arena.alloc(Value, composite.fields.len);
        for (values, composite.fields, 0..) |*value, *field, i| {
            const place = pairs.find(field.name) orelse {
                value.* = if (base) |known| known[i] else try self.convert(.null_value, field.type);
                continue;
            };
            const text = pairs.at(place).value;
            const given: Value = if (text) |own| .{ .text = own } else .null_value;
            value.* = try self.convert(given, field.type);
        }
        return .{ .record = .{ .names = composite.names, .values = values } };
    }

    /// A field whose name is no key of the object has the value of `base`, or is NULL.
    pub fn rowOf(
        self: *Reader,
        fields: []const Composite.Field,
        document: []const u8,
        base: ?[]const Value,
    ) EvalError![]Value {
        const kind = json.kindOf(document);
        if (kind != .object) {
            const shown = if (kind == .array) "an array" else "a scalar";
            const text = "cannot call populate_composite on {s}";
            return reason.give(error.InvalidValue, "22023", text, .{shown});
        }
        const values = try self.arena.alloc(Value, fields.len);
        for (values, fields, 0..) |*value, *field, i| {
            const old: Value = if (base) |known| known[i] else .null_value;
            const part = json.member(document, field.name) orelse {
                value.* = if (base == null) try self.convert(.null_value, field.type) else old;
                continue;
            };
            self.key = field.name;
            value.* = try self.valueOf(part, field.type, old);
        }
        return values;
    }

    fn valueOf(self: *Reader, part: []const u8, target: Target, old: Value) EvalError!Value {
        const kind = json.kindOf(part);
        if (kind == .null) return self.convert(.null_value, target);
        switch (target.column_type) {
            .json, .jsonb => {
                const own: Value = if (self.is_jsonb) .{ .jsonb = part } else .{ .json = part };
                return self.convert(own, target);
            },
            .array => if (kind == .array) {
                var shape: array_part.Shape = .{};
                const elements = try self.elementsOf(part, target.element(), &shape, 0);
                // Lists without any element are an empty array.
                const is_empty = shape.innermost == null;
                return .{ .array = if (is_empty) &.{} else elements };
            } else if (kind != .string) return self.refuseArray(),
            .record => if (kind != .string) if (target.modifier.composite) |composite| {
                const base = if (old == .record) old.record.values else null;
                const own = try self.fromObject(composite, part, base);
                return self.convert(own, target);
            },
            else => {},
        }
        return self.convert(try json_function.textOf(self.arena, part), target);
    }

    fn elementsOf(
        self: *Reader,
        list: []const u8,
        target: Target,
        shape: *array_part.Shape,
        dimension: usize,
    ) EvalError![]const Value {
        if (dimension == array_part.dimensions_max) {
            return array_part.tooManyDimensions(dimension + 1);
        }
        const elements = try self.arena.alloc(Value, json.count(list));
        var items: json.Items = .init(list);
        for (elements, 0..) |*element, i| {
            // SAFETY: `count` has found as many.
            const item = items.next() orelse unreachable;
            const is_list = json.kindOf(item) == .array;
            if (!shape.hasLists(dimension, is_list)) {
                element.* = try self.valueOf(item, target, .null_value);
                continue;
            }
            if (!is_list) return self.refuseElement(i);
            const inner = try self.elementsOf(item, target, shape, dimension + 1);
            element.* = .{ .array = inner };
        }
        if (shape.takesLength(dimension, elements.len)) return elements;
        const err = reason.give(error.InvalidValue, "22P02", "malformed JSON array", .{});
        const text = "Multidimensional arrays must have sub-arrays with matching dimensions.";
        reason.explain(text, .{});
        return err;
    }

    fn convert(self: *Reader, value: Value, target: Target) EvalError!Value {
        const own = try cast.cast(self.arena, value, target.withoutDomain(), .assignment);
        const domain = target.modifier.domain orelse return own;
        const evaluator: *const SubqueryEvaluator = try .of(self.catalog);
        try evaluator.check_domain_fn(evaluator.ptr, self.arena, domain, own);
        return own;
    }

    fn refuseElement(self: *Reader, index: usize) EvalError {
        const err = reason.give(error.InvalidValue, "22P02", "expected JSON array", .{});
        const text = "See the array element [{d}] of key \"{s}\".";
        reason.suggest(text, .{ index, self.key });
        return err;
    }

    fn refuseArray(self: *Reader) EvalError {
        const err = reason.give(error.InvalidValue, "22P02", "expected JSON array", .{});
        reason.suggest("See the value of key \"{s}\".", .{self.key});
        return err;
    }
};
