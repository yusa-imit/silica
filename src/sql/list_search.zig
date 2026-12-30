//! What a condition wants of the indexes that list what is in the values of a column
//! (`storage/gin_index.zig`): the elements of arrays, the parts of JSON documents, the words of a
//! TSVECTOR and the trigrams of texts.
//!
//! What such an index finds can be more than the condition wants, so somebody has to ask it again
//! for each row.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const GinOpClass = catalog.GinOpClass;
const IndexInfo = catalog.IndexInfo;
const engine = @import("engine.zig");
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Value = executor.Value;
const gin_index = @import("../storage/gin_index.zig");
const Search = gin_index.Search;
const Wanted = gin_index.Wanted;
const Condition = @import("index_lookup.zig").Condition;
const hstore_entries = @import("hstore_entries.zig");
const index_search = @import("index_search.zig");
const json_path = @import("json_path.zig");
const json_path_function = @import("json_path_function.zig");
const json_path_index = @import("json_path_index.zig");
const list_entries = @import("list_entries.zig");
const pattern_list = @import("pattern_list.zig");
const regex = @import("../util/regex.zig");
const rewrite = @import("rewrite.zig");
const trigram = @import("trigram.zig");
const trigram_function = @import("trigram_function.zig");

/// Null if no index knows more about the rows than that each of them can be one. Lives as long as
/// the arena of the condition.
pub fn find(condition: *const Condition) EngineError!?Search {
    const gpa = condition.arena.allocator();
    var searches: std.ArrayList(Search) = .empty;
    for (condition.parts) |part| {
        try searches.append(gpa, try searchFor(condition, part) orelse continue);
    }
    return switch (searches.items.len) {
        0 => null,
        1 => searches.items[0],
        else => .{ .all = searches.items },
    };
}

/// Whether an index knows more about the rows that a part of the condition is true for.
pub fn isUsed(condition: *const Condition, part: *const Expr) EngineError!bool {
    return try searchFor(condition, part) != null;
}

fn searchFor(condition: *const Condition, expr: *const Expr) EngineError!?Search {
    const part = rewrite.bare(expr);
    switch (part.*) {
        .binary_op => |operation| {
            const left = operation.left;
            const right = operation.right;
            return switch (operation.op) {
                .@"and" => both(condition, left, right),
                .@"or" => either(condition, left, right),
                .json_contains => try contained(condition, .array_ops, left, right) orelse
                    try contained(condition, .jsonb_ops, left, right) orelse
                    contained(condition, .hstore_ops, left, right),
                .json_key_exists, .json_any_key_exists, .json_all_keys_exist => {
                    return withKeys(condition, operation.op, left, right);
                },
                .ts_match => try contained(condition, .tsvector_ops, left, right) orelse
                    try contained(condition, .tsvector_ops, right, left) orelse
                    fitting(condition, left, right, json_path_index.matching),
                .equal => try textLike(condition, left, right, .equal) orelse
                    try textLike(condition, right, left, .equal) orelse
                    oneOf(condition, part),
                else => null,
            };
        },
        .in_list, .any => return oneOf(condition, part),
        .like => |like| {
            if (like.negated or like.similar) return null;
            return textLike(condition, like.expr, like.pattern, .like);
        },
        .function_call => |call| {
            if (std.ascii.eqlIgnoreCase(call.name, "regexp_like")) {
                return matching(condition, call.args);
            }
            if (std.mem.eql(u8, call.name, json_path_function.exists_operator)) {
                return fitting(condition, call.args[0], call.args[1], json_path_index.existing);
            }
            if (pattern_list.ofFunction(call.name)) |own| {
                const sign, const quantifier = own;
                if (sign.isNegated()) return null;
                return patterns(condition, call.args, sign, quantifier);
            }
            const operator = trigram_function.operatorOf(&call) orelse return null;
            const limit = operator.limitIn(condition.db);
            const left, const right = .{ call.args[0], call.args[1] };
            return switch (operator.column) {
                .left => textLike(condition, left, right, .{ .similar = limit }),
                .right => textLike(condition, right, left, .{ .similar = limit }),
                .any => try textLike(condition, left, right, .{ .similar = limit }) orelse
                    textLike(condition, right, left, .{ .similar = limit }),
            };
        },
        else => return null,
    }
}

fn both(condition: *const Condition, left: *const Expr, right: *const Expr) EngineError!?Search {
    const a = try searchFor(condition, left) orelse return searchFor(condition, right);
    const b = try searchFor(condition, right) orelse return a;
    return .{ .all = try condition.arena.allocator().dupe(Search, &.{ a, b }) };
}

fn either(condition: *const Condition, left: *const Expr, right: *const Expr) EngineError!?Search {
    const a = try searchFor(condition, left) orelse return null;
    const b = try searchFor(condition, right) orelse return null;
    return .{ .any = try condition.arena.allocator().dupe(Search, &.{ a, b }) };
}

/// `values @> wanted` and `values @@ wanted`
fn contained(
    condition: *const Condition,
    class: GinOpClass,
    values: *const Expr,
    wanted: *const Expr,
) EngineError!?Search {
    const place = try findIndex(condition, class, values) orelse return null;
    const given = try condition.valueOfConstant(wanted) orelse return null;
    if (given == .null_value) return null;
    // The keys of the index are those of the type of the column: 1.0 is no key in INTEGER[].
    const target: cast.Target = if (class == .tsvector_ops)
        .{ .column_type = .tsquery }
    else
        place.type;
    const gpa = condition.arena.allocator();
    const query = cast.convert(gpa, given, target, .assignment) catch return null;
    const bytes = try executor.serializeValueBytes(gpa, query);
    const parts = engine.ginOpClassImpl(class).wantedBy(gpa, bytes) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    return searchIn(condition, place, parts);
}

/// `values ? key`, `values ?| keys` and `values ?& keys`
fn withKeys(
    condition: *const Condition,
    op: ast.BinaryOp,
    values: *const Expr,
    wanted: *const Expr,
) EngineError!?Search {
    const place, const is_json = if (try findIndex(condition, .jsonb_ops, values)) |found|
        .{ found, true }
    else if (try findIndex(condition, .hstore_ops, values)) |found|
        .{ found, false }
    else
        return null;
    const given = try condition.valueOfConstant(wanted) orelse return null;
    if (given == .null_value) return null;
    const arena = condition.arena.allocator();
    var keys: []const Value = &.{given};
    if (op != .json_key_exists) {
        const texts: cast.Target = .{ .column_type = .array, .modifier = .{ .element = .text } };
        const list = cast.convert(arena, given, texts, .assignment) catch return null;
        keys = list.array;
    }
    var parts: std.ArrayList(Wanted) = .empty;
    for (keys) |key| {
        if (key == .null_value) continue; // It does not count.
        if (key != .text) return null;
        try parts.append(arena, if (is_json)
            gin_index.JsonbOpsOpClass.wantedKey(arena, key.text) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else null
        else
            try hstore_entries.wantedKey(arena, key.text));
    }
    if (parts.items.len == 0) return null;
    const is_any = op == .json_any_key_exists;
    const entries: Wanted = if (is_any) .{ .any = parts.items } else .{ .all = parts.items };
    return searchIn(condition, place, entries);
}

/// `documents @? path` and `documents @@ path`
fn fitting(
    condition: *const Condition,
    documents: *const Expr,
    wanted: *const Expr,
    comptime wantedBy: fn (Allocator, json_path.Path) gin_index.OpClassError!?Wanted,
) EngineError!?Search {
    const place = try findIndex(condition, .jsonb_ops, documents) orelse return null;
    const given = try condition.valueOfConstant(wanted) orelse return null;
    const text = switch (given) {
        .text, .jsonpath => |text| text,
        else => return null,
    };
    const gpa = condition.arena.allocator();
    const path = json_path.parse(gpa, text) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    const parts = wantedBy(gpa, path) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    return searchIn(condition, place, parts);
}

/// A condition for a text that an index has the trigrams of.
fn textLike(
    condition: *const Condition,
    texts: *const Expr,
    wanted: *const Expr,
    use: trigram.Use,
) EngineError!?Search {
    const place = try findIndex(condition, .trgm_ops, texts) orelse return null;
    const given = try condition.valueOfConstant(wanted) orelse return null;
    if (given != .text) return null;
    const parts = try trigram.wantedFor(condition.arena.allocator(), use, given.text);
    return searchIn(condition, place, parts);
}

/// `value = 1` and `value IN (1, 2)` for a column of an index of several that has the values.
fn oneOf(condition: *const Condition, part: *const Expr) EngineError!?Search {
    const arena = condition.arena.allocator();
    for (condition.table.indexes) |*index| {
        if (index.state != .valid or index.gin_opclass != .several_ops) continue;
        for (0..index.columnCount()) |i| {
            const values = try index_search.valuesFor(condition, index, i, part) orelse continue;
            const place: Place = .{ .index = index, .column = i, .type = values.type };
            if (index.listClass(i, place.type.column_type) != .none) continue;
            return searchIn(condition, place, try list_entries.wantedValues(arena, values.list));
        }
    }
    return null;
}

/// `regexp_like(texts, pattern [, flags])`, which `texts ~ pattern` is too.
fn matching(condition: *const Condition, args: []const *const Expr) EngineError!?Search {
    if (args.len < 2 or args.len > 3) return null;
    const place = try findIndex(condition, .trgm_ops, args[0]) orelse return null;
    const pattern = try condition.valueOfConstant(args[1]) orelse return null;
    const letters = if (args.len == 3) try condition.valueOfConstant(args[2]) else null;
    if (pattern != .text or (args.len == 3 and (letters orelse return null) != .text)) return null;
    var options: regex.Options = .{};
    if (letters) |flags| for (flags.text) |letter| options.set(letter) catch return null;
    const gpa = condition.arena.allocator();
    const wanted = try trigram.wantedForRegex(gpa, pattern.text, options);
    return searchIn(condition, place, wanted);
}

/// `texts LIKE ANY (list)` and `texts ~ ALL (list)`: what each pattern of the list wants.
fn patterns(
    condition: *const Condition,
    args: []const *const Expr,
    sign: pattern_list.Sign,
    quantifier: pattern_list.Quantifier,
) EngineError!?Search {
    const place = try findIndex(condition, .trgm_ops, args[0]) orelse return null;
    const given = try condition.valueOfConstant(args[1]) orelse return null;
    if (given == .null_value) return null;
    const arena = condition.arena.allocator();
    const list = cast.convert(arena, given, .{
        .column_type = .array,
        .modifier = .{ .element = .text },
    }, .assignment) catch return null;
    var searches: std.ArrayList(Search) = .empty;
    for (list.array) |pattern| {
        // The rows of a NULL are none, so another pattern has to find them.
        if (pattern == .null_value and quantifier == .any) continue;
        const wanted = if (pattern != .text)
            null
        else if (sign.isLike())
            try trigram.wantedFor(arena, .like, pattern.text)
        else
            try trigram.wantedForRegex(arena, pattern.text, .{ .ignore_case = sign.ignoresCase() });
        const search = try searchIn(condition, place, wanted) orelse {
            if (quantifier == .all) continue;
            return null;
        };
        try searches.append(arena, search);
    }
    if (searches.items.len == 0) return null;
    return switch (quantifier) {
        .any => .{ .any = searches.items },
        .all => .{ .all = searches.items },
    };
}

fn searchIn(condition: *const Condition, place: Place, wanted: ?Wanted) EngineError!?Search {
    const own = wanted orelse return null;
    const arena = condition.arena.allocator();
    return .{ .index = .{
        .root_page_id = place.index.root_page_id,
        .wanted = try list_entries.wantedAt(arena, place.index, place.column, own),
    } };
}

const Place = struct {
    index: *const IndexInfo,
    /// Which of its columns.
    column: usize,
    /// The type of the values of the column.
    type: cast.Target,
};

fn findIndex(
    condition: *const Condition,
    class: GinOpClass,
    values: *const Expr,
) EngineError!?Place {
    for (condition.table.indexes) |*index| {
        if (index.state != .valid) continue;
        if (index.gin_opclass != class and index.gin_opclass != .several_ops) continue;
        const column, const target = for (0..index.columnCount()) |i| {
            const target = try condition.typeIn(index, i, values) orelse continue;
            if (index.listClass(i, target.column_type) == class) break .{ i, target };
        } else continue;
        // The first change of the table makes a new one of it.
        const is_old = gin_index.isOld(condition.db.pages, index.root_page_id) catch
            return error.StorageError;
        if (!is_old) return .{ .index = index, .column = column, .type = target };
    }
    return null;
}
