//! How PostgreSQL shall store something: `WITH (fillfactor = 70)`, `USING heap`,
//! `TABLESPACE pg_default` and their like. Silica stores rows in one way only. It checks the words
//! as PostgreSQL does, and forgets all but those of an HNSW index.

const std = @import("std");

const ast = @import("ast.zig");
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const Token = @import("tokenizer.zig").Token;

pub const Kind = enum {
    table,
    /// The table of PostgreSQL for the long values of a table.
    toast,
    /// What ALTER TABLE says of one column.
    column,
    view,
    btree,
    hash,
    gin,
    gist,
    brin,
    hnsw,
    ivfflat,
    /// One of these.
    index,

    /// PostgreSQL knows some more kinds of indexes, which are none here.
    pub fn ofIndex(method: ?[]const u8) Kind {
        const kind = std.meta.stringToEnum(Kind, method orelse "btree") orelse return .btree;
        return switch (kind) {
            .btree, .hash, .gin, .gist, .brin, .hnsw, .ivfflat => kind,
            .table, .toast, .column, .view, .index => .btree,
        };
    }
};

/// The values that an option can have.
const Range = union(enum) {
    boolean,
    integer: [2]i64,
    real: [2]f64,
    one_of: []const []const u8,
};

const Options = std.StaticStringMap(Range);

const int_max = std.math.maxInt(i32);

const of_autovacuum = [_]struct { []const u8, Range }{
    .{ "autovacuum_enabled", .boolean },
    .{ "autovacuum_vacuum_threshold", .{ .integer = .{ 0, int_max } } },
    .{ "autovacuum_vacuum_max_threshold", .{ .integer = .{ -1, int_max } } },
    .{ "autovacuum_vacuum_scale_factor", .{ .real = .{ 0, 100 } } },
    .{ "autovacuum_vacuum_insert_threshold", .{ .integer = .{ -1, int_max } } },
    .{ "autovacuum_vacuum_insert_scale_factor", .{ .real = .{ 0, 100 } } },
    .{ "autovacuum_vacuum_cost_delay", .{ .real = .{ 0, 100 } } },
    .{ "autovacuum_vacuum_cost_limit", .{ .integer = .{ 1, 10_000 } } },
    .{ "autovacuum_freeze_min_age", .{ .integer = .{ 0, 1_000_000_000 } } },
    .{ "autovacuum_freeze_max_age", .{ .integer = .{ 100_000, 2_000_000_000 } } },
    .{ "autovacuum_freeze_table_age", .{ .integer = .{ 0, 2_000_000_000 } } },
    .{ "autovacuum_multixact_freeze_min_age", .{ .integer = .{ 0, 1_000_000_000 } } },
    .{ "autovacuum_multixact_freeze_max_age", .{ .integer = .{ 10_000, 2_000_000_000 } } },
    .{ "autovacuum_multixact_freeze_table_age", .{ .integer = .{ 0, 2_000_000_000 } } },
    .{ "log_autovacuum_min_duration", .{ .integer = .{ -1, int_max } } },
    .{ "vacuum_index_cleanup", .{ .one_of = &.{ "on", "off", "auto" } } },
    .{ "vacuum_truncate", .boolean },
};

const of_btree = .{.{ "deduplicate_items", Range.boolean }};
const of_gin = .{
    .{ "fastupdate", Range.boolean },
    .{ "gin_pending_list_limit", Range{ .integer = .{ 64, int_max } } },
};
const of_gist = .{.{ "buffering", Range{ .one_of = &.{ "on", "off", "auto" } } }};
const of_brin = .{
    .{ "autosummarize", Range.boolean },
    .{ "pages_per_range", Range{ .integer = .{ 1, 131_072 } } },
};
const of_hnsw = .{
    .{ "ef_construction", Range{ .integer = .{ 4, 1000 } } },
    .{ "m", Range{ .integer = .{ 2, 100 } } },
};
const of_ivfflat = .{.{ "lists", Range{ .integer = .{ 1, 32_768 } } }};
const fill_factor = .{ "fillfactor", Range{ .integer = .{ 10, 100 } } };

const of_table: Options = .initComptime(of_autovacuum ++ .{
    fill_factor,
    .{ "autovacuum_analyze_threshold", Range{ .integer = .{ 0, int_max } } },
    .{ "autovacuum_analyze_scale_factor", Range{ .real = .{ 0, 100 } } },
    .{ "parallel_workers", Range{ .integer = .{ 0, 1024 } } },
    .{ "toast_tuple_target", Range{ .integer = .{ 128, 8160 } } },
    .{ "user_catalog_table", Range.boolean },
});

fn optionsOf(kind: Kind) *const Options {
    return switch (kind) {
        .table => &of_table,
        .toast => comptime &.initComptime(of_autovacuum),
        .column => comptime &.initComptime(.{
            .{ "n_distinct", Range{ .real = .{ -1, std.math.floatMax(f64) } } },
            .{ "n_distinct_inherited", Range{ .real = .{ -1, std.math.floatMax(f64) } } },
        }),
        .view => comptime &.initComptime(.{
            .{ "check_option", Range{ .one_of = &.{ "local", "cascaded" } } },
            .{ "security_barrier", Range.boolean },
            .{ "security_invoker", Range.boolean },
        }),
        .btree => comptime &.initComptime(.{fill_factor} ++ of_btree),
        .hash => comptime &.initComptime(.{fill_factor}),
        .gin => comptime &.initComptime(of_gin),
        .gist => comptime &.initComptime(.{fill_factor} ++ of_gist),
        .brin => comptime &.initComptime(of_brin),
        .hnsw => comptime &.initComptime(of_hnsw),
        .ivfflat => comptime &.initComptime(of_ivfflat),
        .index => comptime options: {
            @setEvalBranchQuota(10_000);
            break :options &.initComptime(.{fill_factor} ++ of_btree ++ of_gin ++ of_gist ++
                of_brin ++ of_hnsw ++ of_ivfflat);
        },
    };
}

const invalid_value = "22023";

/// `(fillfactor = 70, ...)`, behind WITH or SET.
pub fn parseList(parser: *Parser, kind: Kind) Error!ast.ViewChange {
    return (try parseNames(parser, kind, true)).view;
}

/// The same behind CREATE INDEX.
pub fn parseOfIndex(parser: *Parser, method: ?[]const u8) Error!ast.GraphOptions {
    const first = parser.peek();
    const options = (try parseNames(parser, .ofIndex(method), true)).graph;
    if (options.width >= 2 * options.degree) return options;
    const text = "ef_construction must be greater than or equal to 2 * m";
    return parser.refuse(first, invalid_value, text, .{});
}

/// `(fillfactor, ...)`, behind RESET. PostgreSQL takes any name.
pub fn parseReset(parser: *Parser, kind: Kind) Error!ast.ViewChange {
    return (try parseNames(parser, kind, false)).view;
}

/// The options that change something here.
const Found = struct { view: ast.ViewChange = .{}, graph: ast.GraphOptions = .{} };

fn parseNames(parser: *Parser, kind: Kind, has_values: bool) Error!Found {
    _ = try parser.expect(.left_paren);
    var found: Found = .{};
    var names: std.ArrayList([]const u8) = .empty;
    while (true) {
        const start = parser.pos;
        const option = try parseOption(parser, kind, has_values);
        const own = parser.tokens[start..parser.pos];
        const name = own[option.name_place];
        const text = parser.nameOf(name);
        for (names.items) |other| if (std.mem.eql(u8, text, other)) {
            const message = "parameter \"{s}\" specified more than once";
            return parser.refuse(name, invalid_value, message, .{text});
        };
        // One of the other table is none of this one.
        if (option.name_place == 0) try names.append(parser.arena.allocator(), text);
        if (kind == .view) noteOption(&found.view, text, if (has_values) option.value else null);
        if (kind == .hnsw and has_values) noteGraphOption(&found.graph, text, option.value);
        if (!parser.match(.comma)) break;
    }
    _ = try parser.expect(.right_paren);
    return found;
}

/// `value` is null for RESET.
fn noteOption(found: *ast.ViewChange, name: []const u8, value: ?[]const u8) void {
    if (std.mem.eql(u8, name, "check_option")) {
        const text = value orelse {
            found.check = .none;
            return;
        };
        found.check = if (std.ascii.eqlIgnoreCase(text, "local")) .local else .cascaded;
        return;
    }
    const choice: ast.ViewOptions.Choice = if (value) |text|
        if (isTrue(text) orelse false) .on else .off
    else
        .usual;
    if (std.mem.eql(u8, name, "security_barrier")) found.security_barrier = choice;
    if (std.mem.eql(u8, name, "security_invoker")) found.security_invoker = choice;
}

fn noteGraphOption(found: *ast.GraphOptions, name: []const u8, value: []const u8) void {
    // SAFETY: `checkValue` has read the number, and it is at most 1000.
    const number = std.fmt.parseFloat(f64, value) catch unreachable;
    const own = if (std.mem.eql(u8, name, "m")) &found.degree else &found.width;
    own.* = @intFromFloat(@round(number));
}

const Option = struct {
    /// Which of its tokens is the name. `toast.` can be before it.
    name_place: usize,
    value: []const u8,
};

fn parseOption(parser: *Parser, kind: Kind, has_values: bool) Error!Option {
    const first = parser.peek();
    var name = try parser.expectIdentifier();
    var name_place: usize = 0;
    var options = optionsOf(kind);
    if (parser.match(.dot)) {
        if (kind != .table or !std.mem.eql(u8, name, "toast")) {
            const text = "unrecognized parameter namespace \"{s}\"";
            return parser.refuse(first, invalid_value, text, .{name});
        }
        name = try parser.expectIdentifier();
        name_place = 2;
        options = optionsOf(.toast);
    }
    if (!has_values) {
        if (!parser.check(.equals)) return .{ .name_place = name_place, .value = "" };
        const text = "RESET must not include values for parameters";
        return parser.refuse(parser.peek(), "42601", text, .{});
    }
    const value = if (parser.match(.equals)) try parseValue(parser) else "true";
    if (kind == .table and std.mem.eql(u8, name, "oids")) {
        if (isTrue(value) == false) return .{ .name_place = name_place, .value = value };
        const text = "tables declared WITH OIDS are not supported";
        return parser.refuse(first, "0A000", text, .{});
    }
    const range = options.get(name) orelse {
        return parser.refuse(first, invalid_value, "unrecognized parameter \"{s}\"", .{name});
    };
    try checkValue(parser, first, name, &range, value);
    return .{ .name_place = name_place, .value = value };
}

/// A number, a text or a word.
pub fn parseValue(parser: *Parser) Error![]const u8 {
    const start = parser.peek();
    const has_sign = parser.match(.minus) or parser.match(.plus);
    const token = parser.peek();
    if (parser.match(.integer_literal) or parser.match(.float_literal)) {
        const end = token.start + token.len;
        return parser.source[start.start..end];
    }
    if (!has_sign and parser.match(.string_literal)) return parser.stringText(token);
    if (!has_sign and Parser.isName(token)) return parser.expectIdentifier();
    return parser.failWith("expected the value of the option");
}

/// As a text in a setting of PostgreSQL. Null for another one.
pub fn isTrue(text: []const u8) ?bool {
    for ([_][]const u8{ "true", "on", "yes", "1" }) |yes| {
        if (std.ascii.eqlIgnoreCase(text, yes)) return true;
    }
    for ([_][]const u8{ "false", "off", "no", "0" }) |no| {
        if (std.ascii.eqlIgnoreCase(text, no)) return false;
    }
    return null;
}

fn checkValue(
    parser: *Parser,
    token: Token,
    name: []const u8,
    range: *const Range,
    value: []const u8,
) Error!void {
    const is_right = switch (range.*) {
        .boolean => isTrue(value) != null,
        .one_of => |names| for (names) |known| {
            if (std.ascii.eqlIgnoreCase(known, value)) break true;
        } else false,
        .integer => |ends| is_right: {
            const number = std.fmt.parseFloat(f64, value) catch break :is_right false;
            if (!std.math.isFinite(number)) break :is_right false;
            const low: f64 = @floatFromInt(ends[0]);
            const high: f64 = @floatFromInt(ends[1]);
            if (@round(number) >= low and @round(number) <= high) return;
            const err = parser.refuse(token, invalid_value, out_of_bounds, .{ value, name });
            const text = "Valid values are between \"{d}\" and \"{d}\".";
            try parser.explain(text, .{ ends[0], ends[1] });
            return err;
        },
        .real => |ends| is_right: {
            const number = std.fmt.parseFloat(f64, value) catch break :is_right false;
            if (!std.math.isFinite(number)) break :is_right false;
            if (number >= ends[0] and number <= ends[1]) return;
            const err = parser.refuse(token, invalid_value, out_of_bounds, .{ value, name });
            const text = "Valid values are between \"{d:.6}\" and \"{d:.6}\".";
            try parser.explain(text, .{ ends[0], ends[1] });
            return err;
        },
    };
    if (is_right) return;
    const kind = switch (range.*) {
        .boolean => "boolean",
        .integer => "integer",
        .real => "floating point",
        .one_of => "enum",
    };
    const text = "invalid value for {s} option \"{s}\": {s}";
    const err = parser.refuse(token, invalid_value, text, .{ kind, name, value });
    if (range.* == .one_of) try explainNames(parser, range.one_of);
    return err;
}

const out_of_bounds = "value {s} out of bounds for option \"{s}\"";

/// `"on", "off", and "auto"`
fn explainNames(parser: *Parser, names: []const []const u8) Error!void {
    var list: std.ArrayList(u8) = .empty;
    const gpa = parser.arena.allocator();
    for (names, 1..) |name, count| {
        if (count > 1 and names.len > 2) try list.append(gpa, ',');
        if (count > 1) try list.append(gpa, ' ');
        if (count == names.len and count > 1) try list.appendSlice(gpa, "and ");
        try list.print(gpa, "\"{s}\"", .{name});
    }
    try parser.explain("Valid values are {s}.", .{list.items});
}

/// What can come between the columns of a table and ON COMMIT.
pub fn parseOfTable(parser: *Parser) Error!void {
    try parseMethod(parser);
    if (parser.matchWords(&.{ "without", "oids" })) return;
    if (!parser.check(.kw_with) or !parser.checkAhead(.left_paren, 1)) return;
    _ = parser.advance();
    _ = try parseList(parser, .table);
}

/// `USING heap`
fn parseMethod(parser: *Parser) Error!void {
    if (parser.match(.kw_using)) try expectMethod(parser);
}

/// The name of the only way in which PostgreSQL itself stores a table.
pub fn expectMethod(parser: *Parser) Error!void {
    const token = parser.peek();
    const name = try parser.expectIdentifier();
    if (std.mem.eql(u8, name, "heap")) return;
    return parser.refuse(token, "42704", "access method \"{s}\" does not exist", .{name});
}

/// `TABLESPACE pg_default`, if it comes.
pub fn parseTablespace(parser: *Parser) Error!void {
    if (parser.matchWord("tablespace")) try expectTablespace(parser);
}

pub fn expectTablespace(parser: *Parser) Error!void {
    const token = parser.peek();
    const name = try parser.expectIdentifier();
    if (std.mem.eql(u8, name, "pg_default")) return;
    if (std.mem.eql(u8, name, "pg_global")) {
        const text = "only shared relations can be placed in pg_global tablespace";
        return parser.refuse(token, invalid_value, text, .{});
    }
    return parser.refuse(token, "42704", "tablespace \"{s}\" does not exist", .{name});
}

/// Of the index behind a PRIMARY KEY or a UNIQUE: `WITH (...)` and `USING INDEX TABLESPACE ...`.
pub fn parseOfKey(parser: *Parser) Error!void {
    if (parser.match(.kw_with)) _ = try parseList(parser, .btree);
    if (parser.matchWords(&.{ "using", "index", "tablespace" })) try expectTablespace(parser);
}

/// `STORAGE plain` and `COMPRESSION pglz` behind the type of a column.
pub fn parseOfColumn(parser: *Parser) Error!void {
    while (true) {
        if (parser.matchWord("storage")) {
            try expectStorage(parser);
        } else if (parser.matchWord("compression")) {
            try expectCompression(parser);
        } else return;
    }
}

fn expectStorage(parser: *Parser) Error!void {
    const token = parser.peek();
    const name = try parser.expectIdentifier();
    for ([_][]const u8{ "plain", "external", "extended", "main", "default" }) |known| {
        if (std.ascii.eqlIgnoreCase(name, known)) return;
    }
    return parser.refuse(token, invalid_value, "invalid storage type \"{s}\"", .{name});
}

fn expectCompression(parser: *Parser) Error!void {
    const token = parser.peek();
    const name = try parser.expectIdentifier();
    for ([_][]const u8{ "pglz", "lz4", "default" }) |known| {
        if (std.mem.eql(u8, name, known)) return;
    }
    return parser.refuse(token, invalid_value, "invalid compression method \"{s}\"", .{name});
}

/// An action of ALTER TABLE, ALTER VIEW or ALTER INDEX that is about the whole of it. Null if
/// something else comes.
pub fn parseAction(parser: *Parser, kind: Kind) Error!?ast.AlterTableAction {
    const start = parser.pos;
    if (parser.matchWord("reset") and parser.check(.left_paren)) {
        return actionOf(try parseReset(parser, kind));
    }
    parser.pos = start;
    if (parser.matchWords(&.{ "cluster", "on" })) {
        return .{ .check_index = .{ .name = try parser.expectIdentifier() } };
    }
    if (parser.matchWords(&.{ "replica", "identity" })) return try parseReplicaIdentity(parser);
    if (!parser.match(.kw_set)) return null;
    if (parser.check(.left_paren)) return actionOf(try parseList(parser, kind));
    // The rows of every table are safe.
    if (parser.matchWord("logged") or parser.matchWord("unlogged")) return .no_change;
    if (parser.matchWords(&.{ "without", "cluster" })) return .no_change;
    if (parser.matchWords(&.{ "without", "oids" })) return .no_change;
    if (parser.matchWord("tablespace")) {
        try expectTablespace(parser);
        return .no_change;
    }
    if (parser.matchWords(&.{ "access", "method" })) {
        if (!parser.match(.kw_default)) try expectMethod(parser);
        return .no_change;
    }
    parser.pos = start;
    return null;
}

fn actionOf(found: ast.ViewChange) ast.AlterTableAction {
    return if (std.meta.eql(found, .{})) .no_change else .{ .set_view_options = found };
}

fn parseReplicaIdentity(parser: *Parser) Error!ast.AlterTableAction {
    if (parser.matchWords(&.{ "using", "index" })) {
        return .{ .check_index = .{ .name = try parser.expectIdentifier(), .is_unique = true } };
    }
    for ([_][]const u8{ "default", "full", "nothing" }) |word| {
        if (parser.matchWord(word)) return .no_change;
    }
    return parser.failWith("expected DEFAULT, FULL, NOTHING or USING INDEX");
}

/// What ALTER COLUMN says of the storage of a column. False if something else comes.
pub fn parseColumnAction(parser: *Parser) Error!bool {
    const start = parser.pos;
    if (parser.matchWord("reset") and parser.check(.left_paren)) {
        _ = try parseReset(parser, .column);
        return true;
    }
    parser.pos = start;
    if (!parser.match(.kw_set)) return false;
    if (parser.check(.left_paren)) {
        _ = try parseList(parser, .column);
    } else if (parser.matchWord("storage")) {
        try expectStorage(parser);
    } else if (parser.matchWord("compression")) {
        try expectCompression(parser);
    } else if (parser.matchWord("statistics")) {
        try parseStatistics(parser);
    } else {
        parser.pos = start;
        return false;
    }
    return true;
}

fn parseStatistics(parser: *Parser) Error!void {
    if (parser.match(.kw_default)) return;
    const start = parser.peek();
    const is_negative = parser.match(.minus);
    const token = try parser.expect(.integer_literal);
    const target = std.fmt.parseInt(i32, parser.lexeme(token), 10) catch int_max;
    if (!is_negative or target <= 1) return;
    return parser.refuse(start, invalid_value, "statistics target -{d} is too low", .{target});
}

// ── Tests ──

const Session = @import("answer_test.zig").Session;

test "the message says what an option can be" {
    var session: Session = try .init(&.{"CREATE TABLE a (id int, s text)"});
    defer session.deinit();
    const wrong = [_][2][]const u8{
        .{
            "ALTER TABLE a SET (fillfactor = 5)",
            "value 5 out of bounds for option \"fillfactor\"",
        },
        .{
            "ALTER TABLE a SET (autovacuum_vacuum_scale_factor = -0.5)",
            "value -0.5 out of bounds for option \"autovacuum_vacuum_scale_factor\"",
        },
    };
    for (wrong) |pair| {
        const failure = try session.failureOf(pair[0]);
        try std.testing.expectEqualStrings("22023", failure.sqlstate);
        try std.testing.expectEqualStrings(pair[1], failure.message);
    }
}
