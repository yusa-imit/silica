//! VACUUM, ANALYZE, CLUSTER, REINDEX, EXPLAIN and LOCK TABLE: how they begin, and what the ones
//! that change nothing do. PostgreSQL has many options for them. Silica checks their names, and
//! only a few of them mean something here.

const std = @import("std");
const assert = std.debug.assert;

const access_object = @import("access_object.zig");
const analyze_mod = @import("analyze.zig");
const ast = @import("ast.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const storageError = @import("engine.zig").storageError;
const notice = @import("notice.zig");
const Parser = @import("parser.zig").Parser;
const partition = @import("partition.zig");
const Error = Parser.Error;
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const storage_option = @import("storage_option.zig");
const Token = @import("tokenizer.zig").Token;

// ── Options ──

/// An option in parentheses, such as `ANALYZE` or `COSTS OFF`.
const Option = struct {
    name: []const u8,
    /// Empty if the option has none.
    value: []const u8,

    fn isOn(self: *const Option) bool {
        return self.value.len == 0 or storage_option.isTrue(self.value) == true;
    }
};

/// The options in parentheses, of which the statement knows `known`.
fn parseOptions(
    parser: *Parser,
    statement: []const u8,
    known: []const []const u8,
) Error![]const Option {
    if (!parser.match(.left_paren)) return &.{};
    var options: std.ArrayList(Option) = .empty;
    while (true) {
        const token = parser.peek();
        const name = try parser.expectIdentifier();
        const is_known = for (known) |other| {
            if (std.ascii.eqlIgnoreCase(name, other)) break true;
        } else false;
        if (!is_known) {
            const text = "unrecognized {s} option \"{s}\"";
            return parser.refuse(token, "42601", text, .{ statement, name });
        }
        const has_value = !parser.check(.comma) and !parser.check(.right_paren);
        const value = if (has_value) try storage_option.parseValue(parser) else "";
        try options.append(parser.arena.allocator(), .{ .name = name, .value = value });
        if (!parser.match(.comma)) break;
    }
    _ = try parser.expect(.right_paren);
    return options.items;
}

fn isSet(options: []const Option, name: []const u8) bool {
    var is_set = false;
    for (options) |*option| {
        if (std.ascii.eqlIgnoreCase(option.name, name)) is_set = option.isOn();
    }
    return is_set;
}

// ── VACUUM, ANALYZE and CLUSTER ──

pub fn parseVacuum(parser: *Parser) Error!ast.VacuumStmt {
    _ = try parser.expect(.kw_vacuum);
    const options = try parseOptions(parser, "VACUUM", &.{
        "analyze",     "buffer_usage_limit",  "disable_page_skipping",
        "freeze",      "full",                "index_cleanup",
        "parallel",    "process_main",        "process_toast",
        "skip_locked", "truncate",            "only_database_stats",
        "verbose",     "skip_database_stats",
    });
    if (options.len == 0) {
        _ = parser.matchWord("full");
        _ = parser.matchWord("freeze");
        _ = parser.matchWord("verbose");
    }
    const analyzes = isSet(options, "analyze") or
        options.len == 0 and parser.match(.kw_analyze);
    const start = parser.peek();
    const tables = try parseTables(parser);
    for (tables) |*table| if (table.columns.len > 0 and !analyzes) {
        const text = "ANALYZE option must be specified when a column list is provided";
        return parser.refuse(start, "0A000", text, .{});
    };
    return .{ .tables = tables, .analyzes = analyzes };
}

pub fn parseAnalyze(parser: *Parser) Error!ast.AnalyzeStmt {
    _ = try parser.expect(.kw_analyze);
    const known = [_][]const u8{ "buffer_usage_limit", "skip_locked", "verbose" };
    const options = try parseOptions(parser, "ANALYZE", &known);
    if (options.len == 0) _ = parser.matchWord("verbose");
    return .{ .tables = try parseTables(parser) };
}

/// `users, orders (id, total)`, or nothing.
fn parseTables(parser: *Parser) Error![]const ast.MaintainedTable {
    if (!Parser.isName(parser.peek())) return &.{};
    var tables: std.ArrayList(ast.MaintainedTable) = .empty;
    while (true) {
        try tables.append(parser.arena.allocator(), .{
            .name = try parser.expectRelation(),
            .columns = try parser.parseColumnNames() orelse &.{},
        });
        if (!parser.match(.comma)) return tables.items;
    }
}

/// Behind CLUSTER.
pub fn parseCluster(parser: *Parser) Error!ast.ClusterStmt {
    const options = try parseOptions(parser, "CLUSTER", &.{"verbose"});
    if (options.len == 0) _ = parser.matchWord("verbose");
    if (!Parser.isName(parser.peek())) return .{};
    const table = try parser.expectRelation();
    const index = if (parser.match(.kw_using)) try parser.expectIdentifier() else null;
    return .{ .table = table, .index = index };
}

/// A row that is deleted or changed leaves nothing behind, and its pages are used again, so there
/// is nothing to clean up.
pub fn vacuum(db: *Database, stmt: *const ast.VacuumStmt) EngineError!void {
    try checkAlone(db, "VACUUM");
    if (stmt.analyzes) return analyze(db, stmt.tables, "vacuum");
    for (stmt.tables) |*table| {
        try checkTable(db, table);
        _ = try access_object.mayMaintain(db, table.name, "vacuum");
    }
    if (stmt.tables.len > 0) return;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const tables = db.catalog.listEntries(arena.allocator(), .table) catch |err|
        return Database.catalogError(err);
    for (tables) |*table| _ = try access_object.mayMaintain(db, table.name, "vacuum");
}

/// Without tables, all of them. `verb` is what a user who may not do it is told.
pub fn analyze(
    db: *Database,
    tables: []const ast.MaintainedTable,
    comptime verb: []const u8,
) EngineError!void {
    if (tables.len == 0) return analyzeAll(db, verb);
    for (tables) |*table| {
        try checkTable(db, table);
        if (!try access_object.mayMaintain(db, table.name, verb)) continue;
        try analyze_mod.analyze(db, table.name);
        try analyzePartitions(db, table.name);
    }
}

/// Someone who may analyze a table may do so with its partitions.
fn analyzePartitions(db: *Database, name: []const u8) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const partitions = partition.list(&db.catalog, arena.allocator(), name) catch |err|
        return Database.catalogError(err);
    for (partitions) |*own| {
        try analyze_mod.analyze(db, own.name);
        try analyzePartitions(db, own.name);
    }
}

fn analyzeAll(db: *Database, comptime verb: []const u8) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const tables = db.catalog.listEntries(arena.allocator(), .table) catch |err|
        return Database.catalogError(err);
    for (tables) |*table| {
        if (!try access_object.mayMaintain(db, table.name, verb)) continue;
        try analyze_mod.analyze(db, table.name);
    }
}

/// An index of Silica never has the rows of its table in its order.
pub fn cluster(db: *Database, stmt: *const ast.ClusterStmt) EngineError!void {
    const name = stmt.table orelse return checkAlone(db, "CLUSTER");
    try checkTable(db, &.{ .name = name });
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    if (stmt.index) |index| try relation.checkIndexOf(db, &table, index, false);
}

fn checkTable(db: *Database, wanted: *const ast.MaintainedTable) EngineError!void {
    const kind = try relation.kindOf(db, wanted.name);
    if (kind != .@"materialized view") try relation.checkNamed(db, wanted.name, .table);
    const table = try db.openTable(wanted.name);
    defer table.deinit(db.allocator);
    for (wanted.columns) |column| {
        if (table.columnIndex(column) == null) return db.noColumn(wanted.name, column);
    }
}

/// Refuses a statement inside a transaction of the user.
/// Every commit is on the disk when it returns, also those of sessions that do not wait for it, and
/// a log that has become long is in the file of the pages.
pub fn checkpoint(db: *Database) EngineError!void {
    const store = &db.storage.store;
    store.sync(db.io) catch |err| return storageError(err);
    store.write_back_log(db.io);
}

/// DROP DATABASE IF EXISTS for one that is not there.
pub fn dropMissingDatabase(db: *Database, name: []const u8) EngineError!void {
    try checkAlone(db, "DROP DATABASE");
    try notice.skip(db, "00000", "database \"{s}\" does not exist", .{name});
}

pub fn checkAlone(db: *Database, comptime statement: []const u8) EngineError!void {
    const txn = &(db.current_txn orelse return);
    if (txn.is_implicit) return;
    const text = statement ++ " cannot run inside a transaction block";
    return db.refuse("25001", "", text, .{});
}

// ── REINDEX ──

pub fn parseReindex(parser: *Parser) Error!ast.ReindexStmt {
    _ = try parser.expect(.kw_reindex);
    _ = try parseOptions(parser, "REINDEX", &.{ "concurrently", "tablespace", "verbose" });
    const first = parser.peek();
    if (parser.match(.kw_index)) {
        _ = parser.matchWord("concurrently");
        return .{ .index = try parser.expectRelationOf(.index) };
    }
    if (parser.match(.kw_table)) {
        _ = parser.matchWord("concurrently");
        return .{ .table = try parser.expectRelation() };
    }
    if (parser.matchWord("schema")) {
        _ = parser.matchWord("concurrently");
        return .{ .schema = try parser.expectIdentifier() };
    }
    if (parser.match(.kw_database) or parser.matchWord("system")) {
        _ = parser.matchWord("concurrently");
        // There is one database here, whatever a client calls it.
        if (Parser.isName(parser.peek())) _ = try parser.expectIdentifier();
        return .database;
    }
    const text = "expected INDEX, TABLE, SCHEMA or DATABASE after REINDEX";
    return parser.refuse(first, "42601", text, .{});
}

// ── EXPLAIN ──

/// What stands between EXPLAIN and its statement.
pub fn parseExplained(parser: *Parser) Error!ast.ExplainStmt.Options {
    const is_query = switch (parser.tokens[@min(parser.pos + 1, parser.tokens.len - 1)].type) {
        .kw_select, .kw_values, .kw_with, .kw_table, .left_paren => true,
        else => false,
    };
    if (!parser.check(.left_paren) or is_query) {
        const analyzes = parser.match(.kw_analyze);
        return .{ .analyze = analyzes, .verbose = parser.matchWord("verbose") };
    }
    const start = parser.peek();
    const options = try parseOptions(parser, "EXPLAIN", &.{
        "analyze",  "buffers",   "costs",   "format", "generic_plan", "memory",
        "settings", "serialize", "summary", "timing", "verbose",      "wal",
    });
    var result: ast.ExplainStmt.Options = .{};
    var is_generic = false;
    var counts_log = false;
    for (options) |*option| {
        const Name = enum {
            analyze,
            buffers,
            costs,
            format,
            generic_plan,
            memory,
            settings,
            serialize,
            summary,
            timing,
            verbose,
            wal,
        };
        var buffer: [16]u8 = undefined;
        // SAFETY: `parseOptions` takes no other names.
        const name = std.meta.stringToEnum(Name, std.ascii.lowerString(&buffer, option.name)).?;
        if (name == .serialize) continue;
        if (name == .format) {
            result.format = try formatOf(parser, start, option.value);
            continue;
        }
        const is_on = option.value.len == 0 or storage_option.isTrue(option.value) orelse {
            const text = "{t} requires a Boolean value";
            return parser.refuse(start, "42601", text, .{name});
        };
        switch (name) {
            .analyze => result.analyze = is_on,
            .costs => result.costs = is_on,
            .generic_plan => is_generic = is_on,
            .summary => result.summary = is_on,
            .timing => result.timing = is_on,
            .verbose => result.verbose = is_on,
            .wal => counts_log = is_on,
            else => {}, // What they tell of PostgreSQL has no meaning here.
        }
    }
    const refused: []const u8 = if (result.analyze)
        if (is_generic) "s ANALYZE and GENERIC_PLAN cannot be used together" else return result
    else if (counts_log)
        " WAL requires ANALYZE"
    else if (result.timing == true)
        " TIMING requires ANALYZE"
    else
        return result;
    return parser.refuse(start, "22023", "EXPLAIN option{s}", .{refused});
}

fn formatOf(
    parser: *Parser,
    start: Token,
    value: []const u8,
) Error!ast.ExplainStmt.Format {
    if (value.len == 0) return parser.refuse(start, "42601", "format requires a parameter", .{});
    inline for (comptime std.enums.values(ast.ExplainStmt.Format)) |format| {
        if (std.ascii.eqlIgnoreCase(value, @tagName(format))) return format;
    }
    const text = "unrecognized value for EXPLAIN option \"format\": \"{s}\"";
    return parser.refuse(start, "22023", text, .{value});
}

// ── LOCK TABLE ──

/// Behind LOCK.
pub fn parseLock(parser: *Parser) Error!ast.LockStmt {
    _ = parser.match(.kw_table);
    var tables: std.ArrayList([]const u8) = .empty;
    while (true) {
        try tables.append(parser.arena.allocator(), (try parser.expectMaybeOnly()).name);
        if (!parser.match(.comma)) break;
    }
    const mode: ast.LockMode = if (parser.match(.kw_in)) try parseMode(parser) else .writers;
    return .{
        .tables = tables.items,
        .mode = mode,
        .is_nowait = parser.matchWord("nowait"),
    };
}

fn parseMode(parser: *Parser) Error!ast.LockMode {
    const modes = [_]struct { []const []const u8, ast.LockMode }{
        .{ &.{ "access", "share", "mode" }, .nobody },
        .{ &.{ "row", "share", "mode" }, .nobody },
        .{ &.{ "row", "exclusive", "mode" }, .writers },
        .{ &.{ "share", "update", "exclusive", "mode" }, .writers },
        .{ &.{ "share", "row", "exclusive", "mode" }, .writers },
        .{ &.{ "share", "mode" }, .writers },
        .{ &.{ "exclusive", "mode" }, .writers },
        .{ &.{ "access", "exclusive", "mode" }, .writers },
    };
    for (modes) |mode| if (parser.matchWords(mode[0])) return mode[1];
    return parser.failWith("expected a lock mode, such as ACCESS EXCLUSIVE MODE");
}

/// The statement has the lock already, as SELECT ... FOR UPDATE gets it.
pub fn lock(db: *Database, stmt: *const ast.LockStmt, is_inside: bool) EngineError!void {
    assert(stmt.tables.len > 0);
    if (db.current_txn == null and !is_inside) {
        const text = "LOCK TABLE can only be used in transaction blocks";
        return db.refuse("25P01", "", text, .{});
    }
    for (stmt.tables) |name| switch (try relation.kindOf(db, name) orelse .table) {
        .table, .view => {
            try relation.checkRelation(db, name);
            try access_object.checkLock(db, name, stmt.mode);
        },
        else => {
            const text = "cannot lock relation \"{s}\"";
            return db.refuse("42809", name, text, .{schema.ownName(name)});
        },
    };
}

// ── Tests ──

const Session = @import("answer_test.zig").Session;

test "what only some statements know, or none here" {
    var session: Session = try .init(&.{ "CREATE TABLE a (id int)", "INSERT INTO a VALUES (1)" });
    defer session.deinit();
    const wrong = [_][2][]const u8{
        .{ "42601", "VACUUM (nix) a" },
        .{ "42601", "ANALYZE (full) a" },
        .{ "42601", "EXPLAIN (nix) SELECT 1" },
        .{ "22023", "EXPLAIN (FORMAT nix) SELECT 1" },
        .{ "42601", "LOCK a IN NIX MODE" },
        .{ "25P01", "LOCK a" },
        .{ "42704", "CLUSTER a USING a" },
    };
    for (wrong) |pair| {
        errdefer std.debug.print("{s}\n", .{pair[1]});
        try std.testing.expectEqualStrings(pair[0], (try session.failureOf(pair[1])).sqlstate);
    }
    try session.run("BEGIN");
    try std.testing.expectEqualStrings("25001", (try session.failureOf("VACUUM a")).sqlstate);
    try session.run("ROLLBACK");
}

test "EXPLAIN runs the query only with ANALYZE" {
    var session: Session = try .init(&.{"CREATE SEQUENCE s"});
    defer session.deinit();
    try session.run("EXPLAIN (ANALYZE off, COSTS off, FORMAT text) SELECT nextval('s')");
    try session.expect("SELECT nextval('s')", "1");
    try session.run("EXPLAIN (ANALYZE, BUFFERS) SELECT nextval('s')");
    try session.expect("SELECT nextval('s')", "3");
}
