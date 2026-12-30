//! COPY: rows of a file or a client into a table, and rows of a table or a query out of it.
//!
//! COPY FROM is one statement, however long its data is. The data comes in pieces: a file is read
//! that way, and a client sends it so. `Load` keeps what is left between two of them. A client can
//! be slow, and while something writes, all others wait for it. So `Upload` collects what comes,
//! and writes when it has everything, or much.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const cascade = @import("cascade.zig");
const cast = @import("cast.zig");
const copy_text = @import("copy_text.zig");
const csv = @import("csv.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const failure = @import("failure.zig");
const foreign_key = @import("foreign_key.zig");
const instead_of = @import("instead_of.zig");
const interrupt = @import("interrupt.zig");
const materialized_view = @import("materialized_view.zig");
const Parser = @import("parser.zig").Parser;
const Leaves = @import("partition_write.zig").Leaves;
const RowWriter = @import("row_writer.zig").RowWriter;
const schema = @import("schema.zig");
const system_catalog = @import("system_catalog.zig");
const system_function = @import("system_function.zig");
const table_rules = @import("table_rules.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const trigger = @import("trigger.zig");
const Column = @import("typing.zig").Column;

const ChangedRow = trigger.ChangedRow;
const CopyOptions = ast.CopyOptions;
const CopyStmt = ast.CopyStmt;
const Database = engine.Database;
const EngineError = engine.EngineError;
const Triggers = trigger.Triggers;
const Value = executor.Value;

/// Which way `sql` moves rows between the client and the database, if it is a COPY with STDIN or
/// STDOUT. Null for all others, and if it has an error.
pub fn clientDirection(gpa: Allocator, sql: []const u8) ?ast.CopyDirection {
    var tokenizer: Tokenizer = .init(sql);
    if (tokenizer.next().type != .kw_copy) return null;
    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    var parser = Parser.init(arena.allocator(), sql, &arena) catch return null;
    const stmt = (parser.parseOnlyStatement() catch return null) orelse return null;
    return if (stmt == .copy and stmt.copy.path == null) stmt.copy.direction else null;
}

pub const Query = struct {
    sql: []const u8,
    /// Where it begins in the statement, if it is a part of it.
    start: ?usize = null,
};

/// A COPY with STDIN or STDOUT that can run.
pub const Prepared = struct {
    stmt: *const CopyStmt,
    /// Gives the rows of COPY TO. That of COPY FROM has the columns that its data is for.
    query: Query,
    columns: []const Column,

    /// Refuses the binary format, which only a client of the server can speak.
    pub fn checkText(self: *const Prepared, db: *Database) EngineError!void {
        if (self.stmt.options.format != .binary) return;
        return db.refuse("0A000", "", "only clients of the server have COPY in binary", .{});
    }
};

// ── COPY FROM ──

/// What a COPY FROM knows between two pieces of its data.
pub const Load = struct {
    /// Has the rows that foreign keys and triggers look at after the last one.
    kept: ast.AstArena,
    changes: std.ArrayList(ChangedRow) = .empty,
    /// The data that is not written yet. Belongs to `gpa`.
    pending: std.ArrayList(u8) = .empty,
    gpa: Allocator,
    count: u64 = 0,
    lines: u32 = 0,
    line_end: ?csv.Reader.LineEnd = null,
    has_begun: bool = false,
    has_passed_header: bool = false,
    /// Whether a line `\.` has come, behind which nothing counts.
    has_ended: bool = false,
    /// How much data is in memory, if no single row is longer.
    piece_size: usize = 8 * 1024 * 1024,
    /// How much was still there when the last piece had been read.
    unread_size: usize = 0,

    pub fn init(gpa: Allocator) Load {
        return .{ .gpa = gpa, .kept = .init(gpa) };
    }

    pub fn deinit(self: *Load) void {
        self.pending.deinit(self.gpa);
        self.kept.deinit();
    }

    /// How much data to have before it is read. If a row is longer than a piece, twice what was
    /// there of it, so that its beginning is not read again and again.
    fn sizeWanted(self: *const Load) usize {
        return @max(self.piece_size, 2 * self.unread_size);
    }
};

/// A piece of the rows for the COPY FROM STDIN that runs next.
pub const Piece = struct {
    load: *Load,
    /// The rows, if the client has sent them in the binary format. Otherwise, they are in
    /// `load.pending`.
    rows: ?[]const []const Value = null,
    is_last: bool,
};

/// Runs COPY FROM with a file.
pub fn readFile(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const CopyStmt,
    path: []const u8,
) EngineError!u64 {
    if (stmt.options.format == .binary) return db.refuse("0A000", "", no_binary_files, .{});
    const file = std.Io.Dir.cwd().openFile(db.io, path, .{}) catch |err|
        return noFile(db, path, err, "reading");
    defer file.close(db.io);
    var file_reader = file.reader(db.io, &.{});
    var load: Load = .init(db.allocator);
    defer load.deinit();
    while (true) {
        const wanted = load.sizeWanted() - load.pending.items.len;
        const before = load.pending.items.len;
        file_reader.interface.appendExact(db.allocator, &load.pending, wanted) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (err != error.EndOfStream) return noFile(db, path, err, "reading");
        };
        const is_last = load.pending.items.len - before < wanted;
        try write(db, arena, stmt, .{ .load = &load, .is_last = is_last });
        if (is_last) return load.count;
    }
}

const no_binary_files = "COPY has the binary format only for STDIN and STDOUT";

fn noFile(
    db: *Database,
    path: []const u8,
    err: anyerror,
    comptime what: []const u8,
) EngineError {
    const sqlstate: *const [5:0]u8 = switch (err) {
        error.FileNotFound => "58P01",
        error.AccessDenied, error.PermissionDenied => "42501",
        else => "58030",
    };
    const why = switch (err) {
        error.FileNotFound => "No such file or directory",
        error.AccessDenied, error.PermissionDenied => "Permission denied",
        error.IsDir => "Is a directory",
        else => @errorName(err),
    };
    const text = "could not open file \"{s}\" for " ++ what ++ ": {s}";
    return db.failAs(sqlstate, EngineError.ExecutionError, "", text, .{ path, why });
}

/// Writes the rows of a piece. The last one looks after foreign keys and triggers.
pub fn write(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const CopyStmt,
    piece: Piece,
) EngineError!void {
    const gpa = arena.allocator();
    const load = piece.load;
    const name = stmt.source.table.name;
    const is_instead = instead_of.has(&db.catalog, name, .insert) catch |err|
        return Database.catalogError(err);
    var target = if (is_instead)
        try instead_of.target(db, arena, name)
    else
        try db.writeTarget(arena, name, .{ .kind = .insert, .reads_rows = false });
    defer if (!is_instead) target.table.deinit(db.allocator);
    try materialized_view.checkUse(db, &target.table, .copy);
    // It writes the numbers of an identity as they are.
    target.overriding = .system_value;
    const given = stmt.source.table.columns;
    const columns = if (given.len > 0) given else try copiedColumns(db, gpa, &target);
    const targets = try db.insertTargets(gpa, &target, columns, columns.len);
    for (targets) |index| {
        const column = &target.table.columns[index];
        if (!column.flags.is_generated) continue;
        const text = "column \"{s}\" is a generated column";
        const err = db.refuse("42P10", column.name, text, .{column.name});
        db.detail.explain("Generated columns cannot be used in COPY.", .{});
        return err;
    }
    const events: trigger.Events = .{ .insert = true };
    const triggers: Triggers = try .load(db, arena, &target, events);
    var writer: RowWriter = .init(db, arena, &target, &triggers, false);
    defer writer.deinit();
    if (target.table.isPartitioned()) {
        writer.leaves = try .create(db, arena, &target, &writer, events);
    }
    var rows: Rows = .{
        .db = db,
        .stmt = stmt,
        .load = load,
        .target = &target,
        .is_instead = is_instead,
        .columns = columns,
        .targets = targets,
        .triggers = &triggers,
        .leaves = writer.leaves,
        .keeps_rows = foreign_key.hasAny(&target.table) or triggers.items.len > 0 or
            (if (writer.leaves) |leaves| try leaves.anyNeedsRows() else false),
        .where = if (stmt.where_sql) |sql| where: {
            try table_rules.checkRowCondition(db, arena, &target.table, sql, .copy);
            break :where try db.storedExpr(arena, &target.table, &.{}, sql);
        } else null,
    };
    if (!load.has_begun) try triggers.beforeStatement();
    load.has_begun = true;
    switch (stmt.options.format) {
        .text, .csv => try rows.readText(gpa, piece.is_last),
        .binary => for (piece.rows.?) |values| try rows.add(values, load.count + 1),
    }
    if (piece.is_last and rows.keeps_rows) {
        const rows_written = load.changes.items;
        try cascade.finish(&target.table, &triggers, rows_written, rows_written, writer.leaves);
    }
}

/// The columns without a list: all that are not generated, or all of a view.
fn copiedColumns(
    db: *Database,
    arena: Allocator,
    target: *const Database.WriteTarget,
) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (target.columns) |column| {
        const index = column.index orelse continue;
        if (target.table.columns[index].flags.is_generated) continue;
        try names.append(arena, column.name);
    }
    if (names.items.len > 0) return names.items;
    return nothingToCopy(db, target.named);
}

fn nothingToCopy(db: *Database, name: []const u8) EngineError {
    const text = "COPY has nothing to do for \"{s}\", which has only generated columns";
    return db.refuse("0A000", name, text, .{name});
}

const Rows = struct {
    db: *Database,
    stmt: *const CopyStmt,
    load: *Load,
    target: *const Database.WriteTarget,
    /// Whether it is a view, and its triggers do the work.
    is_instead: bool,
    /// The names of the values of a row, and their places in the table.
    columns: []const []const u8,
    targets: []const u16,
    triggers: *const Triggers,
    /// The partitions if the table is divided.
    leaves: ?*Leaves,
    /// Whether something looks at all rows in the end.
    keeps_rows: bool,
    where: ?*const ast.Expr,
    /// The line of the row, or the lines.
    line_text: []const u8 = "",

    fn readText(self: *Rows, arena: Allocator, is_last: bool) EngineError!void {
        const load = self.load;
        if (load.has_ended) return load.pending.clearRetainingCapacity();
        const options = &self.stmt.options;
        const text = load.pending.items;
        const end = switch (options.format) {
            .csv => end: {
                // Up to version 17, psql sends the line that ends the data, and so did the servers
                // take it. A file can have a value like that.
                const from_client = if (self.stmt.path == null) withoutEndMark(text) else text;
                var reader: csv.Reader = .init(from_client, csvFormat(options));
                reader.force_null = try self.marked(arena, &options.force_null);
                reader.force_not_null = try self.marked(arena, &options.force_not_null);
                break :end try self.readRecords(&reader, is_last);
            },
            .text => end: {
                var reader: copy_text.Reader = .init(text, textFormat(options));
                break :end try self.readRecords(&reader, is_last);
            },
            .binary => unreachable, // SAFETY: `write` has the rows of it.
        };
        // If more comes, the mark is none, and still there to be read.
        load.pending.replaceRangeAssumeCapacity(0, if (is_last) text.len else end, "");
        load.unread_size = load.pending.items.len;
    }

    fn withoutEndMark(text: []const u8) []const u8 {
        const line = std.mem.trimEnd(u8, text, "\r\n");
        const rest = std.mem.cutSuffix(u8, line, "\\.") orelse return text;
        return if (std.mem.endsWith(u8, rest, "\n") or rest.len == 0) rest else text;
    }

    /// For each column whether the option names it.
    fn marked(
        self: *Rows,
        arena: Allocator,
        names: *const CopyOptions.Columns,
    ) EngineError![]const bool {
        const marks = try arena.alloc(bool, self.columns.len);
        for (marks, self.columns) |*mark, column| mark.* = names.has(column);
        return marks;
    }

    /// Writes all whole records. Returns the place behind them.
    fn readRecords(self: *Rows, reader: anytype, is_last: bool) EngineError!usize {
        const load = self.load;
        reader.is_last = is_last;
        reader.line_end = load.line_end;
        reader.lines_ended = load.lines;
        defer load.lines = reader.lines_ended;
        defer load.line_end = reader.line_end;
        var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
        defer arena.deinit();
        while (true) {
            _ = arena.reset(.retain_capacity);
            const start = reader.position;
            const record = reader.next(arena.allocator()) catch |err| switch (err) {
                error.NeedsMore => return reader.position,
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidCsv => {
                    self.line_text = reader.text[start..reader.position];
                    const failed = self.db.fail(EngineError.InvalidCsv, "", "{s}", .{reader.why});
                    return self.at(reader.line, null, null, failed);
                },
            } orelse {
                // The reader has no more, also if only a mark for the end says so.
                load.has_ended = load.has_ended or reader.is_last;
                return reader.text.len;
            };
            self.line_text = std.mem.trimEnd(u8, reader.text[start..reader.position], "\r\n");
            const is_header = self.stmt.options.header != .none and !load.has_passed_header;
            load.has_passed_header = true;
            if (is_header) {
                if (self.stmt.options.header == .match) {
                    self.checkHeader(record) catch |err|
                        return self.at(reader.line, null, null, err);
                }
                continue;
            }
            const values = try self.valuesOf(arena.allocator(), record, reader.line);
            try self.add(values, reader.line);
        }
    }

    fn checkHeader(self: *Rows, record: []const ?[]const u8) EngineError!void {
        const db = self.db;
        if (record.len != self.columns.len) {
            const text = "wrong number of fields in header line: got {d}, expected {d}";
            const args = .{ record.len, self.columns.len };
            return db.failAs("22P04", EngineError.InvalidCsv, "", text, args);
        }
        for (record, self.columns, 1..) |field, column, place| {
            const name = field orelse {
                const text = "column name mismatch in header line field {d}: got null value, " ++
                    "expected \"{s}\"";
                return db.failAs("22P04", EngineError.InvalidCsv, "", text, .{ place, column });
            };
            if (std.mem.eql(u8, name, column)) continue;
            const text = "column name mismatch in header line field {d}: got \"{s}\", " ++
                "expected \"{s}\"";
            const args = .{ place, name, column };
            return db.failAs("22P04", EngineError.InvalidCsv, "", text, args);
        }
    }

    /// The texts of a record, each for its column.
    fn valuesOf(
        self: *Rows,
        arena: Allocator,
        record: []const ?[]const u8,
        line: u64,
    ) EngineError![]const Value {
        const db = self.db;
        if (record.len < self.columns.len) {
            const text = "missing data for column \"{s}\"";
            const args = .{self.columns[record.len]};
            const err = db.failAs("22P04", EngineError.InvalidCsv, "", text, args);
            return self.at(line, null, null, err);
        }
        if (record.len > self.columns.len) {
            const text = "extra data after last expected column";
            const err = db.failAs("22P04", EngineError.InvalidCsv, "", text, .{});
            return self.at(line, null, null, err);
        }
        const values = try arena.alloc(Value, record.len);
        for (values, record, self.columns, self.targets) |*value, field, column, place| {
            const text = field orelse {
                value.* = .null_value;
                continue;
            };
            const has_zero = std.mem.findScalar(u8, text, 0) != null;
            if (has_zero or !std.unicode.utf8ValidateSlice(text)) {
                const why = "invalid byte sequence for encoding \"UTF8\"";
                const err = db.failAs("22021", EngineError.InvalidValue, "", why, .{});
                return self.at(line, column, null, err);
            }
            value.* = .{ .text = text };
            const target: cast.Target = .ofColumn(&self.target.table.columns[place]);
            const reader = system_function.inputFunction(target) orelse continue;
            const function = system_function.find(reader).?;
            value.* = system_function.run(db, arena, function, &.{value.*}) catch |err|
                return self.at(line, column, value.*, engine.evalError(err));
        }
        return values;
    }

    /// Writes a row. `line` is where it comes from.
    fn add(self: *Rows, values: []const Value, line: u64) EngineError!void {
        const db = self.db;
        const table = &self.target.table;
        var scratch: ast.AstArena = .init(db.allocator);
        defer scratch.deinit();
        const arena = if (self.keeps_rows) &self.load.kept else &scratch;
        const gpa = arena.allocator();
        if (values.len != self.targets.len) {
            const text = "row field count is {d}, expected {d}";
            const args = .{ values.len, self.targets.len };
            const err = db.failAs("22P04", EngineError.InvalidCsv, "", text, args);
            return self.at(line, null, null, err);
        }
        const given = try gpa.alloc(?Value, table.columns.len);
        @memset(given, null);
        for (values, self.targets) |value, index| given[index] = value;
        // The new row has copies of the values.
        const row = db.wholeRow(gpa, self.target, given) catch |err| {
            const place = self.placeOf(gpa, values, err) orelse
                return self.at(line, null, null, err);
            return self.at(line, self.columns[place], values[place], err);
        };
        if (self.where) |condition| {
            const read = Database.borrowedRow(gpa, self.target.names, row);
            const truth = db.truthOf(gpa, condition, &read) catch |err|
                return self.at(line, null, null, err);
            if (truth != true) return;
        }
        self.writeRow(arena, row) catch |err| return self.at(line, null, null, err);
    }

    /// The place of the value that its column has refused with `err`, if it is one of them.
    fn placeOf(self: *Rows, arena: Allocator, values: []const Value, err: EngineError) ?usize {
        for (values, self.targets, 0..) |value, index, place| {
            const column = &self.target.table.columns[index];
            _ = self.db.valueFor(arena, column, value) catch |refused|
                return if (refused == err) place else null;
        }
        return null;
    }

    fn writeRow(self: *Rows, arena: *ast.AstArena, row: []Value) EngineError!void {
        const db = self.db;
        const load = self.load;
        const proposed: ChangedRow = .{ .old = null, .new = row };
        const gpa = arena.allocator();
        if (self.is_instead) {
            const done = try self.triggers.insteadOfRow(gpa, proposed);
            load.count += @intFromBool(done != null);
            return;
        }
        const leaf = if (self.leaves) |leaves| try leaves.leafFor(row) else null;
        const target = if (leaf) |own| &own.target else self.target;
        const triggers = if (leaf) |own| &own.triggers else self.triggers;
        const values = try triggers.proposed(gpa, target, proposed, row) orelse return;
        if (leaf) |own| if (triggers.hasBeforeRow()) try own.checkStays(values);
        try db.completeRow(gpa, target, values);
        const rows = [_]ChangedRow{.{
            .old = null,
            .new = values,
            // The next piece of the data opens the partitions again.
            .partition = if (leaf == null) "" else try gpa.dupe(u8, target.table.name),
            .turn = load.count,
        }};
        const written = try db.insertRows(arena, target, &rows, null, triggers);
        load.count += 1;
        if (self.keeps_rows) try load.changes.appendSlice(load.kept.allocator(), written);
    }

    /// `err`, and where in the data it comes from.
    fn at(
        self: *Rows,
        line: u64,
        column: ?[]const u8,
        value: ?Value,
        err: EngineError,
    ) EngineError {
        const table = self.target.named;
        const detail = &self.db.detail;
        const line_text = if (std.unicode.utf8ValidateSlice(self.line_text)) self.line_text else "";
        const text = if (value) |given| switch (given) {
            .text => |text| text,
            .null_value => "null input",
            else => "",
        } else if (column == null) line_text else "";
        const has_quotes = value == null or value.? != .null_value;
        const quote = if (has_quotes) "\"" else "";
        // Which column it is stands here too.
        if (column != null) detail.context_len = 0;
        const format = "COPY {s}, line {d}{s}{s}{s}{s}{s}{s}";
        detail.place(format, .{
            table,
            line,
            if (column != null) ", column " else "",
            column orelse "",
            if (text.len > 0) ": " else "",
            if (text.len > 0) quote else "",
            failure.shortened(text),
            if (text.len > 0) quote else "",
        });
        return err;
    }
};

fn csvFormat(options: *const CopyOptions) csv.Format {
    return .{
        .delimiter = (&options.delimiter)[0..1],
        .null_text = options.null_text,
        .quote = options.quote,
        .escape = options.escape,
    };
}

fn textFormat(options: *const CopyOptions) copy_text.Format {
    return .{ .delimiter = options.delimiter, .null_text = options.null_text };
}

/// A COPY FROM STDIN whose data comes from somebody else, a bit at a time.
pub const Upload = struct {
    db: *Database,
    /// Has the statement.
    arena: ast.AstArena,
    sql: []const u8,
    prepared: Prepared,
    load: Load,
    /// Whether it has begun a transaction itself, because its data came in more than one piece.
    has_transaction: bool = false,

    /// Finds out what the statement wants. `self` must stay where it is until `close`.
    pub fn open(self: *Upload, db: *Database, sql: []const u8) EngineError!void {
        self.* = .{
            .db = db,
            .arena = .init(db.allocator),
            .sql = "",
            .prepared = undefined,
            .load = .init(db.allocator),
        };
        errdefer self.close();
        self.sql = try self.arena.allocator().dupe(u8, sql);
        self.prepared = try db.prepareCopy(&self.arena, self.sql);
        assert(self.prepared.stmt.direction == .from);
    }

    /// Takes back what is not finished. The database still knows its last error after it.
    pub fn close(self: *Upload) void {
        if (self.has_transaction) {
            const detail = self.db.detail;
            defer self.db.detail = detail;
            self.run("ROLLBACK") catch {}; // It is gone with an error too.
        }
        self.load.deinit();
        self.arena.deinit();
    }

    /// Takes the next part of the data in the text or CSV format.
    pub fn give(self: *Upload, data: []const u8) EngineError!void {
        assert(self.prepared.stmt.options.format != .binary);
        const load = &self.load;
        if (load.has_ended) return;
        var rest = data;
        while (rest.len > 0) {
            const wanted = load.sizeWanted();
            const count = @min(rest.len, wanted - load.pending.items.len);
            try load.pending.appendSlice(load.gpa, rest[0..count]);
            rest = rest[count..];
            if (load.pending.items.len == wanted) try self.write(null, false);
        }
    }

    /// Takes the next rows of the binary format.
    pub fn giveRows(self: *Upload, rows: []const []const Value) EngineError!void {
        assert(self.prepared.stmt.options.format == .binary);
        try self.write(rows, false);
    }

    /// Ends the data. Returns how many rows are new. `rows` has the last ones in the binary format.
    pub fn finish(self: *Upload, rows: []const []const Value) EngineError!u64 {
        const is_binary = self.prepared.stmt.options.format == .binary;
        try self.write(if (is_binary) rows else null, true);
        if (self.has_transaction) {
            self.has_transaction = false;
            try self.run("COMMIT");
        }
        return self.load.count;
    }

    fn write(self: *Upload, rows: ?[]const []const Value, is_last: bool) EngineError!void {
        const db = self.db;
        if (!is_last and db.current_txn == null) {
            try self.run("BEGIN");
            self.has_transaction = true;
        }
        const piece: Piece = .{ .load = &self.load, .rows = rows, .is_last = is_last };
        db.copied = &piece;
        defer db.copied = null;
        try self.run(self.sql);
    }

    /// All parts of the data are one statement, which has to stop as a whole.
    fn run(self: *Upload, sql: []const u8) EngineError!void {
        const outer = interrupt.begin(self.db);
        defer interrupt.end(outer);
        var result = try self.db.execSQL(sql);
        result.close(self.db.allocator);
    }
};

// ── COPY TO ──

/// The query with the rows that COPY TO gives, or with the columns that COPY FROM takes.
pub fn queryOf(db: *Database, arena: Allocator, stmt: *const CopyStmt) EngineError!Query {
    const table = switch (stmt.source) {
        .query => |query| return .{ .sql = query.sql, .start = query.start },
        .table => |table| table,
    };
    const info = if (try db.isView(table.name)) null else try db.openTable(table.name);
    defer if (info) |opened| opened.deinit(db.allocator);
    var list: Writer.Allocating = .init(arena);
    for (table.columns) |name| {
        if (info) |opened| {
            for (opened.columns) |column| {
                if (std.ascii.eqlIgnoreCase(column.name, name)) break;
            } else return db.noColumn(table.name, name);
        }
        list.writer.print(", \"{s}\"", .{name}) catch return error.OutOfMemory;
    }
    if (info) |opened| if (stmt.direction == .to and opened.isPartitioned()) {
        const text = "cannot copy from partitioned table \"{s}\"";
        const err = db.refuse("42809", table.name, text, .{schema.ownName(table.name)});
        db.detail.suggest("Try the COPY (SELECT ...) TO variant.", .{});
        return err;
    };
    if (table.columns.len == 0) if (info) |opened| {
        for (opened.columns) |column| {
            if (column.flags.is_generated) continue;
            list.writer.print(", \"{s}\"", .{column.name}) catch return error.OutOfMemory;
        }
        if (list.written().len == 0) return nothingToCopy(db, table.name);
    };
    const columns = std.mem.cutPrefix(u8, list.written(), ", ") orelse "*";
    if (system_catalog.has(table.name)) {
        const sql = try std.fmt.allocPrint(arena, "SELECT {s} FROM {s}", .{ columns, table.name });
        return .{ .sql = sql };
    }
    const place = schema.placeOf(&db.catalog, table.name) catch |err|
        return Database.catalogError(err);
    return .{ .sql = try std.fmt.allocPrint(arena, "SELECT {s} FROM {f}", .{ columns, place }) };
}

/// The options about single columns name some that COPY copies.
pub fn checkForced(db: *Database, stmt: *const CopyStmt, columns: []const Column) EngineError!void {
    const options = &stmt.options;
    for ([_]struct { *const CopyOptions.Columns, []const u8 }{
        .{ &options.force_quote, "FORCE_QUOTE" },
        .{ &options.force_not_null, "FORCE_NOT_NULL" },
        .{ &options.force_null, "FORCE_NULL" },
    }) |option| {
        const wanted, const option_name = option;
        for (wanted.names) |name| {
            for (columns) |*column| {
                if (std.ascii.eqlIgnoreCase(column.name, name)) break;
            } else {
                const text = "{s} column \"{s}\" not referenced by COPY";
                return db.refuse("42P10", name, text, .{ option_name, name });
            }
        }
    }
}

/// Writes the lines of COPY TO in the text or CSV format.
pub const Lines = struct {
    options: *const CopyOptions,
    names: []const []const u8,

    /// The first line, if the options ask for one.
    pub fn writeHeader(self: *const Lines, out: *Writer) Writer.Error!void {
        if (self.options.header == .none) return;
        for (self.names, 0..) |name, i| {
            if (i > 0) try out.writeByte(self.options.delimiter);
            switch (self.options.format) {
                .csv => try csv.writeField(out, self.csvFormatOf(), name),
                .text => try copy_text.writeField(out, textFormat(self.options), name),
                .binary => unreachable, // SAFETY: it has no lines.
            }
        }
        try out.writeByte('\n');
    }

    /// Null stands for NULL.
    pub fn write(self: *const Lines, out: *Writer, texts: []const ?[]const u8) Writer.Error!void {
        for (texts, self.names, 0..) |text, name, i| {
            if (i > 0) try out.writeByte(self.options.delimiter);
            switch (self.options.format) {
                .csv => {
                    const format = self.csvFormatOf();
                    const has_quotes = text != null and self.options.force_quote.has(name);
                    if (has_quotes) {
                        try csv.writeQuoted(out, format, text.?);
                    } else {
                        try csv.writeField(out, format, text);
                    }
                },
                .text => try copy_text.writeField(out, textFormat(self.options), text),
                .binary => unreachable, // SAFETY: it has no lines.
            }
        }
        try out.writeByte('\n');
    }

    fn csvFormatOf(self: *const Lines) csv.Format {
        var format = csvFormat(self.options);
        format.has_one_column = self.names.len == 1;
        return format;
    }
};

/// Writes the rows of a COPY TO in the text or CSV format. Returns how many there are.
pub fn writeRows(
    db: *Database,
    arena: Allocator,
    stmt: *const CopyStmt,
    /// Of the query that `queryOf` gives.
    result: *engine.QueryResult,
    out: *Writer,
) EngineError!u64 {
    const rows = &(result.rows orelse return EngineError.ExecutionError);
    const names = try rows.columns(arena);
    const lines: Lines = .{ .options = &stmt.options, .names = names };
    lines.writeHeader(out) catch return EngineError.ExecutionError;
    var scratch: std.heap.ArenaAllocator = .init(db.allocator);
    defer scratch.deinit();
    const texts = try arena.alloc(?[]const u8, names.len);
    var count: u64 = 0;
    while (rows.next() catch |err| return engine.rowError(err)) |next_row| : (count += 1) {
        var row = next_row;
        defer row.deinit();
        _ = scratch.reset(.retain_capacity);
        for (texts, row.values) |*text, value| text.* = switch (value) {
            .null_value => null,
            .boolean => |boolean| if (boolean) "t" else "f",
            else => try cast.format(scratch.allocator(), value),
        };
        lines.write(out, texts) catch return EngineError.ExecutionError;
    }
    return count;
}

/// Runs COPY TO with a file.
pub fn writeFile(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const CopyStmt,
    path: []const u8,
) EngineError!u64 {
    if (stmt.options.format == .binary) return db.refuse("0A000", "", no_binary_files, .{});
    // A query that is wrong leaves the file alone.
    const query = try queryOf(db, arena.allocator(), stmt);
    try checkForced(db, stmt, try db.checkCopyQuery(arena, query));
    errdefer db.detail.moveBy(query.start);
    var result = try db.execSQLUnlocked(query.sql);
    defer result.close(db.allocator);
    const file = std.Io.Dir.cwd().createFile(db.io, path, .{}) catch |err|
        return noFile(db, path, err, "writing");
    defer file.close(db.io);
    var buffer: [4096]u8 = undefined;
    var file_writer = file.writer(db.io, &buffer);
    const count = try writeRows(db, arena.allocator(), stmt, &result, &file_writer.interface);
    file_writer.interface.flush() catch return EngineError.ExecutionError;
    return count;
}
