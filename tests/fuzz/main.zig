//! Runs the statements of the answer files, `src/sql/testdata`, and others that are made of them by
//! chance. Most of those are nonsense. Silica can refuse each of them, but none may end the process
//! or keep memory, and the columns that a client is told of have to be those that it gets.
//!
//! One seed decides on all of them, so a failure comes back with it:
//!
//!     zig build test-fuzz -- --seeds 200 --first 1
//!     zig build test-fuzz -- --seed 17 --print

const std = @import("std");
const silica = @import("silica");
const mutation = @import("mutator.zig");
const Driver = @import("driver.zig").Driver;
const Bound = mutation.Bound;
const Mutator = mutation.Mutator;
const Target = silica.cast.Target;
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const std_options: std.Options = .{ .log_level = .err };
pub const panic = std.debug.FullPanic(tellPanic);

/// A database gets no more. Many of the statements ask for it.
const memory_max = 1 << 30;
/// The statements of a longer file are cut into parts of so many.
const statements_max = 300;
const changes_per_statement = 3;
const time_limit = "SET statement_timeout = '1s'";
/// So many tables of a file go through COPY.
const tables_max = 3;

/// What runs now, for the message of a panic.
var now: struct { seed: u64 = 0, statement: []const u8 = "" } = .{};

fn tellPanic(message: []const u8, address: ?usize) noreturn {
    std.debug.print(
        "\nThe same again: zig build test-fuzz -- --seed {d}\nThe statement: {s}\n",
        now,
    );
    std.debug.defaultPanic(message, address);
}

pub fn main(init: std.process.Init) !u8 {
    const arena = init.arena.allocator();
    const arguments = try init.minimal.args.toSlice(arena);
    const options: Options = try .parse(arguments[2..]);
    const files = try readFiles(arena, init.io, arguments[1]);
    // Tells who has kept memory, which takes too long for many seeds.
    var watcher: std.heap.DebugAllocator(.{ .stack_trace_frames = 12 }) = .init;
    defer _ = watcher.deinit();
    const gpa = if (options.count == 1) watcher.allocator() else std.heap.smp_allocator;
    var count: usize = 0;
    for (options.first..options.first + options.count) |seed| {
        count += run(gpa, init.io, files, seed, options.is_printing) catch |err| {
            std.debug.print("\nThe same again: zig build test-fuzz -- --seed {d}\n", .{seed});
            return err;
        };
    }
    std.debug.print("{d} seeds, {d} statements\n", .{ options.count, count });
    return 0;
}

const Options = struct {
    first: u64 = 1,
    count: u64 = 100,
    is_printing: bool = false,

    fn parse(arguments: []const []const u8) !Options {
        var self: Options = .{};
        var rest = arguments;
        while (rest.len > 0) {
            if (std.mem.eql(u8, rest[0], "--print")) {
                self.is_printing = true;
                rest = rest[1..];
                continue;
            }
            if (rest.len == 1) return error.UnknownOption;
            const number = try std.fmt.parseInt(u64, rest[1], 10);
            if (std.mem.eql(u8, rest[0], "--seed")) {
                self.first = number;
                self.count = 1;
            } else if (std.mem.eql(u8, rest[0], "--first")) {
                self.first = number;
            } else if (std.mem.eql(u8, rest[0], "--seeds")) {
                self.count = number;
            } else return error.UnknownOption;
            rest = rest[2..];
        }
        return self;
    }
};

const Statements = []const []const u8;

/// The statements of each file, in the order of the names.
fn readFiles(arena: Allocator, io: Io, path: []const u8) ![]const Statements {
    const dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var entries = dir.iterate();
    while (try entries.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".sql")) continue;
        try names.append(arena, try arena.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, names.items, {}, isBefore);
    var files: std.ArrayList(Statements) = .empty;
    for (names.items) |name| {
        const text = try dir.readFileAlloc(io, name, arena, .unlimited);
        var statements: std.ArrayList([]const u8) = .empty;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |line| {
            if (line.len > 0 and isUsed(line)) try statements.append(arena, line);
        }
        if (statements.items.len > 0) try files.append(arena, statements.items);
    }
    return files.items;
}

fn isBefore(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Whether it is a statement, and none that would write a file, wait or lift the limits.
fn isUsed(line: []const u8) bool {
    if (std.mem.startsWith(u8, line, "--")) return false;
    for ([_][]const u8{ "copy", "pg_sleep", "_timeout", "reset all", "discard" }) |word| {
        if (std.ascii.findIgnoreCase(line, word) != null) return false;
    }
    return true;
}

/// Returns how many statements it has run.
fn run(
    gpa: Allocator,
    io: Io,
    files: []const Statements,
    seed: u64,
    is_printing: bool,
) !usize {
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena_state.deinit();
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    const own = files[random.uintLessThan(usize, files.len)];
    const mutator: Mutator = .{
        .arena = arena_state.allocator(),
        .random = random,
        .own = own,
        .other = files[random.uintLessThan(usize, files.len)],
    };
    const start = random.uintLessThan(usize, own.len -| statements_max + 1);
    var limited: Limited = .{ .inner = gpa };
    {
        const db = try limited.allocator().create(silica.Database);
        defer limited.allocator().destroy(db);
        db.* = try .open(io, limited.allocator(), ":memory:", .{});
        defer db.close();
        now = .{ .seed = seed };
        try execute(db, time_limit);
        for (own[0..start]) |statement| if (makesSomething(statement)) try execute(db, statement);
        var driver: Driver = try .init(mutator.arena, random, db);
        defer driver.deinit();
        const client: Client = .{
            .db = db,
            .mutator = &mutator,
            .driver = if (random.boolean()) &driver else null,
            .is_printing = is_printing,
        };
        for (own[start..@min(start + statements_max, own.len)]) |statement| {
            try client.send(statement);
            for (0..changes_per_statement) |_| {
                const changed = try mutator.change(statement) orelse continue;
                if (isUsed(changed)) try client.send(changed);
            }
        }
        if (client.driver) |own_driver| {
            now.statement = "(values and tables)";
            for ([_][]const u8{ "ROLLBACK", "RESET ALL", time_limit }) |statement| {
                try own_driver.send(statement, &.{});
            }
            try own_driver.finish(try pickTables(mutator.arena, random, db));
        }
        now.statement = "(the end)";
    }
    if (limited.used != 0) {
        std.debug.print("{d} bytes are still there after the end\n", .{limited.used});
        return error.MemoryKept;
    }
    const count: usize = @min(statements_max, own.len);
    return count * (1 + changes_per_statement);
}

/// Some of the tables that the statements have made.
fn pickTables(arena: Allocator, random: std.Random, db: *silica.Database) ![]const []const u8 {
    var result = db.exec(
        \\SELECT oid::regclass::text FROM pg_class
        \\WHERE relkind = 'r' AND relnatts > 0 AND relnamespace = 'public'::regnamespace
        \\ORDER BY relname
    ) catch return &.{};
    defer result.close(db.allocator);
    var names: std.ArrayList([]const u8) = .empty;
    const rows = &(result.rows orelse return &.{});
    while (rows.next() catch return &.{}) |found| {
        var row = found;
        defer row.deinit();
        try names.append(arena, try arena.dupe(u8, row.values[0].text));
    }
    random.shuffle([]const u8, names.items);
    return names.items[0..@min(tables_max, names.items.len)];
}

fn makesSomething(statement: []const u8) bool {
    for ([_][]const u8{ "create", "insert", "alter", "set", "do" }) |word| {
        if (std.ascii.startsWithIgnoreCase(statement, word)) return true;
    }
    return false;
}

/// Sends a statement in one of the ways that a client can.
const Client = struct {
    db: *silica.Database,
    mutator: *const Mutator,
    /// Set if the statements go through the protocol of the server.
    driver: ?*Driver,
    is_printing: bool,

    fn send(self: *const Client, statement: []const u8) !void {
        const way = self.mutator.random.uintLessThan(u8, 4);
        const bound = if (way < 2) try self.mutator.bind(statement) else null;
        if (self.is_printing) {
            const text = if (bound) |own| own.statement else statement;
            std.debug.print("{s}\n", .{text});
        }
        if (self.driver) |driver| {
            now.statement = if (bound) |own| own.statement else statement;
            return driver.send(now.statement, if (bound) |own| own.constants else &.{});
        }
        const own = bound orelse return execute(self.db, statement);
        if (way == 0) return self.sendBound(&own);
        const arena = self.mutator.arena;
        const constants = try std.mem.join(arena, ", ", own.constants);
        const parts = [_][]const u8{ own.statement, constants };
        try execute(self.db, try std.fmt.allocPrint(arena, "PREPARE fuzz AS {s}", .{parts[0]}));
        try execute(self.db, try std.fmt.allocPrint(arena, "EXECUTE fuzz ({s})", .{parts[1]}));
        try execute(self.db, "DEALLOCATE ALL");
    }

    /// As a driver does it: it can say what types the parameters have, and is told the others. It
    /// runs the statement again with other values, which are NULL here.
    fn sendBound(self: *const Client, bound: *const Bound) !void {
        now.statement = bound.statement;
        const db = self.db;
        var arena: silica.ast.AstArena = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const given = try gpa.alloc(Target, bound.constants.len);
        for (given) |*to| to.* = self.pickType();
        const told = db.describe(&arena, bound.statement, given) catch return;
        const types = try gpa.dupe(Target, told.parameters);
        for (types) |*to| if (to.column_type == .untyped) {
            to.* = .{ .column_type = .text };
        };
        var statement = db.prepareFor(db.allocator, bound.statement, types) catch return;
        defer statement.close();
        for ([_]bool{ false, true }) |is_null| {
            for (0..statement.bound_params.len) |i| {
                const has_value = !is_null and i < bound.constants.len and i < types.len;
                const text = if (has_value) std.mem.trim(u8, bound.constants[i], "'") else "";
                const value: silica.Value = if (has_value)
                    silica.cast.cast(gpa, .{ .text = text }, types[i], .explicit) catch .null_value
                else
                    .null_value;
                try statement.bind(i, value);
            }
            var result = statement.execute() catch continue;
            defer result.close(db.allocator);
            try checkColumns(&result, told, bound.statement);
        }
    }

    fn pickType(self: *const Client) Target {
        const types = [_]silica.cast.Target{
            .{ .column_type = .integer }, .{ .column_type = .text },
            .{ .column_type = .numeric }, .{ .column_type = .timestamptz },
            .{ .column_type = .jsonb },   .{ .column_type = .boolean },
        };
        const place = self.mutator.random.uintLessThan(usize, 2 * types.len);
        return if (place < types.len) types[place] else .{ .column_type = .untyped };
    }
};

/// As a client of the server does it: first it asks for the columns, and then it gets the rows.
fn execute(db: *silica.Database, statement: []const u8) !void {
    now.statement = statement;
    var arena: silica.ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const told = db.describe(&arena, statement, &.{}) catch null;
    var result = db.exec(statement) catch return;
    defer result.close(db.allocator);
    try checkColumns(&result, told, statement);
}

/// `told` is null for an error, which the server sends instead of the rows.
fn checkColumns(
    result: *silica.QueryResult,
    told: ?silica.typing.Description,
    statement: []const u8,
) !void {
    const rows = &(result.rows orelse return);
    var row = rows.next() catch return orelse return;
    defer row.deinit();
    const description = told orelse return;
    const count = if (description.columns) |columns| columns.len else 0;
    if (count == row.values.len) return;
    std.debug.print("{d} columns instead of {d}: {s}\n", .{ row.values.len, count, statement });
    return error.OtherColumns;
}

/// Has no more than `memory_max`, and knows how much of it is in use.
const Limited = struct {
    inner: Allocator,
    used: usize = 0,

    fn allocator(self: *Limited) Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }

    fn alloc(context: *anyopaque, len: usize, alignment: std.mem.Alignment, address: usize) ?[*]u8 {
        const self: *Limited = @ptrCast(@alignCast(context));
        if (self.used + len > memory_max) return null;
        const memory = self.inner.rawAlloc(len, alignment, address) orelse return null;
        self.used += len;
        return memory;
    }

    fn resize(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        len: usize,
        address: usize,
    ) bool {
        const self: *Limited = @ptrCast(@alignCast(context));
        if (self.used - memory.len + len > memory_max) return false;
        if (!self.inner.rawResize(memory, alignment, len, address)) return false;
        self.used = self.used - memory.len + len;
        return true;
    }

    fn remap(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        len: usize,
        address: usize,
    ) ?[*]u8 {
        const self: *Limited = @ptrCast(@alignCast(context));
        if (self.used - memory.len + len > memory_max) return null;
        const moved = self.inner.rawRemap(memory, alignment, len, address) orelse return null;
        self.used = self.used - memory.len + len;
        return moved;
    }

    fn free(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, address: usize) void {
        const self: *Limited = @ptrCast(@alignCast(context));
        self.used -= memory.len;
        self.inner.rawFree(memory, alignment, address);
    }
};
