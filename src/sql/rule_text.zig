//! Which tables and columns the policies read, and what policies and triggers do when a table or a
//! column gets another name. PostgreSQL keeps numbers of tables and columns in them. The catalog
//! has names and texts instead, so they change with the table, as those of the views do in
//! `view_text.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const catalog_mod = @import("catalog.zig");
const column_names = @import("column_names.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Parser = @import("parser.zig").Parser;
const schema = @import("schema.zig");
const StoredPolicy = @import("stored_policy.zig").StoredPolicy;
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const tokenizer = @import("tokenizer.zig");
const Token = tokenizer.Token;
const view_text = @import("view_text.zig");
const Reading = view_text.Reading;

/// A condition of a policy with a table before each name that could mean something else later. It
/// is read as the one of a query.
pub fn settled(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    condition: []const u8,
) EngineError![]const u8 {
    const gpa = arena.allocator();
    const start = try beginning(gpa, table);
    const whole = try std.mem.concat(gpa, u8, &.{ start, condition, ending });
    const text = try view_text.settled(db, arena, whole);
    return text[start.len .. text.len - ending.len];
}

fn beginning(gpa: Allocator, table: []const u8) Allocator.Error![]const u8 {
    return std.fmt.allocPrint(gpa, "SELECT 1 FROM {s} WHERE (", .{
        try view_text.writtenFull(gpa, table),
    });
}

/// Behind a condition that ends with a comment too.
const ending = "\n)";

/// The policies that read a table, or one of its columns. A policy of the table itself always does.
pub fn readersOf(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    column: ?[]const u8,
) EngineError![]const StoredPolicy {
    const gpa = arena.allocator();
    var readers: std.ArrayList(StoredPolicy) = .empty;
    const all = db.catalog.listPolicies(gpa) catch |err| return Database.catalogError(err);
    for (all) |policy| {
        const start = try beginning(gpa, policy.table_name);
        for ([_]?[]const u8{ policy.using_expr, policy.with_check_expr }) |condition| {
            const sql = condition orelse continue;
            const whole = try std.mem.concat(gpa, u8, &.{ start, sql, ending });
            const reading = try Reading.of(db, arena, whole) orelse continue;
            const does_read = if (column) |name|
                reading.reads(table, name)
            else
                reading.names(table);
            if (!does_read) continue;
            try readers.append(gpa, policy);
            break;
        }
    }
    return readers.items;
}

/// The policies with their new texts, and the triggers of the table.
pub const Renaming = struct {
    db: *Database,
    arena: *ast.AstArena,
    change: view_text.Change,
    policies: []const Policy = &.{},
    triggers: []const *const StoredTrigger = &.{},

    const Policy = struct {
        old: StoredPolicy,
        new: StoredPolicy,
        /// What the conditions that change were before.
        readings: [2]?Reading,
    };

    /// Before the statement does it.
    pub fn of(
        db: *Database,
        arena: *ast.AstArena,
        change: *const view_text.Change,
    ) EngineError!Renaming {
        const gpa = arena.allocator();
        var self: Renaming = .{ .db = db, .arena = arena, .change = change.* };
        self.triggers = db.catalog.triggersOf(gpa, change.table) catch |err|
            return Database.catalogError(err);
        var policies: std.ArrayList(Policy) = .empty;
        const all = db.catalog.listPolicies(gpa) catch |err| return Database.catalogError(err);
        for (all) |*old| {
            const is_own = std.mem.eql(u8, old.table_name, change.table);
            var policy: Policy = .{ .old = old.*, .new = old.*, .readings = @splat(null) };
            const is_moved = is_own and change.column == null;
            if (is_moved) policy.new.table_name = change.new_name;
            const using = try self.changed(&policy, old.using_expr, 0);
            const with_check = try self.changed(&policy, old.with_check_expr, 1);
            policy.new.using_expr = using;
            policy.new.with_check_expr = with_check;
            const has_changed = policy.readings[0] != null or policy.readings[1] != null;
            if (is_moved or has_changed) try policies.append(gpa, policy);
        }
        self.policies = policies.items;
        return self;
    }

    /// A condition with the new name. Without the old one it stays as it is, and so does one that
    /// is broken, which no query can use.
    fn changed(
        self: *const Renaming,
        policy: *Policy,
        condition: ?[]const u8,
        place: usize,
    ) EngineError!?[]const u8 {
        const sql = condition orelse return null;
        const gpa = self.arena.allocator();
        const start = try beginning(gpa, policy.old.table_name);
        const written = try std.mem.concat(gpa, u8, &.{ start, sql, ending });
        const whole = try view_text.settled(self.db, self.arena, written);
        const reading = try Reading.of(self.db, self.arena, whole) orelse return sql;
        var edits: view_text.Edits = .{ .gpa = gpa, .sql = whole, .start = start.len };
        if (self.change.column) |column| {
            if (!reading.reads(self.change.table, column)) return sql;
            if (view_text.Renaming.needsNames(&reading, self.change.table, column)) {
                return self.refuse(&policy.old);
            }
            const origin: @import("typing.zig").Origin = .{
                .table = self.change.table,
                .column = column,
            };
            try view_text.Renaming.renameIn(&reading, &edits, origin, self.change.new_name);
        } else {
            try view_text.Renaming.renameTables(&reading, &edits, &self.change);
            if (std.mem.eql(u8, policy.old.table_name, self.change.table)) {
                try self.renameQualifiers(&reading, &edits);
            }
        }
        const text = try edits.done();
        if (text.ptr == whole.ptr) return sql;
        policy.readings[place] = reading;
        return text[start.len .. text.len - ending.len];
    }

    /// `posts.id` in the policy of `posts`. In a query of the condition with a `posts` of its own,
    /// the name stands for that one, and `renameTables` keeps it there. `posts` alone is the row.
    fn renameQualifiers(
        self: *const Renaming,
        reading: *const Reading,
        edits: *view_text.Edits,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        const old_name = schema.ownName(self.change.table);
        const new_name = try view_text.written(gpa, schema.ownName(self.change.new_name));
        const tokens = try tokensOf(gpa, reading.sql);
        const table = try self.db.openTable(self.change.table);
        defer table.deinit(self.db.allocator);
        const has_column = table.columnIndex(old_name) != null;
        for (reading.parsed.parts.columns.items) |*part| {
            const place = placeOf(tokens, part.token) orelse continue;
            if (part.token.start < edits.start or place < 2) continue;
            const is_alone = tokens[place - 1].type != .dot;
            if (is_alone and has_column) continue;
            const token = if (is_alone) tokens[place] else beforeDot(tokens, place - 1);
            if (!isName(reading.sql, token, old_name)) continue;
            if (isHidden(reading, tokens, place, old_name)) continue;
            (try edits.at(token)).text = new_name;
        }
    }

    fn refuse(self: *const Renaming, policy: *const StoredPolicy) EngineError {
        const name = self.change.column orelse schema.ownName(self.change.table);
        const text = "cannot rename \"{s}\" because policy \"{s}\" on \"{s}\" cannot follow it";
        const table = schema.ownName(policy.table_name);
        return self.db.refuse("0A000", "", text, .{ name, policy.policy_name, table });
    }

    /// Once the statement has done it.
    pub fn finish(self: *const Renaming) EngineError!void {
        for (self.policies) |*policy| try self.finishPolicy(policy);
        if (self.change.column) |column| return self.renameInTriggers(column);
        self.moveTriggers() catch |err| return Database.catalogError(err);
        const own = &self.db.catalog;
        const has_policies = own.isRLSEnabled(self.change.table) catch |err|
            return Database.catalogError(err);
        if (!has_policies) return;
        own.enableRLS(self.change.new_name) catch |err| return Database.catalogError(err);
        own.disableRLS(self.change.table) catch |err| return Database.catalogError(err);
    }

    fn finishPolicy(self: *const Renaming, policy: *const Policy) EngineError!void {
        const gpa = self.arena.allocator();
        const old = &policy.old;
        const new = &policy.new;
        const start = try beginning(gpa, new.table_name);
        for (policy.readings, [_]?[]const u8{ new.using_expr, new.with_check_expr }) |was, sql| {
            const before = was orelse continue;
            const whole = try std.mem.concat(gpa, u8, &.{ start, sql.?, ending });
            const again = try Reading.of(self.db, self.arena, whole) orelse
                return self.refuse(old);
            if (!again.isLike(&before, &self.change)) return self.refuse(old);
        }
        const own = &self.db.catalog;
        own.putPolicy(new) catch |err| return Database.catalogError(err);
        if (std.mem.eql(u8, old.table_name, new.table_name)) return;
        own.moveDescription(
            &.{ .kind = .policy, .owner = old.table_name, .name = old.policy_name },
            &.{ .kind = .policy, .owner = new.table_name, .name = old.policy_name },
        ) catch |err| return Database.catalogError(err);
        own.dropPolicy(old.table_name, old.policy_name, false) catch |err|
            return Database.catalogError(err);
    }

    fn moveTriggers(self: *const Renaming) !void {
        const own = &self.db.catalog;
        for (self.triggers) |trigger| {
            var new = trigger.*;
            new.table = self.change.new_name;
            try own.changeTrigger(trigger, &new);
            try own.moveDescription(
                &.{ .kind = .trigger, .owner = trigger.table, .name = trigger.name },
                &.{ .kind = .trigger, .owner = new.table, .name = trigger.name },
            );
        }
        for (try own.listTriggers(self.arena.allocator())) |trigger| {
            const constraint = trigger.constraint orelse continue;
            if (!std.mem.eql(u8, constraint.from, self.change.table)) continue;
            var new = trigger.*;
            new.constraint.?.from = self.change.new_name;
            try own.changeTrigger(trigger, &new);
        }
    }

    /// The columns behind UPDATE OF, and those of NEW and OLD in WHEN.
    fn renameInTriggers(self: *const Renaming, column: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        const new_name = self.change.new_name;
        for (self.triggers) |trigger| {
            var new = trigger.*;
            new.update_columns =
                try column_names.renamed(gpa, trigger.update_columns, column, new_name);
            new.when_sql = try renamedInRows(gpa, trigger.when_sql, column, new_name);
            self.db.catalog.changeTrigger(trigger, &new) catch |err|
                return Database.catalogError(err);
        }
    }
};

/// Whether a query around the token, inside of the condition, has a table with the name.
fn isHidden(reading: *const Reading, tokens: []const Token, place: usize, name: []const u8) bool {
    // The first one is the table of the policy.
    for (reading.parsed.parts.tables.items[1..]) |*table| {
        const from = placeOf(tokens, table.last) orelse continue;
        const own_name = if (table.hasAlias()) named: {
            const end = table.token.start + table.token.len;
            const next = for (tokens[0 .. from + 1]) |token| {
                if (token.start >= end and token.type != .kw_as) break token;
            } else continue;
            break :named isName(reading.sql, next, name);
        } else std.mem.eql(u8, schema.ownName(table.name), name);
        if (!own_name) continue;
        const first, const last = parenthesesAround(tokens, from);
        if (place > first and place < last) return true;
    }
    return false;
}

fn renamedInRows(
    gpa: Allocator,
    sql: []const u8,
    old_name: []const u8,
    new_name: []const u8,
) Allocator.Error![]const u8 {
    const tokens = try tokensOf(gpa, sql);
    const name = try column_names.quoted(gpa, new_name);
    var text: std.ArrayList(u8) = .empty;
    var end: usize = 0;
    for (tokens, 0..) |token, i| {
        if (i < 2 or tokens[i - 1].type != .dot or !isName(sql, token, old_name)) continue;
        const row = beforeDot(tokens, i - 1);
        if (!isName(sql, row, "new") and !isName(sql, row, "old")) continue;
        try text.print(gpa, "{s}{s}", .{ sql[end..token.start], name });
        end = token.start + token.len;
    }
    try text.appendSlice(gpa, sql[end..]);
    return text.items;
}

test renamedInRows {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "NEW.a > old.\"a\"", "NEW.b > old.b" },
        .{ "(new).a > 1 AND 'new.a' <> NEW . a", "(new).b > 1 AND 'new.a' <> NEW . b" },
        .{ "f(new.aa, a, old.A)", "f(new.aa, a, old.b)" },
    }) |case| {
        const sql, const wanted = case;
        try std.testing.expectEqualStrings(
            wanted,
            try renamedInRows(arena.allocator(), sql, "a", "b"),
        );
    }
}

fn tokensOf(gpa: Allocator, sql: []const u8) Allocator.Error![]const Token {
    var tokens: std.ArrayList(Token) = .empty;
    var source: tokenizer.Tokenizer = .init(sql);
    while (true) {
        const token = source.next();
        if (token.type == .eof) return tokens.items;
        try tokens.append(gpa, token);
    }
}

/// `t` of `t.x` and of `(t).x`. The dot is not the first token.
fn beforeDot(tokens: []const Token, dot: usize) Token {
    const last = tokens[dot - 1];
    return if (last.type == .right_paren and dot > 2) tokens[dot - 2] else last;
}

fn placeOf(tokens: []const Token, wanted: Token) ?usize {
    const order = struct {
        fn of(start: usize, token: Token) std.math.Order {
            return std.math.order(start, token.start);
        }
    };
    return std.sort.binarySearch(Token, tokens, @as(usize, wanted.start), order.of);
}

fn isName(sql: []const u8, token: Token, name: []const u8) bool {
    const text = token.lexeme(sql);
    if (token.type == .quoted_identifier) return std.mem.eql(u8, text[1 .. text.len - 1], name);
    return std.ascii.eqlIgnoreCase(text, name);
}

/// The places of the innermost parentheses with a token in them.
fn parenthesesAround(tokens: []const Token, place: usize) struct { usize, usize } {
    var depth: usize = 0;
    var first = place;
    while (first > 0) {
        first -= 1;
        switch (tokens[first].type) {
            .right_paren => depth += 1,
            .left_paren => if (depth == 0) break else {
                depth -= 1;
            },
            else => {},
        }
    }
    depth = 0;
    var last = place;
    while (last < tokens.len) : (last += 1) switch (tokens[last].type) {
        .left_paren => depth += 1,
        .right_paren => if (depth == 0) break else {
            depth -= 1;
        },
        else => {},
    };
    return .{ first, last };
}
