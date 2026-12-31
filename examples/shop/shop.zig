//! A small shop: customers order, and a payment company charges them.
//!
//! It is an ordinary program with a database, and knows nothing of tests. `simulation.zig` runs it on
//! a computer that loses its power again and again.

const std = @import("std");
const silica = @import("silica");

/// Mistakes that are easy to make, and that an ordinary test does not find. They are here to show
/// that the simulation finds them.
pub const Mistake = enum {
    none,
    /// The stock and the order are changed in two transactions.
    two_transactions,
    /// The company is not told which order a payment is for, so it cannot know that it had that one.
    payment_without_order,
    /// The customer hears of the order before the COMMIT.
    early_answer,
};

/// Whom the shop asks for the money.
pub const Company = struct {
    context: *anyopaque,
    chargeFn: *const fn (*anyopaque, order: ?i64, amount: i64) error{NoAnswer}!void,

    /// Does nothing if it has the payment for this order already. Without an answer, nobody knows
    /// whether it has.
    fn charge(self: Company, order: ?i64, amount: i64) error{NoAnswer}!void {
        return self.chargeFn(self.context, order, amount);
    }
};

/// Whom the shop tells about an order.
pub const Customer = struct {
    context: *anyopaque,
    confirmFn: *const fn (*anyopaque, order: i64, item: i64, count: i64) void,

    fn confirm(self: Customer, order: i64, item: i64, count: i64) void {
        self.confirmFn(self.context, order, item, count);
    }
};

pub const Shop = struct {
    db: silica.Database,
    mistake: Mistake,

    pub const price = 12;
    pub const items = [_]struct { name: []const u8, stock: i64 }{
        .{ .name = "lamp", .stock = 20 },
        .{ .name = "chair", .stock = 35 },
        .{ .name = "table", .stock = 8 },
    };

    pub fn open(io: std.Io, gpa: std.mem.Allocator, path: []const u8, mistake: Mistake) !Shop {
        var self: Shop = .{ .db = try .open(io, gpa, path, .{}), .mistake = mistake };
        errdefer self.db.close();
        try self.makeTables();
        return self;
    }

    pub fn close(self: *Shop) void {
        self.db.close();
    }

    /// In one transaction, because the power can go between any two statements.
    fn makeTables(self: *Shop) !void {
        try self.begin();
        errdefer self.takeBack();
        _ = try self.run(
            \\CREATE TABLE IF NOT EXISTS items (
            \\    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            \\    name TEXT NOT NULL,
            \\    stock BIGINT NOT NULL CHECK (stock >= 0)
            \\)
        , &.{});
        _ = try self.run(
            \\CREATE TABLE IF NOT EXISTS orders (
            \\    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            \\    item BIGINT NOT NULL REFERENCES items,
            \\    count BIGINT NOT NULL,
            \\    is_paid BOOLEAN NOT NULL DEFAULT FALSE
            \\)
        , &.{});
        if (try self.number("SELECT count(*) FROM items", &.{}) == 0) {
            for (items) |item| _ = try self.run(
                "INSERT INTO items (name, stock) VALUES ($1, $2)",
                &.{ .{ .text = item.name }, .{ .integer = item.stock } },
            );
        }
        try self.commit();
    }

    /// False if there are not that many.
    pub fn order(self: *Shop, customer: Customer, item: i64, count: i64) !bool {
        try self.begin();
        errdefer self.takeBack();
        const taken = try self.run(
            "UPDATE items SET stock = stock - $1 WHERE id = $2 AND stock >= $1",
            &.{ .{ .integer = count }, .{ .integer = item } },
        );
        if (taken == 0) {
            self.takeBack();
            return false;
        }
        if (self.mistake == .two_transactions) {
            try self.commit();
            try self.begin();
        }
        const id = try self.number(
            "INSERT INTO orders (item, count) VALUES ($1, $2) RETURNING id",
            &.{ .{ .integer = item }, .{ .integer = count } },
        );
        if (self.mistake == .early_answer) customer.confirm(id, item, count);
        try self.commit();
        if (self.mistake != .early_answer) customer.confirm(id, item, count);
        return true;
    }

    /// Has the next order that is not paid yet charged. False if there is none.
    pub fn chargeNext(self: *Shop, company: Company) !bool {
        const id = try self.number(
            "SELECT COALESCE(min(id), 0) FROM orders WHERE NOT is_paid",
            &.{},
        );
        if (id == 0) return false;
        const count = try self.number(
            "SELECT count FROM orders WHERE id = $1",
            &.{.{ .integer = id }},
        );
        // The company has the money before this database knows it. If the power goes in between, the
        // shop asks once more, and the number of the order keeps the customer from paying twice.
        const reference = if (self.mistake == .payment_without_order) null else id;
        try company.charge(reference, count * price);
        _ = try self.run(
            "UPDATE orders SET is_paid = TRUE WHERE id = $1",
            &.{.{ .integer = id }},
        );
        return true;
    }

    // ── Statements ───────────────

    fn begin(self: *Shop) !void {
        _ = try self.run("BEGIN", &.{});
    }

    fn commit(self: *Shop) !void {
        _ = try self.run("COMMIT", &.{});
    }

    /// If this fails too, the next one to open the database does it.
    fn takeBack(self: *Shop) void {
        _ = self.run("ROLLBACK", &.{}) catch {};
    }

    /// Returns how many rows the statement has changed.
    fn run(self: *Shop, sql: []const u8, parameters: []const silica.Value) !u64 {
        const gpa = self.db.allocator;
        var statement = try self.db.prepare(gpa, sql);
        defer statement.close();
        for (parameters, 0..) |value, index| try statement.bind(index, value);
        var result = try statement.execute();
        defer result.close(gpa);
        return result.rows_affected;
    }

    /// The only value of the only row.
    pub fn number(self: *Shop, sql: []const u8, parameters: []const silica.Value) !i64 {
        const gpa = self.db.allocator;
        var statement = try self.db.prepare(gpa, sql);
        defer statement.close();
        for (parameters, 0..) |value, index| try statement.bind(index, value);
        var result = try statement.execute();
        defer result.close(gpa);
        var row = try result.rows.?.next() orelse return error.NoRow;
        defer row.deinit();
        return row.values[0].integer;
    }
};
