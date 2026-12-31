//! `zig build tpcc -- [seconds] [warehouses]`: the orders of a wholesale supplier, after TPC-C.
//!
//! It has the tables of TPC-C, its five kinds of transactions in their shares, and its checks at
//! the end. It has less data and one client that never waits, so its numbers are none of TPC-C.

const std = @import("std");
const Io = std.Io;

const silica = @import("silica");
const Database = silica.engine.Database;
const PreparedStatement = silica.engine.PreparedStatement;
const Value = silica.Value;

const common = @import("common.zig");

const districts_max = 10;
const customers_max = 300;
const items_max = 10_000;

const Kind = enum { new_order, payment, order_status, delivery, stock_level };

/// `$1` is the warehouse and `$2` the district.
const Statement = enum {
    begin,
    commit,
    rollback,
    take_number,
    add_order,
    add_new_order,
    take_stock,
    add_line,
    order_total,
    pay_warehouse,
    pay_district,
    pay_customer,
    add_history,
    customer_by_name,
    last_order,
    lines_of_order,
    oldest_new_order,
    carry_order,
    carry_lines,
    charge_customer,
    low_stock,

    fn text(self: Statement) []const u8 {
        return switch (self) {
            .begin => "BEGIN",
            .commit => "COMMIT",
            .rollback => "ROLLBACK",
            .take_number =>
            \\UPDATE district SET d_next_o_id = d_next_o_id + 1 WHERE d_w_id = $1 AND d_id = $2
            \\RETURNING d_next_o_id - 1
            ,
            .add_order => "INSERT INTO orders VALUES ($1, $2, $3, $4, now(), NULL, $5)",
            .add_new_order => "INSERT INTO new_order VALUES ($1, $2, $3)",
            .take_stock =>
            \\UPDATE stock SET s_quantity = s_quantity - $3 +
            \\  CASE WHEN s_quantity < $3 + 10 THEN 91 ELSE 0 END,
            \\  s_ytd = s_ytd + $3, s_order_cnt = s_order_cnt + 1
            \\WHERE s_w_id = $1 AND s_i_id = $2
            ,
            .add_line =>
            \\INSERT INTO order_line SELECT $1, $2, $3, $4, i_id, NULL, $6, $6 * i_price
            \\FROM item WHERE i_id = $5
            ,
            .order_total =>
            \\SELECT sum(ol_amount) * (1 - min(c_discount)) * (1 + min(w_tax) + min(d_tax))
            \\FROM order_line, customer, warehouse, district
            \\WHERE ol_w_id = $1 AND ol_d_id = $2 AND ol_o_id = $3 AND w_id = $1
            \\  AND d_w_id = $1 AND d_id = $2 AND c_w_id = $1 AND c_d_id = $2 AND c_id = $4
            ,
            .pay_warehouse => "UPDATE warehouse SET w_ytd = w_ytd + $2 WHERE w_id = $1",
            .pay_district =>
            \\UPDATE district SET d_ytd = d_ytd + $3 WHERE d_w_id = $1 AND d_id = $2
            ,
            .pay_customer =>
            \\UPDATE customer SET c_balance = c_balance - $4, c_payment_cnt = c_payment_cnt + 1
            \\WHERE c_w_id = $1 AND c_d_id = $2 AND c_id = $3
            ,
            .add_history => "INSERT INTO history VALUES ($1, $2, $3, now(), $4)",
            .customer_by_name =>
            \\SELECT c_id FROM customer WHERE c_w_id = $1 AND c_d_id = $2 AND c_last = $3
            \\ORDER BY c_first LIMIT 1
            ,
            .last_order =>
            \\SELECT o_id FROM orders WHERE o_w_id = $1 AND o_d_id = $2 AND o_c_id = $3
            \\ORDER BY o_id DESC LIMIT 1
            ,
            .lines_of_order =>
            \\SELECT ol_number, ol_i_id, ol_quantity, ol_amount, ol_delivered FROM order_line
            \\WHERE ol_w_id = $1 AND ol_d_id = $2 AND ol_o_id = $3
            ,
            .oldest_new_order =>
            \\DELETE FROM new_order WHERE no_w_id = $1 AND no_d_id = $2 AND no_o_id =
            \\  (SELECT min(no_o_id) FROM new_order WHERE no_w_id = $1 AND no_d_id = $2)
            \\RETURNING no_o_id
            ,
            .carry_order =>
            \\UPDATE orders SET o_carrier_id = $4 WHERE o_w_id = $1 AND o_d_id = $2 AND o_id = $3
            \\RETURNING o_c_id
            ,
            .carry_lines =>
            \\UPDATE order_line SET ol_delivered = now()
            \\WHERE ol_w_id = $1 AND ol_d_id = $2 AND ol_o_id = $3
            ,
            .charge_customer =>
            \\UPDATE customer SET c_balance = c_balance + (SELECT sum(ol_amount) FROM order_line
            \\  WHERE ol_w_id = $1 AND ol_d_id = $2 AND ol_o_id = $4)
            \\WHERE c_w_id = $1 AND c_d_id = $2 AND c_id = $3
            ,
            .low_stock =>
            \\SELECT count(DISTINCT s_i_id) FROM district, order_line, stock
            \\WHERE d_w_id = $1 AND d_id = $2 AND ol_w_id = $1 AND ol_d_id = $2
            \\  AND ol_o_id >= d_next_o_id - 20 AND ol_o_id < d_next_o_id
            \\  AND s_w_id = $1 AND s_i_id = ol_i_id AND s_quantity < $3
            ,
        };
    }
};

const schema = [_][]const u8{
    \\CREATE TABLE warehouse (w_id INTEGER PRIMARY KEY, w_name TEXT, w_tax NUMERIC(4, 4),
    \\  w_ytd NUMERIC(12, 2))
    ,
    \\CREATE TABLE district (d_w_id INTEGER, d_id INTEGER, d_name TEXT, d_tax NUMERIC(4, 4),
    \\  d_ytd NUMERIC(12, 2), d_next_o_id INTEGER, PRIMARY KEY (d_w_id, d_id))
    ,
    \\CREATE TABLE customer (c_w_id INTEGER, c_d_id INTEGER, c_id INTEGER, c_first TEXT,
    \\  c_last TEXT, c_discount NUMERIC(4, 4), c_balance NUMERIC(12, 2), c_payment_cnt INTEGER,
    \\  c_data TEXT, PRIMARY KEY (c_w_id, c_d_id, c_id))
    ,
    \\CREATE TABLE history (h_w_id INTEGER, h_d_id INTEGER, h_c_id INTEGER, h_date TIMESTAMPTZ,
    \\  h_amount NUMERIC(6, 2))
    ,
    \\CREATE TABLE new_order (no_w_id INTEGER, no_d_id INTEGER, no_o_id INTEGER,
    \\  PRIMARY KEY (no_w_id, no_d_id, no_o_id))
    ,
    \\CREATE TABLE orders (o_w_id INTEGER, o_d_id INTEGER, o_id INTEGER, o_c_id INTEGER,
    \\  o_entry TIMESTAMPTZ, o_carrier_id INTEGER, o_ol_cnt INTEGER,
    \\  PRIMARY KEY (o_w_id, o_d_id, o_id))
    ,
    \\CREATE TABLE order_line (ol_w_id INTEGER, ol_d_id INTEGER, ol_o_id INTEGER,
    \\  ol_number INTEGER, ol_i_id INTEGER, ol_delivered TIMESTAMPTZ, ol_quantity INTEGER,
    \\  ol_amount NUMERIC(8, 2), PRIMARY KEY (ol_w_id, ol_d_id, ol_o_id, ol_number))
    ,
    "CREATE TABLE item (i_id INTEGER PRIMARY KEY, i_name TEXT, i_price NUMERIC(5, 2), i_data TEXT)",
    \\CREATE TABLE stock (s_w_id INTEGER, s_i_id INTEGER, s_quantity INTEGER, s_ytd INTEGER,
    \\  s_order_cnt INTEGER, s_data TEXT, PRIMARY KEY (s_w_id, s_i_id))
    ,
    "CREATE INDEX ON customer (c_w_id, c_d_id, c_last, c_first)",
    "CREATE INDEX ON orders (o_w_id, o_d_id, o_c_id, o_id)",
};

/// `$1` is the number of warehouses. Each customer has one order, and the last ones wait for their
/// delivery.
const rows = [_][]const u8{
    \\INSERT INTO item SELECT i, 'item ' || i, 1 + i * 31 % 9900 / 100.0, md5(i::text)
    \\FROM generate_series(1, 10000) i
    ,
    \\INSERT INTO warehouse SELECT w, 'warehouse ' || w, w * 7 % 20 / 100.0, 30000
    \\FROM generate_series(1, $1) w
    ,
    \\INSERT INTO stock SELECT w, i, 10 + i * 13 % 91, 0, 0, md5(i::text)
    \\FROM generate_series(1, $1) w, generate_series(1, 10000) i
    ,
    \\INSERT INTO district SELECT w, d, 'district ' || d, d * 3 % 20 / 100.0, 3000, 301
    \\FROM generate_series(1, $1) w, generate_series(1, 10) d
    ,
    \\INSERT INTO customer SELECT w, d, c, 'first ' || c * 7919 % 1000, 'last ' || c % 100,
    \\  c * 17 % 50 / 100.0, -10, 1, repeat(md5(c::text), 10)
    \\FROM generate_series(1, $1) w, generate_series(1, 10) d, generate_series(1, 300) c
    ,
    "INSERT INTO history SELECT c_w_id, c_d_id, c_id, now(), 10 FROM customer",
    \\INSERT INTO orders SELECT c_w_id, c_d_id, c_id, c_id * 7 % 300 + 1, now(),
    \\  CASE WHEN c_id <= 210 THEN c_id % 10 + 1 END, 5 + c_id % 11 FROM customer
    ,
    \\INSERT INTO new_order SELECT o_w_id, o_d_id, o_id FROM orders WHERE o_carrier_id IS NULL
    ,
    \\INSERT INTO order_line SELECT o_w_id, o_d_id, o_id, n, (o_id * 31 + n * 977) % 10000 + 1,
    \\  CASE WHEN o_carrier_id IS NOT NULL THEN now() END, 5, 0
    \\FROM orders, LATERAL generate_series(1, o_ol_cnt) n
    ,
    "ANALYZE",
};

/// What has to be 0 at the end, whatever has run.
const checks = [_][2][]const u8{
    .{
        "the money of a warehouse is that of its districts",
        \\SELECT count(*) FROM warehouse
        \\WHERE w_ytd <> (SELECT sum(d_ytd) FROM district WHERE d_w_id = w_id)
    },
    .{
        "the next number of a district follows its last order",
        \\SELECT count(*) FROM district WHERE d_next_o_id - 1 <>
        \\  (SELECT max(o_id) FROM orders WHERE o_w_id = d_w_id AND o_d_id = d_id)
    },
    .{
        "an order has as many lines as it says",
        \\SELECT count(*) FROM orders WHERE o_ol_cnt <> (SELECT count(*) FROM order_line
        \\  WHERE ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id)
    },
    .{
        "an order waits for its delivery if it has no carrier",
        \\SELECT count(*) FROM orders LEFT JOIN new_order
        \\  ON no_w_id = o_w_id AND no_d_id = o_d_id AND no_o_id = o_id
        \\WHERE (o_carrier_id IS NULL) <> (no_o_id IS NOT NULL)
    },
    .{
        "the customers owe what has come and is not paid",
        \\SELECT count(*) FROM (SELECT sum(c_balance) AS owed FROM customer) q WHERE owed <>
        \\  (SELECT sum(ol_amount) FROM order_line WHERE ol_delivered IS NOT NULL) -
        \\  (SELECT sum(h_amount) FROM history)
    },
};

const Client = struct {
    db: *Database,
    random: std.Random,
    warehouses: u32,
    prepared: std.EnumArray(Statement, PreparedStatement),

    /// Runs a statement and returns the first value of its first row if that is an integer.
    fn run(self: *Client, name: Statement, values: anytype) !?i64 {
        const statement = self.prepared.getPtr(name);
        inline for (values, 0..) |value, i| try statement.bind(i, valueOf(value));
        var result = try statement.execute();
        defer result.close(self.db.allocator);
        return firstOf(&result);
    }

    fn pick(self: *Client, max: u32) u32 {
        return self.random.intRangeAtMost(u32, 1, max);
    }

    fn transact(self: *Client, kind: Kind) !void {
        _ = try self.run(.begin, .{});
        const w, const d = .{ self.pick(self.warehouses), self.pick(districts_max) };
        const is_kept = switch (kind) {
            .new_order => try self.order(w, d),
            .payment => try self.pay(w, d),
            .order_status => try self.look(w, d),
            .delivery => try self.deliver(w),
            .stock_level => try self.count(w, d),
        };
        _ = try self.run(if (is_kept) .commit else .rollback, .{});
    }

    /// One of a hundred orders has a wrong item, and leaves nothing.
    fn order(self: *Client, w: u32, d: u32) !bool {
        const c, const lines = .{ self.pick(customers_max), 4 + self.pick(11) };
        const number = (try self.run(.take_number, .{ w, d })).?;
        _ = try self.run(.add_order, .{ w, d, number, c, lines });
        _ = try self.run(.add_new_order, .{ w, d, number });
        const is_wrong = self.pick(100) == 1;
        for (1..lines + 1) |line| {
            const quantity, const item = .{ self.pick(10), self.pick(items_max) };
            _ = try self.run(.take_stock, .{ w, item, quantity });
            _ = try self.run(.add_line, .{ w, d, number, line, item, quantity });
        }
        _ = try self.run(.order_total, .{ w, d, number, c });
        return !is_wrong;
    }

    fn pay(self: *Client, w: u32, d: u32) !bool {
        const c, const amount = .{ try self.customer(w, d), self.pick(5000) };
        _ = try self.run(.pay_warehouse, .{ w, amount });
        _ = try self.run(.pay_district, .{ w, d, amount });
        _ = try self.run(.pay_customer, .{ w, d, c, amount });
        _ = try self.run(.add_history, .{ w, d, c, amount });
        return true;
    }

    /// Six of ten customers say their name and not their number.
    fn customer(self: *Client, w: u32, d: u32) !i64 {
        if (self.pick(10) > 6) return self.pick(customers_max);
        var buffer: [16]u8 = undefined;
        const name = try std.fmt.bufPrint(&buffer, "last {d}", .{self.pick(100) - 1});
        return (try self.run(.customer_by_name, .{ w, d, name })).?;
    }

    fn look(self: *Client, w: u32, d: u32) !bool {
        const c = try self.customer(w, d);
        const number = try self.run(.last_order, .{ w, d, c }) orelse return true;
        _ = try self.run(.lines_of_order, .{ w, d, number });
        return true;
    }

    /// Carries the oldest order of each district.
    fn deliver(self: *Client, w: u32) !bool {
        const carrier = self.pick(10);
        for (1..districts_max + 1) |d| {
            const number = try self.run(.oldest_new_order, .{ w, d }) orelse continue;
            const c = (try self.run(.carry_order, .{ w, d, number, carrier })).?;
            _ = try self.run(.carry_lines, .{ w, d, number });
            _ = try self.run(.charge_customer, .{ w, d, c, number });
        }
        return true;
    }

    fn count(self: *Client, w: u32, d: u32) !bool {
        _ = try self.run(.low_stock, .{ w, d, 10 + self.pick(10) });
        return true;
    }
};

fn valueOf(value: anytype) Value {
    return switch (@typeInfo(@TypeOf(value))) {
        .int, .comptime_int => .{ .integer = @intCast(value) },
        else => .{ .text = value },
    };
}

fn firstOf(result: *silica.engine.QueryResult) !?i64 {
    const source = result.rows orelse return null;
    var first: ?i64 = null;
    var is_first = true;
    while (try source.next()) |found| : (is_first = false) {
        var row = found;
        defer row.deinit();
        if (is_first and row.values[0] == .integer) first = row.values[0].integer;
    }
    return first;
}

pub fn main(init: std.process.Init) !void {
    const given = try init.minimal.args.toSlice(init.arena.allocator());
    const seconds = if (given.len > 1) try std.fmt.parseInt(u32, given[1], 10) else 10;
    const warehouses = if (given.len > 2) try std.fmt.parseInt(u32, given[2], 10) else 1;

    var own: common.TemporaryFile = try .open(init.io, init.gpa, "tpcc.db", .{});
    defer own.close();
    const db = &own.db;
    for (schema) |sql| try common.run(db, sql);
    for (rows) |sql| {
        var statement = try db.prepare(init.gpa, sql);
        defer statement.close();
        if (statement.bound_params.len > 0) try statement.bind(0, .{ .integer = warehouses });
        var result = try statement.execute();
        result.close(init.gpa);
    }

    var prng: std.Random.DefaultPrng = .init(20);
    var client: Client = .{
        .db = db,
        .random = prng.random(),
        .warehouses = warehouses,
        .prepared = .initUndefined(),
    };
    for (std.enums.values(Statement)) |name| {
        client.prepared.set(name, try db.prepare(init.gpa, name.text()));
    }
    defer for (std.enums.values(Statement)) |name| client.prepared.getPtr(name).close();
    try measure(init, &client, seconds);

    for (checks) |check| {
        const what, const sql = check;
        var result = try db.exec(sql);
        defer result.close(init.gpa);
        if (try firstOf(&result) == 0) continue;
        std.debug.print("Not so: {s}\n", .{what});
        return error.Inconsistent;
    }
}

fn measure(init: std.process.Init, client: *Client, seconds: u32) !void {
    var times: std.EnumArray(Kind, std.ArrayList(u64)) = .initFill(.empty);
    defer for (&times.values) |*list| list.deinit(init.gpa);
    const start = Io.Clock.awake.now(init.io);
    var last = start;
    while (start.durationTo(last).toSeconds() < seconds) {
        const kind: Kind = switch (client.pick(100)) {
            1...45 => .new_order,
            46...88 => .payment,
            89...92 => .order_status,
            93...96 => .delivery,
            else => .stock_level,
        };
        try client.transact(kind);
        const now = Io.Clock.awake.now(init.io);
        try times.getPtr(kind).append(init.gpa, @intCast(last.durationTo(now).toMicroseconds()));
        last = now;
    }
    std.debug.print("{s:>24}{s:>14}{s:>12}\n", .{ "per minute", "median, us", "99 %, us" });
    for (std.enums.values(Kind)) |kind| {
        const list = times.getPtr(kind).items;
        if (list.len == 0) continue;
        std.mem.sort(u64, list, {}, std.sort.asc(u64));
        const rate = list.len * 60 / seconds;
        const median = list[list.len / 2];
        const slow = list[list.len * 99 / 100];
        std.debug.print("{t:<14}{d:>10}{d:>14}{d:>12}\n", .{ kind, rate, median, slow });
    }
}
