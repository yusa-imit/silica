//! Runs the shop on a computer that loses its power again and again, and looks whether it keeps its
//! promises. All that happens comes from one number, the seed, so what goes wrong once goes wrong
//! again.
//!
//!     zig build simulate                                    # 200 seeds
//!     zig build simulate -- --seed 17                       # one of them, with all that happens
//!     zig build simulate -- --mistake payment_without_order # does it find this one?

const std = @import("std");
const silica = @import("silica");
const shop_mod = @import("shop.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Machine = silica.testing.Machine;
const Mistake = shop_mod.Mistake;
const Shop = shop_mod.Shop;

/// The database says it when a commit fails, which here is no news.
pub const std_options: std.Options = .{ .logFn = sayNothing };

fn sayNothing(
    comptime _: std.log.Level,
    comptime _: @EnumLiteral(),
    comptime _: []const u8,
    _: anytype,
) void {}

const path = "shop.db";
const starts_max = 6;

/// All that is not on the computer, and goes on when its power is off.
const World = struct {
    gpa: Allocator,
    random: std.Random,
    /// The story, to be read if something goes wrong.
    story: *Io.Writer,
    /// What customers were told.
    orders: std.ArrayList(Order) = .empty,
    /// What the company has charged.
    payments: std.ArrayList(Payment) = .empty,

    const Order = struct { id: i64, item: i64, count: i64 };
    const Payment = struct { order: ?i64, amount: i64 };

    fn deinit(self: *World) void {
        self.orders.deinit(self.gpa);
        self.payments.deinit(self.gpa);
    }

    fn customer(self: *World) shop_mod.Customer {
        return .{ .context = self, .confirmFn = confirm };
    }

    fn confirm(context: *anyopaque, id: i64, item: i64, count: i64) void {
        const self: *World = @ptrCast(@alignCast(context));
        self.orders.append(self.gpa, .{ .id = id, .item = item, .count = count }) catch
            @panic("out of memory");
        self.tell("  order {d}: {d} of item {d}", .{ id, count, item });
    }

    fn company(self: *World) shop_mod.Company {
        return .{ .context = self, .chargeFn = charge };
    }

    fn charge(context: *anyopaque, order: ?i64, amount: i64) error{NoAnswer}!void {
        const self: *World = @ptrCast(@alignCast(context));
        const is_new = for (self.payments.items) |payment| {
            if (payment.order != null and payment.order == order) break false;
        } else true;
        if (is_new) self.payments.append(self.gpa, .{ .order = order, .amount = amount }) catch
            @panic("out of memory");
        self.tell("  the company {s} {d}", .{ if (is_new) "charges" else "has already", amount });
        if (self.random.uintLessThan(u8, 10) > 0) return;
        self.tell("  its answer does not arrive", .{});
        return error.NoAnswer;
    }

    fn tell(self: *World, comptime format: []const u8, arguments: anytype) void {
        self.story.print(format ++ "\n", arguments) catch @panic("out of memory");
    }

    fn broken(self: *World, comptime format: []const u8, arguments: anytype) error{Broken} {
        self.tell("BROKEN: " ++ format, arguments);
        return error.Broken;
    }

    // ── What the shop has promised ───────────────

    fn check(self: *World, shop: *Shop) !void {
        for (self.orders.items) |order| {
            const found = try shop.number(
                "SELECT count(*) FROM orders WHERE id = $1 AND item = $2 AND count = $3",
                &.{ .{ .integer = order.id }, .{ .integer = order.item }, .{ .integer = order.count } },
            );
            if (found == 0) return self.broken("order {d} is gone", .{order.id});
        }
        for (Shop.items, 1..) |item, id| {
            const parameters = [_]silica.Value{.{ .integer = @intCast(id) }};
            const left = try shop.number("SELECT stock FROM items WHERE id = $1", &parameters);
            const sold = try shop.number(
                "SELECT COALESCE(sum(count), 0)::BIGINT FROM orders WHERE item = $1",
                &parameters,
            );
            if (left + sold != item.stock) return self.broken(
                "{d} of item {d} are left and {d} are sold, but there were {d}",
                .{ left, id, sold, item.stock },
            );
        }
        const paid = self.paidAmount();
        const due = Shop.price * try shop.number(
            "SELECT COALESCE(sum(count), 0)::BIGINT FROM orders",
            &.{},
        );
        if (paid > due) return self.broken("customers have paid {d} instead of {d}", .{ paid, due });
        const known = Shop.price * try shop.number(
            "SELECT COALESCE(sum(count), 0)::BIGINT FROM orders WHERE is_paid",
            &.{},
        );
        if (known > paid) return self.broken("the shop believes to have {d} of {d}", .{ known, paid });
    }

    fn paidAmount(self: *const World) i64 {
        var sum: i64 = 0;
        for (self.payments.items) |payment| sum += payment.amount;
        return sum;
    }

    // ── A day in the shop ───────────────

    fn work(self: *World, shop: *Shop, io: Io) !void {
        for (0..self.random.intRangeAtMost(u8, 3, 30)) |_| {
            try io.sleep(.fromSeconds(self.random.uintLessThan(u8, 60)), .awake);
            if (self.random.uintLessThan(u8, 3) == 0) {
                _ = shop.chargeNext(self.company()) catch |err| if (err != error.NoAnswer) return err;
                continue;
            }
            const item = self.random.intRangeAtMost(i64, 1, Shop.items.len);
            const count = self.random.intRangeAtMost(i64, 1, 4);
            if (!try shop.order(self.customer(), item, count))
                self.tell("  no {d} of item {d} are left", .{ count, item });
        }
    }

    /// The power stays on this time.
    fn finish(self: *World, shop: *Shop) !void {
        while (shop.chargeNext(self.company()) catch |err| again: {
            if (err != error.NoAnswer) return err;
            break :again true;
        }) {}
        try self.check(shop);
        const due = Shop.price * try shop.number(
            "SELECT COALESCE(sum(count), 0)::BIGINT FROM orders",
            &.{},
        );
        const paid = self.paidAmount();
        if (paid != due) return self.broken("customers have paid {d} instead of {d}", .{ paid, due });
    }
};

/// Fails with `Broken` if the shop does not keep a promise. Then `story` says which one, and what has
/// happened until then.
fn simulate(gpa: Allocator, io: Io, dir: Io.Dir, seed: u64, mistake: Mistake, story: *Io.Writer) !void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var world: World = .{ .gpa = gpa, .random = random, .story = story };
    defer world.deinit();
    const machine = try Machine.create(gpa, io, dir, seed);
    defer machine.destroy();

    for (0..random.intRangeAtMost(u8, 1, starts_max)) |_| {
        world.tell("start", .{});
        machine.cutPowerAfter(random.intRangeAtMost(u32, 1, 250));
        live(&world, machine, mistake) catch |err| if (!machine.isOff()) return err;
        world.tell("the power goes", .{});
        try machine.restart();
    }
    world.tell("start", .{});
    var shop: Shop = try .open(machine.io(), gpa, path, mistake);
    defer shop.close();
    try world.finish(&shop);
}

/// From the start of the program to its end, or to that of the power.
fn live(world: *World, machine: *Machine, mistake: Mistake) !void {
    var shop: Shop = try .open(machine.io(), world.gpa, path, mistake);
    defer shop.close();
    try world.check(&shop);
    try world.work(&shop, machine.io());
}

// ── The program ───────────────

const Options = struct {
    first: u64 = 1,
    count: u64 = 200,
    mistake: Mistake = .none,

    fn parse(arguments: []const []const u8) !Options {
        var self: Options = .{};
        var index: usize = 1;
        while (index + 1 < arguments.len) : (index += 2) {
            const name = arguments[index];
            const value = arguments[index + 1];
            if (std.mem.eql(u8, name, "--seed")) {
                self.first = try std.fmt.parseInt(u64, value, 10);
                self.count = 1;
            } else if (std.mem.eql(u8, name, "--first")) {
                self.first = try std.fmt.parseInt(u64, value, 10);
            } else if (std.mem.eql(u8, name, "--seeds")) {
                self.count = try std.fmt.parseInt(u64, value, 10);
            } else if (std.mem.eql(u8, name, "--mistake")) {
                self.mistake = std.meta.stringToEnum(Mistake, value) orelse
                    return error.UnknownMistake;
            } else return error.UnknownOption;
        }
        if (index != arguments.len) return error.UnknownOption;
        return self;
    }
};

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const options: Options = try .parse(try init.minimal.args.toSlice(init.arena.allocator()));
    var buffer: [1024]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &buffer);
    const out = &stdout.interface;
    defer out.flush() catch {};

    var number: [8]u8 = undefined;
    io.random(&number);
    var name_buffer: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buffer, ".zig-cache/tmp/simulation-{x}", .{&number});
    const cwd = Io.Dir.cwd();
    const dir = try cwd.createDirPathOpen(io, name, .{ .open_options = .{ .iterate = true } });
    defer cwd.deleteTree(io, name) catch {};
    defer dir.close(io);

    for (options.first..options.first + options.count) |seed| {
        var story: Io.Writer.Allocating = .init(init.gpa);
        defer story.deinit();
        const result = simulate(init.gpa, io, dir, seed, options.mistake, &story.writer);
        if (options.count == 1) try out.writeAll(story.written());
        result catch |err| {
            if (options.count > 1) try out.writeAll(story.written());
            if (err != error.Broken) return err;
            try out.print("\nThe same again: zig build simulate -- --seed {d}", .{seed});
            if (options.mistake != .none) try out.print(" --mistake {t}", .{options.mistake});
            try out.writeAll("\n");
            return 1;
        };
    }
    if (options.count > 1) try out.print("{d} seeds, and nothing is broken\n", .{options.count});
    return 0;
}

const testing = std.testing;

/// The story of the seed, which the caller frees, and whether something broke.
fn storyOf(seed: u64, mistake: Mistake) !struct { []const u8, bool } {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var story: Io.Writer.Allocating = .init(testing.allocator);
    defer story.deinit();
    simulate(testing.allocator, testing.io, tmp.dir, seed, mistake, &story.writer) catch |err| {
        if (err != error.Broken) return err;
        return .{ try story.toOwnedSlice(), true };
    };
    return .{ try story.toOwnedSlice(), false };
}

test "the shop keeps its promises" {
    testing.log_level = .err;
    for (1..16) |seed| {
        const story, const is_broken = try storyOf(seed, .none);
        defer testing.allocator.free(story);
        errdefer std.debug.print("seed {d}:\n{s}", .{ seed, story });
        try testing.expect(!is_broken);
    }
}

test "each mistake is found, and found again with the same seed" {
    testing.log_level = .err;
    for (std.enums.values(Mistake)) |mistake| {
        if (mistake == .none) continue;
        errdefer std.debug.print("{t} was not found\n", .{mistake});
        for (1..60) |seed| {
            const story, const is_broken = try storyOf(seed, mistake);
            defer testing.allocator.free(story);
            if (!is_broken) continue;
            const again, _ = try storyOf(seed, mistake);
            defer testing.allocator.free(again);
            try testing.expectEqualStrings(story, again);
            break;
        } else return error.MistakeNotFound;
    }
}
