//! The allocator of the program: small pieces of memory from slabs of 64 KB, larger ones from the
//! operating system.
//!
//! Some of the larger ones are kept when they are free. A query that puts some MB into a hash
//! table or a sort gets them again in the next one, without the time that the system needs to hand
//! out and clear each page of them.
//!
//! It is made like `std.heap.SmpAllocator`: the state is in shards, and each thread stays with one
//! of them, so that threads seldom wait for each other. That one goes on to the next shard for
//! good when its own has no memory of a size left. So a loop can end up getting memory from one
//! shard and giving it back to another, where nobody looks for it, and maps new slabs forever: a
//! join that needed 16 MB got 300 bytes more for every row. Here a thread changes its shard only if
//! another thread is in the way, and before it maps a slab, it takes what the other shards have
//! free. It waits a moment for one that another thread has right now. Without that, a thread that
//! gives back what another one gets would make the other one map slab after slab.

const builtin = @import("builtin");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const assert = std.debug.assert;
const PageAllocator = std.heap.PageAllocator;

/// Of the last allocator that the thread has used. Each one has a shard with this number, or one
/// for the rest of a division.
threadlocal var shard_index: u32 = 0;

const slab_size: usize = @max(std.heap.page_size_max, 64 * 1024);
/// A free piece has the address of the next one in it.
const class_min = std.math.log2(@sizeOf(usize));
const class_count = std.math.log2(slab_size) - class_min;

pub const Shard = struct {
    /// Two shards have no cache line in common.
    _: void align(std.atomic.cache_line) = {},
    mutex: std.atomic.Mutex = .unlocked,
    /// For each class, the next piece of its last slab that nobody has had. At the end of a slab if
    /// there is none.
    next_addresses: [class_count]usize = @splat(0),
    /// For each class, the first free piece, or 0.
    free_addresses: [class_count]usize = @splat(0),

    /// Another thread has a shard for some nanoseconds, if the system does not stop it just then.
    /// To wait without an end is no choice for a thread that has a shard itself: the other one may
    /// wait for that.
    fn lockSoon(shard: *Shard) bool {
        for (0..50) |_| {
            if (shard.mutex.tryLock()) return true;
            std.atomic.spinLoopHint();
        }
        return false;
    }
};

/// Larger pieces than those of slabs, but not the largest.
const Kept = struct {
    mutex: std.atomic.Mutex = .unlocked,
    /// For each size, the first free piece, or 0.
    free_addresses: [size_count]usize = @splat(0),
    /// How much memory the free pieces have.
    size: usize = 0,

    const piece_max = 16 * 1024 * 1024;
    const size_count = std.math.log2(piece_max) - std.math.log2(slab_size) + 1;
    const size_max = 64 * 1024 * 1024;

    /// Null for a piece that goes back to the system. Windows counts all memory that a program has
    /// asked for, and not only what it has touched.
    fn placeOf(size: usize, alignment: Alignment) ?usize {
        if (builtin.os.tag == .windows or size > piece_max) return null;
        if (alignment.toByteUnits() > std.heap.page_size_min) return null;
        return classOf(size, alignment) - class_count;
    }

    fn lock(self: *Kept) void {
        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
    }

    /// The address of a free piece, or 0.
    fn take(self: *Kept, place: usize) usize {
        self.lock();
        defer self.mutex.unlock();
        const address = self.free_addresses[place];
        if (address == 0) return 0;
        const first: *const usize = @ptrFromInt(address);
        self.free_addresses[place] = first.*;
        self.size -= sizeOf(place + class_count);
        return address;
    }

    /// False if there are enough of them.
    fn give(self: *Kept, place: usize, first: *usize) bool {
        const size = sizeOf(place + class_count);
        self.lock();
        defer self.mutex.unlock();
        if (self.size + size > size_max) return false;
        self.size += size;
        first.* = self.free_addresses[place];
        self.free_addresses[place] = @intFromPtr(first);
        return true;
    }
};

const shard_count_max = 128;
var global_shards: [shard_count_max]Shard = @splat(.{});
var global: SlabAllocator = .{ .shards = &.{} };

/// The one for the whole program. Call this before there is a second thread.
pub fn ofProgram() Allocator {
    if (global.shards.len == 0) {
        const cpu_count = std.Thread.getCpuCount() catch shard_count_max;
        global.shards = global_shards[0..std.math.clamp(cpu_count, 1, shard_count_max)];
    }
    return global.allocator();
}

/// The size of a piece is a power of two. That of class 0 has room for an address.
fn classOf(size: usize, alignment: Alignment) usize {
    const bits = @bitSizeOf(usize) - @clz(size - 1);
    return @max(bits, @backingInt(alignment), class_min) - class_min;
}

fn sizeOf(class: usize) usize {
    return @as(usize, 1) << @intCast(class + class_min);
}

pub const SlabAllocator = struct {
    shards: []Shard,
    /// How many slabs have been mapped. They are never given back.
    slab_count: std.atomic.Value(usize) = .init(0),
    kept: Kept = .{},

    pub fn allocator(self: *SlabAllocator) Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }

    fn lockShard(self: *SlabAllocator) *Shard {
        var index = shard_index % self.shards.len;
        while (!self.shards[index].mutex.tryLock()) index = (index + 1) % self.shards.len;
        shard_index = @intCast(index);
        return &self.shards[index];
    }

    fn alloc(context: *anyopaque, size: usize, alignment: Alignment, _: usize) ?[*]u8 {
        const self: *SlabAllocator = @ptrCast(@alignCast(context));
        const class = classOf(size, alignment);
        if (class >= class_count) return self.allocLarge(size, alignment);

        const shard = self.lockShard();
        defer shard.mutex.unlock();
        if (shard.free_addresses[class] == 0) {
            const next = shard.next_addresses[class];
            if (next % slab_size != 0) {
                shard.next_addresses[class] = next + sizeOf(class);
                return @ptrFromInt(next);
            }
            shard.free_addresses[class] = self.takeFromOthers(shard, class);
        }
        const address = shard.free_addresses[class];
        if (address == 0) return self.mapSlab(shard, class);
        const first: *const usize = @ptrFromInt(address);
        shard.free_addresses[class] = first.*;
        return @ptrFromInt(address);
    }

    /// All free pieces that one of the other shards has, or 0.
    fn takeFromOthers(self: *SlabAllocator, own: *const Shard, class: usize) usize {
        @branchHint(.unlikely);
        for (self.shards) |*shard| {
            if (shard == own or !shard.lockSoon()) continue;
            defer shard.mutex.unlock();
            const address = shard.free_addresses[class];
            shard.free_addresses[class] = 0;
            if (address != 0) return address;
        }
        return 0;
    }

    fn mapSlab(self: *SlabAllocator, shard: *Shard, class: usize) ?[*]u8 {
        @branchHint(.unlikely);
        // The address of a slab is a multiple of its size, which shows where it ends.
        const slab = PageAllocator.map(slab_size, .fromByteUnits(slab_size)) orelse return null;
        _ = self.slab_count.fetchAdd(1, .monotonic);
        shard.next_addresses[class] = @intFromPtr(slab) + sizeOf(class);
        return slab;
    }

    fn resize(_: *anyopaque, memory: []u8, alignment: Alignment, new_size: usize, _: usize) bool {
        const class = classOf(memory.len, alignment);
        const new_class = classOf(new_size, alignment);
        if (class < class_count) return new_class == class;
        if (new_class < class_count) return false;
        return reallocLarge(memory, alignment, new_size, false) != null;
    }

    fn remap(_: *anyopaque, memory: []u8, alignment: Alignment, new_size: usize, _: usize) ?[*]u8 {
        const class = classOf(memory.len, alignment);
        const new_class = classOf(new_size, alignment);
        if (class < class_count) return if (new_class == class) memory.ptr else null;
        if (new_class < class_count) return null;
        return reallocLarge(memory, alignment, new_size, true);
    }

    fn free(context: *anyopaque, memory: []u8, alignment: Alignment, _: usize) void {
        const self: *SlabAllocator = @ptrCast(@alignCast(context));
        const class = classOf(memory.len, alignment);
        if (class >= class_count) return self.freeLarge(memory, alignment);
        const first: *usize = @ptrCast(@alignCast(memory.ptr));
        const shard = self.lockShard();
        defer shard.mutex.unlock();
        first.* = shard.free_addresses[class];
        shard.free_addresses[class] = @intFromPtr(first);
    }

    /// How much of the system's memory a large piece has.
    fn mappedSize(size: usize, alignment: Alignment) usize {
        const place = Kept.placeOf(size, alignment) orelse return size;
        return sizeOf(place + class_count);
    }

    fn allocLarge(self: *SlabAllocator, size: usize, alignment: Alignment) ?[*]u8 {
        if (Kept.placeOf(size, alignment)) |place| {
            const address = self.kept.take(place);
            if (address != 0) return @ptrFromInt(address);
        }
        return PageAllocator.map(mappedSize(size, alignment), alignment);
    }

    fn reallocLarge(memory: []u8, alignment: Alignment, new_size: usize, may_move: bool) ?[*]u8 {
        const mapped = memory.ptr[0..mappedSize(memory.len, alignment)];
        const new_mapped_size = mappedSize(new_size, alignment);
        return PageAllocator.realloc(mapped, alignment, new_mapped_size, may_move);
    }

    fn freeLarge(self: *SlabAllocator, memory: []u8, alignment: Alignment) void {
        if (Kept.placeOf(memory.len, alignment)) |place| {
            if (self.kept.give(place, @ptrCast(@alignCast(memory.ptr)))) return;
        }
        const mapped = memory.ptr[0..mappedSize(memory.len, alignment)];
        PageAllocator.unmap(@alignCast(mapped));
    }
};

const testing = std.testing;

fn testInstance(shards: []Shard) SlabAllocator {
    for (shards) |*shard| shard.* = .{};
    return .{ .shards = shards };
}

fn unmapKept(instance: *SlabAllocator) void {
    for (0..Kept.size_count) |place| while (true) {
        const address = instance.kept.take(place);
        if (address == 0) break;
        const memory: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(address);
        PageAllocator.unmap(memory[0..sizeOf(place + class_count)]);
    };
}

test "SlabAllocator: what each allocator has to do" {
    var shards: [3]Shard = undefined;
    var instance = testInstance(&shards);
    const gpa = instance.allocator();
    try std.heap.testAllocator(gpa);
    try std.heap.testAllocatorAligned(gpa);
    try std.heap.testAllocatorLargeAlignment(gpa);
    try std.heap.testAllocatorAlignedShrink(gpa);
}

test "SlabAllocator: pieces do not overlap" {
    var shards: [2]Shard = undefined;
    var instance = testInstance(&shards);
    const gpa = instance.allocator();
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    var pieces: [200][]u8 = @splat(&.{});
    defer for (pieces) |piece| gpa.free(piece);
    for (0..20_000) |i| {
        const slot = random.uintLessThan(usize, pieces.len);
        const old = pieces[slot];
        try testing.expect(std.mem.allEqual(u8, old, @truncate(slot)));
        gpa.free(old);
        pieces[slot] = &.{};
        const bits_max: u6 = if (i % 100 == 0) 18 else 11;
        const size_max = @as(usize, 1) << random.uintAtMost(u6, bits_max);
        pieces[slot] = try gpa.alloc(u8, random.intRangeAtMost(usize, 1, size_max));
        @memset(pieces[slot], @truncate(slot));
    }
}

test "SlabAllocator: large pieces are kept, but not too many" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var shards: [2]Shard = undefined;
    var instance = testInstance(&shards);
    const gpa = instance.allocator();
    defer unmapKept(&instance);
    const first = try gpa.alloc(u8, 100_000);
    const address = first.ptr;
    gpa.free(first);
    try testing.expectEqual(128 * 1024, instance.kept.size);
    const second = try gpa.alloc(u8, 130_000);
    try testing.expectEqual(address, second.ptr);
    try testing.expectEqual(0, instance.kept.size);
    gpa.free(second);

    var pieces: [20][]u8 = undefined;
    for (&pieces, 0..) |*piece, i| {
        piece.* = try gpa.alloc(u8, 10_000_000);
        @memset(piece.*, @intCast(i));
    }
    for (pieces, 0..) |piece, i| {
        try testing.expect(std.mem.allEqual(u8, piece, @intCast(i)));
        gpa.free(piece);
    }
    try testing.expect(instance.kept.size <= Kept.size_max);
    try testing.expect(instance.kept.size >= Kept.size_max - Kept.piece_max);
}

test "SlabAllocator: large pieces change their size" {
    var shards: [2]Shard = undefined;
    var instance = testInstance(&shards);
    defer unmapKept(&instance);
    const gpa = instance.allocator();
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(gpa);
    for (0..200) |i| {
        const bits = random.intRangeAtMost(u5, 10, 25);
        const size = random.intRangeAtMost(usize, 1, @as(usize, 1) << bits);
        const old_size = list.items.len;
        const kept_size = @min(old_size, size);
        // Look at some places only: the whole takes long without optimization.
        const places = [_]usize{ 0, kept_size / 3, kept_size -| 1 };
        var old: [places.len]u8 = @splat(0);
        if (kept_size > 0) for (&old, places) |*byte, place| {
            byte.* = list.items[place];
        };
        if (size < old_size) {
            list.shrinkAndFree(gpa, size);
        } else {
            try list.resize(gpa, size);
        }
        if (kept_size > 0) for (old, places) |byte, place| {
            try testing.expectEqual(byte, list.items[place]);
        };
        for ([_]usize{ 0, size / 3, size / 2, size - 1 }) |place| list.items[place] = @truncate(i);
    }
}

test "SlabAllocator: memory that comes back to another shard is used again" {
    var shards: [2]Shard = undefined;
    var instance = testInstance(&shards);
    const gpa = instance.allocator();
    for (0..5000) |_| {
        shard_index = 0;
        const piece = try gpa.alloc(u8, 200);
        // As if another thread had been in the way.
        shard_index = 1;
        gpa.free(piece);
    }
    try testing.expectEqual(1, instance.slab_count.raw);
}

test "SlabAllocator: one thread gives back what another one gets" {
    const Queue = struct {
        items: [64]std.atomic.Value(usize) = @splat(.init(0)),

        const count = 20_000;
        const size = 100;

        fn give(queue: *@This(), gpa: Allocator, is_full: *bool) void {
            for (0..count) |i| {
                const piece = gpa.alloc(u8, size) catch {
                    is_full.* = true;
                    return;
                };
                @memset(piece, @truncate(i));
                const item = &queue.items[i % queue.items.len];
                while (item.load(.acquire) != 0) std.Thread.yield() catch {};
                item.store(@intFromPtr(piece.ptr), .release);
            }
        }
    };
    var shards: [2]Shard = undefined;
    var instance = testInstance(&shards);
    const gpa = instance.allocator();
    var queue: Queue = .{};
    var is_full = false;
    const thread = try std.Thread.spawn(.{}, Queue.give, .{ &queue, gpa, &is_full });
    defer thread.join();
    for (0..Queue.count) |i| {
        const item = &queue.items[i % queue.items.len];
        while (item.load(.acquire) == 0) std.Thread.yield() catch {};
        const piece: [*]u8 = @ptrFromInt(item.swap(0, .acq_rel));
        try testing.expect(std.mem.allEqual(u8, piece[0..Queue.size], @truncate(i)));
        gpa.free(piece[0..Queue.size]);
    }
    // The 64 pieces under way fill less than one slab.
    try testing.expect(instance.slab_count.raw <= 4);
}
