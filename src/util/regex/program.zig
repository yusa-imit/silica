//! A part of a regular expression as steps, and a machine that follows all ways through the steps
//! at the same time. The time it takes grows with the length of the text and the count of steps,
//! never faster, whatever the expression is.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Class = @import("class.zig").Class;
const Error = regex.Error;
const regex = @import("../regex.zig");

/// A regular expression as it is written.
pub const Node = union(enum) {
    /// One character.
    class: *const Class,
    /// No character, but something about the place.
    assertion: Assertion,
    group: Group,
    sequence: []const Node,
    alternation: []const Node,
    repeat: Repeat,

    pub const Group = struct {
        child: *const Node,
        /// From 1, or null for a group that is not captured.
        capture: ?u32,
    };

    pub const Repeat = struct {
        child: *const Node,
        min: u32,
        /// Null if there is no limit.
        max: ?u32,
        preference: Preference,
    };
};

pub const Preference = enum { none, longest, shortest };

pub const Assertion = union(enum) {
    text_start,
    text_end,
    line_start,
    line_end,
    word_start,
    word_end,
    word_edge,
    no_word_edge,
    look: Look,

    pub const Look = struct {
        /// Goes backward for what is before the place.
        program: *const Program,
        is_negative: bool,
    };
};

pub const Direction = enum { forward, backward };

const Step = union(enum) {
    /// The next step comes after it.
    class: *const Class,
    /// The next step comes after it.
    assertion: Assertion,
    jump: u32,
    /// One way goes to the next step, the other one to this step.
    split: u32,
    end,
};

pub const Program = struct {
    steps: []const Step,
    direction: Direction,
    /// Which of the machine's lists it uses.
    index: u32,
};

/// Makes the programs of one regular expression.
pub const Compiler = struct {
    arena: Allocator,
    programs_count: u32 = 0,
    steps_count: usize = 0,
    /// What `error.InvalidPattern` of the parser is about.
    fault: regex.Fault = .options,

    /// Bounds the memory for `((a{255}){255}){255}`.
    const steps_max = 200_000;

    pub fn compile(self: *Compiler, node: Node, direction: Direction) Error!*const Program {
        var steps: std.ArrayList(Step) = .empty;
        try self.write(&steps, node, direction);
        try self.append(&steps, .end);
        const program = try self.arena.create(Program);
        program.* = .{
            .steps = try steps.toOwnedSlice(self.arena),
            .direction = direction,
            .index = self.programs_count,
        };
        self.programs_count += 1;
        return program;
    }

    fn append(self: *Compiler, steps: *std.ArrayList(Step), step: Step) Error!void {
        if (self.steps_count == steps_max) return error.UnsupportedPattern;
        self.steps_count += 1;
        try steps.append(self.arena, step);
    }

    fn write(
        self: *Compiler,
        steps: *std.ArrayList(Step),
        node: Node,
        direction: Direction,
    ) Error!void {
        switch (node) {
            .class => |class| try self.append(steps, .{ .class = class }),
            .assertion => |assertion| try self.append(steps, .{ .assertion = assertion }),
            .group => |group| try self.write(steps, group.child.*, direction),
            .sequence => |children| for (0..children.len) |index| {
                const child = switch (direction) {
                    .forward => children[index],
                    .backward => children[children.len - 1 - index],
                };
                try self.write(steps, child, direction);
            },
            .alternation => |children| try self.writeAlternation(steps, children, direction),
            .repeat => |repeat| try self.writeRepeat(steps, repeat, direction),
        }
    }

    fn writeAlternation(
        self: *Compiler,
        steps: *std.ArrayList(Step),
        children: []const Node,
        direction: Direction,
    ) Error!void {
        assert(children.len > 1);
        const jumps = try self.arena.alloc(usize, children.len - 1);
        for (children[0..jumps.len], jumps) |child, *jump| {
            const split = steps.items.len;
            try self.append(steps, .{ .split = 0 });
            try self.write(steps, child, direction);
            jump.* = steps.items.len;
            try self.append(steps, .{ .jump = 0 });
            steps.items[split].split = @intCast(steps.items.len);
        }
        try self.write(steps, children[jumps.len], direction);
        for (jumps) |jump| steps.items[jump].jump = @intCast(steps.items.len);
    }

    fn writeRepeat(
        self: *Compiler,
        steps: *std.ArrayList(Step),
        repeat: Node.Repeat,
        direction: Direction,
    ) Error!void {
        for (0..repeat.min) |_| try self.write(steps, repeat.child.*, direction);
        if (repeat.max) |max| {
            assert(max >= repeat.min);
            const splits = try self.arena.alloc(usize, max - repeat.min);
            for (splits) |*split| {
                split.* = steps.items.len;
                try self.append(steps, .{ .split = 0 });
                try self.write(steps, repeat.child.*, direction);
            }
            for (splits) |split| steps.items[split].split = @intCast(steps.items.len);
            return;
        }
        const split = steps.items.len;
        try self.append(steps, .{ .split = 0 });
        try self.write(steps, repeat.child.*, direction);
        try self.append(steps, .{ .jump = @intCast(split) });
        steps.items[split].split = @intCast(steps.items.len);
    }
};

/// Where matches begin.
pub const Starts = union(enum) {
    at: usize,
    /// At any place that the machine comes to.
    all,
    places: Places,
};

pub const Match = struct { start: usize, end: usize };

/// Some places in a match, its start and its end included.
pub const Places = struct {
    start: usize,
    bits: std.DynamicBitSetUnmanaged,

    pub fn init(arena: Allocator, match: Match) Allocator.Error!Places {
        const count = match.end - match.start + 1;
        return .{ .start = match.start, .bits = try .initEmpty(arena, count) };
    }

    pub fn has(self: Places, place: usize) bool {
        return self.bits.isSet(place - self.start);
    }

    pub fn set(self: *Places, place: usize) void {
        self.bits.set(place - self.start);
    }

    pub fn unset(self: *Places, place: usize) void {
        self.bits.unset(place - self.start);
    }
};

pub const Machine = struct {
    arena: Allocator,
    text: []const u21,
    /// One for each program, made when it is needed.
    lists: []?Lists,

    /// The steps at which the ways through a program are now, and where they began. A way that
    /// began earlier comes first.
    const Lists = struct {
        /// At which place in the text a step was seen last, so that no step is taken twice.
        seen: []usize,
        now: List,
        next: List,
        pending: []u32,
    };

    const List = struct {
        steps: []u32,
        starts: []usize,
        count: usize = 0,

        fn init(arena: Allocator, size: usize) Allocator.Error!List {
            return .{
                .steps = try arena.alloc(u32, size),
                .starts = try arena.alloc(usize, size),
            };
        }
    };

    const never = std.math.maxInt(usize);

    pub fn init(arena: Allocator, programs_count: u32, text: []const u21) Allocator.Error!Machine {
        const lists = try arena.alloc(?Lists, programs_count);
        @memset(lists, null);
        return .{ .arena = arena, .text = text, .lists = lists };
    }

    fn listsOf(self: *Machine, program: *const Program) Allocator.Error!*Lists {
        const lists = &self.lists[program.index];
        const count = program.steps.len;
        if (lists.* == null) lists.* = .{
            .seen = try self.arena.alloc(usize, count),
            .now = try .init(self.arena, count),
            .next = try .init(self.arena, count),
            .pending = try self.arena.alloc(u32, count),
        };
        const result = &lists.*.?;
        @memset(result.seen, never);
        return result;
    }

    /// Follows the program from `from` to `to`, which is before `from` if it goes backward.
    pub fn run(
        self: *Machine,
        program: *const Program,
        starts: Starts,
        from: usize,
        to: usize,
    ) Allocator.Error!Run {
        assert(@max(from, to) <= self.text.len);
        assert(if (program.direction == .forward) from <= to else to <= from);
        const lists = try self.listsOf(program);
        lists.now.count = 0;
        return .{
            .machine = self,
            .program = program,
            .lists = lists,
            .starts = starts,
            .position = from,
            .to = to,
        };
    }

    fn holds(self: *Machine, assertion: Assertion, position: usize) Allocator.Error!bool {
        const text = self.text;
        return switch (assertion) {
            .text_start => position == 0,
            .text_end => position == text.len,
            .line_start => position == 0 or text[position - 1] == '\n',
            .line_end => position == text.len or text[position] == '\n',
            .word_start => !self.isWordBefore(position) and self.isWordAfter(position),
            .word_end => self.isWordBefore(position) and !self.isWordAfter(position),
            .word_edge => self.isWordBefore(position) != self.isWordAfter(position),
            .no_word_edge => self.isWordBefore(position) == self.isWordAfter(position),
            .look => |look| found: {
                const to = if (look.program.direction == .forward) text.len else 0;
                var matches = try self.run(look.program, .{ .at = position }, position, to);
                break :found (try matches.next() != null) != look.is_negative;
            },
        };
    }

    fn isWordBefore(self: *const Machine, position: usize) bool {
        return position > 0 and Class.word.contains(self.text[position - 1]);
    }

    fn isWordAfter(self: *const Machine, position: usize) bool {
        return position < self.text.len and Class.word.contains(self.text[position]);
    }
};

/// The matches of a program: for each place where one ends, the one that began first. The end
/// that the machine comes to first is the first one here.
pub const Run = struct {
    machine: *Machine,
    program: *const Program,
    lists: *Machine.Lists,
    starts: Starts,
    position: usize,
    to: usize,
    is_done: bool = false,

    pub fn next(self: *Run) Allocator.Error!?Match {
        while (!self.is_done) {
            const position = self.position;
            const match = try self.arrive();
            if (position == self.to or (self.lists.now.count == 0 and self.isLastStart())) {
                self.is_done = true;
            } else {
                self.move();
            }
            if (match) |start| return .{ .start = start, .end = position };
        }
        return null;
    }

    /// Goes on only with matches that begin before `start`, if there can be any.
    pub fn onlyBefore(self: *Run, start: usize) void {
        self.starts = .{ .at = start };
        const now = &self.lists.now;
        while (now.count > 0 and now.starts[now.count - 1] >= start) now.count -= 1;
        if (now.count == 0) self.is_done = true;
    }

    /// No match begins at a later place.
    fn isLastStart(self: *const Run) bool {
        return switch (self.starts) {
            .at => |start| switch (self.program.direction) {
                .forward => start <= self.position,
                .backward => start >= self.position,
            },
            .all, .places => false,
        };
    }

    /// Goes from the steps in `now` through all steps that take no character. After it, `now` has
    /// only steps that take one. Returns where the match that ends here began.
    fn arrive(self: *Run) Allocator.Error!?usize {
        const lists = self.lists;
        const before = lists.now;
        lists.now = lists.next;
        lists.now.count = 0;
        lists.next = before;
        var match: ?usize = null;
        for (before.steps[0..before.count], before.starts[0..before.count]) |step, start| {
            if (try self.follow(step, start)) match = match orelse start;
        }
        const is_start = switch (self.starts) {
            .at => |start| start == self.position,
            .all => true,
            .places => |places| places.has(self.position),
        };
        if (is_start and try self.follow(0, self.position)) match = match orelse self.position;
        return match;
    }

    /// Returns true if a way from the step comes to the end.
    fn follow(self: *Run, first: u32, start: usize) Allocator.Error!bool {
        const lists = self.lists;
        const steps = self.program.steps;
        var is_match = false;
        if (lists.seen[first] == self.position) return false;
        lists.seen[first] = self.position;
        lists.pending[0] = first;
        var pending_count: usize = 1;
        while (pending_count > 0) {
            pending_count -= 1;
            const index = lists.pending[pending_count];
            const targets: [2]?u32 = switch (steps[index]) {
                .end => targets: {
                    is_match = true;
                    break :targets .{ null, null };
                },
                .class => targets: {
                    const now = &lists.now;
                    now.steps[now.count] = index;
                    now.starts[now.count] = start;
                    now.count += 1;
                    break :targets .{ null, null };
                },
                .assertion => |assertion| .{
                    if (try self.machine.holds(assertion, self.position)) index + 1 else null,
                    null,
                },
                .jump => |target| .{ target, null },
                .split => |target| .{ index + 1, target },
            };
            for (targets) |maybe_target| {
                const target = maybe_target orelse continue;
                if (lists.seen[target] == self.position) continue;
                lists.seen[target] = self.position;
                lists.pending[pending_count] = target;
                pending_count += 1;
            }
        }
        return is_match;
    }

    /// Takes the next character. The steps in `now` that take it go on, the others end.
    fn move(self: *Run) void {
        const character = switch (self.program.direction) {
            .forward => self.machine.text[self.position],
            .backward => self.machine.text[self.position - 1],
        };
        const now = &self.lists.now;
        var count: usize = 0;
        for (now.steps[0..now.count], now.starts[0..now.count]) |step, start| {
            if (!self.program.steps[step].class.contains(character)) continue;
            now.steps[count] = step + 1;
            now.starts[count] = start;
            count += 1;
        }
        now.count = count;
        switch (self.program.direction) {
            .forward => self.position += 1,
            .backward => self.position -= 1,
        }
    }
};
