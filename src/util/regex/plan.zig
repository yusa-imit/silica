//! Finds what the groups of an expression matched, once it is known where the whole match is.
//!
//! The rules are those of PostgreSQL. A part takes the longest text that lets the rest match, or
//! the shortest if its first quantifier is like `*?`. The part on the left goes first. Of the
//! branches of `a|b`, the first one that matches is taken. This is not what Perl does: there, the
//! order of the branches decides how long the match is.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const program_mod = @import("program.zig");
const Compiler = program_mod.Compiler;
const Error = @import("../regex.zig").Error;
const Machine = program_mod.Machine;
const Match = program_mod.Match;
const Node = program_mod.Node;
const Places = program_mod.Places;
const Preference = program_mod.Preference;
const Program = program_mod.Program;

/// A part of an expression, and how to divide what it matched. A part without groups needs no
/// more than its preference.
pub const Plan = struct {
    traits: Traits = .{},
    kind: Kind = .whole,
    capture: ?u32 = null,

    const Kind = union(enum) {
        whole,
        /// `((a))`: this part matched the same text.
        same: *const Plan,
        pair: Pair,
        alternation: []const Branch,
        repeat: Repeat,
    };

    const Pair = struct {
        left: *const Plan,
        right: *const Plan,
        left_forward: *const Program,
        right_backward: *const Program,
    };

    const Branch = struct { plan: Plan, forward: *const Program };

    const Repeat = struct {
        child: *const Plan,
        child_forward: *const Program,
        /// Goes backward. Has the child as often as it can come if there is no limit, or once.
        rest_backward: *const Program,
        max: ?u32,
    };
};

/// What the parts of an expression have in them.
const Traits = struct {
    preference: Preference = .none,
    /// Parts of it prefer the longest text and others the shortest.
    is_mixed: bool = false,
    has_groups: bool = false,

    /// `a` decides about the preference.
    fn joined(a: Traits, b: Traits) Traits {
        const is_clash = a.preference != .none and b.preference != .none and
            a.preference != b.preference;
        return .{
            .preference = if (a.preference != .none) a.preference else b.preference,
            .is_mixed = a.is_mixed or b.is_mixed or is_clash,
            .has_groups = a.has_groups or b.has_groups,
        };
    }

    fn isWhole(self: Traits) bool {
        return !self.is_mixed and !self.has_groups;
    }
};

pub fn make(compiler: *Compiler, node: Node) Error!Plan {
    return switch (node) {
        .class, .assertion => .{},
        .group => |group| ofGroup(compiler, group),
        .sequence => |children| ofSequence(compiler, children),
        .alternation => |children| ofAlternation(compiler, children),
        .repeat => |repeat| ofRepeat(compiler, repeat),
    };
}

fn create(compiler: *Compiler, plan: Plan) Allocator.Error!*const Plan {
    const result = try compiler.arena.create(Plan);
    result.* = plan;
    return result;
}

fn ofGroup(compiler: *Compiler, group: Node.Group) Error!Plan {
    var plan = try make(compiler, group.child.*);
    const capture = group.capture orelse return plan;
    if (plan.capture != null) {
        const same = try create(compiler, plan);
        plan = .{ .traits = same.traits, .kind = .{ .same = same } };
    }
    plan.capture = capture;
    plan.traits.has_groups = true;
    return plan;
}

fn ofAlternation(compiler: *Compiler, children: []const Node) Error!Plan {
    var traits: Traits = .{ .preference = .longest };
    const plans = try compiler.arena.alloc(Plan, children.len);
    for (children, plans) |child, *plan| {
        plan.* = try make(compiler, child);
        traits = traits.joined(plan.traits);
    }
    if (!traits.has_groups) return .{ .traits = traits };
    const branches = try compiler.arena.alloc(Plan.Branch, children.len);
    for (children, plans, branches) |child, plan, *branch| {
        branch.* = .{ .plan = plan, .forward = try compiler.compile(child, .forward) };
    }
    return .{ .traits = traits, .kind = .{ .alternation = branches } };
}

fn ofRepeat(compiler: *Compiler, repeat: Node.Repeat) Error!Plan {
    if (repeat.max == 0) return .{};
    const child = try make(compiler, repeat.child.*);
    const traits = (Traits{ .preference = repeat.preference }).joined(child.traits);
    if (!child.traits.has_groups) return .{ .traits = traits };
    if (repeat.min == 1 and repeat.max == 1) {
        if (repeat.preference == .none) return child;
        const is_same = child.traits.preference == .none or
            child.traits.preference == repeat.preference;
        if (is_same and !child.traits.is_mixed) return child;
    }
    if (repeat.min > 0) {
        // Only what the last one matched counts, so the ones before it are one part.
        const before: Node = .{ .repeat = .{
            .child = repeat.child,
            .min = repeat.min - 1,
            .max = if (repeat.max) |max| max - 1 else null,
            .preference = repeat.preference,
        } };
        return .{ .traits = traits, .kind = .{ .pair = .{
            .left = try create(compiler, .{ .traits = .{ .preference = traits.preference } }),
            .right = try create(compiler, child),
            .left_forward = try compiler.compile(before, .forward),
            .right_backward = try compiler.compile(repeat.child.*, .backward),
        } } };
    }
    var rest: Node = repeat.child.*;
    if (repeat.max == null) rest = .{ .repeat = repeat };
    return .{ .traits = traits, .kind = .{ .repeat = .{
        .child = try create(compiler, child),
        .child_forward = try compiler.compile(repeat.child.*, .forward),
        .rest_backward = try compiler.compile(rest, .backward),
        .max = repeat.max,
    } } };
}

const Part = struct {
    plan: Plan,
    /// With the preference of the quantifier in `(a){1,1}`, which the plan does not have.
    traits: Traits,
    /// The index of its first node.
    start: usize,
};

/// Parts without groups that prefer the same are taken together. All others stand alone.
fn partsOf(compiler: *Compiler, children: []const Node) Error![]const Part {
    var parts: std.ArrayList(Part) = .empty;
    var before: Traits = .{};
    var start: usize = 0;
    for (children, 0..) |child, index| {
        const plan = try make(compiler, child);
        const is_group = switch (child) {
            .group => true,
            .repeat => |repeat| repeat.child.* == .group and repeat.max != 0,
            else => false,
        };
        const joined = before.joined(plan.traits);
        if (!is_group and joined.isWhole()) {
            before = joined;
            continue;
        }
        if (start < index) try parts.append(compiler.arena, .{
            .plan = .{ .traits = before },
            .traits = before,
            .start = start,
        });
        const own: Traits = .{
            .preference = if (child == .repeat) child.repeat.preference else .none,
        };
        try parts.append(compiler.arena, .{
            .plan = plan,
            .traits = own.joined(plan.traits),
            .start = index,
        });
        before = .{};
        start = index + 1;
    }
    if (start < children.len) try parts.append(compiler.arena, .{
        .plan = .{ .traits = before },
        .traits = before,
        .start = start,
    });
    return parts.toOwnedSlice(compiler.arena);
}

/// The last part is the innermost one: `a(b)c` is `a` beside the pair of `(b)` and `c`.
fn ofSequence(compiler: *Compiler, children: []const Node) Error!Plan {
    const parts = try partsOf(compiler, children);
    if (parts.len == 0) return .{};
    var index = parts.len - 1;
    var plan = parts[index].plan;
    while (index > 0) {
        const start = parts[index].start;
        index -= 1;
        const left = parts[index];
        const traits = left.traits.joined(plan.traits);
        if (!traits.has_groups) {
            plan = .{ .traits = traits };
            continue;
        }
        const left_node: Node = .{ .sequence = children[left.start..start] };
        const right_node: Node = .{ .sequence = children[start..] };
        const right = try create(compiler, plan);
        plan = .{ .traits = traits, .kind = .{ .pair = .{
            .left = try create(compiler, left.plan),
            .right = right,
            .left_forward = try compiler.compile(left_node, .forward),
            .right_backward = try compiler.compile(right_node, .backward),
        } } };
    }
    return plan;
}

// ── Taking a match apart ──

/// Sets what the groups matched. A group that took no part keeps what it has.
pub fn divide(
    machine: *Machine,
    root: *const Plan,
    match: Match,
    captures: []?Match,
) Allocator.Error!void {
    var plan = root;
    var rest = match;
    // The right part of a pair is the next one here, so that a long sequence is no recursion.
    while (true) {
        if (plan.capture) |capture| captures[capture - 1] = rest;
        switch (plan.kind) {
            .whole => return,
            .same => |child| plan = child,
            .alternation => |branches| plan = try branchOf(machine, branches, rest),
            .pair => |pair| {
                const middle = try middleOf(machine, pair, rest);
                const left: Match = .{ .start = rest.start, .end = middle };
                try divide(machine, pair.left, left, captures);
                rest.start = middle;
                plan = pair.right;
            },
            .repeat => |repeat| {
                if (rest.start == rest.end) {
                    if (!try takesPartInNothing(machine, repeat, rest.start)) return;
                } else {
                    rest = try lastOf(machine, repeat, rest);
                }
                plan = repeat.child;
            },
        }
    }
}

fn branchOf(
    machine: *Machine,
    branches: []const Plan.Branch,
    match: Match,
) Allocator.Error!*const Plan {
    for (branches) |*branch| {
        const start = match.start;
        var run = try machine.run(branch.forward, .{ .at = start }, start, match.end);
        while (try run.next()) |found| if (found.end == match.end) return &branch.plan;
    }
    unreachable; // One of the branches made the match.
}

fn middleOf(machine: *Machine, pair: Plan.Pair, match: Match) Allocator.Error!usize {
    const middles = try startsOf(machine, pair.right_backward, .{ .at = match.end }, match);
    return choose(machine, pair.left_forward, pair.left.traits.preference, match, middles);
}

/// The places from which the program, which goes backward, comes to one of the `ends`.
fn startsOf(
    machine: *Machine,
    program: *const Program,
    ends: program_mod.Starts,
    match: Match,
) Allocator.Error!Places {
    assert(program.direction == .backward);
    var places: Places = try .init(machine.arena, match);
    var run = try machine.run(program, ends, match.end, match.start);
    while (try run.next()) |found| places.set(found.end);
    return places;
}

/// The one of the places that the part prefers to end at. It begins where the match does.
fn choose(
    machine: *Machine,
    program: *const Program,
    preference: Preference,
    match: Match,
    places: Places,
) Allocator.Error!usize {
    var chosen: ?usize = null;
    var run = try machine.run(program, .{ .at = match.start }, match.start, match.end);
    while (try run.next()) |found| {
        if (!places.has(found.end)) continue;
        chosen = found.end;
        if (preference == .shortest) break;
    }
    return chosen.?; // The parts made the match together, so there is such a place.
}

/// Whether a group in `(a*)*` matched the empty text, if that is all there is. It took no part if
/// it prefers the shortest text or cannot match an empty one.
fn takesPartInNothing(
    machine: *Machine,
    repeat: Plan.Repeat,
    place: usize,
) Allocator.Error!bool {
    if (repeat.child.traits.preference == .shortest) return false;
    var run = try machine.run(repeat.child_forward, .{ .at = place }, place, place);
    return try run.next() != null;
}

/// What the last one of the repeated parts matched. None of them matches an empty text.
fn lastOf(machine: *Machine, repeat: Plan.Repeat, match: Match) Allocator.Error!Match {
    assert(match.start < match.end);
    const rests = try restsOf(machine, repeat, match);
    var last: Match = .{ .start = match.start, .end = match.start };
    var parts_left: usize = repeat.max orelse 1;
    while (last.end != match.end) {
        if (repeat.max != null) parts_left -= 1;
        const places = &rests[@min(parts_left, rests.len - 1)];
        places.unset(last.end);
        last.start = last.end;
        last.end = try choose(
            machine,
            repeat.child_forward,
            repeat.child.traits.preference,
            .{ .start = last.start, .end = match.end },
            places.*,
        );
    }
    return last;
}

/// From which places so many parts or fewer come to the end. The first one is for no part. Only
/// one if there is no limit.
fn restsOf(machine: *Machine, repeat: Plan.Repeat, match: Match) Allocator.Error![]Places {
    var rests: std.ArrayList(Places) = .empty;
    const max = repeat.max orelse {
        const ends: program_mod.Starts = .{ .at = match.end };
        const places = try startsOf(machine, repeat.rest_backward, ends, match);
        try rests.append(machine.arena, places);
        return rests.toOwnedSlice(machine.arena);
    };
    var places: Places = try .init(machine.arena, match);
    places.set(match.end);
    try rests.append(machine.arena, places);
    for (1..max) |_| {
        const before = places;
        places = try startsOf(machine, repeat.rest_backward, .{ .places = before }, match);
        places.bits.setUnion(before.bits);
        if (places.bits.eql(before.bits)) break;
        try rests.append(machine.arena, places);
    }
    return rests.toOwnedSlice(machine.arena);
}
