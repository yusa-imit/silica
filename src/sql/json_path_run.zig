//! Follows a JSONPATH through a document.
//!
//! A step gets one item, and hands what it leads to on to the next step, one item after the other.
//! What the last step leads to is found. The rules, and the texts of the errors, are those of
//! PostgreSQL: in the lax mode, a step for members takes the elements of an array one by one, a
//! step for elements takes anything else as an array of one, and what is not there is no error.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const Characters = @import("characters.zig").Characters;
const json = @import("json.zig");
const json_path = @import("json_path.zig");
const Error = @import("function.zig").Error;
const Moment = moments.Moment;
const moments = @import("json_path_moment.zig");
const numeric_math = @import("numeric.zig");
const Path = json_path.Path;
const pattern_mod = @import("pattern.zig");
const reason = @import("reason.zig");
const Regex = @import("../util/regex.zig").Regex;
const Step = json_path.Step;

/// What a path leads to: a text as JSONB has it, or a moment, which JSON does not know.
pub const Item = union(enum) {
    json: []const u8,
    moment: Moment,

    pub fn kind(self: Item) ?json.Kind {
        return if (self == .json) json.kindOf(self.json) else null;
    }

    fn typeName(self: Item) []const u8 {
        return switch (self) {
            .json => |text| @tagName(json.kindOf(text)),
            .moment => |moment| moment.kind.name(),
        };
    }

    /// The item as a text of JSONB.
    pub fn textIn(self: Item, arena: Allocator) Error![]const u8 {
        if (self == .json) return self.json;
        return quoted(arena, try self.moment.text(arena));
    }
};

const List = std.ArrayList(Item);

/// `failed` is an error that the path or the call has asked to be silent about.
pub const Result = enum { found, nothing, failed };

const Truth = enum {
    no,
    yes,
    unknown,

    fn of(is_true: bool) Truth {
        return if (is_true) .yes else .no;
    }
};

pub const Options = struct {
    /// The values of `$name`.
    variables: ?[]const u8 = null,
    is_silent: bool = false,
    /// Whether a moment without a zone can be one in the zone of the session.
    uses_zone: bool = false,
};

/// Follows the path through a document of JSONB. Without `found`, it only looks whether there is
/// something. What is found has parts of the document, the variables and the arena.
pub fn run(
    arena: Allocator,
    path: Path,
    document: []const u8,
    options: Options,
    found: ?*List,
) Error!Result {
    if (options.variables) |variables| if (json.kindOf(variables) != .object) {
        const format = "\"vars\" argument is not an object";
        const err = reason.give(error.InvalidArgument, "22023", format, .{});
        reason.explain("Jsonpath parameters should be encoded as key-value pairs of \"vars\" " ++
            "object.", .{});
        return err;
    };
    var follower: Follower = .{
        .arena = arena,
        .is_lax = !path.is_strict,
        .ignores_structure = !path.is_strict,
        .document = document,
        .variables = options.variables,
        .throws = !options.is_silent,
        .uses_zone = options.uses_zone,
        .current = .{ .json = document },
        .base = .{ .text = document, .id = 0 },
        .bases_count = if (options.variables == null) 1 else 2,
        .stack_start = @frameAddress(),
    };
    const root: Item = .{ .json = document };
    if (follower.is_lax or found != null) return follower.step(path.first, root, found);
    // An error can come after the first thing that is found.
    var all: List = .empty;
    const result = try follower.step(path.first, root, &all);
    if (result == .failed) return .failed;
    return if (all.items.len > 0) .found else .nothing;
}

const stack_bytes_max = 2 * 1024 * 1024;

const Follower = struct {
    arena: Allocator,
    is_lax: bool,
    /// Whether it is no error that something is not there, or is of another kind.
    ignores_structure: bool,
    document: []const u8,
    variables: ?[]const u8,
    throws: bool,
    uses_zone: bool,
    /// What `@` stands for.
    current: Item,
    /// How many elements the array around a subscript has.
    array_length: usize = 0,
    /// The document that the items are parts of, for the numbers of `.keyvalue()`.
    base: Base,
    bases_count: i64,
    stack_start: usize,
    expressions: std.AutoHashMapUnmanaged(*const Step, Regex) = .empty,

    const Base = struct { text: []const u8, id: i64 };

    fn fail(
        self: *const Follower,
        sqlstate: *const [5:0]u8,
        comptime format: []const u8,
        args: anytype,
    ) Error!Result {
        if (!self.throws) return .failed;
        return reason.give(error.InvalidArgument, sqlstate, format, args);
    }

    /// What does not fit is an error only in the strict mode.
    fn misfit(
        self: *const Follower,
        sqlstate: *const [5:0]u8,
        comptime format: []const u8,
        args: anytype,
    ) Error!Result {
        return if (self.ignores_structure) .nothing else self.fail(sqlstate, format, args);
    }

    fn goOn(self: *Follower, from: *const Step, item: Item, found: ?*List) Error!Result {
        return self.goTo(from.next, item, found);
    }

    fn goTo(self: *Follower, next: ?*const Step, item: Item, found: ?*List) Error!Result {
        if (next) |step_after| return self.step(step_after, item, found);
        if (found) |list| try list.append(self.arena, item);
        return .found;
    }

    fn step(self: *Follower, this: *const Step, item: Item, found: ?*List) Error!Result {
        return self.stepInto(this, item, found, self.is_lax);
    }

    /// `opens_array` says whether a step that is not for arrays takes the elements of one.
    fn stepInto(
        self: *Follower,
        this: *const Step,
        item: Item,
        found: ?*List,
        opens_array: bool,
    ) Error!Result {
        const here = @frameAddress();
        if (@max(here, self.stack_start) - @min(here, self.stack_start) > stack_bytes_max) {
            const format = "stack depth limit exceeded";
            return reason.give(error.ValueOutOfRange, "54001", format, .{});
        }
        const takes_elements = switch (this.kind) {
            .member, .any_member, .filter, .datetime => true,
            .method => |method| method != .size and method != .type,
            else => false,
        };
        if (takes_elements and opens_array and item.kind() == .array) {
            return self.eachPart(this, item, found, false);
        }
        switch (this.kind) {
            .root => {
                const base = self.base;
                defer self.base = base;
                self.base = .{ .text = self.document, .id = 0 };
                return self.goOn(this, .{ .json = self.document }, found);
            },
            .current => return self.goOn(this, self.current, found),
            .last => {
                const place = try std.fmt.allocPrint(self.arena, "{d}", .{
                    @as(i64, @intCast(self.array_length)) - 1,
                });
                return self.goOn(this, .{ .json = place }, found);
            },
            .null => return self.goOn(this, .{ .json = "null" }, found),
            .boolean => |boolean| return self.goOn(this, ofBoolean(boolean), found),
            .number, .string => |text| return self.goOn(this, .{ .json = text }, found),
            .variable => |name| return self.variable(this, name, found),
            .member => |name| return self.member(this, name, item, found),
            .any_member => {
                if (item.kind() == .object) return self.goInto(this, item, found);
                const format = "jsonpath wildcard member accessor can only be applied to an object";
                return self.misfit("2203C", format, .{});
            },
            .any_element => {
                if (item.kind() == .array) return self.goInto(this, item, found);
                if (self.is_lax) return self.goOn(this, item, found);
                const format = "jsonpath wildcard array accessor can only be applied to an array";
                return self.misfit("22039", format, .{});
            },
            .elements => |ranges| return self.elements(this, ranges, item, found),
            .any_below => |levels| return self.anyBelow(this, levels, item, found),
            .filter => |condition| {
                if (try self.holdsFor(condition, item) != .yes) return .nothing;
                return self.goOn(this, item, found);
            },
            .method => |method| return self.call(this, method, item, found),
            .datetime => |template| return self.datetime(this, template, item, found),
            .plus, .minus => |operand| return self.signed(this, operand, item, found),
            .arithmetic => return self.arithmetic(this, item, found),
            else => {
                const answer: Item = switch (try self.truthOf(this, item)) {
                    .unknown => .{ .json = "null" },
                    else => |truth| ofBoolean(truth == .yes),
                };
                return self.goOn(this, answer, found);
            },
        }
    }

    fn ofBoolean(boolean: bool) Item {
        return .{ .json = if (boolean) "true" else "false" };
    }

    fn goInto(self: *Follower, this: *const Step, item: Item, found: ?*List) Error!Result {
        return self.eachPart(this.next, item, found, self.is_lax);
    }

    /// Goes on with each element of an array or value of an object.
    fn eachPart(
        self: *Follower,
        next: ?*const Step,
        item: Item,
        found: ?*List,
        opens_arrays: bool,
    ) Error!Result {
        var parts: Parts = .of(item.json);
        var result: Result = .nothing;
        while (parts.next()) |part| {
            result = if (next) |step_after|
                try self.stepInto(step_after, part, found, opens_arrays)
            else
                try self.goTo(null, part, found);
            if (result == .failed or (result == .found and found == null)) break;
        }
        return result;
    }

    fn member(
        self: *Follower,
        this: *const Step,
        name: []const u8,
        item: Item,
        found: ?*List,
    ) Error!Result {
        if (item.kind() != .object) {
            const format = "jsonpath member accessor can only be applied to an object";
            return self.misfit("2203A", format, .{});
        }
        const value = json.member(item.json, name) orelse
            return self.misfit("2203A", "JSON object does not contain key \"{s}\"", .{name});
        return self.goOn(this, .{ .json = value }, found);
    }

    fn variable(self: *Follower, this: *const Step, name: []const u8, found: ?*List) Error!Result {
        const variables = self.variables orelse "{}";
        const value = json.member(variables, name) orelse {
            const format = "could not find jsonpath variable \"{s}\"";
            return reason.give(error.InvalidArgument, "42704", format, .{name});
        };
        const base = self.base;
        defer self.base = base;
        self.base = .{ .text = variables, .id = 1 };
        return self.goOn(this, .{ .json = value }, found);
    }

    // ── Arrays ──

    fn elements(
        self: *Follower,
        this: *const Step,
        ranges: []const json_path.Range,
        item: Item,
        found: ?*List,
    ) Error!Result {
        const is_array = item.kind() == .array;
        if (!is_array and !self.is_lax) {
            const format = "jsonpath array accessor can only be applied to an array";
            return self.misfit("22039", format, .{});
        }
        const length: i64 = @intCast(if (is_array) json.count(item.json) else 1);
        const outer_length = self.array_length;
        defer self.array_length = outer_length;
        self.array_length = @intCast(length);
        var result: Result = .nothing;
        for (ranges) |range| {
            const first = try self.subscript(range.first, item) orelse return .failed;
            const last = if (range.last) |end|
                try self.subscript(end, item) orelse return .failed
            else
                first;
            if (!self.ignores_structure and (first < 0 or first > last or last >= length)) {
                return self.fail("22033", "jsonpath array subscript is out of bounds", .{});
            }
            result = .nothing;
            const start: usize = @intCast(@max(first, 0));
            const end: usize = @intCast(@max(@min(last + 1, length), 0));
            if (start >= end) continue;
            if (!is_array) {
                result = try self.goOn(this, item, found);
            } else {
                var parts: Parts = .of(item.json);
                for (0..end) |place| {
                    const part = parts.next().?; // SAFETY: there are `length` of them.
                    if (place < start) continue;
                    result = try self.goOn(this, part, found);
                    if (result == .failed or (result == .found and found == null)) break;
                }
            }
            if (result == .failed or (result == .found and found == null)) break;
        }
        return result;
    }

    /// Null for an error that is silent.
    fn subscript(self: *Follower, place: *const Step, item: Item) Error!?i64 {
        var values: List = .empty;
        if (try self.step(place, item, &values) == .failed) return null;
        if (values.items.len != 1 or values.items[0].kind() != .number) {
            const format = "jsonpath array subscript is not a single numeric value";
            _ = try self.fail("22033", format, .{});
            return null;
        }
        const number = values.items[0].json;
        const whole = number[0 .. std.mem.findScalar(u8, number, '.') orelse number.len];
        return std.fmt.parseInt(i32, whole, 10) catch {
            const format = "jsonpath array subscript is out of integer range";
            _ = try self.fail("22033", format, .{});
            return null;
        };
    }

    // ── All below ──

    fn anyBelow(
        self: *Follower,
        this: *const Step,
        levels: json_path.Levels,
        item: Item,
        found: ?*List,
    ) Error!Result {
        var result: Result = .nothing;
        if (levels.first == 0) {
            result = try self.lenient(this.next, item, found, self.is_lax);
            // As in PostgreSQL, what is below decides if it fails here.
            if (result == .found and found == null) return result;
        }
        const kind = item.kind();
        if (kind != .array and kind != .object) return result;
        return self.below(this.next, levels, 1, item, found);
    }

    fn below(
        self: *Follower,
        next: ?*const Step,
        levels: json_path.Levels,
        level: u32,
        item: Item,
        found: ?*List,
    ) Error!Result {
        const here = @frameAddress();
        if (@max(here, self.stack_start) - @min(here, self.stack_start) > stack_bytes_max) {
            const format = "stack depth limit exceeded";
            return reason.give(error.ValueOutOfRange, "54001", format, .{});
        }
        var result: Result = .nothing;
        if (level > levels.last) return result;
        const only_ends = levels.first == json_path.Levels.deepest;
        var parts: Parts = .of(item.json);
        while (parts.next()) |part| {
            const kind = part.kind().?; // SAFETY: parts of a document are JSON.
            const has_parts = kind == .array or kind == .object;
            if (if (only_ends) !has_parts else level >= levels.first) {
                result = try self.lenient(next, part, found, self.is_lax);
                if (result == .failed or (result == .found and found == null)) break;
            }
            if (level < levels.last and has_parts) {
                result = try self.below(next, levels, level + 1, part, found);
                if (result == .failed or (result == .found and found == null)) break;
            }
        }
        return result;
    }

    /// Goes on, and what does not fit is no error in the next steps, also in the strict mode.
    fn lenient(
        self: *Follower,
        next: ?*const Step,
        item: Item,
        found: ?*List,
        opens_array: bool,
    ) Error!Result {
        const step_after = next orelse return self.goTo(null, item, found);
        const ignores_structure = self.ignores_structure;
        defer self.ignores_structure = ignores_structure;
        self.ignores_structure = true;
        return self.stepInto(step_after, item, found, opens_array);
    }

    // ── Methods ──

    fn call(
        self: *Follower,
        this: *const Step,
        method: json_path.Method,
        item: Item,
        found: ?*List,
    ) Error!Result {
        switch (method) {
            .type => {
                const name = try quoted(self.arena, item.typeName());
                return self.goOn(this, .{ .json = name }, found);
            },
            .size => {
                const is_array = item.kind() == .array;
                if (!is_array and !self.is_lax) {
                    const format = "jsonpath item method .size() can only be applied to an array";
                    return self.misfit("22039", format, .{});
                }
                const size = if (is_array) json.count(item.json) else 1;
                const text = try std.fmt.allocPrint(self.arena, "{d}", .{size});
                return self.goOn(this, .{ .json = text }, found);
            },
            .keyvalue => return self.pairs(this, item, found),
            .double => return self.double(this, item, found),
            .abs, .ceiling, .floor => {
                if (item.kind() != .number) {
                    const format = "jsonpath item method .{s}() can only be applied to a " ++
                        "numeric value";
                    return self.fail("22036", format, .{@tagName(method)});
                }
                const text = switch (method) {
                    .abs => std.mem.trimStart(u8, item.json, "-"),
                    .ceiling => try self.wholeOf(item.json, .up),
                    else => try self.wholeOf(item.json, .down),
                };
                return self.goOn(this, .{ .json = text }, found);
            },
        }
    }

    fn wholeOf(
        self: *Follower,
        number: []const u8,
        rounding: numeric_math.Rounding,
    ) Error![]const u8 {
        const own = try cast.parseNumeric(self.arena, number);
        const whole = try numeric_math.rounded(self.arena, own, 0, rounding);
        return numeric_math.format(self.arena, whole);
    }

    fn double(self: *Follower, this: *const Step, item: Item, found: ?*List) Error!Result {
        const kind = item.kind();
        if (kind != .number and kind != .string) {
            const format = "jsonpath item method .double() can only be applied to a string or " ++
                "numeric value";
            return self.fail("22036", format, .{});
        }
        const text = if (kind == .number)
            item.json
        else
            try json.stringBytes(self.arena, item.json);
        const real = cast.toReal(.{ .text = text }) catch std.math.inf(f64);
        if (std.math.isFinite(real)) {
            if (kind == .number) return self.goOn(this, item, found);
            const numeric = try cast.numericOfReal(self.arena, real);
            const number = try numeric_math.format(self.arena, numeric);
            return self.goOn(this, .{ .json = number }, found);
        }
        if (kind == .number) {
            const format = "numeric argument of jsonpath item method .double() is out of range " ++
                "for type double precision";
            return self.fail("22036", format, .{});
        }
        const format = "string argument of jsonpath item method .double() is not a valid " ++
            "representation of a double precision number";
        return self.fail("22036", format, .{});
    }

    fn datetime(
        self: *Follower,
        this: *const Step,
        template: ?[]const u8,
        item: Item,
        found: ?*List,
    ) Error!Result {
        if (item.kind() != .string) {
            const format = "jsonpath item method .datetime() can only be applied to a string";
            return self.fail("22031", format, .{});
        }
        const text = try json.stringBytes(self.arena, item.json);
        if (template) |pattern| {
            const moment = moments.parseWith(text, pattern) catch |err| {
                return if (self.throws or err == error.OutOfMemory) err else .failed;
            };
            return self.goOn(this, .{ .moment = moment }, found);
        }
        if (try moments.parse(text)) |moment| {
            return self.goOn(this, .{ .moment = moment }, found);
        }
        const failed = self.fail("22031", "datetime format is not recognized: \"{s}\"", .{text});
        reason.suggest("Use a datetime template argument to specify the input data format.", .{});
        return failed;
    }

    /// An object with a key, its value and a number of the object for each member.
    fn pairs(self: *Follower, this: *const Step, item: Item, found: ?*List) Error!Result {
        if (item.kind() != .object) {
            const format = "jsonpath item method .keyvalue() can only be applied to an object";
            return self.fail("2203C", format, .{});
        }
        const place: i64 = @intCast(@intFromPtr(item.json.ptr) -% @intFromPtr(self.base.text.ptr));
        const id = place + self.base.id * 10_000_000_000;
        const base = self.base;
        defer self.base = base;
        var members: json.Members = .init(item.json);
        var result: Result = .nothing;
        while (members.next()) |pair| {
            const object = try std.fmt.allocPrint(
                self.arena,
                "{{\"id\": {d}, \"key\": {s}, \"value\": {s}}}",
                .{ id, pair.key, pair.value },
            );
            self.base = .{ .text = object, .id = self.bases_count };
            self.bases_count += 1;
            result = try self.goOn(this, .{ .json = object }, found);
            if (result == .failed or (result == .found and found == null)) break;
        }
        return result;
    }

    // ── Arithmetic ──

    fn arithmetic(self: *Follower, this: *const Step, item: Item, found: ?*List) Error!Result {
        const operator = this.kind.arithmetic.operator;
        const sides = this.kind.arithmetic.sides;
        var left: List = .empty;
        var right: List = .empty;
        if (try self.valuesOf(sides.left, item, &left) == .failed) return .failed;
        if (try self.valuesOf(sides.right, item, &right) == .failed) return .failed;
        for ([_]List{ left, right }, [_][]const u8{ "left", "right" }) |list, side| {
            if (list.items.len == 1 and list.items[0].kind() == .number) continue;
            const format = "{s} operand of jsonpath operator {s} is not a single numeric value";
            return self.fail("22038", format, .{ side, operator.symbol() });
        }
        const number = self.compute(operator, left.items[0].json, right.items[0].json) catch |err| {
            return if (self.throws or err == error.OutOfMemory) err else .failed;
        };
        return self.goOn(this, .{ .json = number }, found);
    }

    fn compute(
        self: *Follower,
        operator: json_path.Operator,
        left: []const u8,
        right: []const u8,
    ) Error![]const u8 {
        const arena = self.arena;
        const a = try cast.parseNumeric(arena, left);
        const b = try cast.parseNumeric(arena, right);
        return numeric_math.format(arena, try switch (operator) {
            .add => numeric_math.add(arena, a, b),
            .subtract => numeric_math.subtract(arena, a, b),
            .multiply => numeric_math.multiply(arena, a, b),
            .divide => numeric_math.divide(arena, a, b),
            .remainder => numeric_math.remainder(arena, a, b),
        });
    }

    fn signed(
        self: *Follower,
        this: *const Step,
        operand: *const Step,
        item: Item,
        found: ?*List,
    ) Error!Result {
        var numbers: List = .empty;
        if (try self.valuesOf(operand, item, &numbers) == .failed) return .failed;
        var result: Result = .nothing;
        for (numbers.items) |number| {
            if (number.kind() != .number) {
                if (found == null and this.next == null) continue;
                const symbol: []const u8 = if (this.kind == .plus) "+" else "-";
                const format = "operand of unary jsonpath operator {s} is not a numeric value";
                return self.fail("2203B", format, .{symbol});
            }
            const text = if (this.kind == .plus)
                number.json
            else
                try json_path.opposite(self.arena, number.json);
            switch (try self.goOn(this, .{ .json = text }, found)) {
                .failed => return .failed,
                .found => if (found == null) return .found else {
                    result = .found;
                },
                .nothing => {},
            }
        }
        return result;
    }

    /// What a side of an operator leads to. In the lax mode, an array stands for its elements.
    fn valuesOf(self: *Follower, side: *const Step, item: Item, found: *List) Error!Result {
        if (!self.is_lax) return self.step(side, item, found);
        var all: List = .empty;
        const result = try self.step(side, item, &all);
        if (result == .failed) return .failed;
        for (all.items) |value| {
            if (value.kind() == .array) {
                _ = try self.eachPart(null, value, found, false);
            } else try found.append(self.arena, value);
        }
        return .found;
    }

    // ── Conditions ──

    fn holdsFor(self: *Follower, condition: *const Step, item: Item) Error!Truth {
        const outer = self.current;
        defer self.current = outer;
        self.current = item;
        return self.truthOf(condition, item);
    }

    fn truthOf(self: *Follower, condition: *const Step, item: Item) Error!Truth {
        switch (condition.kind) {
            .both => |sides| {
                const left = try self.truthOf(sides.left, item);
                if (left == .no) return .no;
                const right = try self.truthOf(sides.right, item);
                return if (right == .yes) left else right;
            },
            .either => |sides| {
                const left = try self.truthOf(sides.left, item);
                if (left == .yes) return .yes;
                const right = try self.truthOf(sides.right, item);
                return if (right == .no) left else right;
            },
            .not => |inner| return switch (try self.truthOf(inner, item)) {
                .unknown => .unknown,
                .yes => .no,
                .no => .yes,
            },
            .is_unknown => |inner| return .of(try self.truthOf(inner, item) == .unknown),
            .exists => |inner| return self.exists(inner, item),
            .comparison => |comparison| return self.compared(condition, comparison.sides, item),
            .starts_with => |sides| return self.compared(condition, sides, item),
            .like_regex => |like| return self.compared(
                condition,
                .{ .left = like.text, .right = null },
                item,
            ),
            else => unreachable, // SAFETY: the parser puts nothing else where a condition is.
        }
    }

    fn exists(self: *Follower, inner: *const Step, item: Item) Error!Truth {
        const throws = self.throws;
        defer self.throws = throws;
        self.throws = false;
        // In the strict mode, an error can come after the first thing that is found.
        var all: List = .empty;
        return switch (try self.step(inner, item, if (self.is_lax) null else &all)) {
            .failed => .unknown,
            .found => .yes,
            .nothing => .of(all.items.len > 0),
        };
    }

    const AllSides = struct {
        left: *const Step,
        right: ?*const Step,

        fn of(sides: anytype) AllSides {
            return .{ .left = sides.left, .right = sides.right };
        }
    };

    /// Looks for two items for which the condition holds, one of each side.
    fn compared(
        self: *Follower,
        condition: *const Step,
        any_sides: anytype,
        item: Item,
    ) Error!Truth {
        const sides: AllSides = .of(any_sides);
        var left: List = .empty;
        var right: List = .empty;
        {
            const throws = self.throws;
            defer self.throws = throws;
            self.throws = false;
            if (try self.valuesOf(sides.left, item, &left) == .failed) return .unknown;
            if (sides.right) |side| {
                const result = if (condition.kind == .comparison)
                    try self.valuesOf(side, item, &right)
                else
                    try self.step(side, item, &right);
                if (result == .failed) return .unknown;
            } else try right.append(self.arena, .{ .json = "null" });
        }
        var truth: Truth = .no;
        for (left.items) |a| for (right.items) |b| {
            switch (try self.fits(condition, a, b)) {
                .no => {},
                .yes => {
                    if (self.is_lax) return .yes;
                    truth = .yes;
                },
                .unknown => {
                    if (!self.is_lax) return .unknown;
                    truth = .unknown;
                },
            }
        };
        return truth;
    }

    fn fits(self: *Follower, condition: *const Step, a: Item, b: Item) Error!Truth {
        switch (condition.kind) {
            .comparison => |comparison| return self.compare(comparison.operator, a, b),
            .starts_with => {
                if (a.kind() != .string or b.kind() != .string) return .unknown;
                const text = try json.stringBytes(self.arena, a.json);
                const start = try json.stringBytes(self.arena, b.json);
                return .of(std.mem.startsWith(u8, text, start));
            },
            .like_regex => |like| {
                if (a.kind() != .string) return .unknown;
                const entry = try self.expressions.getOrPut(self.arena, condition);
                if (!entry.found_existing) {
                    errdefer _ = self.expressions.remove(condition);
                    const codes = (try Characters.init(self.arena, like.pattern)).codes;
                    const options = like.flags.options();
                    const arena = self.arena;
                    entry.value_ptr.* = try pattern_mod.compile(arena, codes, options, .not_needed);
                }
                const text = try json.stringBytes(self.arena, a.json);
                const characters: Characters = try .init(self.arena, text);
                var searcher = try entry.value_ptr.searcher(self.arena, characters.codes);
                return .of(try searcher.isMatch());
            },
            else => unreachable, // SAFETY: `truthOf` calls `compared` only for these.
        }
    }

    fn compare(self: *Follower, operator: json_path.Comparison, a: Item, b: Item) Error!Truth {
        const order = if (a == .moment and b == .moment)
            try moments.order(a.moment, b.moment, self.uses_zone) orelse return .unknown
        else order: {
            const kind = a.kind();
            if (kind != b.kind()) {
                // NULL is another value than all others, but neither less nor greater.
                const has_null = kind == .null or b.kind() == .null;
                return if (has_null) .of(operator == .not_equal) else .unknown;
            }
            if (kind == .array or kind == .object) return .unknown;
            break :order json.order(a.json, b.json);
        };
        return .of(switch (operator) {
            .equal => order == .eq,
            .not_equal => order != .eq,
            .less => order == .lt,
            .less_or_equal => order != .gt,
            .greater => order == .gt,
            .greater_or_equal => order != .lt,
        });
    }
};

/// The elements of an array or the values of an object.
const Parts = struct {
    items: json.Items,
    is_object: bool,

    fn of(text: []const u8) Parts {
        const kind = json.kindOf(text);
        assert(kind == .array or kind == .object);
        return .{ .items = .init(text), .is_object = kind == .object };
    }

    fn next(self: *Parts) ?Item {
        if (self.is_object) _ = self.items.next() orelse return null;
        return .{ .json = self.items.next() orelse return null };
    }
};

fn quoted(arena: Allocator, bytes: []const u8) Error![]const u8 {
    var writer: Writer.Allocating = .init(arena);
    json.writeString(&writer.writer, bytes) catch return error.OutOfMemory;
    return writer.toOwnedSlice();
}
