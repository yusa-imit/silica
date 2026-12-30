//! The functions that PostgreSQL has for everybody, from the list that
//! `tests/postgres/function_list.py` writes. The tables of the system show those that Silica has
//! too, with the numbers that they have there.

const std = @import("std");
const assert = std.debug.assert;

const own_function = @import("own_function.zig");
const planner = @import("planner.zig");
const system_types = @import("system_types.zig");

/// The lines are in the order of the names, and those with the same name in that of their numbers.
const text = @embedFile("function_list.txt");

/// `number name flags result arguments`
pub const Listed = struct {
    number: u32,
    name: []const u8,
    kind: Kind,
    /// As in `pg_proc`: `i`, `s` or `v`.
    volatility: []const u8,
    /// As in `pg_proc`: `s`, `r` or `u`.
    parallel: []const u8,
    is_strict: bool,
    is_set: bool,
    /// The number of the type.
    result: u32,
    /// The arguments as they are in the list.
    written: []const u8,

    pub const Kind = enum {
        function,
        aggregate,
        window,
        procedure,

        /// As in `pg_proc`.
        pub fn letter(kind: Kind) []const u8 {
            return switch (kind) {
                .function => "f",
                .aggregate => "a",
                .window => "w",
                .procedure => "p",
            };
        }
    };

    pub fn arguments(self: *const Listed) Arguments {
        return .{ .rest = self.written };
    }

    /// Whether it is `rank` or another one whose arguments are a row among those that it orders.
    pub fn isHypothetical(self: *const Listed) bool {
        return self.kind == .aggregate and std.mem.endsWith(u8, self.written, ";");
    }

    /// Whether the parameters are of these types. Null is one that nobody knows.
    pub fn takesTypes(self: *const Listed, types: []const ?u32) bool {
        var list = self.arguments();
        var place: usize = 0;
        while (list.next()) |argument| {
            if (!argument.mode.isInput()) continue;
            if (place >= types.len or types[place] != argument.type) return false;
            place += 1;
        }
        return place == types.len;
    }

    /// Whether a call can have this many arguments.
    pub fn takesCount(self: *const Listed, count: usize) bool {
        var least: usize = 0;
        var most: usize = 0;
        var list = self.arguments();
        while (list.next()) |argument| {
            if (!argument.mode.isInput()) continue;
            if (argument.mode == .variadic) return count >= least;
            most += 1;
            if (argument.default.len == 0) least += 1;
        }
        return count >= least and count <= most;
    }
};

pub const Argument = struct {
    mode: Mode = .in,
    name: []const u8 = "",
    /// The number of the type.
    type: u32,
    /// Empty if there is none.
    default: []const u8 = "",
    /// Whether it stands in ORDER BY behind WITHIN GROUP.
    is_ordered: bool = false,

    pub const Mode = enum {
        in,
        out,
        inout,
        variadic,
        table,

        fn ofLetter(own: u8) Mode {
            return switch (own) {
                'o' => .out,
                'b' => .inout,
                'v' => .variadic,
                't' => .table,
                else => unreachable, // SAFETY: a test reads the whole list.
            };
        }

        /// As in `pg_proc`.
        pub fn letter(mode: Mode) []const u8 {
            return switch (mode) {
                .in => "i",
                .out => "o",
                .inout => "b",
                .variadic => "v",
                .table => "t",
            };
        }

        pub fn isInput(mode: Mode) bool {
            return switch (mode) {
                .in, .inout, .variadic => true,
                .out, .table => false,
            };
        }
    };
};

pub const Arguments = struct {
    rest: []const u8,
    is_ordered: bool = false,

    pub fn next(self: *Arguments) ?Argument {
        if (std.mem.cutPrefix(u8, self.rest, ";")) |rest| {
            self.rest = rest;
            self.is_ordered = true;
        }
        if (self.rest.len == 0) return null;
        const end = std.mem.findAny(u8, self.rest, ",;") orelse self.rest.len;
        var own = self.rest[0..end];
        // The semicolon stays, and says that the next one is of ORDER BY.
        const is_comma = end < self.rest.len and self.rest[end] == ',';
        self.rest = self.rest[if (is_comma) end + 1 else end..];
        var argument: Argument = .{ .type = 0, .is_ordered = self.is_ordered };
        if (own.len > 2 and own[1] == ' ') {
            argument.mode = .ofLetter(own[0]);
            own = own[2..];
        }
        if (std.mem.cutScalar(u8, own, '=')) |parts| own, argument.default = parts;
        if (std.mem.cutScalar(u8, own, ':')) |parts| argument.name, own = parts;
        argument.type = typeNamed(own) orelse 0;
        return argument;
    }
};

/// The number of a type by its name in `pg_type`, where `_int4` is an array. Null if Silica has no
/// such type.
fn typeNamed(name: []const u8) ?u32 {
    if (system_types.findNamed(name)) |found| return found.number;
    const element = std.mem.cutPrefix(u8, name, "_") orelse return null;
    const found = system_types.findNamed(element) orelse return null;
    return if (found.array == 0) null else found.array;
}

/// The functions that Silica has too. With a `name`, only those that have it.
pub const Reader = struct {
    rest: []const u8,
    name: ?[]const u8 = null,

    pub fn next(self: *Reader) ?Listed {
        while (self.rest.len > 0) {
            const line, self.rest = std.mem.cutScalar(u8, self.rest, '\n') orelse
                .{ self.rest, "" };
            if (self.name) |wanted| if (!std.mem.eql(u8, nameOf(line), wanted)) {
                self.rest = "";
                return null;
            };
            const listed = read(line) orelse continue;
            if (isKnown(listed.name)) return listed;
        }
        return null;
    }
};

fn isKnown(name: []const u8) bool {
    return own_function.isBuiltin(name) or planner.WindowFunc.fromName(name) != null;
}

pub fn all() Reader {
    return .{ .rest = text };
}

pub fn named(name: []const u8) Reader {
    return .{ .rest = text[placeOf(name)..], .name = name };
}

/// The function with a number of PostgreSQL.
pub fn numbered(number: u32) ?Listed {
    var buffer: [16]u8 = undefined; // SAFETY: only what `bufPrint` has written is read.
    const start = std.fmt.bufPrint(&buffer, "\n{d} ", .{number}) catch return null;
    // Before the first line stands no other one.
    const place = if (std.mem.startsWith(u8, text, start[1..]))
        0
    else
        (std.mem.find(u8, text, start) orelse return null) + 1;
    var reader: Reader = .{ .rest = text[place..] };
    const listed = reader.next() orelse return null;
    return if (listed.number == number) listed else null;
}

/// The number of the function with the name, the first one if there are several.
pub fn numberOf(name: []const u8) ?u32 {
    var functions = named(name);
    return if (functions.next()) |listed| listed.number else null;
}

/// Where the first line with a name that is not before `name` begins.
fn placeOf(name: []const u8) usize {
    var low: usize = 0;
    var high: usize = text.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        const start = if (std.mem.findScalarLast(u8, text[low..middle], '\n')) |place|
            low + place + 1
        else
            low;
        const end = (std.mem.findScalarPos(u8, text, start, '\n') orelse text.len - 1) + 1;
        if (std.mem.order(u8, nameOf(text[start..end]), name) == .lt) low = end else high = start;
    }
    return low;
}

fn nameOf(line: []const u8) []const u8 {
    var words = std.mem.splitScalar(u8, line, ' ');
    _ = words.next();
    return words.next() orelse "";
}

/// Null if a type is none of Silica.
fn read(line: []const u8) ?Listed {
    var words = std.mem.splitScalar(u8, line, ' ');
    const number = words.next().?;
    const name = words.next().?;
    const flags = words.next().?;
    const result = words.next().?;
    assert(flags.len == 5);
    const listed: Listed = .{
        // SAFETY: a test reads the whole list.
        .number = std.fmt.parseInt(u32, number, 10) catch unreachable,
        .name = name,
        .kind = switch (flags[0]) {
            'a' => .aggregate,
            'w' => .window,
            'p' => .procedure,
            else => .function,
        },
        .volatility = flags[1..2],
        .parallel = flags[2..3],
        .is_strict = flags[3] == 's',
        .is_set = flags[4] == 'r',
        .result = typeNamed(result) orelse return null,
        .written = words.rest(),
    };
    var arguments = listed.arguments();
    while (arguments.next()) |argument| if (argument.type == 0) return null;
    return listed;
}

test "the list of functions" {
    const testing = std.testing;
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, text, "\n"), '\n');
    var before: []const u8 = "";
    var number_before: u32 = 0;
    while (lines.next()) |line| {
        const name = nameOf(line);
        const order = std.mem.order(u8, before, name);
        try testing.expect(order != .gt);
        const listed = read(line) orelse {
            before = name;
            number_before = 0;
            continue;
        };
        if (order == .eq) try testing.expect(listed.number > number_before);
        before = name;
        number_before = listed.number;
        try testing.expect(system_types.find(listed.result) != null);
        const first = named(name).rest;
        try testing.expectEqualStrings(name, nameOf(first));
        try testing.expect(first.ptr == text.ptr or (first.ptr - 1)[0] == '\n');
        if (isKnown(name)) {
            try testing.expectEqualStrings(name, numbered(listed.number).?.name);
        }
    }
}

test "what a line of the list says" {
    const testing = std.testing;
    const lower = numbered(870).?;
    try testing.expectEqualStrings("lower", lower.name);
    try testing.expectEqual(.function, lower.kind);
    try testing.expectEqual(system_types.text, lower.result);
    try testing.expect(lower.takesCount(1) and !lower.takesCount(0) and !lower.takesCount(2));

    var functions = named("make_interval");
    const interval = functions.next().?;
    try testing.expect(functions.next() == null);
    try testing.expect(interval.takesCount(0) and interval.takesCount(7));
    var arguments = interval.arguments();
    const years = arguments.next().?;
    try testing.expectEqualStrings("years", years.name);
    try testing.expectEqualStrings("0", years.default);
    try testing.expectEqual(system_types.int4, years.type);

    functions = named("percentile_disc");
    arguments = functions.next().?.arguments();
    try testing.expect(!arguments.next().?.is_ordered);
    try testing.expect(arguments.next().?.is_ordered);
    try testing.expect(arguments.next() == null);

    functions = named("json_each");
    arguments = functions.next().?.arguments();
    try testing.expectEqual(.in, arguments.next().?.mode);
    try testing.expectEqual(.out, arguments.next().?.mode);

    functions = named("no_such_function");
    try testing.expect(functions.next() == null);
    try testing.expect(numbered(1) == null);
}
