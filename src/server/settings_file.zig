//! The file `silica.conf`: what the settings of the sessions of the server are at their beginning.
//!
//! A line is `name = value` or `name: value`, and # or ; begins a comment. Quotes keep the blanks
//! of a value, and a backslash at the end of a line goes on with the next one.
//!
//! Only the server reads it. A program that uses silica as a library, and the shell, would not
//! expect that a file somewhere else changes what a statement does.

const std = @import("std");
const builtin = @import("builtin");
const silica = @import("silica");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const Environ = std.process.Environ;
const ConfigManager = silica.config_manager.ConfigManager;
const FileLine = silica.config_manager.FileLine;
const Setting = @import("options.zig").Setting;

const log = std.log.scoped(.settings_file);

const bytes_max = 1024 * 1024;
const blanks = " \t\r";

/// Sets what RESET goes back to. The first of the files that is there counts, and a line that
/// cannot be used does not keep the others from it. `environ_map` has the home directory.
pub fn use(
    io: Io,
    gpa: Allocator,
    environ_map: ?*const Environ.Map,
    config: *ConfigManager,
) error{ OutOfMemory, Canceled }!void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const path_of_user = try pathOfUser(arena.allocator(), environ_map);
    const of_system: ?[]const u8 =
        if (builtin.os.tag == .windows) null else "/etc/silica/silica.conf";
    for ([_]?[]const u8{ "silica.conf", path_of_user, of_system }) |candidate| {
        const path = candidate orelse continue;
        const limit: Io.Limit = .limited(bytes_max);
        const text = Io.Dir.cwd().readFileAlloc(io, path, arena.allocator(), limit) catch |err| {
            switch (err) {
                error.OutOfMemory, error.Canceled => |known| return known,
                error.FileNotFound, error.NotDir => {},
                else => log.warn("cannot read {s}: {t}", .{ path, err }),
            }
            continue;
        };
        return useText(arena.allocator(), path, text, config);
    }
}

fn pathOfUser(arena: Allocator, environ_map: ?*const Environ.Map) Allocator.Error!?[]const u8 {
    const map = environ_map orelse return null;
    if (builtin.os.tag == .windows) {
        const home = map.get("USERPROFILE") orelse return null;
        return try std.fmt.allocPrint(arena, "{s}\\AppData\\Roaming\\silica\\silica.conf", .{home});
    }
    const home = map.get("HOME") orelse return null;
    return try std.fmt.allocPrint(arena, "{s}/.config/silica/silica.conf", .{home});
}

fn useText(
    arena: Allocator,
    path: []const u8,
    text: []const u8,
    config: *ConfigManager,
) Allocator.Error!void {
    var lines: Lines = .{ .arena = arena, .rest = Lines.init(text) };
    while (try lines.next()) |line| {
        const number = lines.number;
        const setting = parse(arena, line) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            log.warn("{s}:{d}: this is not 'name = value'", .{ path, number });
            try config.noteLine(.{ .path = path, .number = number, .problem = .syntax });
            continue;
        } orelse continue;
        const name, const value = .{ setting.name, setting.value };
        const problem: ?FileLine.Problem = if (config.setInitial(name, value)) |_|
            null
        else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.UnknownParameter => .unknown, // It may be for a newer version.
            else => refused: {
                log.warn("{s}:{d}: {s} cannot be '{s}'", .{ path, number, name, value });
                break :refused .refused;
            },
        };
        try config.noteLine(.{
            .path = path,
            .number = number,
            .name = name,
            .value = value,
            .problem = problem,
        });
    }
}

const Lines = struct {
    arena: Allocator,
    rest: std.mem.SplitIterator(u8, .scalar),
    /// Of the last line that `next` has given, or of its end if it goes over several.
    number: u32 = 0,

    fn init(text: []const u8) std.mem.SplitIterator(u8, .scalar) {
        return std.mem.splitScalar(u8, text, '\n');
    }

    fn next(self: *Lines) Allocator.Error!?[]const u8 {
        var whole: std.ArrayList(u8) = .empty;
        while (self.rest.next()) |raw| {
            self.number += 1;
            const line = std.mem.trim(u8, raw, blanks);
            const start = std.mem.cutSuffix(u8, line, "\\") orelse {
                try whole.appendSlice(self.arena, line);
                return whole.items;
            };
            try whole.appendSlice(self.arena, start);
        }
        return if (whole.items.len == 0) null else whole.items;
    }
};

/// Null if the line has no setting.
fn parse(arena: Allocator, line: []const u8) error{ OutOfMemory, InvalidSyntax }!?Setting {
    const end = findOutsideQuotes(line, "#;") orelse line.len;
    const text = std.mem.trim(u8, line[0..end], blanks);
    if (text.len == 0) return null;
    const separator = std.mem.findAny(u8, text, "=:") orelse return error.InvalidSyntax;
    const name = std.mem.trimEnd(u8, text[0..separator], blanks);
    const value = std.mem.trimStart(u8, text[separator + 1 ..], blanks);
    if (name.len == 0 or value.len == 0) return error.InvalidSyntax;
    if (findOutsideQuotes(value, text[separator..][0..1]) != null) return error.InvalidSyntax;
    return .{ .name = name, .value = try withoutQuotes(arena, value) };
}

fn findOutsideQuotes(text: []const u8, wanted: []const u8) ?usize {
    var quote: ?u8 = null;
    for (text, 0..) |byte, i| {
        if (quote) |open| {
            if (byte == open and text[i - 1] != '\\') quote = null;
        } else if (isQuote(byte)) {
            quote = byte;
        } else if (std.mem.findScalar(u8, wanted, byte) != null) return i;
    }
    return null;
}

fn isQuote(byte: u8) bool {
    return byte == '"' or byte == '\'';
}

/// A backslash before a quote takes it as it is.
fn withoutQuotes(arena: Allocator, value: []const u8) Allocator.Error![]const u8 {
    const last = value[value.len - 1];
    const is_quoted = value.len > 1 and isQuote(last) and value[0] == last;
    const inner = if (is_quoted) value[1 .. value.len - 1] else value;
    var result: std.ArrayList(u8) = try .initCapacity(arena, inner.len);
    for (inner, 0..) |byte, i| {
        if (byte == '\\' and i + 1 < inner.len and isQuote(inner[i + 1])) continue;
        result.appendAssumeCapacity(byte);
    }
    return result.items;
}

const testing = std.testing;

fn expectSetting(line: []const u8, name: []const u8, value: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const setting = (try parse(arena.allocator(), line)).?;
    try testing.expectEqualStrings(name, setting.name);
    try testing.expectEqualStrings(value, setting.value);
}

test "a line of silica.conf" {
    try expectSetting("work_mem = 8MB", "work_mem", "8MB");
    try expectSetting("  work_mem=8MB\t", "work_mem", "8MB");
    try expectSetting("work_mem:   8MB", "work_mem", "8MB");
    try expectSetting("search_path = public, admin", "search_path", "public, admin");
    try expectSetting("search_path = 'public, admin'", "search_path", "public, admin");
    try expectSetting("application_name = \"  a  \"", "application_name", "  a  ");
    try expectSetting("application_name = \"\"", "application_name", "");
    try expectSetting("application_name = \"a \\\"b\\\" c\"", "application_name", "a \"b\" c");
    try expectSetting("application_name = 'it\\'s'", "application_name", "it's");
    try expectSetting("application_name = \"a = b # c\" # d = e", "application_name", "a = b # c");
    try expectSetting("DateStyle = ISO ; the default", "DateStyle", "ISO");
    try expectSetting("application_name = a:b", "application_name", "a:b");
    try expectSetting("application_name = '", "application_name", "'");
}

test "lines of silica.conf without a setting, and those that are none" {
    for ([_][]const u8{ "", "  ", "# work_mem = 8MB", " ; work_mem = 8MB" }) |line| {
        try testing.expectEqual(null, try parse(testing.failing_allocator, line));
    }
    for ([_][]const u8{ "a b", "a = b = c", " = b", "a = # b", "a =" }) |line| {
        try testing.expectError(error.InvalidSyntax, parse(testing.failing_allocator, line));
    }
}

test "the lines of silica.conf, and what goes over several" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const text = "work_mem = 8MB\r\n\nsearch_path = public, \\\n  app, \\\r\n\tother\nlast = 1\\";
    var lines: Lines = .{ .arena = arena.allocator(), .rest = Lines.init(text) };
    const wanted = [_]struct { u32, []const u8 }{
        .{ 1, "work_mem = 8MB" },
        .{ 2, "" },
        .{ 5, "search_path = public, app, other" },
        .{ 6, "last = 1" },
    };
    for (&wanted) |line| {
        try testing.expectEqualStrings(line[1], (try lines.next()).?);
        try testing.expectEqual(line[0], lines.number);
    }
    try testing.expectEqual(null, try lines.next());
}

test "what the settings are with a silica.conf of the user" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, ".config/silica");
    try tmp.dir.writeFile(io, .{
        .sub_path = ".config/silica/silica.conf",
        .data = "work_mem = 9MB\nof_a_newer_version = 1\nwork_mem = 8MB\n" ++
            "lock_timeout = 2s\n\nwhat is this\nport = many\nwork_mem = much\n",
    });
    const home = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(home);
    var environ_map: Environ.Map = .init(testing.allocator);
    defer environ_map.deinit();
    try environ_map.put("HOME", home);

    var database: silica.engine.Database = try .open(io, testing.allocator, ":memory:", .{});
    defer database.close();
    const config = &database.config;
    try testing.expectEqualStrings("5s", config.get("lock_timeout").?);
    try use(io, testing.allocator, &environ_map, config);
    try testing.expectEqualStrings("8MB", config.get("work_mem").?);
    try testing.expectEqualStrings("2s", config.get("lock_timeout").?);
    try expectRows(
        &database,
        "SELECT right(sourcefile, 12) || ':' || sourceline, seqno, name, setting, applied, " ++
            "error FROM pg_file_settings",
        "/silica.conf:1 1 work_mem 9MB false NULL;" ++
            "/silica.conf:2 2 of_a_newer_version 1 false unrecognized configuration parameter;" ++
            "/silica.conf:3 3 work_mem 8MB true NULL;" ++
            "/silica.conf:4 4 lock_timeout 2s true NULL;" ++
            "/silica.conf:6 5 NULL NULL false syntax error;" ++
            "/silica.conf:7 6 port many false unrecognized configuration parameter;" ++
            "/silica.conf:8 7 work_mem much false setting could not be applied;",
    );
    const shown = "SELECT setting, source, sourceline FROM pg_settings " ++
        "WHERE name IN ('work_mem', 'statement_timeout') ORDER BY name";
    try expectRows(&database, shown, "0 default NULL;8192 configuration file 3;");
    for ([_][]const u8{ "CREATE ROLE reader", "SET ROLE reader" }) |sql| {
        var result = try database.exec(sql);
        result.close(testing.allocator);
    }
    try expectRows(&database, shown, "0 default NULL;8192 configuration file NULL;");
    try testing.expectError(
        error.PermissionDenied,
        database.exec("SELECT count(*) FROM pg_file_settings"),
    );
    var back = try database.exec("RESET ROLE");
    back.close(testing.allocator);
    try config.set("work_mem", "16MB");
    try expectRows(&database, shown, "0 default NULL;16384 session NULL;");
    try config.reset("work_mem");
    try testing.expectEqualStrings("8MB", config.get("work_mem").?);
}

/// `expected` has the values of each row, with a blank between them.
fn expectRows(database: *silica.engine.Database, sql: []const u8, expected: []const u8) !void {
    var result = try database.exec(sql);
    defer result.close(testing.allocator);
    var found: std.Io.Writer.Allocating = .init(testing.allocator);
    defer found.deinit();
    while (try result.rows.?.next()) |next_row| {
        var row = next_row;
        defer row.deinit();
        for (row.values, 0..) |value, i| {
            if (i > 0) try found.writer.writeByte(' ');
            switch (value) {
                .text => |text| try found.writer.writeAll(text),
                .integer => |number| try found.writer.print("{d}", .{number}),
                .boolean => |truth| try found.writer.print("{}", .{truth}),
                else => try found.writer.writeAll("NULL"),
            }
        }
        try found.writer.writeByte(';');
    }
    try testing.expectEqualStrings(expected, found.written());
}
