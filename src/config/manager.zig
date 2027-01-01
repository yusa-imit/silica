//! The settings of a session: what SET changes, and SHOW and RESET look at.
//!
//! A value is kept as SHOW prints it, as in PostgreSQL: `SET lock_timeout = 5000` makes it `5s`.
//! SET in a transaction is taken back with it, and SET LOCAL ends with the transaction in any case.
//! `parameters.zig` has the list of the settings. An application can have others, with a dot in
//! their names, such as `app.user_id`. SET makes them, and row security often reads them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Path = @import("../sql/schema.zig").Path;
const text_style = @import("../sql/text_style.zig");
const DateStyle = text_style.DateStyle;
const time_zone = @import("../sql/time_zone.zig");

pub const Range = struct { min: i64 = std.math.minInt(i64), max: i64 = std.math.maxInt(i64) };

/// Which values a setting takes.
pub const Kind = union(enum) {
    text,
    /// `on` or `off`. Also true, false, yes, no, 1 and 0.
    boolean,
    integer: Range,
    real: struct { min: f64, max: f64 },
    /// An amount of memory. A number without a unit counts kilobytes, see also `is_in_blocks`.
    kilobytes: Range,
    /// A length of time. A number without a unit counts milliseconds.
    milliseconds: Range,
    /// One of these words. The first one of a group is what the others stand for.
    choice: []const []const []const u8,
    /// The name of a time zone, or a number of hours to the east.
    time_zone,
    /// A list of names, with quotes as in a statement.
    names,
    /// A form of dates, such as ISO, and an order of day and month. SET can name only one of them.
    date_style,
};

pub const Definition = struct {
    /// As SHOW prints it. SET takes it in any case.
    name: []const u8,
    kind: Kind,
    default: []const u8,
    description: []const u8,
    /// SHOW prints it, but nobody can change it.
    is_fixed: bool = false,
    /// It says who the session is, so no file and no option of a client can set it.
    is_user: bool = false,
    /// The server tells its clients about each change.
    is_reported: bool = false,
    /// `pg_settings` shows it in blocks of 8 kB, as in PostgreSQL. Programs multiply it by 8192.
    is_in_blocks: bool = false,
};

pub const ConfigError = error{
    UnknownParameter,
    /// A name with a dot whose parts are no names.
    InvalidParameterName,
    /// The setting has no such value, or silica does not support it.
    InvalidParameterValue,
    /// The setting cannot be changed.
    FixedParameter,
    OutOfMemory,
};

pub const Setting = struct {
    definition: *const Definition,
    /// What RESET goes back to.
    initial: []const u8,
    session: []const u8,
    /// The value of SET LOCAL, up to the end of the transaction.
    local: ?[]const u8 = null,
    /// Another one after each SET for the whole session.
    version: u64 = 0,
    /// What clients know, if the setting is one that they hear about.
    reported: ?[]const u8,
    /// Whether an application has made it. Then the definition belongs to the setting.
    is_custom: bool = false,

    pub fn value(self: *const Setting) []const u8 {
        return self.local orelse self.session;
    }
};

/// A line of `silica.conf`.
pub const FileLine = struct {
    path: []const u8,
    number: u32,
    /// Empty if the line makes no sense, as the value is then.
    name: []const u8 = "",
    value: []const u8 = "",
    problem: ?Problem = null,

    pub const Problem = enum {
        syntax,
        unknown,
        refused,

        pub fn text(problem: Problem) []const u8 {
            return switch (problem) {
                .syntax => "syntax error",
                .unknown => "unrecognized configuration parameter",
                .refused => "setting could not be applied",
            };
        }
    };
};

pub const ConfigManager = struct {
    allocator: Allocator,
    settings: std.ArrayList(Setting) = .empty,
    /// Whether the changes from now on belong to a transaction.
    in_transaction: bool = false,
    /// Counts the changes, so that somebody who has read the settings knows when to do it again.
    revision: u64 = 0,
    /// As `revision`, without the changes of search_path. A function that has a path of its own
    /// changes it twice with each call.
    other_revision: u64 = 0,
    /// Up to where clients have heard about the changes.
    reported_revision: u64 = 0,
    /// What the transaction has changed, or the statement if there is none. The newest one is last.
    changes: std.ArrayList(Change) = .empty,
    /// The settings of the functions that run. The newest one is last.
    holds: std.ArrayList(Hold) = .empty,
    /// How many there have been.
    hold_count: u64 = 0,
    /// The settings in the file of the server, for `pg_file_settings`. They have own copies.
    file_lines: std.ArrayList(FileLine) = .empty,

    /// What a setting was before a change.
    const Change = struct {
        index: usize,
        session: []const u8,
        local: ?[]const u8,
        version: u64,
        /// The number of the `Hold` that has made it, or 0.
        hold: u64 = 0,
    };

    /// A setting that a function has while it runs.
    const Hold = struct { number: u64, version: u64 };

    pub fn init(allocator: Allocator) ConfigManager {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ConfigManager) void {
        self.forgetChanges();
        self.changes.deinit(self.allocator);
        self.holds.deinit(self.allocator);
        for (self.settings.items) |setting| {
            self.allocator.free(setting.initial);
            self.allocator.free(setting.session);
            if (setting.local) |local| self.allocator.free(local);
            if (setting.reported) |reported| self.allocator.free(reported);
            if (setting.is_custom) self.freeDefinition(setting.definition);
        }
        self.settings.deinit(self.allocator);
        for (self.file_lines.items) |*line| self.freeLine(line);
        self.file_lines.deinit(self.allocator);
    }

    /// Takes note of a line of a file whose setting `setInitial` has taken, or not.
    pub fn noteLine(self: *ConfigManager, line: FileLine) Allocator.Error!void {
        try self.file_lines.ensureUnusedCapacity(self.allocator, 1);
        const gpa = self.allocator;
        const path = try gpa.dupe(u8, line.path);
        errdefer gpa.free(path);
        const name = try gpa.dupe(u8, line.name);
        errdefer gpa.free(name);
        const value = try gpa.dupe(u8, line.value);
        self.file_lines.appendAssumeCapacity(.{
            .path = path,
            .number = line.number,
            .name = name,
            .value = value,
            .problem = line.problem,
        });
    }

    fn freeLine(self: *ConfigManager, line: *const FileLine) void {
        for ([_][]const u8{ line.path, line.name, line.value }) |text| self.allocator.free(text);
    }

    /// The line that a setting has its first value from, or null if it is not from a file.
    pub fn lineOf(self: *const ConfigManager, name: []const u8) ?*const FileLine {
        var place = self.file_lines.items.len;
        while (place > 0) {
            place -= 1;
            const line = &self.file_lines.items[place];
            if (line.problem == null and std.ascii.eqlIgnoreCase(line.name, name)) return line;
        }
        return null;
    }

    /// Adds a setting. `definition` has to outlive the manager.
    pub fn register(self: *ConfigManager, definition: *const Definition) ConfigError!void {
        assert(self.indexOf(definition.name) == null);
        try self.settings.ensureUnusedCapacity(self.allocator, 1);
        const initial = try canonical(self.allocator, definition, definition.default, "");
        errdefer self.allocator.free(initial);
        const session = try self.allocator.dupe(u8, initial);
        errdefer self.allocator.free(session);
        const reported: ?[]const u8 = if (definition.is_reported)
            try self.allocator.dupe(u8, initial)
        else
            null;
        self.settings.appendAssumeCapacity(.{
            .definition = definition,
            .initial = initial,
            .session = session,
            .reported = reported,
        });
    }

    fn indexOf(self: *const ConfigManager, name: []const u8) ?usize {
        for (self.settings.items, 0..) |setting, i| {
            if (std.ascii.eqlIgnoreCase(setting.definition.name, name)) return i;
        }
        return null;
    }

    /// The place of a setting that SET names. One with a dot in its name does not have to be there.
    fn indexFor(self: *ConfigManager, name: []const u8) ConfigError!usize {
        if (self.indexOf(name)) |index| return index;
        if (std.mem.findScalar(u8, name, '.') == null) return error.UnknownParameter;
        if (!isCustomName(name)) return error.InvalidParameterName;
        const definition = try self.allocator.create(Definition);
        definition.* = .{ .name = "", .kind = .text, .default = "", .description = "" };
        errdefer self.freeDefinition(definition);
        definition.name = try self.allocator.dupe(u8, name);
        try self.register(definition);
        const index = self.settings.items.len - 1;
        self.settings.items[index].is_custom = true;
        return index;
    }

    fn freeDefinition(self: *ConfigManager, definition: *const Definition) void {
        self.allocator.free(definition.name);
        self.allocator.destroy(definition);
    }

    /// Whether it has two parts or more, each of them a name that needs no quotes.
    fn isCustomName(name: []const u8) bool {
        var parts = std.mem.splitScalar(u8, name, '.');
        while (parts.next()) |part| {
            if (part.len == 0 or std.ascii.isDigit(part[0]) or part[0] == '$') return false;
            for (part) |byte| {
                const is_part = std.ascii.isAlphanumeric(byte) or byte == '_' or byte == '$' or
                    !std.ascii.isAscii(byte);
                if (!is_part) return false;
            }
        }
        return true;
    }

    pub fn find(self: *const ConfigManager, name: []const u8) ?*const Setting {
        return &self.settings.items[self.indexOf(name) orelse return null];
    }

    /// The value as SHOW prints it. Valid until the next change.
    pub fn get(self: *const ConfigManager, name: []const u8) ?[]const u8 {
        return (self.find(name) orelse return null).value();
    }

    /// Whether a setting that is `on` or `off` is on.
    pub fn isOn(self: *const ConfigManager, name: []const u8) bool {
        const setting = self.find(name).?;
        assert(setting.definition.kind == .boolean);
        return std.mem.eql(u8, setting.value(), "on");
    }

    pub fn milliseconds(self: *const ConfigManager, name: []const u8) i64 {
        const setting = self.find(name).?;
        assert(setting.definition.kind == .milliseconds);
        // SAFETY: `canonical` has written the value with one of the units.
        return parseAmount(setting.value(), &time_units, time_units[4]) catch unreachable;
    }

    pub fn real(self: *const ConfigManager, name: []const u8) f64 {
        const setting = self.find(name).?;
        assert(setting.definition.kind == .real);
        // SAFETY: `canonical` has written the value.
        return std.fmt.parseFloat(f64, setting.value()) catch unreachable;
    }

    pub fn integer(self: *const ConfigManager, name: []const u8) i64 {
        const setting = self.find(name).?;
        assert(setting.definition.kind == .integer);
        // SAFETY: `canonical` has written the value.
        return std.fmt.parseInt(i64, setting.value(), 10) catch unreachable;
    }

    pub fn kilobytes(self: *const ConfigManager, name: []const u8) i64 {
        const setting = self.find(name).?;
        assert(setting.definition.kind == .kilobytes);
        // SAFETY: `canonical` has written the value.
        return parseAmount(setting.value(), &memory_units, memory_units[3]) catch unreachable;
    }

    /// How the session writes dates, intervals and bytes.
    pub fn textStyle(self: *const ConfigManager) text_style.Style {
        // SAFETY: `canonical` has written the values.
        const date = DateStyle.parse(self.get("DateStyle").?, .{}) orelse unreachable;
        const interval = self.get("IntervalStyle").?;
        const bytes = self.get("bytea_output").?;
        return .{
            .date = date.form,
            .order = date.order,
            .interval = std.meta.stringToEnum(text_style.IntervalForm, interval) orelse unreachable,
            .bytes = std.meta.stringToEnum(text_style.BytesForm, bytes) orelse unreachable,
        };
    }

    /// Sets what RESET goes back to, and the value itself. Not for use in a transaction.
    pub fn setInitial(self: *ConfigManager, name: []const u8, text: []const u8) ConfigError!void {
        const index = try self.indexFor(name);
        const definition = self.settings.items[index].definition;
        if (definition.is_fixed or definition.is_user) return error.FixedParameter;
        try self.start(index, text);
    }

    /// The name of the setting if SET would take the value.
    pub fn check(
        self: *const ConfigManager,
        name: []const u8,
        text: []const u8,
    ) ConfigError![]const u8 {
        const index = self.indexOf(name) orelse {
            if (std.mem.findScalar(u8, name, '.') == null) return error.UnknownParameter;
            return if (isCustomName(name)) name else error.InvalidParameterName;
        };
        const setting = &self.settings.items[index];
        const definition = setting.definition;
        if (definition.is_fixed) return error.FixedParameter;
        self.allocator.free(try canonical(self.allocator, definition, text, setting.value()));
        return definition.name;
    }

    /// `setInitial` for the user of the session, after somebody has looked whether it may be this
    /// one.
    pub fn setUser(self: *ConfigManager, name: []const u8) ConfigError!void {
        const index = self.indexOf("session_authorization").?;
        assert(self.settings.items[index].definition.is_user);
        try self.start(index, name);
    }

    /// As `setUser`, for the role that the session begins with.
    pub fn setRole(self: *ConfigManager, name: []const u8) ConfigError!void {
        try self.start(self.indexOf("role").?, name);
    }

    fn start(self: *ConfigManager, index: usize, text: []const u8) ConfigError!void {
        assert(!self.in_transaction);
        const setting = &self.settings.items[index];
        const initial = try canonical(self.allocator, setting.definition, text, setting.initial);
        errdefer self.allocator.free(initial);
        const session = try self.allocator.dupe(u8, initial);
        // No statement takes it back, so it is no change of one.
        self.free(self.swap(index, self.ofSession(index, session)));
        self.allocator.free(setting.initial);
        setting.initial = initial;
    }

    /// For a setting that says how the server is, so that only the program changes it.
    pub fn setFixed(self: *ConfigManager, name: []const u8, text: []const u8) ConfigError!void {
        const index = self.indexOf(name) orelse return error.UnknownParameter;
        const setting = &self.settings.items[index];
        assert(setting.definition.is_fixed);
        const session = try canonical(self.allocator, setting.definition, text, setting.value());
        // No transaction takes it back.
        self.free(self.swap(index, self.ofSession(index, session)));
    }

    /// SET SESSION
    pub fn set(self: *ConfigManager, name: []const u8, text: []const u8) ConfigError!void {
        const index = try self.indexFor(name);
        const setting = &self.settings.items[index];
        if (setting.definition.is_fixed) return error.FixedParameter;
        const session = try canonical(self.allocator, setting.definition, text, setting.value());
        errdefer self.allocator.free(session);
        try self.change(index, self.ofSession(index, session));
    }

    /// SET LOCAL. Outside of a transaction, it ends with the statement, as in PostgreSQL.
    pub fn setLocal(self: *ConfigManager, name: []const u8, text: []const u8) ConfigError!void {
        const index = try self.indexFor(name);
        const setting = &self.settings.items[index];
        if (setting.definition.is_fixed) return error.FixedParameter;
        const local = try canonical(self.allocator, setting.definition, text, setting.value());
        return self.takeLocal(index, local);
    }

    /// Takes the memory of `local`, also if it fails.
    fn takeLocal(self: *ConfigManager, index: usize, local: []const u8) error{OutOfMemory}!void {
        errdefer self.allocator.free(local);
        const setting = &self.settings.items[index];
        const session = try self.allocator.dupe(u8, setting.session);
        errdefer self.allocator.free(session);
        const version = setting.version;
        try self.change(index, .{
            .index = index,
            .session = session,
            .local = local,
            .version = version,
        });
    }

    /// Gives a setting the value that a function has for it, up to `release`.
    pub fn hold(self: *ConfigManager, name: []const u8, text: []const u8) ConfigError!void {
        try self.holds.ensureUnusedCapacity(self.allocator, 1);
        const index = try self.indexFor(name);
        if (self.settings.items[index].definition.kind == .names) {
            // CREATE FUNCTION has read the list, and most functions with a setting have this one.
            try self.takeLocal(index, try self.allocator.dupe(u8, text));
        } else try self.setLocal(name, text);
        self.hold_count += 1;
        const own = &self.changes.items[self.changes.items.len - 1];
        own.hold = self.hold_count;
        self.holds.appendAssumeCapacity(.{ .number = own.hold, .version = own.version });
    }

    /// Ends the newest `hold`. The setting is what it was before, whatever SET LOCAL has made of it
    /// since then. As in PostgreSQL, a SET for the whole session stays, and so does what comes
    /// after it.
    pub fn release(self: *ConfigManager) void {
        const own = self.holds.pop().?;
        var place = self.changes.items.len;
        while (place > 0) : (place -= 1) {
            if (self.changes.items[place - 1].hold == own.number) break;
        } else return; // The transaction has ended, or has gone back to before the function.
        const old = self.changes.items[place - 1];
        if (self.settings.items[old.index].version != own.version) return;
        // Nothing is left to take back, so that a function does not add to the list with each call.
        self.free(self.swap(old.index, old));
        var kept = place - 1;
        for (self.changes.items[place..]) |later| {
            if (later.index == old.index) {
                self.free(later);
            } else {
                self.changes.items[kept] = later;
                kept += 1;
            }
        }
        self.changes.shrinkRetainingCapacity(kept);
    }

    /// A value that SET gives to the whole session.
    fn ofSession(self: *const ConfigManager, index: usize, session: []const u8) Change {
        return .{
            .index = index,
            .session = session,
            .local = null,
            .version = self.revision + 1,
        };
    }

    /// Ends a statement. One that is no part of a transaction is one of its own.
    pub fn endStatement(self: *ConfigManager, has_failed: bool) void {
        if (self.in_transaction or self.changes.items.len == 0) return;
        if (has_failed) self.rollback() else self.commit();
    }

    /// Takes the values of `new`.
    fn change(self: *ConfigManager, index: usize, new: Change) error{OutOfMemory}!void {
        try self.changes.ensureUnusedCapacity(self.allocator, 1);
        self.changes.appendAssumeCapacity(self.swap(index, new));
    }

    fn swap(self: *ConfigManager, index: usize, new: Change) Change {
        const setting = &self.settings.items[index];
        const old: Change = .{
            .index = index,
            .session = setting.session,
            .local = setting.local,
            .version = setting.version,
        };
        setting.session = new.session;
        setting.local = new.local;
        setting.version = new.version;
        self.countChange(setting);
        return old;
    }

    fn countChange(self: *ConfigManager, setting: *const Setting) void {
        self.revision += 1;
        if (setting.definition.kind != .names) self.other_revision += 1;
    }

    fn free(self: *ConfigManager, old: Change) void {
        self.allocator.free(old.session);
        if (old.local) |local| self.allocator.free(local);
    }

    /// RESET name
    pub fn reset(self: *ConfigManager, name: []const u8) ConfigError!void {
        const index = try self.indexFor(name);
        if (self.settings.items[index].definition.is_fixed) return error.FixedParameter;
        const session = try self.allocator.dupe(u8, self.settings.items[index].initial);
        errdefer self.allocator.free(session);
        try self.change(index, self.ofSession(index, session));
    }

    /// As in PostgreSQL, the user of the session stays.
    pub fn resetAll(self: *ConfigManager) ConfigError!void {
        for (self.settings.items) |setting| {
            const definition = setting.definition;
            if (!definition.is_fixed and !definition.is_user) try self.reset(definition.name);
        }
    }

    /// The changes from now on belong to a transaction.
    pub fn begin(self: *ConfigManager) void {
        assert(!self.in_transaction);
        self.endStatement(false);
        self.in_transaction = true;
    }

    /// Ends the transaction. SET stays and SET LOCAL goes.
    pub fn commit(self: *ConfigManager) void {
        self.in_transaction = false;
        self.forgetChanges();
        self.dropLocals();
    }

    fn dropLocals(self: *ConfigManager) void {
        for (self.settings.items) |*setting| {
            self.allocator.free(setting.local orelse continue);
            setting.local = null;
            self.countChange(setting);
        }
    }

    fn forgetChanges(self: *ConfigManager) void {
        for (self.changes.items) |old| self.free(old);
        self.changes.clearRetainingCapacity();
    }

    /// Ends the transaction and takes all of its changes back.
    pub fn rollback(self: *ConfigManager) void {
        self.rollbackTo(0);
        self.in_transaction = false;
    }

    /// The place of a savepoint for `rollbackTo`.
    pub fn mark(self: *const ConfigManager) usize {
        return self.changes.items.len;
    }

    /// Takes back the changes since a savepoint.
    pub fn rollbackTo(self: *ConfigManager, place: usize) void {
        while (self.changes.items.len > place) {
            const old = self.changes.pop().?;
            self.free(self.swap(old.index, old));
        }
    }

    /// The next setting that is not what clients know, or null.
    pub fn takeReport(self: *ConfigManager) error{OutOfMemory}!?*const Setting {
        if (self.reported_revision == self.revision) return null;
        for (self.settings.items) |*setting| {
            const reported = setting.reported orelse continue;
            if (std.mem.eql(u8, reported, setting.value())) continue;
            setting.reported = try self.allocator.dupe(u8, setting.value());
            self.allocator.free(reported);
            return setting;
        }
        self.reported_revision = self.revision;
        return null;
    }
};

// ── Values ───────────────────────────

const Unit = struct { name: []const u8, size: i64 };

/// From the biggest one down, as SHOW looks for one that fits.
const time_units = [_]Unit{
    .{ .name = "d", .size = 24 * 60 * 60 * 1000 },
    .{ .name = "h", .size = 60 * 60 * 1000 },
    .{ .name = "min", .size = 60 * 1000 },
    .{ .name = "s", .size = 1000 },
    .{ .name = "ms", .size = 1 },
};

const memory_units = [_]Unit{
    .{ .name = "TB", .size = 1024 * 1024 * 1024 },
    .{ .name = "GB", .size = 1024 * 1024 },
    .{ .name = "MB", .size = 1024 },
    .{ .name = "kB", .size = 1 },
};

/// What a number without a unit counts for `is_in_blocks`.
const block: Unit = .{ .name = "8kB", .size = 8 };

/// A value as SHOW prints it. Caller owns the result.
pub fn canonical(
    gpa: Allocator,
    definition: *const Definition,
    text: []const u8,
    /// The value up to now, for what the text does not say. Empty if there is none.
    before: []const u8,
) ConfigError![]u8 {
    return switch (definition.kind) {
        .text => gpa.dupe(u8, text),
        .names => {
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            const path = try Path.parse(arena.allocator(), text, "");
            return if (path == null) error.InvalidParameterValue else gpa.dupe(u8, text);
        },
        .boolean => gpa.dupe(u8, if (try parseBoolean(text)) "on" else "off"),
        .integer => |range| {
            const trimmed = std.mem.trim(u8, text, " ");
            const number = std.fmt.parseInt(i64, trimmed, 10) catch
                return error.InvalidParameterValue;
            if (number < range.min or number > range.max) return error.InvalidParameterValue;
            return std.fmt.allocPrint(gpa, "{d}", .{number});
        },
        .real => |range| {
            const number = std.fmt.parseFloat(f64, std.mem.trim(u8, text, " ")) catch
                return error.InvalidParameterValue;
            if (!(number >= range.min and number <= range.max)) return error.InvalidParameterValue;
            return std.fmt.allocPrint(gpa, "{d}", .{number});
        },
        .kilobytes => |range| {
            const last: Unit = if (definition.is_in_blocks) block else memory_units[3];
            return formatAmount(gpa, text, &memory_units, last, range);
        },
        .milliseconds => |range| {
            return formatAmount(gpa, text, &time_units, time_units[time_units.len - 1], range);
        },
        .choice => |groups| for (groups) |group| {
            const is_named = for (group) |word| {
                if (std.ascii.eqlIgnoreCase(word, text)) break true;
            } else false;
            if (is_named) break gpa.dupe(u8, group[0]);
        } else error.InvalidParameterValue,
        .time_zone => try time_zone.canonicalName(gpa, text) orelse error.InvalidParameterValue,
        .date_style => {
            const kept = DateStyle.parse(before, .{}) orelse DateStyle{};
            const style = DateStyle.parse(text, kept) orelse return error.InvalidParameterValue;
            return gpa.dupe(u8, style.name());
        },
    };
}

/// What `withoutUnit` counts, or null if the setting is no amount.
pub fn unitOf(definition: *const Definition) ?[]const u8 {
    if (definition.is_in_blocks) return "8kB";
    const units = unitsOf(definition) orelse return null;
    return units[units.len - 1].name;
}

fn unitsOf(definition: *const Definition) ?[]const Unit {
    return switch (definition.kind) {
        .kilobytes => &memory_units,
        .milliseconds => &time_units,
        else => null,
    };
}

/// An amount that `canonical` has made, as a number of `unitOf`. Anything else is as it was.
pub fn withoutUnit(arena: Allocator, definition: *const Definition, text: []const u8) ![]const u8 {
    const units = unitsOf(definition) orelse return arena.dupe(u8, text);
    const amount = try parseAmount(text, units, units[units.len - 1]);
    const number = if (definition.is_in_blocks) @divFloor(amount, 8) else amount;
    return std.fmt.allocPrint(arena, "{d}", .{number});
}

fn parseBoolean(text: []const u8) ConfigError!bool {
    for ([_][]const u8{ "on", "true", "yes", "1", "t", "y" }) |word| {
        if (std.ascii.eqlIgnoreCase(word, text)) return true;
    }
    for ([_][]const u8{ "off", "false", "no", "0", "f", "n" }) |word| {
        if (std.ascii.eqlIgnoreCase(word, text)) return false;
    }
    return error.InvalidParameterValue;
}

/// Milliseconds, for a time like `1s` or `7d`. A number without a unit is one of milliseconds.
pub fn parseMilliseconds(text: []const u8) ConfigError!i64 {
    return parseAmount(text, &time_units, time_units[time_units.len - 1]);
}

/// Reads a number with one of the units, or without for `alone`.
fn parseAmount(text: []const u8, units: []const Unit, alone: Unit) ConfigError!i64 {
    const trimmed = std.mem.trim(u8, text, " ");
    const digits = std.mem.findNone(u8, trimmed, "0123456789.-") orelse trimmed.len;
    const number = std.fmt.parseFloat(f64, trimmed[0..digits]) catch
        return error.InvalidParameterValue;
    const name = std.mem.trimStart(u8, trimmed[digits..], " ");
    const size = for (units) |unit| {
        if (std.ascii.eqlIgnoreCase(unit.name, name)) break unit.size;
    } else if (name.len == 0) alone.size else return error.InvalidParameterValue;
    const amount = @round(number * @as(f64, @floatFromInt(size)));
    if (!(@abs(amount) < 1 << 53)) return error.InvalidParameterValue;
    return @trunc(amount);
}

fn formatAmount(
    gpa: Allocator,
    text: []const u8,
    units: []const Unit,
    alone: Unit,
    range: Range,
) ConfigError![]u8 {
    const amount = try parseAmount(text, units, alone);
    if (amount < range.min or amount > range.max) return error.InvalidParameterValue;
    if (amount == 0) return gpa.dupe(u8, "0");
    for (units) |unit| {
        if (@rem(amount, unit.size) != 0) continue;
        return std.fmt.allocPrint(gpa, "{d}{s}", .{ @divExact(amount, unit.size), unit.name });
    }
    unreachable; // The last unit fits every number.
}

// ── Tests ────────────────────────────

const testing = std.testing;

const samples = [_]Definition{
    sample("title", .text, "", .{ .is_reported = true }),
    sample("TimeZone", .time_zone, "UTC", .{}),
    sample("force", .boolean, "off", .{}),
    sample("digits", .{ .integer = .{ .min = -15, .max = 3 } }, "1", .{}),
    sample("part", .{ .real = .{ .min = 0, .max = 1 } }, "0.5", .{}),
    sample("wait", .{ .milliseconds = .{ .min = 0 } }, "5000", .{}),
    sample("memory", .{ .kilobytes = .{ .min = 64 } }, "4MB", .{}),
    sample("version", .text, "1", .{ .is_fixed = true }),
};

fn sample(
    name: []const u8,
    kind: Kind,
    default: []const u8,
    flags: struct { is_fixed: bool = false, is_reported: bool = false },
) Definition {
    return .{
        .name = name,
        .kind = kind,
        .default = default,
        .description = "",
        .is_fixed = flags.is_fixed,
        .is_reported = flags.is_reported,
    };
}

fn sampleSettings() !ConfigManager {
    var config: ConfigManager = .init(testing.allocator);
    errdefer config.deinit();
    for (&samples) |*definition| try config.register(definition);
    return config;
}

test "SHOW prints a value the same way however it was written" {
    var config = try sampleSettings();
    defer config.deinit();
    const Case = struct { []const u8, []const u8, []const u8 };
    for ([_]Case{
        .{ "title", "Any  text", "Any  text" },
        .{ "timezone", "zulu", "Zulu" },
        .{ "timezone", "asia/seoul", "Asia/Seoul" },
        .{ "timezone", "9", "<+09>-09" },
        .{ "timezone", "-3.5", "<-03:30>+03:30" },
        .{ "timezone", "0", "<+00>-00" },
        .{ "timezone", "foo-9", "FOO-9" },
        .{ "timezone", "<+03>-3", "<+03>-3" },
        .{ "FORCE", "TRUE", "on" },
        .{ "force", "0", "off" },
        .{ "digits", " -3 ", "-3" },
        .{ "part", "1", "1" },
        .{ "part", "1e-1", "0.1" },
        .{ "part", " .250 ", "0.25" },
        .{ "wait", "0", "0" },
        .{ "wait", "1500", "1500ms" },
        .{ "wait", "1.5s", "1500ms" },
        .{ "wait", "120 s", "2min" },
        .{ "wait", "7d", "7d" },
        .{ "memory", "65536", "64MB" },
        .{ "memory", "8192kB", "8MB" },
        .{ "memory", "1GB", "1GB" },
    }) |case| {
        errdefer std.log.err("{s} = {s}", .{ case[0], case[1] });
        try config.set(case[0], case[1]);
        try testing.expectEqualStrings(case[2], config.get(case[0]).?);
    }
    try testing.expectEqual(7 * 24 * 60 * 60 * 1000, config.milliseconds("wait"));
    try testing.expectEqual(1024 * 1024, config.kilobytes("memory"));
    try testing.expect(!config.isOn("force"));
    try testing.expectEqual(0.25, config.real("part"));
}

test "a value that a setting does not have changes nothing" {
    var config = try sampleSettings();
    defer config.deinit();
    const Case = struct { []const u8, []const u8, ConfigError };
    for ([_]Case{
        .{ "nothing", "1", error.UnknownParameter },
        .{ "version", "2", error.FixedParameter },
        .{ "TimeZone", "Asia/Nowhere", error.InvalidParameterValue },
        .{ "TimeZone", "KST", error.InvalidParameterValue },
        .{ "part", "1.01", error.InvalidParameterValue },
        .{ "part", "nan", error.InvalidParameterValue },
        .{ "part", "half", error.InvalidParameterValue },
        .{ "TimeZone", "", error.InvalidParameterValue },
        .{ "TimeZone", "200", error.InvalidParameterValue },
        .{ "force", "maybe", error.InvalidParameterValue },
        .{ "force", "", error.InvalidParameterValue },
        .{ "digits", "4", error.InvalidParameterValue },
        .{ "digits", "two", error.InvalidParameterValue },
        .{ "wait", "-1", error.InvalidParameterValue },
        .{ "wait", "s", error.InvalidParameterValue },
        .{ "wait", "5 weeks", error.InvalidParameterValue },
        .{ "wait", "99999999999999999999d", error.InvalidParameterValue },
        .{ "memory", "8", error.InvalidParameterValue },
    }) |case| {
        errdefer std.log.err("{s} = {s}", .{ case[0], case[1] });
        try testing.expectError(case[2], config.set(case[0], case[1]));
        try testing.expectError(case[2], config.setLocal(case[0], case[1]));
        try testing.expectError(case[2], config.check(case[0], case[1]));
    }
    try testing.expectEqualStrings("TimeZone", try config.check("timezone", "Asia/Seoul"));
    try testing.expectEqualStrings("app.user", try config.check("app.user", "x"));
    try testing.expect(config.find("app.user") == null);
    try testing.expectError(error.UnknownParameter, config.reset("nothing"));
    for (config.settings.items) |setting| {
        try testing.expectEqualStrings(setting.initial, setting.value());
    }
}

test "RESET goes back to the initial value" {
    var config = try sampleSettings();
    defer config.deinit();
    try config.setInitial("wait", "2s");
    try config.setInitial("app.user", "ann");
    try config.set("wait", "3s");
    try config.set("app.user", "bob");
    try config.set("title", "x");
    try config.reset("wait");
    try testing.expectEqualStrings("2s", config.get("wait").?);
    try testing.expectEqualStrings("x", config.get("title").?);
    try config.set("wait", "3s");
    try config.resetAll();
    try testing.expectEqualStrings("2s", config.get("wait").?);
    try testing.expectEqualStrings("ann", config.get("app.user").?);
    try testing.expectEqualStrings("", config.get("title").?);
}

test "a statement that fails does not take the initial values back" {
    var config = try sampleSettings();
    defer config.deinit();
    try config.setInitial("wait", "2s");
    config.endStatement(true);
    try testing.expectEqualStrings("2s", config.get("wait").?);
    try config.set("wait", "3s");
    config.endStatement(true);
    try testing.expectEqualStrings("2s", config.get("wait").?);
    try testing.expectError(error.FixedParameter, config.setInitial("version", "2"));
}

test "a transaction takes its settings back, and SET LOCAL ends with it" {
    var config = try sampleSettings();
    defer config.deinit();
    try config.set("title", "before");
    config.endStatement(false);
    try config.setLocal("title", "nobody"); // There is no transaction.
    config.endStatement(false);
    try testing.expectEqualStrings("before", config.get("title").?);
    try config.set("title", "after");
    config.endStatement(true);
    try testing.expectEqualStrings("before", config.get("title").?);

    config.begin();
    try config.set("title", "one");
    try config.setLocal("title", "local");
    const place = config.mark();
    try config.set("title", "two");
    try config.setLocal("digits", "3");
    try testing.expectEqualStrings("two", config.get("title").?);
    config.rollbackTo(place);
    try testing.expectEqualStrings("local", config.get("title").?);
    try testing.expectEqualStrings("1", config.get("digits").?);
    config.commit();
    try testing.expectEqualStrings("one", config.get("title").?);

    config.begin();
    try config.set("title", "three");
    try config.resetAll();
    config.rollback();
    try testing.expectEqualStrings("one", config.get("title").?);
}

test "a function has settings of its own until it ends" {
    var config = try sampleSettings();
    defer config.deinit();
    config.begin();
    try config.setLocal("title", "outer");
    const before = config.mark();

    // What SET LOCAL does in the function goes with it.
    try config.hold("title", "own");
    try testing.expectEqualStrings("own", config.get("title").?);
    try config.setLocal("title", "other");
    try config.set("wait", "3s");
    config.release();
    try testing.expectEqualStrings("outer", config.get("title").?);
    try testing.expectEqualStrings("3s", config.get("wait").?);
    try testing.expectEqual(before + 1, config.mark());
    config.rollbackTo(before);

    // SET is for the whole session, also with the value that was there.
    try config.hold("title", "own");
    try config.set("title", "");
    config.release();
    try testing.expectEqualStrings("", config.get("title").?);
    config.rollbackTo(before);
    try testing.expectEqualStrings("outer", config.get("title").?);

    // One that is taken back counts for nothing.
    try config.hold("title", "own");
    const inside = config.mark();
    try config.set("title", "new");
    config.rollbackTo(inside);
    try config.hold("title", "inner");
    config.release();
    try testing.expectEqualStrings("own", config.get("title").?);
    config.release();
    try testing.expectEqualStrings("outer", config.get("title").?);
    try testing.expectEqual(before, config.mark());

    // The whole transaction can have ended before the function gives back what it had.
    try config.hold("title", "own");
    config.rollback();
    config.release();
    try testing.expectEqualStrings("", config.get("title").?);
    try testing.expectEqual(0, config.holds.items.len);
}

test "SET makes a setting with a dot in its name" {
    var config = try sampleSettings();
    defer config.deinit();
    try testing.expectEqual(null, config.get("app.user"));
    try config.set("app.user", "5");
    config.endStatement(false);
    try testing.expectEqualStrings("5", config.get("App.User").?);

    config.begin();
    try config.set("app.user", "6");
    try config.setLocal("app.\xEB\x82\x98._role2", "admin");
    config.rollback();
    try testing.expectEqualStrings("5", config.get("app.user").?);
    try testing.expectEqualStrings("", config.get("app.\xEB\x82\x98._role2").?);
    try config.reset("app.user");
    try testing.expectEqualStrings("", config.get("app.user").?);

    const wrong = [_][]const u8{ ".", "app.", ".user", "app..x", "app.1", "a.x y", "$a.b", "a.b-" };
    for (wrong) |name| {
        try testing.expectError(error.InvalidParameterName, config.set(name, "x"));
        try testing.expectEqual(null, config.get(name));
    }
    try testing.expectError(error.UnknownParameter, config.set("user", "x"));
}

test "a client hears about a new value once" {
    var config = try sampleSettings();
    defer config.deinit();
    try testing.expectEqual(null, try config.takeReport());
    try config.set("title", "a");
    try config.set("digits", "2"); // Nobody asks for this one.
    try testing.expectEqualStrings("a", (try config.takeReport()).?.value());
    try testing.expectEqual(null, try config.takeReport());
    try config.set("title", "a");
    try testing.expectEqual(null, try config.takeReport());
    try config.set("title", "b");
    try config.set("title", "a"); // As before.
    try testing.expectEqual(null, try config.takeReport());
    config.begin();
    try config.setLocal("title", "b");
    try testing.expectEqualStrings("b", (try config.takeReport()).?.value());
    config.commit();
    try testing.expectEqualStrings("a", (try config.takeReport()).?.value());
}

test "no change is lost or freed twice when memory runs out" {
    const run = struct {
        fn run(gpa: Allocator) !void {
            var config: ConfigManager = .init(gpa);
            defer config.deinit();
            for (&samples) |*definition| try config.register(definition);
            try config.setInitial("wait", "2s");
            config.begin();
            defer config.rollback();
            try config.set("title", "one");
            try config.setLocal("title", "two");
            try config.reset("title");
            try config.set("app.user", "me");
            while (try config.takeReport()) |_| {}
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, run, .{});
}
