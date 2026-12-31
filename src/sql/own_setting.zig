//! CREATE FUNCTION ... SET: the settings that a function has while it runs. They are texts such as
//! `work_mem=8MB`, as those of a role, see `stored_setting.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const ast = @import("ast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const parameters = @import("../config/parameters.zig");
const stored_setting = @import("stored_setting.zig");

/// The settings after each SET and RESET of a statement.
pub fn changed(
    db: *Database,
    arena: Allocator,
    old: []const []const u8,
    changes: []const ast.SettingChange,
) EngineError![]const []const u8 {
    var settings = old;
    for (changes) |*change| {
        const name = switch (change.*) {
            .set => |*own| own.parameter,
            .from_current => |name| name,
            .reset => |name| name orelse "",
        };
        if (!canHave(name)) {
            const text = "SET {s} of a function is not supported";
            return db.refuse("0A000", name, text, .{name});
        }
        // Only the application knows what such a setting is good for.
        const is_custom = change.* != .reset and stored_setting.isCustom(name);
        if (is_custom and try access.Asker.of(db) != null) {
            const text = "permission denied to set parameter \"{s}\"";
            return access.refuse(db, "", text, .{name});
        }
        settings = try stored_setting.changed(db, arena, settings, change);
    }
    return settings;
}

/// Whether a value of its own does no more than its name says. Another user has other privileges,
/// which SECURITY DEFINER is there for, and a transaction has begun before the function.
fn canHave(name: []const u8) bool {
    for ([_][]const u8{ "role", "session_authorization" }) |own| {
        if (std.ascii.eqlIgnoreCase(own, name)) return false;
    }
    return parameters.findOfTransaction(name) == null;
}

/// Gives the session the settings of a function. The caller has to call `leave` for as many as
/// `entered` says, also after an error.
pub fn enter(db: *Database, settings: []const []const u8, entered: *u32) EngineError!void {
    for (settings) |text| {
        const setting = stored_setting.split(text);
        try db.holdSetting(setting.name, setting.value);
        entered.* += 1;
    }
}

pub fn leave(db: *Database, count: u32) void {
    for (0..count) |_| db.config.release();
}
