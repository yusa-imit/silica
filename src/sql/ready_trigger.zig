//! Trigger functions that nobody has to write: those of PostgreSQL, and the one of the extension
//! `moddatetime`.
//!
//! References: https://www.postgresql.org/docs/16/functions-trigger.html,
//! https://www.postgresql.org/docs/16/textsearch-features.html#TEXTSEARCH-UPDATE-TRIGGERS and
//! https://www.postgresql.org/docs/16/contrib-spi.html#CONTRIB-SPI-MODDATETIME

const std = @import("std");
const Allocator = std.mem.Allocator;
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Event = @import("plpgsql.zig").Event;
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const schema = @import("schema.zig");
const search_words = @import("search_words.zig");
const Value = executor.Value;

pub const Ready = enum {
    moddatetime,
    suppress_redundant_updates_trigger,
    tsvector_update_trigger,
    tsvector_update_trigger_column,

    /// The one with this name in the catalog, if the database has it.
    pub fn find(catalog: *Catalog, full: []const u8) !?Ready {
        const name = schema.split(full);
        const ready = std.meta.stringToEnum(Ready, name.own) orelse return null;
        if (ready == .moddatetime) {
            return if (try extension.hasTrigger(catalog, full)) ready else null;
        }
        return if (std.mem.eql(u8, schema.asked(full), name.own)) ready else null;
    }

    /// Whether a name without a schema means a function of the system.
    pub fn isOfSystem(name: []const u8) bool {
        const ready = std.meta.stringToEnum(Ready, name) orelse return false;
        return ready != .moddatetime;
    }
};

/// Runs a trigger. The result is the row that it gives, or null if it gives none. `arena` owns it.
pub fn fire(
    db: *Database,
    arena: Allocator,
    ready: Ready,
    event: *const Event,
) EngineError!?[]const Value {
    const call: Call = .{ .db = db, .arena = arena, .ready = ready, .event = event };
    return switch (ready) {
        .moddatetime => try call.setTime(),
        .suppress_redundant_updates_trigger => try call.suppress(),
        .tsvector_update_trigger, .tsvector_update_trigger_column => try call.updateVector(),
    };
}

const Call = struct {
    db: *Database,
    arena: Allocator,
    ready: Ready,
    event: *const Event,

    fn wrong(self: *const Call, comptime text: []const u8) EngineError {
        const sqlstate = switch (self.ready) {
            .suppress_redundant_updates_trigger => "39P01",
            else => "XX000", // PostgreSQL does not expect it either, so there is no better one.
        };
        const args = .{self.ready};
        return self.db.failAs(sqlstate, error.ExecutionError, "", "{t}: " ++ text, args);
    }

    fn placeOf(self: *const Call, name: []const u8) ?usize {
        return for (self.event.names, 0..) |own, i| {
            if (std.ascii.eqlIgnoreCase(own, name)) break i;
        } else null;
    }

    /// The new row with another value in a column.
    fn with(self: *const Call, place: usize, value: Value) EngineError![]const Value {
        const values = try self.arena.dupe(Value, self.event.row.?.new.?);
        values[place] = value;
        return values;
    }

    /// An UPDATE that changes nothing leaves the row as it is.
    fn suppress(self: *const Call) EngineError!?[]const Value {
        const trigger = self.event.trigger;
        if (self.event.event != .update) return self.wrong("must be called on update");
        if (trigger.timing != .before) return self.wrong("must be called before update");
        if (trigger.level != .row) return self.wrong("must be called for each row");
        const row = &self.event.row.?;
        const old = try executor.serializeRow(self.arena, row.old.?);
        const new = try executor.serializeRow(self.arena, row.new.?);
        return if (std.mem.eql(u8, old, new)) null else row.new.?;
    }

    /// The time of the transaction for the column that the argument names.
    fn setTime(self: *const Call) EngineError![]const Value {
        const trigger = self.event.trigger;
        if (trigger.level != .row) return self.wrong("must be fired for row");
        if (trigger.timing != .before) return self.wrong("must be fired before event");
        if (self.event.event == .insert) return self.wrong("cannot process INSERT events");
        if (self.event.event != .update) return self.wrong("cannot process DELETE events");
        const db = self.db;
        const table = schema.ownName(self.event.table);
        if (trigger.arguments.len != 1) {
            const text = "moddatetime ({s}): A single argument was expected";
            return db.failAs("XX000", error.ExecutionError, "", text, .{table});
        }
        const name = trigger.arguments[0];
        const place = self.placeOf(name) orelse {
            const text = "\"{s}\" has no attribute \"{s}\"";
            return db.failAs("09000", error.ExecutionError, "", text, .{ table, name });
        };
        const target = self.event.types[place];
        if (target.column_type != .timestamp and target.column_type != .timestamptz) {
            const text = "attribute \"{s}\" of \"{s}\" must be type TIMESTAMP or TIMESTAMPTZ";
            return db.failAs("09000", error.ExecutionError, "", text, .{ name, table });
        }
        const now = cast.cast(self.arena, .{ .text = "now" }, target, .explicit) catch
            return error.ExecutionError;
        return self.with(place, now);
    }

    /// The words of some columns for another one.
    fn updateVector(self: *const Call) EngineError![]const Value {
        const db = self.db;
        const trigger = self.event.trigger;
        if (trigger.level != .row) return self.wrong("must be fired for row");
        if (trigger.timing != .before) return self.wrong("must be fired BEFORE event");
        const is_update = self.event.event == .update;
        if (!is_update and self.event.event != .insert) {
            return self.wrong("must be fired for INSERT or UPDATE");
        }
        if (trigger.arguments.len < 3) {
            // The parenthesis has no other one in PostgreSQL either.
            const text = "arguments must be tsvector_field, ts_config, text_field1, ...)";
            return self.wrong(text);
        }
        const vector = trigger.arguments[0];
        const place = self.placeOf(vector) orelse {
            return db.refuse("42703", "", "tsvector column \"{s}\" does not exist", .{vector});
        };
        if (self.event.types[place].column_type != .tsvector) {
            return db.refuse("42804", "", "column \"{s}\" is not of tsvector type", .{vector});
        }
        const config = try self.configOf(trigger.arguments[1]);
        const new = self.event.row.?.new.?;
        var texts: std.ArrayList([]const u8) = .empty;
        var is_needed = !is_update;
        for (trigger.arguments[2..]) |name| {
            const from = self.placeOf(name) orelse {
                return db.refuse("42703", "", "column \"{s}\" does not exist", .{name});
            };
            if (!isText(self.event.types[from])) {
                const why = "column \"{s}\" is not of a character type";
                return db.refuse("42804", "", why, .{name});
            }
            // Also if the column gets the value that it has: this is how to begin with the trigger
            // in a table that has rows.
            for (trigger.updated) |updated| {
                if (std.ascii.eqlIgnoreCase(updated, name)) is_needed = true;
            }
            switch (new[from]) {
                .text, .citext => |own| try texts.append(self.arena, own),
                else => {},
            }
        }
        if (!is_needed) return new;
        const text = try std.mem.join(self.arena, " ", texts.items);
        const words = search_words.vectorOf(self.arena, config, &.{text}) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.ExecutionError;
        const own = words.toText(self.arena) catch return error.OutOfMemory;
        return self.with(place, .{ .tsvector = own });
    }

    fn isText(target: cast.Target) bool {
        return switch (target.column_type) {
            .text => switch (target.modifier.precision) {
                0, Modifier.varchar, Modifier.character => true,
                else => false,
            },
            .citext => true,
            else => false,
        };
    }

    const Modifier = @import("catalog.zig").TypeModifier;

    /// The rules for the words: their name, or that of the column that has it.
    fn configOf(self: *const Call, argument: []const u8) EngineError!search_words.Config {
        const db = self.db;
        const name = if (self.ready == .tsvector_update_trigger) name: {
            if (std.mem.findScalar(u8, argument, '.') != null) break :name argument;
            const text = "text search configuration name \"{s}\" must be schema-qualified";
            return db.refuse("22023", "", text, .{argument});
        } else name: {
            const place = self.placeOf(argument) orelse {
                const text = "configuration column \"{s}\" does not exist";
                return db.refuse("42703", "", text, .{argument});
            };
            if (self.event.types[place].column_type != .text) {
                const text = "column \"{s}\" is not of regconfig type";
                return db.refuse("42804", "", text, .{argument});
            }
            const value = self.event.row.?.new.?[place];
            if (value == .text) break :name value.text;
            const text = "configuration column \"{s}\" must not be null";
            return db.refuse("22004", "", text, .{argument});
        };
        return search_words.Config.find(name) orelse
            db.refuse("42704", "", "text search configuration \"{s}\" does not exist", .{name});
    }
};
