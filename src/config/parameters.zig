//! The settings that a session has.
//!
//! The names and the values are those of PostgreSQL. Its drivers set some of them as soon as they
//! are connected, and go away if they cannot. Where silica has only one way to do something, the
//! setting has only that value, so that nobody believes to have changed it.

const std = @import("std");
const manager = @import("manager.zig");
const Definition = manager.Definition;
const Kind = manager.Kind;
const planner_settings = @import("planner_settings.zig");

/// The version of PostgreSQL that the server says it is. Drivers choose by it what they send.
pub const server_version = "16.0";

const on_only: Kind = .{ .choice = &.{&.{ "on", "true", "yes", "1" }} };
const part: Kind = .{ .real = .{ .min = 0, .max = 1 } };
const milliseconds: Kind = .{ .milliseconds = .{ .min = 0, .max = 2147483647 } };
pub const isolation_levels: Kind = .{ .choice = &.{
    &.{ "read committed", "read uncommitted" },
    &.{"repeatable read"},
    &.{"serializable"},
} };

/// The settings that belong to the open transaction, or say how the next one will be.
pub const of_transaction = [_]Definition{
    .{
        .name = "transaction_isolation",
        .kind = isolation_levels,
        .default = "read committed",
        .description = "The isolation level of the transaction",
    },
    .{
        .name = "transaction_read_only",
        .kind = .boolean,
        .default = "off",
        .description = "Whether the transaction can only read",
    },
    .{
        .name = "transaction_deferrable",
        .kind = .boolean,
        .default = "off",
        .description = "Whether the transaction may wait before it reads, which none does",
    },
};

/// The columns of SHOW ALL.
pub const columns = [_][]const u8{ "name", "setting", "description" };

pub fn find(name: []const u8) ?*const Definition {
    return findOfTransaction(name) orelse findIn(&all, name);
}

pub fn findOfTransaction(name: []const u8) ?*const Definition {
    return findIn(&of_transaction, name);
}

fn findIn(definitions: []const Definition, name: []const u8) ?*const Definition {
    for (definitions) |*definition| {
        if (std.ascii.eqlIgnoreCase(definition.name, name)) return definition;
    }
    return null;
}

pub const all = own ++ planner_settings.all;

const own = [_]Definition{
    // With an effect.
    .{
        .name = "bytea_output",
        .kind = .{ .choice = &.{ &.{"escape"}, &.{"hex"} } },
        .default = "hex",
        .description = "How a BLOB is written as text",
    },
    .{
        .name = "DateStyle",
        .kind = .date_style,
        .default = "ISO, MDY",
        .description = "How dates are written, and what comes first in one such as 1/8/1999",
        .is_reported = true,
    },
    .{
        .name = "IntervalStyle",
        .kind = .{ .choice = &.{
            &.{"postgres"}, &.{"postgres_verbose"}, &.{"sql_standard"}, &.{"iso_8601"},
        } },
        .default = "postgres",
        .description = "How an INTERVAL is written",
        .is_reported = true,
    },
    .{
        .name = "default_transaction_isolation",
        .kind = isolation_levels,
        .default = "read committed",
        .description = "The isolation level of a transaction that names none",
    },
    .{
        .name = "default_transaction_read_only",
        .kind = .boolean,
        .default = "off",
        .description = "Whether a transaction that does not say so can only read",
        .is_reported = true,
    },
    .{
        .name = "default_transaction_deferrable",
        .kind = .boolean,
        .default = "off",
        .description = "What SHOW transaction_deferrable says when the transaction does not",
    },
    .{
        .name = "idle_in_transaction_session_timeout",
        .kind = milliseconds,
        .default = "0",
        .description = "How long a client may leave a transaction idle, 0 for no limit",
    },
    .{
        .name = "lock_timeout",
        .kind = milliseconds,
        .default = "5s",
        .description = "How long to wait for the transaction of another session, 0 for no limit",
    },
    .{
        .name = "maintenance_work_mem",
        .kind = .{ .kilobytes = .{ .min = 64 } },
        .default = "64MB",
        .description = "How much memory the entries of a new index take before they are written",
    },
    .{
        .name = "shared_buffers",
        .kind = .{ .kilobytes = .{ .min = 0 } },
        .default = "8000kB",
        .description = "Memory for the pages of the database, as it was opened",
        .is_fixed = true,
        .is_in_blocks = true,
    },
    .{
        .name = "wal_sync_method",
        .kind = .{ .choice = &.{ &.{"fsync"}, &.{"fsync_writethrough"} } },
        .default = "fsync",
        .description = "How a commit waits for the disk, as the database was opened",
        .is_fixed = true,
    },
    .{
        .name = "statement_timeout",
        .kind = milliseconds,
        .default = "0",
        .description = "How long a statement may take, 0 for no limit",
    },
    .{
        .name = "transaction_timeout",
        .kind = milliseconds,
        .default = "0",
        .description = "How long a transaction may take, 0 for no limit",
    },

    // Of the extension `pg_trgm`.
    .{
        .name = "pg_trgm.similarity_threshold",
        .kind = part,
        .default = "0.3",
        .description = "How similar two texts are at least for the operator %",
    },
    .{
        .name = "pg_trgm.strict_word_similarity_threshold",
        .kind = part,
        .default = "0.5",
        .description = "The same for the operators <<% and %>>",
    },
    .{
        .name = "pg_trgm.word_similarity_threshold",
        .kind = part,
        .default = "0.6",
        .description = "The same for the operators <% and %>",
    },

    // Of the extension `vector`. A search with an index always goes on until it has enough rows.
    .{
        .name = "hnsw.ef_search",
        .kind = .{ .integer = .{ .min = 1, .max = 1000 } },
        .default = "40",
        .description = "How many near rows an index of vectors looks for at least",
    },
    .{
        .name = "hnsw.iterative_scan",
        .kind = .{ .choice = &.{ &.{"off"}, &.{"relaxed_order"}, &.{"strict_order"} } },
        .default = "off",
        .description = "No effect",
    },
    .{
        .name = "hnsw.max_scan_tuples",
        .kind = .{ .integer = .{ .min = 1, .max = std.math.maxInt(i32) } },
        .default = "20000",
        .description = "How many near rows an index of vectors looks for at most",
    },
    .{
        .name = "hnsw.scan_mem_multiplier",
        .kind = .{ .real = .{ .min = 1, .max = 1000 } },
        .default = "1",
        .description = "No effect",
    },
    .{
        .name = "ivfflat.iterative_scan",
        .kind = .{ .choice = &.{ &.{"off"}, &.{"relaxed_order"} } },
        .default = "off",
        .description = "No effect",
    },
    .{
        .name = "ivfflat.max_probes",
        .kind = .{ .integer = .{ .min = 1, .max = 32_768 } },
        .default = "32768",
        .description = "No effect",
    },
    .{
        .name = "ivfflat.probes",
        .kind = .{ .integer = .{ .min = 1, .max = 32_768 } },
        .default = "1",
        .description = "No effect",
    },

    // What silica does anyway.
    .{
        .name = "client_encoding",
        .kind = .{ .choice = &.{&.{ "UTF8", "UTF-8", "UNICODE" }} },
        .default = "UTF8",
        .description = "The encoding of text",
        .is_reported = true,
    },
    .{
        .name = "in_hot_standby",
        .kind = .boolean,
        .default = "off",
        .description = "Whether another server of the group is the one that takes changes",
        .is_fixed = true,
        .is_reported = true,
    },
    .{
        .name = "integer_datetimes",
        .kind = .boolean,
        .default = "on",
        .description = "Whether times are whole microseconds",
        .is_fixed = true,
        .is_reported = true,
    },
    .{
        .name = "is_superuser",
        .kind = .boolean,
        .default = "on",
        .description = "Whether the user of the session may do everything",
        .is_fixed = true,
        .is_reported = true,
    },
    .{
        .name = "password_encryption",
        .kind = .{ .choice = &.{&.{"scram-sha-256"}} },
        .default = "scram-sha-256",
        .description = "What is stored in the place of a password",
    },
    .{
        .name = "server_encoding",
        .kind = .text,
        .default = "UTF8",
        .description = "The encoding of text in the database",
        .is_fixed = true,
        .is_reported = true,
    },
    .{
        .name = "server_version",
        .kind = .text,
        .default = server_version,
        .description = "The version of PostgreSQL that the server is most like",
        .is_fixed = true,
        .is_reported = true,
    },
    .{
        .name = "server_version_num",
        .kind = .text,
        .default = "160000",
        .description = "The same as a number",
        .is_fixed = true,
    },
    .{
        .name = "default_text_search_config",
        .kind = .text,
        .default = "pg_catalog.english",
        .description = "The configuration for full-text search where a function names none",
        .is_fixed = true,
    },
    .{
        .name = "standard_conforming_strings",
        .kind = on_only,
        .default = "on",
        .description = "Whether a backslash in a text is a backslash",
        .is_reported = true,
    },
    .{
        .name = "TimeZone",
        .kind = .time_zone,
        .default = "UTC",
        .description = "The time zone of a TIMESTAMPTZ in a text that does not say another one",
        .is_reported = true,
    },
    .{
        .name = "check_function_bodies",
        .kind = .boolean,
        .default = "on",
        .description = "Whether CREATE FUNCTION reads the body",
    },
    .{
        .name = "client_min_messages",
        .kind = .{ .choice = &.{
            &.{"debug5"}, &.{"debug4"}, &.{"debug3"},  &.{"debug2"}, &.{"debug1"},
            &.{"log"},    &.{"notice"}, &.{"warning"}, &.{"error"},
        } },
        .default = "notice",
        .description = "Which messages of RAISE a client gets",
    },

    // Kept and shown, without an effect.
    .{
        .name = "application_name",
        .kind = .text,
        .default = "",
        .description = "The name of the program",
        .is_reported = true,
    },
    .{
        .name = "default_table_access_method",
        .kind = .text,
        .default = "heap",
        .description = "No effect",
    },
    .{
        .name = "default_tablespace",
        .kind = .text,
        .default = "",
        .description = "No effect",
    },
    .{
        .name = "extra_float_digits",
        .kind = .{ .integer = .{ .min = -15, .max = 3 } },
        .default = "1",
        .description = "No effect: a REAL always has the digits that give it back",
    },
    .{
        .name = "jit",
        .kind = .boolean,
        .default = "off",
        .description = "No effect",
    },
    .{
        .name = "max_connections",
        .kind = .{ .integer = .{ .min = 1, .max = 262143 } },
        .default = "100",
        .description = "No effect: see the options of the server",
    },
    .{
        .name = "row_security",
        .kind = .boolean,
        .default = "on",
        .description = "off shows a superuser all rows, and is an error for others",
    },
    .{
        .name = "role",
        .kind = .text,
        .default = "none",
        .description = "The role whose privileges count, or none for the user of the session",
        .is_user = true,
    },
    .{
        .name = "search_path",
        .kind = .names,
        .default = "public",
        .description = "The schemas in which a name without one is looked for",
    },
    .{
        .name = "session_authorization",
        .kind = .text,
        .default = "silica",
        .description = "The user of the session",
        .is_user = true,
        .is_reported = true,
    },
    .{
        .name = "synchronize_seqscans",
        .kind = .boolean,
        .default = "on",
        .description = "No effect: a table is always read from its beginning",
    },
    .{
        .name = "synchronous_commit",
        .kind = .{ .choice = &.{
            &.{ "on", "true", "yes", "1" },
            &.{ "off", "false", "no", "0" },
            &.{"local"},
            &.{"remote_write"},
            &.{"remote_apply"},
        } },
        .default = "on",
        .description = "No effect: a commit always waits for the disk",
    },
    .{
        .name = "work_mem",
        .kind = .{ .kilobytes = .{ .min = 64, .max = 2147483647 } },
        .default = "4MB",
        .description = "No effect yet",
    },
    .{
        .name = "xmloption",
        .kind = .{ .choice = &.{ &.{"content"}, &.{"document"} } },
        .default = "content",
        .description = "No effect",
    },
};
