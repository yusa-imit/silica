//! The functions that tell about the objects of a database, such as `pg_get_constraintdef` and
//! `obj_description`. Most take the number of an object, as the tables of the system have it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;
const Writer = std.Io.Writer;

const access = @import("access.zig");
const advisory_lock = @import("../tx/advisory_lock.zig");
const channel = @import("channel.zig");
const cursor = @import("cursor.zig");
const ast = @import("ast.zig");
const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const ColumnType = cast.ColumnType;
const catalog = @import("catalog.zig");
const ObjectType = catalog.ObjectType;
const TypeModifier = catalog.TypeModifier;
const encoding = @import("encoding_function.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const extended = @import("extended.zig");
const function_list = @import("function_list.zig");
const predefined_role = @import("predefined_role.zig");
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const schema_mod = @import("schema.zig");
const Span = @import("stability.zig").Span;
const system_catalog = @import("system_catalog.zig");
const system_tables = @import("system_tables.zig");
const input_check = @import("input_check.zig");
const log_place = @import("log_place.zig");
const merge_returning = @import("merge_returning.zig");
const instead_of = @import("instead_of.zig");
const interrupt = @import("interrupt.zig");
const Network = @import("network.zig").Network;
const Parser = @import("parser.zig").Parser;
const partition_condition = @import("partition_condition.zig");
const partition_system = @import("partition_system.zig");
const record_mod = @import("record.zig");
const privilege_function = @import("privilege_function.zig");
const random_function = @import("random_function.zig");
const replication_rows = @import("replication_rows.zig");
const object_names = @import("object_names.zig");
const operator_function = @import("operator_function.zig");
const Schema = system_catalog.Schema;
const Relation = system_catalog.Relation;
const placesAsTexts = @import("hidden_column.zig").placesAsTexts;
const Snapshot = system_catalog.Snapshot;
const single_byte = @import("single_byte.zig");
const system_rows = @import("system_rows.zig");
const system_text = @import("system_text.zig");
const system_types = @import("system_types.zig");
const temporary = @import("temporary.zig");
const usage_rows = @import("usage_rows.zig");
const uuid_function = @import("uuid_function.zig");
const Target = cast.Target;

const number_oid: Target = objectTarget(.oid);
const relation: Target = objectTarget(.regclass);
const plain_text: Target = .{ .column_type = .text };
const own_name: Target = .{
    .column_type = .text,
    .modifier = .{ .precision = TypeModifier.name },
};
const smallint: Target = .{ .column_type = .integer, .modifier = .{ .precision = 2 } };
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };
const bigint: Target = .{ .column_type = .integer };
const boolean: Target = .{ .column_type = .boolean };
const text_list: Target = .{ .column_type = .array, .modifier = .{ .element = .text } };
const double: Target = .{ .column_type = .real };
const decimal: Target = .{ .column_type = .numeric };
const interval: Target = .{ .column_type = .interval };
const blob: Target = .{ .column_type = .blob };
const moment: Target = .{ .column_type = .timestamptz };
const uuid: Target = .{ .column_type = .uuid };
const log_place_type: Target = extended.Kind.pg_lsn.target(0);
/// Whatever comes.
const anything: Target = .{ .column_type = .untyped };

pub fn objectTarget(object: ObjectType) Target {
    return .{ .column_type = .integer, .modifier = .{ .precision = @backingInt(object) } };
}

pub const Function = struct {
    kind: Kind,
    /// The types of the arguments. A text for the number of an object is its name.
    arguments: []const Target,
    /// How many of them a call needs.
    required: u8,
    result: Target,
    /// Which arguments make the result NULL if they are.
    is_strict: bool = true,
    /// How many of the arguments `Typing` adds. A statement cannot give them.
    added: u8 = 0,

    pub fn takesCount(self: *const Function, count: usize) bool {
        return count >= self.required and count <= self.arguments.len;
    }

    /// Whether a statement can call it with so many arguments.
    pub fn takesWritten(self: *const Function, count: usize) bool {
        return self.takesCount(count) and count + self.added <= self.arguments.len;
    }
};

pub const Kind = union(enum) {
    /// The name of an object, which a client gets for a `regclass` and its like.
    name_of: ObjectType,
    /// The number of the object with a name. Without one, an error or a NULL.
    number_of: struct { object: ObjectType, is_needed: bool },
    /// The text of an `int2vector` or an `oidvector`.
    vector_text,
    format_type,
    stored_text,
    constraint,
    index,
    view,
    trigger,
    function,
    function_arguments,
    function_identity,
    function_result,
    is_visible,
    description,
    column_description,
    /// Whether a role may do something.
    allowed: privilege_function.Question,
    has_role,
    /// `has_parameter_privilege`
    may_set,
    /// The list that an object has without a GRANT.
    initial_privileges,
    schema,
    schemas,
    size: enum { table, indexes, all, one },
    size_text,
    encoding_name,
    encoding_number,
    own_encoding,
    is_table,
    temporary_schema,
    is_other_temporary,
    /// What a statement can do to the rows, as the bits of UPDATE, INSERT and DELETE.
    updatable,
    column_updatable,
    /// The last number that a sequence has given.
    last_value,
    advisory: Advisory,
    /// The number of the session.
    session_number,
    /// Where the client of the session is.
    client: enum { address, port },
    /// Tells another session to stop its statement or to leave.
    ask: advisory_lock.Wish,
    /// For a number of seconds, for a time, or until a moment.
    sleep,
    /// How many triggers run inside each other.
    trigger_depth,
    /// One that needs nothing of the catalog. The extensions have only such ones.
    plain: struct {
        run: Run,
        /// How long the same arguments give the same result. Null if that is never sure.
        holds: ?Span,
    },
    /// For what no database here has.
    nothing,
};

/// Gets the arguments with the types that the function wants, and an arena for the result.
pub const Run = *const fn (*Database, Allocator, []const Value) EvalError!Value;

/// What to do with an advisory lock.
const Advisory = union(enum) {
    /// Waits for it.
    take: struct { advisory_lock.Mode, advisory_lock.Keeping },
    /// Tells whether nobody else had it.
    try_take: struct { advisory_lock.Mode, advisory_lock.Keeping },
    give_back: advisory_lock.Mode,
    give_back_all,
};

/// The lock is one BIGINT or two INTEGERs.
fn advisory(comptime kind: Advisory) Function {
    // There is no type for nothing: what PostgreSQL gives as a `void` is an empty text.
    const result = if (kind == .take) plain_text else boolean;
    return call(.{ .advisory = kind }, &.{ bigint, integer }, 1, result);
}

fn call(
    kind: Kind,
    arguments: []const Target,
    required: u8,
    result: Target,
) Function {
    return .{ .kind = kind, .arguments = arguments, .required = required, .result = result };
}

fn definition(comptime kind: Kind) Function {
    return call(kind, &.{ number_oid, boolean }, 1, plain_text);
}

fn visible() Function {
    return call(.is_visible, &.{number_oid}, 1, boolean);
}

/// The name of a role can stand before the other arguments.
fn privilege(comptime question: privilege_function.Question) Function {
    const count = question.argumentCount();
    const arguments: [count + 1]Target = @splat(anything);
    return call(.{ .allowed = question }, &arguments, count, boolean);
}

const absent = Function{
    .kind = .nothing,
    .arguments = &.{ anything, anything, anything },
    .required = 1,
    .result = plain_text,
};

fn named(comptime object: ObjectType, comptime is_needed: bool) Function {
    const kind: Kind = .{ .number_of = .{ .object = object, .is_needed = is_needed } };
    return call(kind, &.{plain_text}, 1, objectTarget(object));
}

fn nameOf(comptime object: ObjectType) Function {
    return call(.{ .name_of = object }, &.{objectTarget(object)}, 1, plain_text);
}

fn sizeOf(comptime kind: Kind) Function {
    return call(kind, &.{ relation, plain_text }, 1, bigint);
}

/// Always the same for the same arguments, so an index can have it.
pub fn fixed(
    comptime run_it: Run,
    comptime arguments: []const Target,
    comptime result: Target,
) Function {
    const kind: Kind = .{ .plain = .{ .run = run_it, .holds = .always } };
    return call(kind, arguments, arguments.len, result);
}

/// The same for the same arguments within a statement.
pub fn stable(
    comptime run_it: Run,
    comptime arguments: []const Target,
    comptime required: u8,
    comptime result: Target,
) Function {
    const kind: Kind = .{ .plain = .{ .run = run_it, .holds = .in_statement } };
    return call(kind, arguments, required, result);
}

pub fn changing(
    comptime run_it: Run,
    comptime arguments: []const Target,
    comptime required: u8,
    comptime result: Target,
) Function {
    return call(.{ .plain = .{ .run = run_it, .holds = null } }, arguments, required, result);
}

const functions = std.StaticStringMapWithEql(Function, std.ascii.eqlIgnoreCase).initComptime(.{
    .{ "acldefault", call(.initial_privileges, &.{ plain_text, number_oid }, 2, text_list) },
    .{ "col_description", call(.column_description, &.{ number_oid, integer }, 2, plain_text) },
    .{ "convert", fixed(encoding.convert, &.{ blob, plain_text, plain_text }, blob) },
    .{ "convert_from", fixed(encoding.from, &.{ blob, plain_text }, plain_text) },
    .{ "convert_to", fixed(encoding.to, &.{ plain_text, plain_text }, blob) },
    .{ "current_schema", call(.schema, &.{}, 0, own_name) },
    .{ "current_schemas", call(.schemas, &.{boolean}, 1, .{
        .column_type = .array,
        .modifier = .{ .element = .text, .precision = TypeModifier.name },
    }) },
    .{ "format_type", Function{
        .kind = .format_type,
        .arguments = &.{ number_oid, integer },
        .required = 2,
        .result = plain_text,
        .is_strict = false,
    } },
    .{ "getdatabaseencoding", call(.own_encoding, &.{}, 0, own_name) },
    .{ "has_any_column_privilege", privilege(.any_column) },
    .{ "has_column_privilege", privilege(.column) },
    .{ "has_database_privilege", privilege(.database) },
    .{ "has_function_privilege", privilege(.function) },
    .{ "has_language_privilege", privilege(.language) },
    .{
        "has_parameter_privilege",
        call(.may_set, &.{ anything, anything, anything }, 2, boolean),
    },
    .{ "has_schema_privilege", privilege(.schema) },
    .{ "has_sequence_privilege", privilege(.sequence) },
    .{ "has_table_privilege", privilege(.table) },
    .{ "has_tablespace_privilege", privilege(.tablespace) },
    .{ "has_type_privilege", privilege(.type) },
    .{ "inet_client_addr", call(.{ .client = .address }, &.{}, 0, .{ .column_type = .inet }) },
    .{ "inet_client_port", call(.{ .client = .port }, &.{}, 0, integer) },
    .{ "int2vectorout", call(.vector_text, &.{anything}, 1, plain_text) },
    .{ "mxid_age", fixed(replication_rows.age, &.{anything}, integer) },
    .{ "obj_description", call(.description, &.{ number_oid, own_name }, 1, plain_text) },
    .{ "oidvectorout", call(.vector_text, &.{anything}, 1, plain_text) },
    .{ "pg_advisory_lock", advisory(.{ .take = .{ .exclusive, .session } }) },
    .{ "pg_advisory_lock_shared", advisory(.{ .take = .{ .shared, .session } }) },
    .{ "pg_advisory_unlock", advisory(.{ .give_back = .exclusive }) },
    .{ "pg_advisory_unlock_all", call(.{ .advisory = .give_back_all }, &.{}, 0, plain_text) },
    .{ "pg_advisory_unlock_shared", advisory(.{ .give_back = .shared }) },
    .{ "pg_advisory_xact_lock", advisory(.{ .take = .{ .exclusive, .transaction } }) },
    .{ "pg_advisory_xact_lock_shared", advisory(.{ .take = .{ .shared, .transaction } }) },
    .{ "merge_action", stable(merge_returning.action, &.{}, 0, plain_text) },
    .{ "pg_backend_pid", call(.session_number, &.{}, 0, integer) },
    .{ "pg_cancel_backend", call(.{ .ask = .stop }, &.{integer}, 1, boolean) },
    .{ "pg_char_to_encoding", call(.encoding_number, &.{own_name}, 1, integer) },
    .{ "pg_client_encoding", call(.own_encoding, &.{}, 0, own_name) },
    .{ "pg_collation_is_visible", visible() },
    .{ "pg_column_is_updatable", call(
        .column_updatable,
        &.{ relation, smallint, boolean },
        3,
        boolean,
    ) },
    .{ "pg_blocking_pids", changing(blockers, &.{integer}, 1, .{
        .column_type = .array,
        .modifier = .{ .element = .integer, .precision = 4 },
    }) },
    .{ "pg_conf_load_time", stable(usage_rows.startTime, &.{}, 0, moment) },
    .{ "pg_conversion_is_visible", visible() },
    .{ "pg_current_wal_flush_lsn", changing(replication_rows.current, &.{}, 0, log_place_type) },
    .{ "pg_current_wal_insert_lsn", changing(replication_rows.current, &.{}, 0, log_place_type) },
    .{ "pg_current_wal_lsn", changing(replication_rows.current, &.{}, 0, log_place_type) },
    .{ "pg_encoding_to_char", call(.encoding_name, &.{integer}, 1, own_name) },
    .{ "pg_function_is_visible", visible() },
    .{ "pg_get_constraintdef", definition(.constraint) },
    .{ "pg_get_expr", call(.stored_text, &.{ plain_text, number_oid, boolean }, 2, plain_text) },
    .{ "pg_get_function_arg_default", absent },
    .{ "pg_get_function_arguments", definition(.function_arguments) },
    .{ "pg_get_function_identity_arguments", definition(.function_identity) },
    .{ "pg_get_function_result", definition(.function_result) },
    .{ "pg_get_function_sqlbody", absent },
    .{ "pg_get_functiondef", definition(.function) },
    .{ "pg_get_indexdef", call(.index, &.{ number_oid, integer, boolean }, 1, plain_text) },
    .{ "pg_get_partition_constraintdef", stable(
        partition_condition.textOf,
        &.{number_oid},
        1,
        plain_text,
    ) },
    .{ "pg_get_partkeydef", stable(partition_system.keyText, &.{number_oid}, 1, plain_text) },
    .{ "pg_get_ruledef", absent },
    .{ "pg_get_statisticsobjdef", absent },
    .{ "pg_get_statisticsobjdef_columns", absent },
    .{ "pg_get_triggerdef", definition(.trigger) },
    .{ "pg_get_userbyid", call(.{ .name_of = .regrole }, &.{number_oid}, 1, own_name) },
    .{ "pg_get_viewdef", call(.view, &.{ relation, anything }, 1, plain_text) },
    .{ "pg_has_role", call(.has_role, &.{ anything, anything, anything }, 2, boolean) },
    .{ "pg_indexes_size", sizeOf(.{ .size = .indexes }) },
    .{ cursor.place_function, stable(
        cursor.currentPlace,
        &.{ plain_text, plain_text, number_oid },
        3,
        objectTarget(.tid),
    ) },
    .{ "pg_input_is_valid", stable(input_check.isValid, &.{ plain_text, plain_text }, 2, boolean) },
    .{ "random", changing(random_function.random, &.{}, 0, double) },
    .{ "random_normal", changing(random_function.randomNormal, &.{ double, double }, 0, double) },
    .{ "setseed", changing(random_function.setSeed, &.{double}, 1, plain_text) },
    .{ "uuid_extract_timestamp", fixed(uuid_function.timeOf, &.{uuid}, moment) },
    .{ "uuid_extract_version", fixed(uuid_function.versionNumber, &.{uuid}, smallint) },
    .{ "uuidv4", changing(uuid_function.random, &.{}, 0, uuid) },
    .{ "uuidv7", changing(uuid_function.inOrder, &.{interval}, 0, uuid) },
    .{ "pg_notification_queue_usage", changing(channel.queueUsage, &.{}, 0, double) },
    // A NULL is an empty text for it.
    .{ "pg_notify", Function{
        .kind = .{ .plain = .{ .run = channel.notify, .holds = null } },
        .arguments = &.{ plain_text, plain_text },
        .required = 2,
        .result = plain_text,
        .is_strict = false,
    } },
    .{ "pg_opclass_is_visible", visible() },
    .{ "pg_operator_is_visible", visible() },
    .{ "pg_opfamily_is_visible", visible() },
    .{ "pg_partition_root", stable(
        partition_system.rootOf,
        &.{relation},
        1,
        objectTarget(.regclass),
    ) },
    .{ "pg_is_wal_replay_paused", stable(replication_rows.isPaused, &.{}, 0, boolean) },
    .{ "pg_last_wal_receive_lsn", changing(replication_rows.received, &.{}, 0, log_place_type) },
    .{ "pg_last_wal_replay_lsn", changing(replication_rows.replayed, &.{}, 0, log_place_type) },
    .{ "pg_last_xact_replay_timestamp", changing(replication_rows.replayedAt, &.{}, 0, moment) },
    .{ "pg_postmaster_start_time", stable(usage_rows.startTime, &.{}, 0, moment) },
    .{ "pg_relation_filenode", stable(usage_rows.fileNumber, &.{relation}, 1, number_oid) },
    .{ "pg_relation_filepath", stable(usage_rows.filePath, &.{relation}, 1, plain_text) },
    .{ "pg_relation_is_publishable", call(.is_table, &.{relation}, 1, boolean) },
    .{ "pg_relation_is_updatable", call(.updatable, &.{ relation, boolean }, 2, integer) },
    .{ "pg_relation_size", sizeOf(.{ .size = .one }) },
    .{ "pg_sequence_last_value", call(.last_value, &.{relation}, 1, bigint) },
    .{ "pg_size_pretty", call(.size_text, &.{anything}, 1, plain_text) },
    .{ "pg_sleep", call(.sleep, &.{double}, 1, plain_text) },
    .{ "pg_sleep_for", call(.sleep, &.{interval}, 1, plain_text) },
    .{ "pg_sleep_until", call(.sleep, &.{moment}, 1, plain_text) },
    .{ "pg_statistics_obj_is_visible", visible() },
    .{ "pg_table_is_visible", visible() },
    .{ "pg_try_advisory_lock", advisory(.{ .try_take = .{ .exclusive, .session } }) },
    .{ "pg_try_advisory_lock_shared", advisory(.{ .try_take = .{ .shared, .session } }) },
    .{ "pg_try_advisory_xact_lock", advisory(.{ .try_take = .{ .exclusive, .transaction } }) },
    .{ "pg_try_advisory_xact_lock_shared", advisory(.{
        .try_take = .{ .shared, .transaction },
    }) },
    .{ "pg_my_temp_schema", call(.temporary_schema, &.{}, 0, number_oid) },
    .{ "pg_is_other_temp_schema", call(.is_other_temporary, &.{number_oid}, 1, boolean) },
    .{ "pg_ts_config_is_visible", visible() },
    .{ "pg_ts_dict_is_visible", visible() },
    .{ "pg_ts_parser_is_visible", visible() },
    .{ "pg_ts_template_is_visible", visible() },
    .{
        "pg_stat_get_db_numbackends",
        stable(usage_rows.sessionCount, &.{number_oid}, 1, integer),
    },
    .{ "pg_stat_reset", changing(usage_rows.reset, &.{}, 0, plain_text) },
    .{ "pg_stat_reset_shared", changing(usage_rows.resetShared, &.{plain_text}, 1, plain_text) },
    .{ "pg_table_size", sizeOf(.{ .size = .table }) },
    .{ "pg_tablespace_location", absent },
    .{ "pg_tablespace_size", changing(usage_rows.tablespaceSize, &.{anything}, 1, bigint) },
    .{ "pg_terminate_backend", call(.{ .ask = .leave }, &.{ integer, bigint }, 1, boolean) },
    .{ "pg_total_relation_size", sizeOf(.{ .size = .all }) },
    .{ "pg_trigger_depth", call(.trigger_depth, &.{}, 0, integer) },
    .{ "pg_type_is_visible", visible() },
    .{
        "pg_wal_lsn_diff",
        fixed(log_place.difference, &.{ log_place_type, log_place_type }, decimal),
    },
    .{ "pg_walfile_name", stable(log_place.fileName, &.{log_place_type}, 1, plain_text) },
    // `Typing` puts the name of the type before the value.
    .{ "pg_typeof", Function{
        .kind = .{ .number_of = .{ .object = .regtype, .is_needed = true } },
        .arguments = &.{ plain_text, anything },
        .required = 1,
        .result = objectTarget(.regtype),
        .is_strict = false,
        .added = 1,
    } },
    .{ "regclassin", named(.regclass, true) },
    .{ "regclassout", nameOf(.regclass) },
    .{ "regnamespacein", named(.regnamespace, true) },
    .{ "regnamespaceout", nameOf(.regnamespace) },
    .{ "regprocedurein", named(.regprocedure, true) },
    .{ "regprocedureout", nameOf(.regprocedure) },
    .{ "regprocin", named(.regproc, true) },
    .{ "regprocout", nameOf(.regproc) },
    .{ "regrolein", named(.regrole, true) },
    .{ "regroleout", nameOf(.regrole) },
    .{ "regtypein", named(.regtype, true) },
    .{ "regtypeout", nameOf(.regtype) },
    .{ "shobj_description", call(.description, &.{ number_oid, own_name }, 2, plain_text) },
    .{ "char_number", fixed(single_byte.number, &.{plain_text}, integer) },
    .{ "record_names", stable(object_names.run, &.{ anything, plain_text }, 2, anything) },
    .{ "tidin", fixed(readPlace, &.{anything}, objectTarget(.tid)) },
    .{ "tidout", fixed(placeText, &.{anything}, plain_text) },
    .{ "to_regclass", named(.regclass, false) },
    .{ "to_regnamespace", named(.regnamespace, false) },
    .{ "to_regproc", named(.regproc, false) },
    .{ "to_regprocedure", named(.regprocedure, false) },
    .{ "to_regrole", named(.regrole, false) },
    .{ "to_regtype", named(.regtype, false) },
});

/// The value for a place of the type `target`. The names of objects become their numbers where the
/// type is `regclass` or its like, also in an array or a row. Everything else stays as it is.
pub fn withNumbers(
    db: *Database,
    arena: Allocator,
    value: Value,
    target: Target,
) EvalError!Value {
    if (value == .null_value or !hasObjects(target)) return value;
    if (target.column_type == .array) {
        const list = if (value == .text)
            try cast.cast(arena, value, text_list, .assignment)
        else
            value;
        if (list != .array) return value;
        const own = try arena.alloc(Value, list.array.len);
        for (own, list.array) |*to, element| {
            // An array of arrays has the type of its elements only once.
            const wanted = if (element == .array) target else target.element();
            to.* = try withNumbers(db, arena, element, wanted);
        }
        return .{ .array = own };
    }
    if (inputFunction(target)) |name| {
        if (value != .text) return value;
        const function = find(name).?; // SAFETY: `inputFunction` has its name.
        return run(db, arena, function, &.{value});
    }
    const fields = target.modifier.composite.?.fields; // `hasObjects` has found one in them.
    const given: []const Value = switch (value) {
        .record => |record| record.values,
        .text => |text| given: {
            var texts: std.ArrayList(?[]const u8) = .empty;
            try record_mod.parse(arena, text, fields.len, &texts);
            const given = try arena.alloc(Value, fields.len);
            for (given, texts.items) |*to, field| {
                to.* = if (field) |own| .{ .text = own } else .null_value;
            }
            break :given given;
        },
        else => return value,
    };
    if (given.len != fields.len) return value;
    const own = try arena.alloc(Value, given.len);
    for (own, given, fields) |*to, from, *field| {
        to.* = try withNumbers(db, arena, from, field.type);
        // The fields of a text have the types of their places.
        const is_done = value == .record or to.* == .null_value;
        if (!is_done) to.* = try cast.cast(arena, to.*, field.type, .assignment);
    }
    const names = if (value == .record) value.record.names else "";
    return .{ .record = .{ .names = names, .values = own } };
}

/// Whether a value of the type is the number of an object that has a name, or has one in it.
pub fn hasObjects(target: Target) bool {
    if (target.column_type == .array) return hasObjects(target.element());
    if (inputFunction(target) != null) return true;
    const composite = target.modifier.composite orelse return false;
    return for (composite.fields) |*field| {
        if (hasObjects(field.type)) break true;
    } else false;
}

pub fn find(name: []const u8) ?*const Function {
    const place = functions.getIndex(name) orelse return operator_function.find(name);
    return &functions.kvs.values[place];
}

/// The function that finds the object with a name, for a type such as `regclass`.
pub fn inputFunction(target: Target) ?[]const u8 {
    if (target.column_type != .integer) return null;
    return switch (target.objectType() orelse return null) {
        .oid, .xid, .cid => null,
        .tid => "tidin",
        .regclass => "regclassin",
        .regnamespace => "regnamespacein",
        .regproc => "regprocin",
        .regprocedure => "regprocedurein",
        .regrole => "regrolein",
        .regtype => "regtypein",
    };
}

/// The function that gives the text of a value whose type has another one than its number, or null.
/// For an array it gives the texts of the elements.
pub fn textFunction(target: Target) ?[]const u8 {
    if (target.isVector()) return "int2vectorout";
    if (target.column_type == .array) return textFunction(target.element());
    if (target.column_type != .integer) return null;
    return switch (target.objectType() orelse return null) {
        .oid, .xid, .cid => null,
        .tid => "tidout",
        .regclass => "regclassout",
        .regnamespace => "regnamespaceout",
        .regproc => "regprocout",
        .regprocedure => "regprocedureout",
        .regrole => "regroleout",
        .regtype => "regtypeout",
    };
}

/// Runs a function. `values` has the arguments as they came. The caller owns the result.
pub fn run(
    db: *Database,
    gpa: Allocator,
    function: *const Function,
    values: []const Value,
) EvalError!Value {
    if (!function.takesCount(values.len)) return error.TypeError;
    if (function.is_strict) for (values) |value| if (value == .null_value) return .null_value;
    switch (function.kind) {
        .advisory => |kind| return useAdvisoryLock(db, gpa, kind, values),
        .session_number => return .{ .integer = db.advisory_locks.number },
        .trigger_depth => return .{ .integer = db.trigger_depth },
        .client => |what| {
            const facts = db.advisory_locks.activity.read(db.io);
            if (facts.kind != .client) return .null_value;
            const address = Network.parseInet(facts.address.slice()) catch return .null_value;
            return if (what == .port) .{ .integer = facts.port } else .{ .inet = address };
        },
        .plain => |own| return runPlain(db, gpa, own.run, function, values),
        .ask => |wish| return ask(db, gpa, wish, values),
        .sleep => {
            try sleep(db, gpa, values[0], function.arguments[0]);
            return .{ .text = try gpa.dupe(u8, "") };
        },
        else => {},
    }
    const snapshot = Snapshot.open(db) catch |err| return evalError(db, err);
    defer snapshot.release();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    var one: Call = .{
        .db = db,
        .arena = arena_state.allocator(),
        .snapshot = snapshot,
        .arguments = undefined,
        .count = values.len,
        .out = .init(arena_state.allocator()),
    };
    var arguments: [arguments_max]Value = @splat(.null_value);
    for (arguments[0..values.len], values, function.arguments[0..values.len]) |*to, value, wanted| {
        const has_names = function.kind == .number_of and value == .array;
        to.* = if (has_names) value else try one.argument(value, wanted);
    }
    one.arguments = arguments[0..function.arguments.len];
    const result = one.answer(function.kind) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |other| return other,
    };
    return result.dupe(gpa);
}

pub const arguments_max = 4;

fn runPlain(
    db: *Database,
    gpa: Allocator,
    own: Run,
    function: *const Function,
    values: []const Value,
) EvalError!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var arguments: [arguments_max]Value = undefined;
    for (arguments[0..values.len], values, function.arguments[0..values.len]) |*to, value, wanted| {
        if (wanted.column_type == .untyped) {
            to.* = value;
        } else if (wanted.column_type == .extended) {
            const kind = extended.Kind.of(wanted.modifier.precision) orelse
                extended.Kind.ofValues(values);
            to.* = try vectorOf(arena, value, kind);
        } else if (value == .text and wanted.objectType() == .regclass) {
            to.* = try numberOfRelation(db, arena, value);
        } else {
            to.* = try cast.cast(arena, value, wanted, .assignment);
        }
    }
    const result = try own(db, arena, arguments[0..values.len]);
    return result.dupe(gpa);
}

/// Only a text of the statement becomes a vector here, and one with numbers of another size.
fn vectorOf(arena: Allocator, value: Value, kind: extended.Kind) EvalError!Value {
    switch (value) {
        .extended => |bytes| if (extended.Kind.ofValue(bytes) == kind) return value,
        .text => {},
        else => return error.TypeError,
    }
    return cast.cast(arena, value, kind.target(0), .assignment);
}

/// A text is the name of a table, an index, a view or a sequence.
pub fn numberOfRelation(db: *Database, arena: Allocator, value: Value) EvalError!Value {
    if (value != .text) return value;
    return run(db, arena, find("regclassin").?, &.{value});
}

/// The place that a text means. One that is a `tid` already stays as it is.
fn readPlace(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    return cast.cast(arena, values[0], objectTarget(.tid), .explicit);
}

/// The text of a `tid`, or those of an array of them.
fn placeText(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    return placesAsTexts(arena, values[0], objectTarget(.tid));
}

/// For a function that cannot take its arguments.
pub fn refuse(
    db: *Database,
    sqlstate: *const [5:0]u8,
    comptime text: []const u8,
    args: anytype,
) EvalError {
    return evalError(db, db.refuse(sqlstate, "", text, args));
}

// ── Other sessions ───────────────────

/// `pg_blocking_pids(pid)`
fn blockers(db: *Database, arena: Allocator, arguments: []const Value) EvalError!Value {
    const number = std.math.cast(u32, arguments[0].integer) orelse return .{ .array = &.{} };
    const numbers = try db.storage.advisory_locks.blockersOf(db.io, arena, number);
    const values = try arena.alloc(Value, numbers.len);
    for (values, numbers) |*value, own| value.* = .{ .integer = own };
    return .{ .array = values };
}

/// pg_cancel_backend and pg_terminate_backend.
fn ask(
    db: *Database,
    gpa: Allocator,
    wish: advisory_lock.Wish,
    values: []const Value,
) EvalError!Value {
    const number = (try cast.cast(gpa, values[0], integer, .assignment)).integer;
    const wait_ms = if (values.len > 1)
        (try cast.cast(gpa, values[1], bigint, .assignment)).integer
    else
        0;
    if (wait_ms < 0) {
        return evalError(db, db.refuse("22003", "", "\"timeout\" must not be negative", .{}));
    }
    const locks = db.advisory_locks.locks;
    const session = std.math.cast(u32, number) orelse 0;
    checkOther(db, gpa, wish, session) catch |err| return evalError(db, err);
    if (!locks.ask(db.io, session, wish)) {
        try warn(db, "PID {d} is not a PostgreSQL backend process", .{number});
        return .{ .boolean = false };
    }
    try interrupt.look(); // It can be this one.
    if (wait_ms == 0) return .{ .boolean = true };
    const time: Io.Duration = .fromMilliseconds(wait_ms);
    const wait: Io.Timeout = .{ .duration = .{ .raw = time, .clock = .awake } };
    const has_ended = locks.awaitEnd(db.io, session, wait) catch |err| return waitError(db, err);
    if (!has_ended) {
        const text = "backend with PID {d} did not terminate within {d} milliseconds";
        try warn(db, text, .{ number, wait_ms });
    }
    return .{ .boolean = has_ended };
}

/// As in PostgreSQL, nobody but a superuser can stop a session of one, and the others need the
/// privileges of its user or of `pg_signal_backend`.
fn checkOther(
    db: *Database,
    gpa: Allocator,
    wish: advisory_lock.Wish,
    session: u32,
) EngineError!void {
    const activities = try db.advisory_locks.locks.activities(db.io, gpa);
    defer gpa.free(activities);
    const other = for (activities) |*doing| {
        if (doing.session == session) break &doing.facts;
    } else return;
    const user = if (other.kind == .client) other.user.slice() else system_catalog.own_name;
    if (try access.isRole(db, user)) return;
    const is_superuser = try access.Asker.ofRole(db, user) == null;
    if (!is_superuser and try access.isRole(db, predefined_role.signal_backend)) return;
    if (wish == .stop) {
        const failed = access.refuse(db, "", "permission denied to cancel query", .{});
        db.detail.explain("{s}", .{if (is_superuser)
            "Only roles with the SUPERUSER attribute may cancel queries of roles with the " ++
                "SUPERUSER attribute."
        else
            "Only roles with privileges of the role whose query is being canceled or with " ++
                "privileges of the \"pg_signal_backend\" role may cancel this query."});
        return failed;
    }
    const failed = access.refuse(db, "", "permission denied to terminate process", .{});
    db.detail.explain("{s}", .{if (is_superuser)
        "Only roles with the SUPERUSER attribute may terminate processes of roles with the " ++
            "SUPERUSER attribute."
    else
        "Only roles with privileges of the role whose process is being terminated or with " ++
            "privileges of the \"pg_signal_backend\" role may terminate this process."});
    return failed;
}

fn warn(db: *Database, comptime format: []const u8, args: anytype) Allocator.Error!void {
    var buffer: [128]u8 = undefined;
    // SAFETY: the numbers have at most 20 digits each.
    const message = std.fmt.bufPrint(&buffer, format, args) catch unreachable;
    try db.addNotice(&.{ .level = .warning, .sqlstate = "01000".*, .message = message });
}

fn sleep(db: *Database, gpa: Allocator, value: Value, wanted: Target) EvalError!void {
    try interrupt.look();
    const longest = 100 * 366 * calendar.micros_per_day;
    const micros: i128 = switch (try cast.cast(gpa, value, wanted, .assignment)) {
        .real => |seconds| micros: {
            if (!(seconds > 0)) return; // Also for what is no number.
            const wanted_micros = seconds * calendar.micros_per_second;
            break :micros @intFromFloat(@min(wanted_micros, longest));
        },
        .interval => |time| executor.intervalMicros(time),
        .timestamptz => |end| @as(i128, end) - Io.Clock.real.now(db.io).toMicroseconds(),
        else => unreachable, // SAFETY: no other type is wanted.
    };
    if (micros <= 0) return;
    const time: Io.Duration = .fromMicroseconds(@intCast(@min(micros, longest)));
    const wait: Io.Timeout = .{ .duration = .{ .raw = time, .clock = .awake } };
    db.advisory_locks.sleep(db.io, interrupt.timeoutFor(db, wait)) catch |err|
        return waitError(db, err);
    try interrupt.look();
}

fn waitError(db: *Database, err: Io.Cancelable) EvalError {
    switch (err) {
        error.Canceled => {
            db.io.recancel();
            db.detail.set(error.Stopped, "57014", null, "the wait was canceled", .{});
            return error.Stopped;
        },
    }
}

fn useAdvisoryLock(
    db: *Database,
    gpa: Allocator,
    kind: Advisory,
    values: []const Value,
) EvalError!Value {
    // Sessions of two servers would both have it.
    if (!db.takesChanges()) return evalError(db, db.refuse(
        "25006",
        "",
        "advisory locks are on the server that leads the group",
        .{},
    ));
    if (kind == .give_back_all) {
        db.advisory_locks.giveBackAll(db.io);
        return .{ .text = try gpa.dupe(u8, "") };
    }
    var numbers: [2]i64 = undefined;
    for (numbers[0..values.len], values) |*number, value| {
        if (value != .integer and value != .text) return error.TypeError;
        const wanted = if (values.len == 1) bigint else integer;
        number.* = (try cast.cast(gpa, value, wanted, .assignment)).integer;
    }
    const key: advisory_lock.Key = if (values.len == 1)
        .ofNumber(numbers[0])
    else
        .ofPair(@intCast(numbers[0]), @intCast(numbers[1]));
    switch (kind) {
        .take => |how| {
            const timeout = interrupt.timeoutFor(db, db.advisoryTimeout());
            _ = db.advisory_locks.take(db.io, key, how[0], how[1], timeout) catch |err| {
                return advisoryError(db, err);
            };
            return .{ .text = try gpa.dupe(u8, "") };
        },
        .try_take => |how| {
            const has_it = db.advisory_locks.take(db.io, key, how[0], how[1], null);
            return .{ .boolean = has_it catch |err| return advisoryError(db, err) };
        },
        .give_back => |mode| {
            return .{ .boolean = db.advisory_locks.giveBack(db.io, key, mode) };
        },
        .give_back_all => unreachable, // SAFETY: It has returned.
    }
}

fn advisoryError(db: *Database, err: advisory_lock.Error) EvalError {
    switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DeadlockDetected => {
            db.storage.usage.noteDeadlock(db.io);
            return error.DeadlockDetected;
        },
        error.Timeout => {
            try interrupt.look(); // It can be the time of the statement.
            const message = "another session has the advisory lock";
            const failed = db.fail(EngineError.LockConflict, "", message, .{});
            assert(failed == error.LockConflict);
        },
        error.Stopped => try interrupt.look(),
        error.Canceled => |canceled| return waitError(db, canceled),
    }
    return error.LockConflict;
}

pub fn evalError(db: *Database, err: EngineError) EvalError {
    if (err == error.OutOfMemory) return error.OutOfMemory;
    // An expression has no error of its own for most of them.
    db.detail.rename(err, error.InvalidArgument);
    return if (err == error.StorageError) error.StorageError else error.InvalidArgument;
}

pub const Call = struct {
    db: *Database,
    arena: Allocator,
    snapshot: *Snapshot,
    /// The ones that are not there are NULL.
    arguments: []const Value,
    /// How many of them came.
    count: usize,
    out: Writer.Allocating,

    fn argument(self: *Call, value: Value, wanted: Target) EvalError!Value {
        if (value == .null_value or wanted.column_type == .untyped) return value;
        if (value == .array and wanted.objectType() != null) return value;
        if (value == .text) {
            if (wanted.objectType()) |object| if (object != .oid) {
                const number = try self.numberNamed(object, value.text, true);
                return .{ .integer = number.? };
            };
        }
        return cast.cast(self.arena, value, wanted, .assignment);
    }

    pub fn numberAt(self: *const Call, place: usize) u32 {
        return switch (self.arguments[place]) {
            .integer => |found| std.math.cast(u32, found) orelse 0,
            else => 0,
        };
    }

    fn flag(self: *const Call, place: usize) bool {
        return self.arguments.len > place and self.arguments[place] == .boolean and
            self.arguments[place].boolean;
    }

    fn nameOfObject(
        self: *Call,
        object: ObjectType,
        value: Value,
    ) (EvalError || Writer.Error)!Value {
        switch (value) {
            .integer => |number| {
                var text: Writer.Allocating = .init(self.arena);
                const own = std.math.cast(u32, number) orelse 0;
                try system_text.writeObject(&text.writer, self.snapshot, object, own);
                return .{ .text = text.written() };
            },
            .array => |elements| {
                const names = try self.arena.alloc(Value, elements.len);
                for (names, elements) |*name, element| {
                    name.* = try self.nameOfObject(object, element);
                }
                return .{ .array = names };
            },
            else => return .null_value,
        }
    }

    fn written(self: *Call) Value {
        return .{ .text = self.out.written() };
    }

    fn answer(self: *Call, kind: Kind) (EvalError || Writer.Error)!Value {
        const snapshot = self.snapshot;
        const out = &self.out.writer;
        switch (kind) {
            .name_of => |object| return self.nameOfObject(object, self.arguments[0]),
            .number_of => |wanted| {
                if (self.arguments[0] != .array) {
                    const text = self.arguments[0].text;
                    const found = try self.numberNamed(wanted.object, text, wanted.is_needed);
                    return if (found) |own| .{ .integer = own } else .null_value;
                }
                const numbers = try self.arena.dupe(Value, self.arguments[0].array);
                for (numbers) |*number| if (number.* == .text) {
                    const found = try self.numberNamed(wanted.object, number.text, true);
                    number.* = .{ .integer = found.? };
                };
                return .{ .array = numbers };
            },
            .vector_text => {
                if (self.arguments[0] != .array) return error.TypeError;
                for (self.arguments[0].array, 0..) |element, i| {
                    if (element != .integer) return error.TypeError;
                    if (i > 0) try out.writeAll(" ");
                    try out.writeAll(try cast.format(self.arena, element));
                }
                return self.written();
            },
            .format_type => {
                if (self.arguments[0] == .null_value) return .null_value;
                const own = self.numberAt(0);
                if (own == 0) return .{ .text = "-" };
                const limits: ?i32 = switch (self.arguments[1]) {
                    .integer => |found| @intCast(found), // An INTEGER by `argument`.
                    else => null,
                };
                const is_known = try system_text.writeType(out, snapshot, own, limits);
                return if (is_known) self.written() else .{ .text = "???" };
            },
            // SAFETY: `run` has done these.
            .advisory, .session_number, .client, .ask, .sleep, .trigger_depth => unreachable,
            // The tables of the system have expressions as they are written.
            .stored_text => return self.arguments[0],
            .constraint,
            .trigger,
            .function,
            .function_arguments,
            .function_identity,
            .function_result,
            => return self.definitionOf(kind),
            .index => {
                const found = snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
                if (found.kind != .index) return .null_value;
                try system_text.writeIndex(
                    out,
                    self.snapshot,
                    found.kind.index,
                    self.numberAt(1),
                    self.flag(2),
                );
                return self.written();
            },
            .view => {
                const found = snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
                switch (found.kind) {
                    .view => |view| try system_text.writeView(out, snapshot, &view.info),
                    .table => |table| {
                        const own = &self.db.catalog;
                        const name = table.name;
                        const query = own.getEntry(self.arena, .materialized_view, name) catch |err|
                            return evalError(self.db, Database.catalogError(err));
                        const names = try self.arena.alloc([]const u8, table.columns.len);
                        for (names, table.columns) |*to, *column| to.* = column.name;
                        const sql = query orelse return .null_value;
                        try system_text.writeQuery(out, snapshot, sql, names);
                    },
                    .system_view => |view| try out.print(" {s};", .{view.query}),
                    else => return .null_value,
                }
                return self.written();
            },
            .is_visible => return self.isVisible(),
            .description => return self.comment(self.numberAt(0), ""),
            .column_description => return self.columnComment(),
            .allowed => |question| return privilege_function.answer(self, question),
            .has_role => return privilege_function.hasRole(self),
            .may_set => return privilege_function.maySet(self),
            .initial_privileges => return privilege_function.initial(self),
            .schema => {
                const found = try schema_mod.reached(self.db, self.arena);
                return if (found.len == 0) .null_value else .{ .text = found[0] };
            },
            .schemas => {
                var all: std.ArrayList(Value) = .empty;
                const path = &self.db.catalog.path;
                const has_own = path.has(schema_mod.own);
                if (self.flag(0) and !path.has(temporary.alias)) {
                    const name = temporary.schemaOf(&self.db.catalog, path);
                    if (name) |found| try all.append(self.arena, .{ .text = found });
                }
                // It comes first unless the path says something else.
                if (self.flag(0) and !has_own) {
                    try all.append(self.arena, .{ .text = schema_mod.own });
                }
                for (try schema_mod.reached(self.db, self.arena)) |name| {
                    try all.append(self.arena, .{ .text = name });
                }
                return .{ .array = all.items };
            },
            .size => |part| return self.size(part),
            .size_text => {
                try writeSize(out, try cast.toReal(self.arguments[0]));
                return self.written();
            },
            .encoding_name => return .{ .text = if (self.numberAt(0) == utf8) "UTF8" else "" },
            .encoding_number => {
                const text = self.arguments[0].text;
                const is_utf8 = std.ascii.eqlIgnoreCase(text, "UTF8") or
                    std.ascii.eqlIgnoreCase(text, "UTF-8");
                return .{ .integer = if (is_utf8) utf8 else -1 };
            },
            .own_encoding => return .{ .text = "UTF8" },
            .temporary_schema => return .{ .integer = snapshot.temporarySchema() orelse 0 },
            // Those of the others are hidden.
            .is_other_temporary => return .{ .boolean = false },
            .is_table => {
                const found = snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
                return .{ .boolean = found.kind == .table };
            },
            .updatable => {
                const found = snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
                if (found.kind == .table) return .{ .integer = 4 + 8 + 16 };
                var bits: i64 = if (self.flag(1)) try self.doneByTriggers(found) else 0;
                if (try self.writableColumns(found)) |columns| {
                    const has_column = std.mem.findScalar(bool, columns, true) != null;
                    bits |= if (has_column) 4 + 8 + 16 else 16;
                }
                return .{ .integer = bits };
            },
            .column_updatable => {
                const found = snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
                const number = self.arguments[1].integer;
                if (number <= 0) return .{ .boolean = false };
                if (found.kind == .table) return .{ .boolean = true };
                const columns = try self.writableColumns(found) orelse &.{};
                return .{ .boolean = number <= columns.len and columns[@intCast(number - 1)] };
            },
            .last_value => {
                const found = snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
                if (found.kind != .sequence) return .null_value;
                const own = &found.kind.sequence.sequence;
                return if (own.is_called) .{ .integer = own.last } else .null_value;
            },
            .plain => unreachable, // SAFETY: `run` has done it.
            .nothing => return .null_value,
        }
    }

    /// What INSTEAD OF triggers do with the rows of a view: 4 stands for UPDATE, 8 for INSERT and
    /// 16 for DELETE.
    fn doneByTriggers(self: *Call, found: *const Relation) EvalError!i64 {
        var bits: i64 = 0;
        const all = [_]ast.TriggerEvent{ .update, .insert, .delete };
        for (all, [_]i64{ 4, 8, 16 }) |event, bit| {
            const has = instead_of.has(&self.snapshot.catalog, found.name, event) catch |err|
                return evalError(self.db, Database.catalogError(err));
            if (has) bits |= bit;
        }
        return bits;
    }

    /// For each column of a view whether a statement can change it. Null if a statement cannot
    /// change the rows.
    fn writableColumns(self: *Call, found: *const Relation) EvalError!?[]const bool {
        if (found.kind != .view) return null;
        return self.db.writableColumns(self.arena, found.name) catch |err| evalError(self.db, err);
    }

    const utf8 = 6;

    // ── Objects by their names ──

    /// Null if there is no such object and `is_needed` is false.
    pub fn numberNamed(
        self: *Call,
        object: ObjectType,
        text: []const u8,
        is_needed: bool,
    ) EvalError!?u32 {
        const trimmed = std.mem.trim(u8, text, " ");
        if (is_needed) {
            if (std.fmt.parseInt(u32, trimmed, 10)) |own| return own else |_| {}
            if (std.mem.eql(u8, trimmed, "-")) return 0;
        }
        if (try self.lookUp(object, trimmed, is_needed)) |found| return found;
        if (!is_needed) return null;
        if (object == .regtype) try self.checkSchema(trimmed);
        const code, const kind = switch (object) {
            .oid, .tid, .xid, .cid => return error.InvalidValue,
            .regclass => .{ "42P01", "relation" },
            .regnamespace => .{ "3F000", "schema" },
            .regproc, .regprocedure => .{ "42883", "function" },
            .regrole => .{ "42704", "role" },
            .regtype => .{ "42704", "type" },
        };
        const message = "{s} \"{s}\" does not exist";
        return evalError(self.db, self.db.refuse(code, trimmed, message, .{ kind, trimmed }));
    }

    fn lookUp(
        self: *Call,
        object: ObjectType,
        text: []const u8,
        is_needed: bool,
    ) EvalError!?u32 {
        if (object == .regtype) return self.typeNamed(text);
        const without_arguments = if (object == .regprocedure)
            (std.mem.cutScalar(u8, text, '(') orelse return null)[0]
        else
            text;
        const schema, const name = try self.splitName(without_arguments) orelse return null;
        const snapshot = self.snapshot;
        // `schema.name` finds nothing if there is no such schema.
        var number: ?u32 = null;
        if (schema) |own| number = snapshot.findSchema(own) orelse return null;
        switch (object) {
            .oid, .regtype, .tid, .xid, .cid => return null,
            .regclass => {
                for (snapshot.relations.values()) |*found| {
                    if (!std.mem.eql(u8, found.own, name)) continue;
                    if (self.isMeant(.relation, number, found)) return found.number;
                }
                return null;
            },
            .regnamespace => return if (schema == null) snapshot.findSchema(name) else null,
            .regproc => return self.functionNamed(number, name, is_needed),
            .regprocedure => return self.functionWith(number, name, text[without_arguments.len..]),
            .regrole => return system_text.roleNamed(self.snapshot, name),
        }
    }

    /// Two functions with the name are as bad as none.
    fn functionNamed(self: *Call, schema: ?u32, name: []const u8, is_needed: bool) EvalError!?u32 {
        var number: ?u32 = null;
        var count: usize = 0;
        for (self.snapshot.functions.values()) |*found| {
            if (!std.mem.eql(u8, found.own, name)) continue;
            if (!self.isMeant(.function, schema, found)) continue;
            number = found.number;
            count += 1;
        }
        if (isOfSystem(schema)) {
            var listed = function_list.named(name);
            while (listed.next()) |found| : (count += 1) number = found.number;
        }
        if (count < 2) return number orelse system_text.findOwnFunction(name);
        if (!is_needed) return null;
        const text = "more than one function named \"{s}\"";
        return evalError(self.db, self.db.refuse("42725", name, text, .{name}));
    }

    /// Whether a name with the schema can mean what every database has.
    fn isOfSystem(schema: ?u32) bool {
        return schema == null or schema == @backingInt(Schema.pg_catalog);
    }

    /// The function with parameters of the types in `list`, which has the parentheses too.
    fn functionWith(self: *Call, schema: ?u32, name: []const u8, list: []const u8) EvalError!?u32 {
        if (list[list.len - 1] != ')') return null;
        const inner = std.mem.trim(u8, list[1 .. list.len - 1], " ");
        var types: std.ArrayList(?u32) = .empty;
        if (inner.len > 0) {
            var rest = std.mem.splitScalar(u8, inner, ',');
            while (rest.next()) |text| {
                try types.append(self.arena, try self.typeNamed(std.mem.trim(u8, text, " ")));
            }
        }
        if (isOfSystem(schema)) {
            var listed = function_list.named(name);
            while (listed.next()) |found| if (found.takesTypes(types.items)) return found.number;
        }
        for (self.snapshot.functions.values()) |*found| {
            if (!std.mem.eql(u8, found.own, name)) continue;
            if (!self.isMeant(.function, schema, found)) continue;
            const parameters = found.info.parameters;
            if (parameters.len != types.items.len) continue;
            const is_same = for (parameters, types.items) |*parameter, wanted| {
                if (self.snapshot.typeNumber(parameter.type) != wanted) break false;
            } else true;
            if (is_same) return found.number;
        }
        return system_text.findOwnFunction(name);
    }

    /// Whether a name means what `found` is. `schema` is the one that the name has.
    fn isMeant(self: *Call, kind: Snapshot.Kind, schema: ?u32, found: anytype) bool {
        if (schema) |wanted| return found.schema == wanted;
        return self.snapshot.isVisible(kind, found.schema, found.own);
    }

    fn checkSchema(self: *Call, text: []const u8) EvalError!void {
        const schema, _ = try self.splitName(text) orelse return;
        const name = schema orelse return;
        if (self.snapshot.findSchema(name) != null) return;
        const message = "schema \"{s}\" does not exist";
        return evalError(self.db, self.db.refuse("3F000", name, message, .{name}));
    }

    const SplitName = struct { ?[]const u8, []const u8 };

    /// `schema.name`, where both can be in quotes, and the name of the database can stand before
    /// them. Other letters are small ones. Null if the text is no name.
    fn splitName(self: *Call, text: []const u8) Allocator.Error!?SplitName {
        var parts: [3][]const u8 = undefined;
        var count: usize = 0;
        var rest = text;
        while (true) {
            if (count == parts.len) return null;
            if (std.mem.startsWith(u8, rest, "\"")) {
                const end = std.mem.findScalarPos(u8, rest, 1, '"') orelse return null;
                parts[count] = rest[1..end];
                rest = rest[end + 1 ..];
            } else {
                const end = std.mem.findScalar(u8, rest, '.') orelse rest.len;
                parts[count] = try std.ascii.allocLowerString(self.arena, rest[0..end]);
                // A table of an early version can have capital letters without quotes.
                if (self.snapshot.findRelation(rest[0..end]) != null) parts[count] = rest[0..end];
                rest = rest[end..];
            }
            if (parts[count].len == 0) return null;
            count += 1;
            if (rest.len == 0) break;
            if (rest[0] != '.') return null;
            rest = rest[1..];
        }
        if (count == 1) return .{ null, parts[0] };
        if (count == 3 and !std.mem.eql(u8, parts[0], system_catalog.own_name)) return null;
        const schema = parts[count - 2];
        const is_temporary = std.mem.eql(u8, schema, temporary.alias) and
            self.snapshot.temporarySchema() != null;
        const found = if (is_temporary) self.db.catalog.temporary.name else schema;
        return .{ found, parts[count - 1] };
    }

    /// The type that a text names, as in `'character varying(20)'::regtype`.
    fn typeNamed(self: *Call, text: []const u8) EvalError!?u32 {
        var tree: ast.AstArena = .init(self.arena);
        defer tree.deinit();
        var parser = Parser.init(self.arena, text, &tree) catch return error.OutOfMemory;
        parser.catalog = &self.snapshot.catalog;
        parser.path = self.db.catalog.path;
        const found = parser.parseOnlyType() catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            // A type that no column can have, such as `unknown` and the one of the rows of a table.
            const element = std.mem.cutSuffix(u8, text, "[]");
            const schema, const own = try self.splitName(element orelse text) orelse return null;
            const number: ?u32 =
                if (schema) |found| self.snapshot.findSchema(found) orelse return null else null;
            const is_array = element != null; // `record[]` is `_record`.
            const name = if (is_array) try std.mem.concat(self.arena, u8, &.{ "_", own }) else own;
            return self.snapshot.findType(number, name);
        };
        const target: cast.Target = .fromAst(found.data_type, found.modifier);
        const own = self.snapshot.typeNumber(target);
        return if (own == 0) null else own;
    }

    // ── What an object is ──

    fn definitionOf(self: *Call, kind: Kind) (EvalError || Writer.Error)!Value {
        const wanted = self.numberAt(0);
        const snapshot = self.snapshot;
        const out = &self.out.writer;
        switch (kind) {
            .constraint => {
                for (snapshot.types.values()) |*own| {
                    if (own.kind != .domain) continue;
                    for (own.kind.domain.checks) |*check| {
                        const number =
                            try system_rows.domainCheckNumber(snapshot, own.name, check.name);
                        if (number != wanted) continue;
                        const constraint: catalog.Constraint = .{
                            .name = check.name,
                            .rule = .{ .check = check.sql },
                            .flags = .{ .is_not_valid = check.is_not_valid },
                        };
                        try system_text.writeConstraint(
                            out,
                            snapshot,
                            null,
                            &constraint,
                            self.flag(1),
                        );
                        return self.written();
                    }
                }
                for (snapshot.relations.values()) |*found| {
                    if (found.kind != .table) continue;
                    const table = found.kind.table;
                    for (table.constraints) |*constraint| {
                        const own = try system_rows.constraintNumber(
                            snapshot,
                            table.name,
                            constraint.name,
                        );
                        if (own != wanted) continue;
                        try system_text.writeConstraint(
                            out,
                            snapshot,
                            table,
                            constraint,
                            self.flag(1),
                        );
                        return self.written();
                    }
                }
                for (try self.triggers()) |*trigger| {
                    const constraint = &(trigger.trigger.constraint orelse continue);
                    if (try numberOfTrigger(snapshot, trigger) != wanted) continue;
                    try system_text.writeTriggerConstraint(out, constraint);
                    return self.written();
                }
                return .null_value;
            },
            .trigger => {
                for (try self.triggers()) |*own| {
                    if (own.number != wanted) continue;
                    try self.writeTrigger(&own.trigger);
                    return self.written();
                }
                return .null_value;
            },
            else => {},
        }
        const placed = snapshot.functions.getPtr(wanted) orelse {
            const listed = function_list.numbered(wanted) orelse return .null_value;
            return self.definitionOfListed(kind, &listed);
        };
        const function = placed.info;
        switch (kind) {
            .function => {
                if (function.aggregate != null) {
                    const text = "\"{s}\" is an aggregate function";
                    return refuse(self.db, "42809", text, .{placed.own});
                }
                try system_text.writeFunction(out, snapshot, placed);
            },
            .function_arguments, .function_identity => {
                const own_kind = system_text.kindOf(function);
                const defaults: system_text.Defaults =
                    if (kind == .function_identity) .left_out else .written;
                const all = function.declared;
                try system_text.writeParameters(out, snapshot, all, own_kind, defaults);
            },
            .function_result => {
                if (function.is_procedure) return .null_value;
                try system_text.writeResult(out, snapshot, function);
            },
            else => unreachable, // `answer` calls it for these.
        }
        return self.written();
    }

    fn definitionOfListed(
        self: *Call,
        kind: Kind,
        listed: *const function_list.Listed,
    ) (EvalError || Writer.Error)!Value {
        const out = &self.out.writer;
        switch (kind) {
            .function => {
                if (listed.kind == .aggregate) {
                    const text = "\"{s}\" is an aggregate function";
                    return refuse(self.db, "42809", text, .{listed.name});
                }
                return .null_value;
            },
            .function_arguments => try system_text.writeListedParameters(out, listed, .written),
            .function_identity => try system_text.writeListedParameters(out, listed, .left_out),
            .function_result => {
                if (listed.kind == .procedure) return .null_value;
                try system_text.writeListedResult(out, listed);
            },
            else => unreachable, // `answer` calls it for these.
        }
        return self.written();
    }

    fn triggers(self: *Call) EvalError![]const partition_system.Trigger {
        return partition_system.triggers(self.snapshot, self.arena) catch |err|
            evalError(self.db, Database.catalogError(err));
    }

    fn numberOfTrigger(
        snapshot: *Snapshot,
        trigger: *const partition_system.Trigger,
    ) Allocator.Error!u32 {
        const own = &trigger.trigger;
        return system_rows.constraintNumber(snapshot, own.table, own.name);
    }

    fn writeTrigger(
        self: *Call,
        trigger: *const StoredTrigger,
    ) (EvalError || Writer.Error)!void {
        const is_pretty = self.flag(1);
        system_text.writeTrigger(self.snapshot, &self.out.writer, trigger, is_pretty) catch |err|
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.WriteFailed => error.WriteFailed,
                else => evalError(self.db, Database.catalogError(err)),
            };
    }

    fn isVisible(self: *Call) Value {
        const wanted = self.numberAt(0);
        const snapshot = self.snapshot;
        if (snapshot.relations.getPtr(wanted)) |found| {
            return .{ .boolean = snapshot.isVisible(.relation, found.schema, found.own) };
        }
        if (snapshot.functions.getPtr(wanted)) |found| {
            return .{ .boolean = snapshot.isVisible(.function, found.schema, found.own) };
        }
        if (system_types.find(wanted) != null) return .{ .boolean = true };
        if (function_list.numbered(wanted) != null) return .{ .boolean = true };
        for (snapshot.types.values()) |*found| {
            if (found.number != wanted and found.array != wanted) continue;
            return .{ .boolean = snapshot.isVisible(.type, found.schema, found.own) };
        }
        return .null_value;
    }

    fn comment(self: *Call, wanted: u32, column: []const u8) EvalError!Value {
        const found = self.snapshot.relations.getPtr(wanted) orelse
            return self.otherComment(wanted);
        if (found.kind == .system or found.kind == .system_view) return .null_value;
        const text = self.snapshot.catalog.getComment(self.arena, found.name, column) catch |err|
            return evalError(self.db, Database.catalogError(err));
        return if (text) |own| .{ .text = own } else .null_value;
    }

    /// That of a function, a type and the like.
    fn otherComment(self: *Call, wanted: u32) EvalError!Value {
        const rows = self.snapshot.rowsOf(.pg_description) catch |err|
            return evalError(self.db, err);
        const columns = system_tables.tables[@backingInt(system_tables.Id.pg_description)].columns;
        const number = catalog.placeOf(columns, "objoid").?;
        const text = catalog.placeOf(columns, "description").?;
        for (rows) |row| if (row[number].integer == wanted) return row[text];
        return .null_value;
    }

    fn columnComment(self: *Call) EvalError!Value {
        const found = self.snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
        const place = self.numberAt(1);
        const name = switch (found.kind) {
            inline .table, .view => |own_kind| own: {
                if (place == 0 or place > own_kind.columns.len) return .null_value;
                break :own own_kind.columns[place - 1].name;
            },
            .composite => |composite| own: {
                if (place == 0 or place > composite.fields.len) return .null_value;
                break :own composite.fields[place - 1].name;
            },
            else => return .null_value,
        };
        return self.comment(self.numberAt(0), name);
    }

    fn size(self: *Call, part: @FieldType(Kind, "size")) EvalError!Value {
        const found = self.snapshot.relations.getPtr(self.numberAt(0)) orelse return .null_value;
        const pages = self.db.pages;
        var count: i64 = 0;
        switch (found.kind) {
            .table => |table| {
                if (part != .indexes) {
                    const root = table.data_root_page_id;
                    count += try executor.countLeafPages(self.arena, pages, root);
                }
                if (part == .indexes or part == .all) for (table.indexes) |*index| {
                    count += try executor.countLeafPages(self.arena, pages, index.root_page_id);
                };
            },
            .index => |index| if (part != .indexes) {
                count = try executor.countLeafPages(self.arena, pages, index.info.root_page_id);
            },
            .view, .sequence, .composite, .system, .system_view => {},
        }
        return .{ .integer = count * pages.filePageSize() };
    }

    /// Each unit up to 10 times the next one, as in PostgreSQL.
    fn writeSize(out: *Writer, bytes: f64) Writer.Error!void {
        const units = [_][]const u8{ "bytes", "kB", "MB", "GB", "TB", "PB" };
        var rest = bytes;
        for (units, 0..) |unit, i| {
            if (@abs(rest) < 10 * 1024 - 0.5 or i + 1 == units.len) {
                return out.print("{d} {s}", .{ @round(rest), unit });
            }
            rest /= 1024;
        }
    }
};
