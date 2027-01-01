//! The rows of the tables of `pg_catalog`, from the objects of a `system_catalog.Snapshot`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const access = @import("access.zig");
const activity = @import("../tx/activity.zig");
const Facts = activity.Facts;
const ast = @import("ast.zig");
const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Catalog = catalog.Catalog;
const ColumnInfo = catalog.ColumnInfo;
const Constraint = catalog.Constraint;
const predefined_role = @import("predefined_role.zig");
const ColumnStats = @import("stats.zig").ColumnStats;
const Domain = @import("domain.zig").Domain;
const default_privilege = @import("default_privilege.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const extension_mod = @import("extension.zig");
const function_list = @import("function_list.zig");
const graph_entries = @import("graph_entries.zig");
const index_rule = @import("index_rule.zig");
const IndexInfo = catalog.IndexInfo;
const Network = @import("network.zig").Network;
const own_cast = @import("own_cast.zig");
const partition = @import("partition.zig");
const partition_alter = @import("partition_alter.zig");
const partition_system = @import("partition_system.zig");
const path_text = @import("path_text.zig");
const Shown = path_text.Shown;
const policy = @import("policy.zig");
const polymorphic = @import("polymorphic.zig");
const privilege = @import("privilege.zig");
const range = @import("range.zig");
const role_mod = @import("role.zig");
const schema_mod = @import("schema.zig");
const stored_setting = @import("stored_setting.zig");
const Definition = @import("../config/manager.zig").Definition;
const SettingShown = @import("../config/shown.zig").Shown;
const settings = @import("../config/parameters.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const system_catalog = @import("system_catalog.zig");
const Counter = system_catalog.Counter;
const Relation = system_catalog.Relation;
const Schema = system_catalog.Schema;
const Snapshot = system_catalog.Snapshot;
const system_dependency = @import("system_dependency.zig");
const system_operators = @import("system_operators.zig");
const system_tables = @import("system_tables.zig");
const Id = system_tables.Id;
const system_text = @import("system_text.zig");
const system_types = @import("system_types.zig");
const time_zone = @import("time_zone.zig");
const replication_rows = @import("replication_rows.zig");
const time_zone_abbreviations = @import("time_zone_abbreviations.zig");
const typing = @import("typing.zig");
const usage_rows = @import("usage_rows.zig");
const Value = @import("executor.zig").Value;

/// The arena of the snapshot owns the result.
pub fn make(snapshot: *Snapshot, id: Id) EngineError![]const []const Value {
    var rows: Rows = .{ .snapshot = snapshot, .arena = snapshot.arena.allocator() };
    rows.fill(id) catch |err| return Database.catalogError(err);
    return rows.list.items;
}

pub const Rows = struct {
    snapshot: *Snapshot,
    arena: Allocator,
    list: std.ArrayList([]const Value) = .empty,
    bounds: partition_system.Bounds = .{},

    fn fill(self: *Rows, id: Id) !void {
        switch (id) {
            .pg_am => try self.addAccessMethods(),
            .pg_opclass => try self.addOperatorClasses(),
            .pg_opfamily => try self.addOperatorFamilies(),
            .pg_attrdef => try self.addDefaults(),
            .pg_attribute => try self.addAttributes(),
            .pg_auth_members => try self.addMembers(),
            .pg_class => try self.addClasses(),
            .pg_collation => try self.addCollations(),
            .pg_constraint => try self.addConstraints(),
            .pg_database => try self.addDatabase(),
            .pg_default_acl => try self.addDefaultPrivileges(),
            .pg_depend => try self.addDependencies(),
            .pg_db_role_setting => try self.addStoredSettings(),
            .pg_description => try self.addDescriptions(),
            .pg_enum => try self.addLabels(),
            .pg_extension => try self.addExtensions(),
            .pg_index => try self.addIndexes(),
            .pg_language => try self.addLanguages(),
            .pg_inherits => try self.addParents(),
            .pg_locks => try self.addLocks(),
            .pg_partitioned_table => try self.addPartitionedTables(),
            .pg_namespace => try self.addSchemas(),
            .pg_policy => try self.addPolicies(),
            .pg_cursors => try self.addCursors(),
            .pg_prepared_statements => try self.addPreparedStatements(),
            .pg_proc => try self.addFunctions(),
            .pg_range => try self.addRanges(),
            .pg_init_privs => try self.addFirstPrivileges(),
            .pg_rewrite => try self.addRules(),
            .pg_authid => try self.addRoles(.pg_authid),
            .pg_roles => try self.addRoles(.pg_roles),
            .pg_sequence => try self.addSequences(),
            .pg_file_settings => try self.addFileLines(),
            .pg_settings => try self.addSettings(),
            .pg_stat_activity => try self.addSessions(),
            .pg_stat_all_indexes => try usage_rows.addIndexes(self),
            .pg_stat_all_tables => try usage_rows.addTables(self),
            .pg_stat_archiver => try usage_rows.addArchive(self),
            .pg_stat_bgwriter => try usage_rows.addWriter(self),
            .pg_stat_database => try usage_rows.addDatabase(self),
            .pg_stat_replication => try replication_rows.addFollowers(self),
            .pg_stat_wal_receiver => try replication_rows.addReceiver(self),
            .pg_stat_xact_all_tables => try usage_rows.addTablesOfTransaction(self),
            .pg_stats => try self.addColumnStatistics(),
            .pg_timezone_abbrevs, .pg_timezone_names => try self.addTimeZones(id),
            .pg_tablespace => {
                const names = [_][]const u8{ "pg_default", "pg_global" };
                for (names, system_catalog.first_tablespace..) |name, number| {
                    try self.add(.pg_tablespace, .{
                        .oid = number,
                        .spcname = name,
                        .spcowner = system_catalog.owner,
                        .spcacl = try self.privilegesOf(.tablespace, "", name),
                    });
                }
            },
            .pg_trigger => try self.addTriggers(),
            .pg_type => try self.addTypes(),
            .pg_aggregate => for (self.snapshot.functions.values()) |*function| {
                const own = &(function.info.aggregate orelse continue);
                try self.addAggregate(function.number, function.info, own);
            },
            .pg_cast => for (try own_cast.all(&self.snapshot.catalog, self.arena)) |own| {
                const entry = try own_cast.entryName(self.arena, own.source, own.target);
                try self.add(.pg_cast, .{
                    .oid = try self.snapshot.numberFor("cast", entry, ""),
                    .castsource = self.snapshot.typeNumber(own.source),
                    .casttarget = self.snapshot.typeNumber(own.target),
                    .castfunc = self.functionNumber(own.function, ""),
                    .castcontext = try self.arena.dupe(u8, &.{@backingInt(own.context)}),
                    .castmethod = try self.arena.dupe(u8, &.{@backingInt(own.method)}),
                });
            },
            // There are no such objects here.
            .pg_amop,
            .pg_amproc,
            .pg_conversion,
            .pg_event_trigger,
            .pg_parameter_acl,
            .pg_foreign_data_wrapper,
            .pg_foreign_server,
            .pg_foreign_table,
            .pg_largeobject,
            .pg_largeobject_metadata,
            .pg_operator,
            .pg_publication,
            .pg_publication_namespace,
            .pg_publication_rel,
            .pg_seclabel,
            .pg_shdepend,
            .pg_shdescription,
            .pg_shseclabel,
            .pg_statistic_ext,
            .pg_subscription,
            .pg_subscription_rel,
            .pg_transform,
            .pg_ts_config,
            .pg_ts_config_map,
            .pg_ts_dict,
            .pg_ts_parser,
            .pg_ts_template,
            .pg_user_mapping,
            => {},
        }
    }

    /// Adds a row. `fields` has the columns that are not NULL, 0, false or empty. A field without a
    /// value is for another table that is made in the same place.
    pub fn add(self: *Rows, comptime id: Id, fields: anytype) Allocator.Error!void {
        const table = &system_tables.tables[@backingInt(id)];
        const Fields = @TypeOf(fields);
        comptime {
            @setEvalBranchQuota(20_000);
            for (@typeInfo(Fields).@"struct".field_names) |name| {
                if (@FieldType(Fields, name) == void) continue;
                if (catalog.placeOf(table.columns, name) == null) @compileError(name);
            }
        }
        const values = try self.arena.alloc(Value, table.columns.len);
        inline for (table.columns, table.nullable, values) |column, is_nullable, *value| {
            value.* = if (@hasField(Fields, column.name))
                try self.valueOf(@field(fields, column.name))
            else if (is_nullable)
                .null_value
            else
                emptyValue(&column);
        }
        try self.list.append(self.arena, values);
    }

    /// A constraint that is no foreign key has a blank in the place of the actions of one.
    fn emptyValue(column: *const ColumnInfo) Value {
        return switch (column.column_type) {
            .integer => .{ .integer = 0 },
            .real => .{ .real = 0 },
            .boolean => .{ .boolean = false },
            .text => .{ .text = if (std.mem.startsWith(u8, column.name, "conf")) " " else "" },
            .blob => .{ .blob = "" },
            .array => .{ .array = &.{} },
            else => .null_value,
        };
    }

    fn valueOf(self: *Rows, from: anytype) Allocator.Error!Value {
        const From = @TypeOf(from);
        if (From == Value) return from;
        switch (@typeInfo(From)) {
            .int, .comptime_int => return .{ .integer = @intCast(from) },
            .float, .comptime_float => return .{ .real = from },
            .bool => return .{ .boolean = from },
            .optional => return if (from) |value| self.valueOf(value) else .null_value,
            .@"enum" => return .{ .integer = @backingInt(from) },
            .pointer => |pointer| {
                if (From == []const Value) return .{ .array = from };
                if (pointer.size == .one) return .{ .text = from };
                if (pointer.child == u8) return .{ .text = from };
                const elements = try self.arena.alloc(Value, from.len);
                for (elements, from) |*to, element| to.* = try self.valueOf(element);
                return .{ .array = elements };
            },
            else => comptime unreachable,
        }
    }

    /// The list of an object, or null for one that is as it was in the beginning.
    fn privilegesOf(
        self: *Rows,
        kind: privilege.Kind,
        owner: []const u8,
        name: []const u8,
    ) !?[]const []const u8 {
        const place: privilege.Place = .{ .kind = kind, .owner = owner, .name = name };
        const known = try self.snapshot.privilegesOf(&place) orelse return null;
        const list = try self.shownList(&place, &known);
        return if (list.untouched == null) try list.texts(self.arena) else null;
    }

    /// The schema `public` belongs to the role that stands for the owner of the database, if no
    /// statement has given it to another one.
    fn shownList(
        self: *Rows,
        place: *const privilege.Place,
        list: *const privilege.List,
    ) Allocator.Error!privilege.List {
        const is_public = place.kind == .schema and std.mem.eql(u8, place.name, "public");
        if (!is_public or !std.mem.eql(u8, list.owner, system_catalog.own_name)) return list.*;
        var shown = list.*;
        shown.items = try list.items.clone(self.arena);
        try shown.moveTo(self.arena, predefined_role.database_owner);
        return shown;
    }

    fn viewOptions(self: *Rows, options: ast.ViewOptions) Allocator.Error!?[]const []const u8 {
        var texts: std.ArrayList([]const u8) = .empty;
        inline for (.{ "security_barrier", "security_invoker" }) |name| {
            switch (@field(options, name)) {
                .usual => {},
                .off => try texts.append(self.arena, name ++ "=false"),
                .on => try texts.append(self.arena, name ++ "=true"),
            }
        }
        switch (options.check) {
            .none => {},
            .local => try texts.append(self.arena, "check_option=local"),
            .cascaded => try texts.append(self.arena, "check_option=cascaded"),
        }
        return if (texts.items.len > 0) texts.items else null;
    }

    fn indexOptions(self: *Rows, info: *const catalog.IndexInfo) !?[]const []const u8 {
        if (info.entries() != .graph or info.isIdle()) return null;
        var texts: std.ArrayList([]const u8) = .empty;
        const options = try graph_entries.optionsOf(self.snapshot.catalog.pages, info);
        for (graph_entries.unusualOptions(options)) |option| {
            const name, const value = option orelse continue;
            const text = try std.fmt.allocPrint(self.arena, "{s}={d}", .{ name, value });
            try texts.append(self.arena, text);
        }
        return if (texts.items.len > 0) texts.items else null;
    }

    /// The number of the owner of an object.
    fn ownerOf(self: *Rows, kind: privilege.Kind, name: []const u8) !u32 {
        const place: privilege.Place = .{ .kind = kind, .name = name };
        const known = try self.snapshot.privilegesOf(&place) orelse return system_catalog.owner;
        const list = try self.shownList(&place, &known);
        return system_text.roleNamed(self.snapshot, list.owner) orelse system_catalog.owner;
    }

    // ── Relations ──

    fn addClasses(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| switch (relation.kind) {
            .table => try self.addTableClass(relation),
            .index => |index| try self.add(.pg_class, .{
                .oid = relation.number,
                .reltuples = try self.entryCount(index.table.name, index.info),
                .relname = relation.own,
                .relnamespace = relation.schema,
                .relowner = try self.ownerOf(.table, index.table.name),
                .relam = methodNumber(index.info),
                .relfilenode = index.info.root_page_id,
                .relkind = if (index.table.isPartitioned()) "I" else "i",
                .relispartition = index.info.parent.len > 0,
                .relhassubclass = index.table.isPartitioned() and try self.isDivided(index.table),
                .relpersistence = self.persistenceOf(relation),
                .relreplident = "n",
                .relnatts = index.info.columnCount() + index.info.included_columns.len,
                .relispopulated = true,
                .reloptions = try self.indexOptions(index.info),
            }),
            .view => |view| try self.add(.pg_class, .{
                .oid = relation.number,
                .relname = relation.own,
                .relnamespace = relation.schema,
                .reltype = relation.row_type,
                .relowner = try self.ownerOf(.table, relation.name),
                .relkind = "v",
                .relpersistence = self.persistenceOf(relation),
                .relreplident = "n",
                .relnatts = view.columns.len,
                // PostgreSQL keeps the query of a view as a rule.
                .relhasrules = true,
                .relhastriggers = try self.hasTriggers(relation.name),
                .relispopulated = true,
                .relacl = try self.privilegesOf(.table, "", relation.name),
                .reloptions = try self.viewOptions(view.info.options),
            }),
            .sequence => try self.add(.pg_class, .{
                .oid = relation.number,
                .relname = relation.own,
                .relnamespace = relation.schema,
                .relowner = try self.ownerOf(.sequence, relation.name),
                .relkind = "S",
                .relpersistence = self.persistenceOf(relation),
                .relreplident = "n",
                .relnatts = 3,
                .reltuples = 1.0,
                .relispopulated = true,
                .relacl = try self.privilegesOf(.sequence, "", relation.name),
            }),
            .composite => |composite| try self.add(.pg_class, .{
                .oid = relation.number,
                .relname = relation.own,
                .relnamespace = relation.schema,
                .reltype = relation.row_type,
                .relowner = try self.ownerOf(.type, relation.name),
                .relkind = "c",
                .relpersistence = "p",
                .relreplident = "n",
                .relnatts = composite.fields.len,
                .relispopulated = true,
            }),
            .system_view => |view| try self.add(.pg_class, .{
                .oid = relation.number,
                .relname = relation.own,
                .relnamespace = relation.schema,
                .relowner = system_catalog.owner,
                .relkind = "v",
                .relpersistence = "p",
                .relreplident = "n",
                .relnatts = view.columns.len,
                .relispopulated = true,
            }),
            .system => |table| try self.add(.pg_class, .{
                .oid = relation.number,
                .relname = relation.own,
                .relnamespace = relation.schema,
                .relowner = system_catalog.owner,
                .relam = heap,
                .reltuples = -1.0,
                .relkind = if (table.isView()) "v" else "r",
                .relpersistence = "p",
                .relreplident = "n",
                .relnatts = table.columns.len,
                .relispopulated = true,
            }),
        };
    }

    fn persistenceOf(self: *const Rows, relation: *const Relation) []const u8 {
        const own_schema = self.snapshot.temporarySchema() orelse return "p";
        return if (relation.schema == own_schema) "t" else "p";
    }

    /// Of an index, or -1 if nobody knows.
    fn entryCount(self: *const Rows, table: []const u8, index: *const IndexInfo) !f64 {
        if (index.condition.len > 0 or index.index_type == .gin) return -1;
        const found = try self.snapshot.catalog.getTableStats(table) orelse return -1;
        return @floatFromInt(found.row_count);
    }

    fn addTableClass(self: *Rows, relation: *const Relation) !void {
        const table = relation.kind.table;
        const statistics = try self.snapshot.catalog.getTableStats(table.name);
        var checks_count: usize = 0;
        for (table.constraints) |constraint| {
            checks_count += @intFromBool(constraint.rule == .check);
        }
        const has_keys = for (table.constraints) |constraint| {
            if (constraint.rule == .foreign_key) break true;
        } else table.children.len > 0;
        try self.add(.pg_class, .{
            .oid = relation.number,
            .relname = relation.own,
            .relnamespace = relation.schema,
            .reltype = relation.row_type,
            .relowner = try self.ownerOf(.table, table.name),
            .relam = if (table.isPartitioned()) @as(u32, 0) else heap,
            .relfilenode = table.data_root_page_id,
            .reltuples = if (statistics) |found| @as(f64, @floatFromInt(found.row_count)) else -1,
            .relpages = if (statistics) |found| found.page_count else 0,
            .relkind = if (table.isView()) "m" else if (table.isPartitioned()) "p" else "r",
            .relispartition = table.isPartition(),
            .relhassubclass = try self.isDivided(table),
            .relpartbound = try self.bounds.textOf(self.arena, self.snapshot, table),
            .relpersistence = self.persistenceOf(relation),
            .relreplident = "d",
            .relhasindex = table.indexes.len + table.idle_indexes.len > 0,
            .relnatts = table.columns.len,
            .relchecks = checks_count,
            // As in PostgreSQL, a foreign key is kept by triggers.
            .relhastriggers = has_keys or try self.hasTriggers(table.name),
            .relrowsecurity = try self.snapshot.catalog.isRLSEnabled(table.name),
            .relhasrules = table.isView(),
            .relispopulated = table.is_filled orelse true,
            .relacl = try self.privilegesOf(.table, "", table.name),
        });
    }

    /// Whether a table has partitions.
    fn isDivided(self: *Rows, table: *const catalog.TableInfo) !bool {
        if (!table.isPartitioned()) return false;
        return (try partition.list(&self.snapshot.catalog, self.arena, table.name)).len > 0;
    }

    /// The parents of the partitions, and those of their indexes.
    fn addParents(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| {
            const name = switch (relation.kind) {
                .table => |table| table.parent,
                .index => |index| index.info.parent,
                else => continue,
            };
            if (name.len == 0) continue;
            const parent = self.snapshot.findRelation(name) orelse continue;
            try self.add(.pg_inherits, .{
                .inhrelid = relation.number,
                .inhparent = parent.number,
                .inhseqno = 1,
            });
        }
    }

    fn addPartitionedTables(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .table or !relation.kind.table.isPartitioned()) continue;
            const table = relation.kind.table;
            const partitioning = &table.partitioning.?;
            const partitions = try partition.list(&self.snapshot.catalog, self.arena, table.name);
            const has_default = partitions.len > 0 and
                partitions[partitions.len - 1].bound == .default;
            const number = if (has_default)
                self.snapshot.findRelation(partitions[partitions.len - 1].name)
            else
                null;
            const own: Relation.Index =
                .{ .info = &partitioning.key, .table = table, .table_number = relation.number };
            const parts = try self.partsOf(own);
            try self.add(.pg_partitioned_table, .{
                .partrelid = relation.number,
                .partstrat = switch (partitioning.strategy) {
                    .range => "r",
                    .list => "l",
                    .hash => "h",
                },
                .partnatts = partitioning.key.columnCount(),
                .partdefid = if (number) |found| found.number else 0,
                .partattrs = parts.places,
                .partclass = parts.classes,
                .partcollation = parts.collations,
                .partexprs = if (partitioning.key.expressions.len > 0)
                    try self.expressionsOf(&partitioning.key)
                else
                    null,
            });
        }
    }

    fn hasTriggers(self: *Rows, name: []const u8) !bool {
        return (try self.snapshot.catalog.triggersOf(self.arena, name)).len > 0;
    }

    fn addAttributes(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| switch (relation.kind) {
            .table => |table| for (table.columns, 1..) |*column, number| {
                const identity = column.numbering.identity;
                try self.addAttribute(relation.number, number, column.name, .ofColumn(column), .{
                    .is_not_null = column.flags.not_null,
                    .has_default = system_text.hasDefault(column),
                    .identity = if (identity) |kind| switch (kind) {
                        .always => "a",
                        .by_default => "d",
                    } else "",
                    .generated = if (column.flags.is_generated) "s" else "",
                    .privileges = try self.privilegesOf(.column, table.name, column.name),
                    .is_inherited = table.isPartition(),
                });
            },
            .composite => |composite| for (composite.fields, 1..) |*field, number| {
                try self.addAttribute(relation.number, number, field.name, field.type, .{});
            },
            .index => |index| {
                const info = index.info;
                const columns = try self.indexColumns(index);
                for (columns.names, columns.types, 1..) |name, column_type, number| {
                    try self.addAttribute(relation.number, number, name, column_type, .{});
                }
                for (info.included_columns, info.columnCount() + 1..) |name, number| {
                    const place = index.table.columnIndex(name) orelse continue;
                    const column = &index.table.columns[place];
                    try self.addAttribute(relation.number, number, name, .ofColumn(column), .{});
                }
            },
            .view => |view| {
                const defaults =
                    try self.snapshot.catalog.viewDefaults(self.arena, relation.name);
                for (view.columns, 1..) |*column, number| {
                    const has_default = for (defaults) |default| {
                        if (std.mem.eql(u8, default.name, column.name)) break true;
                    } else false;
                    try self.addAttribute(relation.number, number, column.name, column.type, .{
                        .has_default = has_default,
                        .privileges = try self.privilegesOf(.column, relation.name, column.name),
                    });
                }
            },
            .sequence => {
                const number = relation.number;
                const bigint: cast.Target = .{ .column_type = .integer };
                try self.addAttribute(number, 1, "last_value", bigint, .{ .is_not_null = true });
                try self.addAttribute(number, 2, "log_cnt", bigint, .{ .is_not_null = true });
                const boolean: cast.Target = .{ .column_type = .boolean };
                try self.addAttribute(number, 3, "is_called", boolean, .{ .is_not_null = true });
            },
            .system_view => |view| {
                var tree: ast.AstArena = .init(self.arena); // Goes with the arena.
                const source = self.snapshot.db.typeSource();
                const columns = try typing.columnsOfView(&tree, source, view.name);
                for (columns, 1..) |column, i| {
                    try self.addAttribute(relation.number, i, column.name, column.type, .{});
                }
            },
            .system => |table| for (table.columns, table.nullable, 1..) |*column, can_be_null, i| {
                try self.addAttribute(relation.number, i, column.name, .ofColumn(column), .{
                    .is_not_null = !can_be_null,
                });
            },
        };
    }

    const AttributeFlags = struct {
        is_not_null: bool = false,
        has_default: bool = false,
        identity: []const u8 = "",
        generated: []const u8 = "",
        privileges: ?[]const []const u8 = null,
        is_inherited: bool = false,
    };

    fn addAttribute(
        self: *Rows,
        relation: u32,
        number: usize,
        name: []const u8,
        target: cast.Target,
        flags: AttributeFlags,
    ) !void {
        // PostgreSQL gives a view a TEXT where nothing says what a value is.
        const found = self.snapshot.typeNumber(target);
        const type_number = if (found == 0) system_types.text else found;
        const shape: Shape = if (found == 0) .of(found) else .ofValues(self.snapshot, target);
        const is_domain = target.modifier.domain != null;
        try self.add(.pg_attribute, .{
            .attrelid = relation,
            .attname = name,
            .atttypid = type_number,
            .attlen = shape.size,
            .attnum = number,
            .attcacheoff = -1,
            .atttypmod = if (is_domain) -1 else system_types.limitsOf(target),
            .attndims = @intFromBool(target.column_type == .array and !target.isVector() and
                !is_domain),
            .attbyval = shape.is_by_value,
            .attalign = shape.alignment,
            .attstorage = shape.storage,
            .attnotnull = flags.is_not_null,
            .atthasdef = flags.has_default,
            .attidentity = flags.identity,
            .attgenerated = flags.generated,
            .attislocal = !flags.is_inherited,
            .attinhcount = @intFromBool(flags.is_inherited),
            .attstattarget = -1,
            .attcollation = shape.collation,
            .attacl = flags.privileges,
        });
    }

    fn addDefaults(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind == .view) try self.addViewDefaults(relation);
            if (relation.kind != .table) continue;
            const table = relation.kind.table;
            for (table.columns, 1..) |*column, number| {
                const text = try system_text.defaultOf(self.snapshot, table, column) orelse
                    continue;
                try self.add(.pg_attrdef, .{
                    .oid = try self.snapshot.numberFor("default", table.name, column.name),
                    .adrelid = relation.number,
                    .adnum = number,
                    .adbin = text,
                });
            }
        }
    }

    fn addViewDefaults(self: *Rows, view: *const Relation) !void {
        for (try self.snapshot.catalog.viewDefaults(self.arena, view.name)) |default| {
            for (view.kind.view.columns, 1..) |*column, number| {
                if (!std.mem.eql(u8, column.name, default.name)) continue;
                try self.add(.pg_attrdef, .{
                    .oid = try self.snapshot.numberFor("default", view.name, column.name),
                    .adrelid = view.number,
                    .adnum = number,
                    .adbin = try system_text.defaultText(self.snapshot, default.value, column.type),
                });
            }
        }
    }

    // ── Indexes and constraints ──

    fn addIndexes(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .index) continue;
            const table = relation.kind.index.table;
            const index = relation.kind.index.info;
            const parts = try self.partsOf(relation.kind.index);
            const constraint = table.constraintOf(index);
            const is_deferrable = if (constraint) |found| found.flags.is_deferrable else false;
            try self.add(.pg_index, .{
                .indexrelid = relation.number,
                .indrelid = relation.kind.index.table_number,
                .indnatts = parts.places.len,
                .indnkeyatts = index.columnCount(),
                .indisunique = index.is_unique,
                .indnullsnotdistinct = index.are_nulls_equal,
                .indisprimary = if (constraint) |found| found.rule == .primary_key else false,
                .indisexclusion = if (constraint) |found| found.rule == .exclusion else false,
                .indimmediate = !is_deferrable,
                .indisvalid = index.state == .valid,
                .indisready = index.state == .valid or index.root_page_id == 0,
                .indislive = true,
                .indkey = parts.places,
                .indcollation = parts.collations,
                .indclass = parts.classes,
                .indoption = parts.options,
                .indexprs = if (index.expressions.len > 0)
                    try self.expressionsOf(index)
                else
                    null,
                .indpred = try self.conditionOf(index),
            });
        }
    }

    /// What an index has for its columns. Those in INCLUDE have only a place.
    const Parts = struct {
        places: []const u32,
        collations: []const u32,
        classes: []const u32,
        options: []const u32,
    };

    fn partsOf(self: *Rows, own: Relation.Index) !Parts {
        const index = own.info;
        const columns = try self.indexColumns(own);
        const key_count = index.columnCount();
        const places = try self.arena.alloc(u32, key_count + index.included_columns.len);
        for (places[0..key_count], 0..) |*place, i| place.* = switch (index.partAt(i)) {
            .column => |column| column + 1,
            .expression => 0,
        };
        for (places[key_count..], index.included_columns) |*place, name| {
            place.* = (own.table.columnIndex(name) orelse 0) + 1;
        }
        const collations = try self.arena.alloc(u32, key_count);
        const classes = try self.arena.alloc(u32, key_count);
        const options = try self.arena.alloc(u32, key_count);
        for (collations, classes, options, 0..) |*collation, *class, *option, i| {
            const type_number = self.snapshot.typeNumber(columns.types[i]);
            collation.* = Shape.of(type_number).collation;
            const method = index.index_type;
            class.* = if (index.classAt(i)) |name|
                (system_operators.find(method, name) orelse continue).number
            else
                system_operators.numberFor(method, type_number);
            const order = index.orderAt(i);
            option.* = @as(u32, @intFromBool(order.is_descending)) |
                @as(u32, @intFromBool(order.has_nulls_first)) << 1;
        }
        return .{
            .places = places,
            .collations = collations,
            .classes = classes,
            .options = options,
        };
    }

    fn expressionsOf(self: *Rows, index: *const catalog.IndexInfo) Allocator.Error![]const u8 {
        const texts = try self.arena.dupe([]const u8, index.expressions);
        for (texts) |*text| {
            text.* = try path_text.of(self.snapshot, self.arena, text.*, .expression);
        }
        return std.mem.join(self.arena, ", ", texts);
    }

    fn conditionOf(self: *Rows, index: *const catalog.IndexInfo) Allocator.Error!?[]const u8 {
        if (index.condition.len == 0) return null;
        var text: std.Io.Writer.Allocating = .init(self.arena);
        const shown: Shown = .{ .snapshot = self.snapshot, .sql = index.condition };
        system_text.writeCondition(&text.writer, shown, false) catch return error.OutOfMemory;
        return text.written();
    }

    const IndexColumns = struct { names: []const []const u8, types: []const cast.Target };

    /// The columns of an index without the included ones.
    fn indexColumns(self: *Rows, index: Relation.Index) EngineError!IndexColumns {
        const db = self.snapshot.db;
        const rule: *index_rule.Rule = try .open(db, index.table, index.info);
        defer rule.release();
        const types = try self.arena.alloc(cast.Target, rule.expressions.len);
        for (types, rule.expressions, 0..) |*target, expression, i| {
            target.* = if (expression) |typed|
                typed.type
            else
                .ofColumn(&index.table.columns[index.info.columnAt(i)]);
        }
        const names = try index_rule.columnNames(self.arena, index.table, index.info, rule);
        return .{ .names = names, .types = types };
    }

    fn addConstraints(self: *Rows) !void {
        for (self.snapshot.types.values()) |*own| {
            if (own.kind != .domain) continue;
            for (own.kind.domain.checks) |*check| try self.add(.pg_constraint, .{
                .oid = try domainCheckNumber(self.snapshot, own.name, check.name),
                .conname = check.name,
                .connamespace = own.schema,
                .contype = "c",
                .convalidated = !check.is_not_valid,
                .contypid = own.number,
                .conislocal = true,
                .conbin = check.sql,
            });
        }
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .table) continue;
            const table = relation.kind.table;
            for (table.constraints) |*constraint| {
                try self.addConstraint(relation, constraint);
            }
        }
        for (try partition_system.triggers(self.snapshot, self.arena)) |*own| {
            if (own.trigger.constraint != null) try self.addTriggerConstraint(&own.trigger);
        }
    }

    fn addTriggerConstraint(self: *Rows, trigger: *const StoredTrigger) !void {
        const relation = self.snapshot.findRelation(trigger.table) orelse return;
        const flags = trigger.constraint.?.flags;
        try self.add(.pg_constraint, .{
            .oid = try constraintNumber(self.snapshot, trigger.table, trigger.name),
            .conname = trigger.name,
            .connamespace = relation.schema,
            .contype = "t",
            .condeferrable = flags.is_deferrable,
            .condeferred = flags.is_deferred,
            .convalidated = true,
            .conrelid = relation.number,
            .conislocal = true,
            .connoinherit = true,
        });
    }

    fn addConstraint(
        self: *Rows,
        relation: *const Relation,
        constraint: *const Constraint,
    ) !void {
        const snapshot = self.snapshot;
        const table = relation.kind.table;
        const number = try constraintNumber(snapshot, table.name, constraint.name);
        const flags = constraint.flags;
        const origin = try self.originOf(table, constraint);
        const is_inherited = origin != 0;
        switch (constraint.rule) {
            .primary_key, .unique, .exclusion => {
                const index = for (table.indexes) |*index| {
                    if (table.isNamedLike(index, constraint.name)) break index;
                } else return;
                try self.add(.pg_constraint, .{
                    .oid = number,
                    .conname = constraint.name,
                    .connamespace = relation.schema,
                    .contype = switch (constraint.rule) {
                        .primary_key => "p",
                        .unique => "u",
                        else => "x",
                    },
                    .condeferrable = flags.is_deferrable,
                    .condeferred = flags.is_deferred,
                    .convalidated = true,
                    .conrelid = relation.number,
                    .conindid = snapshot.findRelation(index.index_name).?.number,
                    .conislocal = !is_inherited,
                    .coninhcount = @intFromBool(is_inherited),
                    .conparentid = origin,
                    .connoinherit = !is_inherited,
                    .conkey = try self.placesIn(index),
                });
            },
            .check => |sql| try self.add(.pg_constraint, .{
                .oid = number,
                .conname = constraint.name,
                .connamespace = relation.schema,
                .contype = "c",
                .convalidated = !flags.is_not_valid,
                .conrelid = relation.number,
                // PostgreSQL does not say from where, as for the others.
                .conislocal = !is_inherited,
                .coninhcount = @intFromBool(is_inherited),
                .conkey = try system_text.columnsIn(self.arena, table, sql),
                .conbin = sql,
            }),
            .foreign_key => |*key| {
                const parent = snapshot.findRelation(key.parent) orelse return;
                if (parent.kind != .table) return;
                const places = try self.placesOf(parent.kind.table, key.parent_columns);
                try self.add(.pg_constraint, .{
                    .oid = number,
                    .conname = constraint.name,
                    .connamespace = relation.schema,
                    .contype = "f",
                    .condeferrable = flags.is_deferrable,
                    .condeferred = flags.is_deferred,
                    .convalidated = !flags.is_not_valid,
                    .conrelid = relation.number,
                    .conindid = indexWith(snapshot, parent.kind.table, places),
                    .confrelid = parent.number,
                    .confupdtype = actionLetter(key.on_update),
                    .confdeltype = actionLetter(key.on_delete),
                    .confmatchtype = if (key.is_full) "f" else "s",
                    .confdelsetcols = if (key.cleared_columns.len > 0)
                        try self.placesOf(table, key.cleared_columns)
                    else
                        null,
                    .conislocal = !is_inherited,
                    .coninhcount = @intFromBool(is_inherited),
                    .conparentid = origin,
                    .connoinherit = !is_inherited and !table.isPartitioned(),
                    .conkey = try self.placesOf(table, key.columns),
                    .confkey = places,
                });
            },
        }
    }

    /// The constraint of the parent that a partition has one from, or 0.
    fn originOf(
        self: *Rows,
        table: *const catalog.TableInfo,
        constraint: *const Constraint,
    ) !u32 {
        if (!table.isPartition()) return 0;
        const parent = self.snapshot.findRelation(table.parent) orelse return 0;
        const origin = partition_alter.originOf(parent.kind.table, table, constraint);
        const found = origin orelse return 0;
        return constraintNumber(self.snapshot, parent.kind.table.name, found.name);
    }

    /// The numbers of columns, which begin at 1.
    fn placesOf(
        self: *Rows,
        table: *const catalog.TableInfo,
        names: []const []const u8,
    ) Allocator.Error![]const u16 {
        const places = try self.arena.alloc(u16, names.len);
        for (places, names) |*place, name| place.* = (table.columnIndex(name) orelse 0) + 1;
        return places;
    }

    /// Those of an index, with 0 for an expression.
    fn placesIn(self: *Rows, index: *const catalog.IndexInfo) Allocator.Error![]const u16 {
        const places = try self.arena.alloc(u16, index.columnCount());
        for (places, 0..) |*place, i| place.* = switch (index.partAt(i)) {
            .column => |column| column + 1,
            .expression => 0,
        };
        return places;
    }

    /// The index that a foreign key needs in the other table.
    fn indexWith(
        snapshot: *const Snapshot,
        table: *const catalog.TableInfo,
        places: []const u16,
    ) u32 {
        for (table.indexes) |*index| {
            if (!index.allowsOne() or !index.isPlain()) continue;
            if (index.columnCount() != places.len) continue;
            const has_all = for (places) |place| {
                if (!index.hasColumn(place - 1)) break false;
            } else true;
            if (has_all) return snapshot.findRelation(index.index_name).?.number;
        }
        return 0;
    }

    fn actionLetter(action: ast.ForeignKeyAction) []const u8 {
        return switch (action) {
            .no_action => "a",
            .restrict => "r",
            .cascade => "c",
            .set_null => "n",
            .set_default => "d",
        };
    }

    // ── Sequences ──

    fn addSequences(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .sequence) continue;
            const sequence = &relation.kind.sequence.sequence;
            try self.add(.pg_sequence, .{
                .seqrelid = relation.number,
                .seqtypid = @as(u32, switch (sequence.type) {
                    .smallint => system_types.int2,
                    .integer => system_types.int4,
                    .bigint => system_types.int8,
                }),
                .seqstart = sequence.start,
                .seqincrement = sequence.increment,
                .seqmax = sequence.max,
                .seqmin = sequence.min,
                .seqcache = 1,
                .seqcycle = sequence.cycles,
            });
        }
    }

    /// What a partition has from its parent goes with either of the two.
    fn addPartitionDependencies(self: *Rows) !void {
        const class_table = numberOfTable(.pg_class);
        for (self.snapshot.relations.values()) |*relation| switch (relation.kind) {
            .table => |table| {
                const parent = self.snapshot.findRelation(table.parent) orelse continue;
                try self.add(.pg_depend, .{
                    .classid = class_table,
                    .objid = relation.number,
                    .refclassid = class_table,
                    .refobjid = parent.number,
                    .deptype = "a",
                });
                for (table.constraints) |*constraint| {
                    const origin = try self.originOf(table, constraint);
                    if (origin == 0) continue;
                    const number =
                        try constraintNumber(self.snapshot, table.name, constraint.name);
                    try self.addPart(.pg_constraint, number, origin, relation.number);
                }
            },
            .index => |index| {
                const parent = self.snapshot.findRelation(index.info.parent) orelse continue;
                try self.addPart(.pg_class, relation.number, parent.number, index.table_number);
            },
            else => {},
        };
        for (try partition_system.triggers(self.snapshot, self.arena)) |*own| {
            if (own.parent == 0) continue;
            const table = self.snapshot.findRelation(own.trigger.table).?.number;
            try self.addPart(.pg_trigger, own.number, own.parent, table);
        }
    }

    fn addPart(self: *Rows, id: Id, number: u32, parent: u32, table: u32) !void {
        for (
            [_]Id{ id, .pg_class },
            [_]u32{ parent, table },
            [_][]const u8{ "P", "S" },
        ) |class, needed, kind| try self.add(.pg_depend, .{
            .classid = numberOfTable(id),
            .objid = number,
            .refclassid = numberOfTable(class),
            .refobjid = needed,
            .deptype = kind,
        });
    }

    /// Which sequence goes with which column, and which index with which constraint.
    fn addDependencies(self: *Rows) !void {
        const class_table = numberOfTable(.pg_class);
        try self.addPartitionDependencies();
        for (self.snapshot.relations.values()) |*relation| switch (relation.kind) {
            .sequence => |counter| {
                const owner = counter.sequence.owner orelse continue;
                const table = self.snapshot.findRelation(owner.table) orelse continue;
                if (table.kind != .table) continue;
                const columns = table.kind.table.columns;
                const place = catalog.placeOf(columns, owner.column) orelse continue;
                try self.add(.pg_depend, .{
                    .classid = class_table,
                    .objid = relation.number,
                    .refclassid = class_table,
                    .refobjid = table.number,
                    .refobjsubid = place + 1,
                    .deptype = if (columns[place].numbering.identity == null) "a" else "i",
                });
            },
            .index => |index| {
                const constraint = index.table.constraintOf(index.info) orelse continue;
                try self.add(.pg_depend, .{
                    .classid = class_table,
                    .objid = relation.number,
                    .refclassid = numberOfTable(.pg_constraint),
                    .refobjid = try constraintNumber(
                        self.snapshot,
                        index.table.name,
                        constraint.name,
                    ),
                    .deptype = "i",
                });
            },
            else => {},
        };
        for (try system_dependency.list(self.snapshot, self.arena)) |*dependency| {
            try self.add(.pg_depend, .{
                .classid = numberOfTable(dependency.object.class),
                .objid = dependency.object.number,
                .objsubid = dependency.column,
                .refclassid = numberOfTable(dependency.needs.class),
                .refobjid = dependency.needs.number,
                .refobjsubid = dependency.needs_column,
                .deptype = switch (dependency.kind) {
                    .normal => "n",
                    .automatic => "a",
                    .internal => "i",
                    .extension => "e",
                },
            });
        }
    }

    /// Each view has one rule, which is its query.
    fn addRules(self: *Rows) !void {
        for (self.snapshot.relations.values()) |*relation| {
            const is_view = switch (relation.kind) {
                .view => true,
                .table => |table| table.isView(),
                else => false,
            };
            if (!is_view) continue;
            try self.add(.pg_rewrite, .{
                .oid = (try system_dependency.ruleOf(self.snapshot, relation.name)).number,
                .rulename = "_RETURN",
                .ev_class = relation.number,
                .ev_type = "1",
                .ev_enabled = "O",
                .is_instead = true,
                .ev_qual = "<>",
                .ev_action = "<>",
            });
        }
    }

    // ── Comments ──

    fn addColumnComments(self: *Rows, relation: *const Relation, columns: anytype) !void {
        for (columns, 1..) |*column, number| {
            const own_catalog = &self.snapshot.catalog;
            const found = try own_catalog.getComment(self.arena, relation.name, column.name);
            const own = found orelse continue;
            try self.addDescription(.pg_class, relation.number, number, own);
        }
    }

    fn addDescriptions(self: *Rows) !void {
        const own_catalog = &self.snapshot.catalog;
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind == .system or relation.kind == .system_view) continue;
            const text = try own_catalog.getComment(self.arena, relation.name, "");
            if (text) |own| try self.addDescription(.pg_class, relation.number, 0, own);
            switch (relation.kind) {
                .table => |table| try self.addColumnComments(relation, table.columns),
                .view => |view| try self.addColumnComments(relation, view.columns),
                .composite => |composite| try self.addColumnComments(relation, composite.fields),
                else => {},
            }
        }
        for (try own_catalog.listEntries(self.arena, .comment)) |entry| {
            const described = Catalog.Described.ofPlace(entry.name) orelse continue;
            const table: Id, const number = try self.placeOf(&described) orelse continue;
            const text = try own_catalog.descriptionOf(self.arena, &described) orelse continue;
            try self.addDescription(table, number, 0, text);
        }
        const public: Catalog.Described = .{ .kind = .schema, .name = "public" };
        if (try own_catalog.descriptionOf(self.arena, &public) == null) {
            const text = "standard public schema";
            try self.addDescription(.pg_namespace, @backingInt(Schema.public), 0, text);
        }
        for (&extension_mod.all) |*extension| {
            if (!try extension_mod.isThere(own_catalog, extension)) continue;
            const described: Catalog.Described = .{ .kind = .extension, .name = extension.name };
            if (try own_catalog.descriptionOf(self.arena, &described) != null) continue;
            const number = try self.numberOfExtension(extension);
            try self.addDescription(.pg_extension, number, 0, extension.description);
        }
    }

    fn addExtensions(self: *Rows) !void {
        for (&extension_mod.all) |*extension| {
            if (!try extension_mod.isThere(&self.snapshot.catalog, extension)) continue;
            const schema: Schema = if (extension.is_given) .pg_catalog else .public;
            const name = extension.name;
            const entry = try self.snapshot.catalog.getEntry(self.arena, .extension, name);
            const own = if (entry) |found|
                self.snapshot.findSchema(extension_mod.schemaIn(found))
            else
                null;
            try self.add(.pg_extension, .{
                .oid = try self.numberOfExtension(extension),
                .extname = extension.name,
                .extowner = system_catalog.owner,
                .extnamespace = own orelse @backingInt(schema),
                .extrelocatable = !extension.is_given,
                .extversion = extension.version,
            });
        }
    }

    fn numberOfExtension(self: *Rows, extension: *const extension_mod.Extension) !u32 {
        // The numbers from 16384 on are for what a user has made.
        if (extension.is_given) return 13_601;
        return self.snapshot.numberFor("extension", extension.name, "");
    }

    /// The table of the system that has an object, and its number there.
    fn placeOf(self: *Rows, described: *const Catalog.Described) !?struct { Id, u32 } {
        const owner = described.owner;
        const name = described.name;
        const snapshot = self.snapshot;
        return switch (described.kind) {
            .function => .{ .pg_proc, try snapshot.numberFor("function", name, "") },
            .type => .{ .pg_type, snapshot.type_numbers.get(name) orelse return null },
            .constraint => .{ .pg_constraint, try constraintNumber(snapshot, owner, name) },
            .domain_check => .{ .pg_constraint, try domainCheckNumber(snapshot, owner, name) },
            .trigger => .{ .pg_trigger, try snapshot.numberFor("trigger", owner, name) },
            .policy => .{ .pg_policy, try snapshot.numberFor("policy", owner, name) },
            .schema => .{ .pg_namespace, snapshot.findSchema(name) orelse return null },
            .cast => .{ .pg_cast, try snapshot.numberFor("cast", name, "") },
            .extension => .{
                .pg_extension,
                try self.numberOfExtension(extension_mod.find(name) orelse return null),
            },
        };
    }

    fn addDescription(
        self: *Rows,
        table: Id,
        number: u32,
        column: usize,
        text: []const u8,
    ) !void {
        try self.add(.pg_description, .{
            .objoid = number,
            .classoid = numberOfTable(table),
            .objsubid = column,
            .description = text,
        });
    }

    // ── Types ──

    fn addTypes(self: *Rows) !void {
        for (&system_types.types) |*each| {
            const letter = each.letter();
            const functions = system_text.ownFunctionNumber(switch (letter[0]) {
                'r' => "range",
                'm' => "multirange",
                else => each.name,
            });
            try self.add(.pg_type, .{
                .oid = each.number,
                .typname = each.name,
                .typnamespace = Schema.pg_catalog,
                .typowner = system_catalog.owner,
                .typlen = each.size,
                .typbyval = each.isByValue(),
                .typtype = letter,
                .typcategory = try self.arena.dupe(u8, &.{each.category}),
                .typispreferred = each.isPreferred(),
                .typisdefined = true,
                .typdelim = ",",
                .typelem = each.element(),
                .typarray = each.array,
                .typinput = functions,
                .typoutput = functions + 1,
                .typreceive = functions + 2,
                .typsend = functions + 3,
                .typalign = try self.arena.dupe(u8, &.{each.alignment}),
                .typstorage = each.storage(),
                .typtypmod = -1,
                .typcollation = Shape.of(each.number).collation,
            });
        }
        for (&system_types.types) |*each| {
            if (each.array == 0) continue;
            const name = try std.mem.concat(self.arena, u8, &.{ "_", each.name });
            try self.addArray(&.{
                .number = each.array,
                .name = name,
                .schema = @backingInt(Schema.pg_catalog),
                .element = each.number,
            });
        }
        for (self.snapshot.types.values()) |*own| try self.addOwnType(own);
    }

    fn addRanges(self: *Rows) !void {
        for (std.enums.values(range.Kind)) |kind| {
            const inner = system_types.numberOf(kind.element()).?;
            const numbers = kind.numbers();
            try self.add(.pg_range, .{
                .rngtypid = numbers.range,
                .rngsubtype = inner,
                .rngmultitypid = numbers.multirange,
                .rngsubopc = system_operators.numberFor(.btree, inner),
            });
        }
    }

    fn addOwnType(self: *Rows, own: *const system_catalog.OwnType) !void {
        if (own.kind == .domain) return self.addDomain(own, own.kind.domain);
        if (own.kind == .of_extension) return self.addTypeOfExtension(own);
        const is_row = own.kind == .row_of or own.kind == .composite;
        const owner = try self.ownerOf(if (own.kind == .row_of) .table else .type, own.name);
        const functions = system_text.ownFunctionNumber(if (is_row) "record" else "enum");
        try self.add(.pg_type, .{
            .oid = own.number,
            .typname = own.own,
            .typnamespace = own.schema,
            .typowner = owner,
            .typlen = @as(i32, if (is_row) -1 else 4),
            .typbyval = !is_row,
            .typtype = if (is_row) "c" else "e",
            .typcategory = if (is_row) "C" else "E",
            .typisdefined = true,
            .typdelim = ",",
            .typrelid = switch (own.kind) {
                .row_of, .composite => |number| number,
                else => 0,
            },
            .typarray = own.array,
            .typinput = functions,
            .typoutput = functions + 1,
            .typreceive = functions + 2,
            .typsend = functions + 3,
            .typalign = if (is_row) "d" else "i",
            .typstorage = if (is_row) "x" else "p",
            .typtypmod = -1,
            // GRANT does not know the type of the rows of a table.
            .typacl = if (own.kind == .row_of)
                null
            else
                try self.privilegesOf(.type, "", own.name),
        });
        const name = try std.mem.concat(self.arena, u8, &.{ "_", own.own });
        try self.addArray(&.{
            .number = own.array,
            .name = name,
            .schema = own.schema,
            .element = own.number,
            .owner = owner,
            .has_rows = is_row,
        });
    }

    /// The type CITEXT is stored and read as a text.
    fn addTypeOfExtension(self: *Rows, own: *const system_catalog.OwnType) !void {
        const is_text = std.mem.eql(u8, own.own, "citext");
        const functions = system_text.ownFunctionNumber(if (is_text) "text" else "enum");
        const shape: Shape = if (is_text) .of(system_types.text) else .long;
        try self.add(.pg_type, .{
            .oid = own.number,
            .typname = own.own,
            .typnamespace = own.schema,
            .typowner = system_catalog.owner,
            .typlen = shape.size,
            .typtype = "b",
            .typcategory = if (is_text) "S" else "U",
            .typisdefined = true,
            .typdelim = ",",
            .typarray = own.array,
            .typinput = functions,
            .typoutput = functions + 1,
            .typreceive = functions + 2,
            .typsend = functions + 3,
            .typalign = shape.alignment,
            .typstorage = shape.storage,
            .typtypmod = -1,
            .typcollation = shape.collation,
            .typacl = try self.privilegesOf(.type, "", own.name),
        });
        const name = try std.mem.concat(self.arena, u8, &.{ "_", own.own });
        try self.addArray(&.{
            .number = own.array,
            .name = name,
            .schema = own.schema,
            .element = own.number,
        });
    }

    fn addDomain(self: *Rows, own: *const system_catalog.OwnType, domain: *const Domain) !void {
        const owner = try self.ownerOf(.type, own.name);
        const values = domain.base.withoutDomain();
        const shape: Shape = .ofValues(self.snapshot, values);
        const functions = system_text.ownFunctionNumber("domain");
        const sql = domain.default_sql;
        const default: ?[]const u8 = if (sql.len == 0)
            null
        else
            try system_text.defaultText(self.snapshot, sql, values);
        const category: []const u8 = switch (values.column_type) {
            .@"enum" => "E",
            .array => "A",
            .citext => "S",
            .extended => "U",
            else => if (system_types.find(self.snapshot.typeNumber(values))) |found|
                try self.arena.dupe(u8, &.{found.type.category})
            else
                "U",
        };
        try self.add(.pg_type, .{
            .oid = own.number,
            .typname = own.own,
            .typnamespace = own.schema,
            .typowner = owner,
            .typlen = shape.size,
            .typbyval = shape.is_by_value,
            .typtype = "d",
            .typcategory = category,
            .typisdefined = true,
            .typdelim = ",",
            .typarray = own.array,
            .typinput = functions,
            .typoutput = functions + 1,
            .typreceive = functions + 2,
            .typsend = functions + 3,
            .typalign = shape.alignment,
            .typstorage = shape.storage,
            .typnotnull = domain.is_not_null,
            .typbasetype = self.snapshot.typeNumber(domain.base),
            .typtypmod = if (domain.parent() == null) system_types.limitsOf(values) else -1,
            .typndims = @intFromBool(values.column_type == .array),
            .typcollation = shape.collation,
            .typdefaultbin = default,
            .typdefault = default,
            .typacl = try self.privilegesOf(.type, "", own.name),
        });
        const name = try std.mem.concat(self.arena, u8, &.{ "_", own.own });
        try self.addArray(&.{
            .number = own.array,
            .name = name,
            .schema = own.schema,
            .element = own.number,
            .owner = owner,
        });
    }

    const Array = struct {
        number: u32,
        name: []const u8,
        schema: u32,
        element: u32,
        owner: u32 = system_catalog.owner,
        has_rows: bool = false,
    };

    fn addArray(self: *Rows, array: *const Array) !void {
        const element = array.element;
        const functions = system_text.ownFunctionNumber("array");
        const caseless = self.snapshot.extension_types.get("citext");
        const is_caseless = element != 0 and element == caseless;
        const collation = Shape.of(if (is_caseless) system_types.text else element).collation;
        try self.add(.pg_type, .{
            .oid = array.number,
            .typname = array.name,
            .typnamespace = array.schema,
            .typowner = array.owner,
            .typlen = -1,
            .typtype = if (element == system_types.record) "p" else "b",
            .typcategory = "A",
            .typisdefined = true,
            .typdelim = ",",
            .typelem = element,
            .typinput = functions,
            .typoutput = functions + 1,
            .typreceive = functions + 2,
            .typsend = functions + 3,
            .typalign = if (array.has_rows) "d" else "i",
            .typstorage = "x",
            .typtypmod = -1,
            .typcollation = collation,
        });
    }

    fn addLabels(self: *Rows) !void {
        for (self.snapshot.types.values()) |*own| {
            if (own.kind != .enumeration) continue;
            const labels = own.kind.enumeration.labels;
            for (labels, 1..) |label, place| try self.add(.pg_enum, .{
                .oid = try self.snapshot.numberFor("label", own.name, label.text),
                .enumtypid = own.number,
                .enumsortorder = @as(f64, @floatFromInt(place)),
                .enumlabel = label.text,
            });
        }
    }

    // ── Functions, triggers and policies ──

    fn addFunctions(self: *Rows) !void {
        for (0..system_text.own_function_count) |place| {
            const number, const name = try system_text.ownFunctionAt(self.arena, place) orelse
                continue;
            try self.add(.pg_proc, .{
                .oid = number,
                .proname = name,
                .pronamespace = Schema.pg_catalog,
                .proowner = system_catalog.owner,
                .prolang = internal_language,
                .procost = 1.0,
                .prokind = "f",
                .proisstrict = true,
                .provolatile = "i",
                .proparallel = "s",
                .pronargs = 1,
                .prorettype = system_types.text,
                .prosrc = name,
            });
        }
        var functions = function_list.all();
        while (functions.next()) |*listed| try self.addListed(listed);
        for (self.snapshot.functions.values()) |*function| try self.addFunction(function);
    }

    /// A function that every database has.
    fn addListed(self: *Rows, listed: *const function_list.Listed) !void {
        const gpa = self.arena;
        var types: std.ArrayList(u32) = .empty;
        var all_types: std.ArrayList(u32) = .empty;
        var modes: std.ArrayList([]const u8) = .empty;
        var names: std.ArrayList([]const u8) = .empty;
        var has_names = false;
        var has_modes = false;
        var default_count: usize = 0;
        var variadic: u32 = 0;
        var arguments = listed.arguments();
        while (arguments.next()) |argument| {
            if (argument.mode.isInput()) try types.append(gpa, argument.type);
            try all_types.append(gpa, argument.type);
            try modes.append(gpa, argument.mode.letter());
            try names.append(gpa, argument.name);
            if (argument.name.len > 0) has_names = true;
            if (argument.mode != .in) has_modes = true;
            if (argument.default.len > 0) default_count += 1;
            if (argument.mode == .variadic) variadic = elementOf(argument.type);
        }
        try self.add(.pg_proc, .{
            .oid = listed.number,
            .proname = listed.name,
            .pronamespace = Schema.pg_catalog,
            .proowner = system_catalog.owner,
            .prolang = internal_language,
            .procost = 1.0,
            .prorows = @as(f64, if (listed.is_set) 1000 else 0),
            .prokind = listed.kind.letter(),
            .proisstrict = listed.is_strict,
            .proretset = listed.is_set,
            .provolatile = listed.volatility,
            .proparallel = listed.parallel,
            .pronargs = types.items.len,
            .pronargdefaults = default_count,
            .prorettype = listed.result,
            .provariadic = variadic,
            .proargtypes = types.items,
            .proallargtypes = if (has_modes) @as(?[]const u32, all_types.items) else null,
            .proargmodes = if (has_modes) @as(?[]const []const u8, modes.items) else null,
            .proargnames = if (has_names) @as(?[]const []const u8, names.items) else null,
            .prosrc = if (listed.kind == .aggregate) "aggregate_dummy" else listed.name,
        });
    }

    /// The type of the elements that a VARIADIC parameter of the type takes one by one.
    fn elementOf(number: u32) u32 {
        const found = system_types.find(number) orelse return 0;
        if (found.is_array) return found.type.number;
        const kind: polymorphic.Kind = switch (number) {
            polymorphic.Kind.array.number() => .element,
            polymorphic.Kind.compatible_array.number() => .compatible,
            else => return number, // `"any"`.
        };
        return kind.number();
    }

    /// The number of the type that the elements of a VARIADIC parameter have.
    fn elementNumber(self: *const Rows, array: cast.Target) u32 {
        const kind = polymorphic.Kind.of(array) orelse
            return self.snapshot.typeNumber(array.element());
        const element: polymorphic.Kind = if (kind == .array) .element else .compatible;
        return element.number();
    }

    fn addFunction(self: *Rows, function: *const system_catalog.Function) !void {
        const info = function.info;
        const types = try self.arena.alloc(u32, info.parameters.len);
        for (types, info.parameters) |*number, *parameter| {
            number.* = self.snapshot.typeNumber(parameter.type);
        }
        const all_types = try self.arena.alloc(u32, info.declared.len);
        const names = try self.arena.alloc([]const u8, info.declared.len);
        const modes = try self.arena.alloc([]const u8, info.declared.len);
        var has_names = false;
        var has_modes = false;
        var default_count: usize = 0;
        for (all_types, names, modes, info.declared) |*number, *name, *mode, *parameter| {
            number.* = self.snapshot.typeNumber(parameter.type);
            name.* = parameter.name;
            mode.* = switch (parameter.mode) {
                .in => "i",
                .out => "o",
                .inout => "b",
                .variadic => "v",
                .table => "t",
            };
            if (parameter.name.len > 0) has_names = true;
            if (parameter.mode != .in) has_modes = true;
            if (parameter.default_sql.len > 0) default_count += 1;
        }
        const has_rows = info.result.is_set;
        try self.add(.pg_proc, .{
            .oid = function.number,
            .proname = function.own,
            .pronamespace = function.schema,
            .proowner = try self.ownerOf(.function, info.name),
            .prolang = @as(u32, if (info.aggregate != null)
                internal_language
            else if (info.language == .plpgsql) plpgsql_language else sql_language),
            .procost = 100.0,
            .prorows = @as(f64, if (has_rows) 1000 else 0),
            .prokind = if (info.aggregate != null) "a" else if (info.is_procedure) "p" else "f",
            .prosecdef = info.is_definer,
            .proisstrict = info.is_strict,
            .proretset = has_rows,
            .provolatile = switch (info.volatility) {
                .immutable => "i",
                .stable => "s",
                .vol => "v",
            },
            .proparallel = "u",
            .pronargs = types.len,
            .pronargdefaults = default_count,
            .prorettype = switch (info.result.kind) {
                .value => |target| self.snapshot.typeNumber(target),
                .row => |table| if (self.snapshot.type_numbers.get(table)) |number|
                    number
                else if (self.snapshot.findRelation(table)) |relation|
                    relation.row_type
                else
                    system_types.record,
                .record => system_types.record,
                .nothing => system_types.void_type,
                .trigger => system_types.trigger,
            },
            .provariadic = if (info.isVariadic())
                self.elementNumber(info.parameters[info.parameters.len - 1].type)
            else
                0,
            .proargtypes = types,
            .proallargtypes = if (has_modes) @as(?[]const u32, all_types) else null,
            .proargmodes = if (has_modes) @as(?[]const []const u8, modes) else null,
            .proargnames = if (has_names) @as(?[]const []const u8, names) else null,
            .prosrc = info.body,
            .proconfig = if (info.settings.len > 0) info.settings else null,
            .proacl = try self.privilegesOf(.function, "", info.name),
        });
    }

    fn addAggregate(
        self: *Rows,
        number: u32,
        function: *const StoredFunction,
        aggregate: *const StoredFunction.Aggregate,
    ) !void {
        const combine = aggregate.option("combinefunc") orelse "";
        const space = aggregate.option("sspace") orelse "";
        try self.add(.pg_aggregate, .{
            .aggfnoid = number,
            .aggkind = "n",
            .aggtransfn = self.functionNumber(aggregate.step, function.name),
            .aggfinalfn = self.functionNumber(aggregate.final, function.name),
            .aggcombinefn = self.functionNumber(combine, function.name),
            .aggfinalextra = aggregate.has_extra,
            .aggfinalmodify = aggregate.final_changes.letter(),
            .aggmfinalmodify = "r",
            .aggtranstype = self.snapshot.typeNumber(aggregate.state),
            .aggtransspace = std.fmt.parseInt(i32, space, 10) catch 0,
            .agginitval = aggregate.initial,
        });
    }

    /// The number of a function by its name in the catalog, or by the one in a statement, which can
    /// leave out the schema of the function `beside` it.
    fn functionNumber(self: *Rows, name: []const u8, beside: []const u8) u32 {
        if (name.len == 0) return 0;
        for (self.snapshot.functions.values()) |*found| {
            if (std.mem.eql(u8, found.info.name, name)) return found.number;
        }
        if (function_list.numberOf(name) orelse system_text.findOwnFunction(name)) |number| {
            return number;
        }
        const wanted = schema_mod.split(name);
        for (self.snapshot.functions.values()) |*found| {
            const own = schema_mod.split(found.info.name);
            if (!std.mem.eql(u8, own.own, wanted.own)) continue;
            if (own.isIn(schema_mod.split(beside).schema)) return found.number;
        }
        return 0;
    }

    fn addTriggers(self: *Rows) !void {
        for (try partition_system.triggers(self.snapshot, self.arena)) |*own| {
            const trigger = &own.trigger;
            const relation = self.snapshot.findRelation(trigger.table) orelse continue;
            const call: @FieldType(ast.TriggerAction, "function") = switch (trigger.action) {
                .statements => .{ .name = "", .arguments = &.{} },
                .function => |call| call,
            };
            const has_condition = trigger.when_sql.len > 0;
            const constraint: ast.TriggerConstraint = trigger.constraint orelse .{};
            const from = self.snapshot.findRelation(constraint.from);
            try self.add(.pg_trigger, .{
                .tgconstrrelid = if (from) |table| table.number else 0,
                .tgconstraint = if (trigger.constraint == null)
                    0
                else
                    try constraintNumber(self.snapshot, trigger.table, trigger.name),
                .tgdeferrable = constraint.flags.is_deferrable,
                .tginitdeferred = constraint.flags.is_deferred,
                .oid = own.number,
                .tgrelid = relation.number,
                .tgparentid = own.parent,
                .tgisinternal = false,
                .tgname = trigger.name,
                .tgfoid = self.snapshot.triggerFunction(call.name),
                .tgtype = triggerBits(trigger),
                .tgenabled = if (trigger.is_enabled) "O" else "D",
                .tgnargs = call.arguments.len,
                .tgqual = if (has_condition) @as(?[]const u8, trigger.when_sql) else null,
                .tgoldtable = givenName(trigger.transition.old),
                .tgnewtable = givenName(trigger.transition.new),
            });
        }
    }

    fn givenName(name: []const u8) ?[]const u8 {
        return if (name.len > 0) name else null;
    }

    fn triggerBits(trigger: *const StoredTrigger) u16 {
        var bits: u16 = if (trigger.level == .row) 1 else 0;
        bits |= switch (trigger.timing) {
            .before => 2,
            .after => 0,
            .instead_of => 64,
        };
        var events = trigger.events.iterator();
        while (events.next()) |event| bits |= switch (event) {
            .insert => 4,
            .delete => 8,
            .update => 16,
            .truncate => 32,
        };
        return bits;
    }

    fn addPolicies(self: *Rows) !void {
        const own_catalog = &self.snapshot.catalog;
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .table) continue;
            for (try own_catalog.policiesOf(self.arena, relation.name)) |*info| {
                const name = info.policy_name;
                const roles = try self.arena.alloc(u32, @max(1, info.roles.len));
                @memset(roles, 0); // Everybody.
                for (roles[0..info.roles.len], info.roles) |*number, role| {
                    number.* = system_text.roleNamed(self.snapshot, role) orelse 0;
                }
                try self.add(.pg_policy, .{
                    .oid = try self.snapshot.numberFor("policy", relation.name, name),
                    .polname = name,
                    .polrelid = relation.number,
                    .polcmd = switch (info.command) {
                        .all => "*",
                        .select => "r",
                        .insert => "a",
                        .update => "w",
                        .delete => "d",
                    },
                    .polpermissive = info.policy_type == .permissive,
                    .polroles = roles,
                    .polqual = try self.shownText(info.using_expr),
                    .polwithcheck = try self.shownText(info.with_check_expr),
                });
            }
        }
    }

    fn shownText(self: *Rows, sql: ?[]const u8) Allocator.Error!?[]const u8 {
        return try path_text.of(self.snapshot, self.arena, sql orelse return null, .expression);
    }

    // ── What ANALYZE has found out ──

    fn addColumnStatistics(self: *Rows) !void {
        const db = self.snapshot.db;
        const asker = try access.Asker.ofRole(db, db.catalog.user.current);
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .table) continue;
            const table = relation.kind.table;
            // The values could be of rows that a policy hides from the user.
            if (try policy.hidesRows(db, table.name)) continue;
            for (table.columns) |*column| {
                if (asker) |role| {
                    const names = [_][]const u8{column.name};
                    if (!try role.hasColumns(db, self.arena, table.name, &names, .select)) continue;
                }
                const facts = try self.snapshot.catalog.getColumnStats(
                    self.arena,
                    table.name,
                    column.name,
                ) orelse continue;
                try self.addColumnFacts(relation, column.name, &facts);
            }
        }
    }

    fn addColumnFacts(
        self: *Rows,
        relation: *const Relation,
        column: []const u8,
        facts: *const ColumnStats,
    ) !void {
        const fractions = try self.arena.alloc(f64, facts.common_fractions.len);
        for (fractions, facts.common_fractions) |*to, fraction| to.* = shortReal(fraction);
        try self.add(.pg_stats, .{
            .schemaname = self.snapshot.schemas.get(relation.schema).?,
            .tablename = relation.own,
            .attname = column,
            .inherited = false,
            .null_frac = shortReal(facts.null_fraction),
            .avg_width = facts.width,
            .n_distinct = shortReal(facts.distinct),
            .most_common_vals = try self.arrayText(facts.common_values),
            .most_common_freqs = if (fractions.len > 0) fractions else null,
            .histogram_bounds = try self.arrayText(facts.bounds),
            .correlation = if (facts.correlation) |found| shortReal(found) else null,
        });
    }

    fn shortReal(value: f64) f64 {
        return cast.ofShortReal(@floatCast(value));
    }

    /// Null if there are none.
    fn arrayText(self: *Rows, values: []const Value) !?[]const u8 {
        if (values.len == 0) return null;
        const elements = try self.arena.dupe(Value, values);
        // It is no array of several dimensions if the values are arrays.
        for (elements) |*element| if (element.* == .array) {
            const text = try cast.asText(self.arena, element.*);
            element.* = .{ .text = text };
        };
        return try cast.asText(self.arena, .{ .array = elements });
    }

    // ── Roles ──

    /// `pg_authid` has the stored passwords, and only a superuser reads it.
    fn addRoles(self: *Rows, comptime table: Id) !void {
        const shows_passwords = table == .pg_authid;
        const own_password = if (shows_passwords) try self.ownPassword() else "********";
        try self.add(table, .{
            .rolname = system_catalog.own_name,
            .rolsuper = true,
            .rolinherit = true,
            .rolcreaterole = true,
            .rolcreatedb = true,
            .rolcanlogin = true,
            .rolreplication = true,
            .rolconnlimit = -1,
            .rolpassword = own_password,
            .rolbypassrls = true,
            .rolconfig = if (table == .pg_roles) try self.settingsOfRole(system_catalog.own_name),
            .oid = system_catalog.owner,
        });
        const roles = &self.snapshot.roles;
        for (roles.keys(), roles.values()) |number, *role| try self.add(table, .{
            .rolname = role.name,
            .rolsuper = role.superuser,
            .rolinherit = role.inherit,
            .rolcreaterole = role.createrole,
            .rolcreatedb = role.createdb,
            .rolcanlogin = role.login,
            .rolreplication = role.replication,
            .rolconnlimit = role.connection_limit,
            .rolpassword = if (shows_passwords) role.password else "********",
            .rolvaliduntil = try self.endOf(role),
            .rolbypassrls = role.bypassrls,
            .rolconfig = if (table == .pg_roles) try self.settingsOfRole(role.name),
            .oid = number,
        });
    }

    fn settingsOfRole(self: *Rows, name: []const u8) !?[]const []const u8 {
        const own_catalog = &self.snapshot.catalog;
        const own = try stored_setting.settingsOf(own_catalog, self.arena, &.{ .role = name });
        return if (own.len == 0) null else own;
    }

    fn addStoredSettings(self: *Rows) !void {
        for (try stored_setting.all(&self.snapshot.catalog, self.arena)) |*own| {
            const place = &own.place;
            const database: u32 =
                if (place.is_of_database) system_catalog.database_number else 0;
            const role = if (place.role.len > 0)
                system_text.roleNamed(self.snapshot, place.role) orelse continue
            else
                0;
            try self.add(.pg_db_role_setting, .{
                .setdatabase = database,
                .setrole = role,
                .setconfig = own.settings,
            });
        }
    }

    fn ownPassword(self: *Rows) !?[]const u8 {
        const own_catalog = &self.snapshot.catalog;
        // It is there only for its password.
        if (!try own_catalog.roleExists(system_catalog.own_name)) return null;
        return (try own_catalog.getRole(system_catalog.own_name)).password;
    }

    /// The moment from which a password is not good any more.
    fn endOf(self: *Rows, role: *const Catalog.RoleInfo) !?Value {
        const stored = role.valid_until orelse return null;
        const text = try role_mod.endOf(self.arena, stored) orelse return null;
        const moment: cast.Target = .{ .column_type = .timestamptz };
        return cast.cast(self.arena, .{ .text = text }, moment, .explicit) catch |err|
            if (err == error.OutOfMemory) error.OutOfMemory else null; // It can be `infinity`.
    }

    fn addMembers(self: *Rows) !void {
        for (try role_mod.allMemberships(self.snapshot.db, self.arena)) |*membership| {
            const role = system_text.roleNamed(self.snapshot, membership.role) orelse continue;
            const member = system_text.roleNamed(self.snapshot, membership.member) orelse continue;
            const names = .{ membership.role, membership.member };
            try self.add(.pg_auth_members, .{
                .oid = try self.snapshot.numberFor("member", names[0], names[1]),
                .roleid = role,
                .member = member,
                .grantor = system_catalog.owner,
                .admin_option = membership.is_admin,
                .inherit_option = if (self.snapshot.roles.getPtr(member)) |own|
                    own.inherit
                else
                    true,
                .set_option = true,
            });
        }
    }

    // ── What is the same in every database ──

    fn addSchemas(self: *Rows) !void {
        const schemas = &self.snapshot.schemas;
        for (schemas.keys(), schemas.values()) |number, name| try self.add(.pg_namespace, .{
            .oid = number,
            .nspname = name,
            .nspowner = try self.ownerOf(.schema, name),
            .nspacl = try self.privilegesOf(.schema, "", name),
        });
    }

    /// What the schemas allow in a new database, and the views of an extension. pg_dump writes only
    /// what differs from it.
    fn addFirstPrivileges(self: *Rows) !void {
        for ([_]Schema{ .pg_catalog, .public }) |schema| {
            const place: privilege.Place = .{ .kind = .schema, .name = @tagName(schema) };
            const first: privilege.List =
                try .initialOf(self.arena, &place, privilege.own_name);
            const list = try self.shownList(&place, &first);
            try self.add(.pg_init_privs, .{
                .objoid = @backingInt(schema),
                .classoid = numberOfTable(.pg_namespace),
                .privtype = "i",
                .initprivs = try list.texts(self.arena),
            });
        }
        for (self.snapshot.relations.values()) |*relation| {
            if (relation.kind != .view) continue;
            if (try extension_mod.ofView(&self.snapshot.catalog, relation.name) == null) continue;
            const place: privilege.Place = .{ .kind = .table, .name = relation.name };
            const known = try self.snapshot.privilegesOf(&place) orelse continue;
            const list = try extension_mod.firstPrivileges(self.arena, known.owner);
            try self.add(.pg_init_privs, .{
                .objoid = relation.number,
                .classoid = numberOfTable(.pg_class),
                .privtype = "e",
                .initprivs = try list.texts(self.arena),
            });
        }
    }

    fn addDefaultPrivileges(self: *Rows) !void {
        for (try default_privilege.all(self.snapshot.db, self.arena)) |*known| {
            const letter = try self.arena.dupe(u8, &.{default_privilege.letterOf(known.kind)});
            const place = try std.mem.concat(self.arena, u8, &.{ known.schema, "\x00", letter });
            try self.add(.pg_default_acl, .{
                .oid = try self.snapshot.numberFor("default privilege", known.owner, place),
                .defaclrole = system_text.roleNamed(self.snapshot, known.owner) orelse continue,
                .defaclnamespace = if (known.schema.len > 0)
                    self.snapshot.findSchema(known.schema) orelse continue
                else
                    0,
                .defaclobjtype = letter,
                .defaclacl = try known.list.texts(self.arena),
            });
        }
    }

    fn addDatabase(self: *Rows) !void {
        try self.add(.pg_database, .{
            .oid = system_catalog.database_number,
            .datname = system_catalog.own_name,
            .datdba = try self.ownerOf(.database, system_catalog.own_name),
            .encoding = utf8,
            .datlocprovider = "c",
            .datallowconn = true,
            .datconnlimit = -1,
            .dattablespace = system_catalog.first_tablespace,
            .datcollate = "C",
            .datctype = "C",
            .datacl = try self.privilegesOf(.database, "", system_catalog.own_name),
        });
    }

    fn addAccessMethods(self: *Rows) !void {
        try self.add(.pg_am, .{ .oid = heap, .amname = "heap", .amtype = "t" });
        for (std.enums.values(catalog.IndexType)) |index_type| {
            if (index_type.extension()) |name| {
                const entry = try self.snapshot.catalog.getEntry(self.arena, .extension, name);
                if (entry == null) continue;
            }
            try self.add(.pg_am, .{
                .oid = numberOfMethod(index_type),
                .amname = @tagName(index_type),
                .amtype = "i",
            });
        }
    }

    fn addOperatorClasses(self: *Rows) !void {
        for (&system_operators.classes) |*class| try self.add(.pg_opclass, .{
            .oid = class.number,
            .opcmethod = numberOfMethod(class.method),
            .opcname = class.name,
            .opcnamespace = try self.schemaOfClass(class) orelse continue,
            .opcowner = system_catalog.owner,
            .opcfamily = class.family_number,
            .opcintype = class.of_type,
            .opcdefault = class.isDefault(),
            .opckeytype = class.key_type,
        });
    }

    /// The number of the schema that an operator class is in, or null if the database has not its
    /// extension.
    fn schemaOfClass(self: *Rows, class: *const system_operators.Class) !?u32 {
        const extension = class.extension orelse return @backingInt(Schema.pg_catalog);
        const entry = try self.snapshot.catalog.getEntry(self.arena, .extension, extension);
        return self.snapshot.findSchema(extension_mod.schemaIn(entry orelse return null));
    }

    fn addOperatorFamilies(self: *Rows) !void {
        for (&system_operators.classes) |*class| {
            if (!class.isFirstOfFamily()) continue;
            try self.add(.pg_opfamily, .{
                .oid = class.family_number,
                .opfmethod = numberOfMethod(class.method),
                .opfname = class.family,
                .opfnamespace = try self.schemaOfClass(class) orelse continue,
                .opfowner = system_catalog.owner,
            });
        }
    }

    fn addCollations(self: *Rows) !void {
        const collations = [_]struct { u32, []const u8, []const u8, ?[]const u8 }{
            .{ 100, "default", "d", null },
            .{ 950, "C", "c", "C" },
            .{ 951, "POSIX", "c", "POSIX" },
        };
        for (collations) |collation| try self.add(.pg_collation, .{
            .oid = collation[0],
            .collname = collation[1],
            .collnamespace = Schema.pg_catalog,
            .collowner = system_catalog.owner,
            .collprovider = collation[2],
            .collisdeterministic = true,
            .collencoding = -1,
            .collcollate = collation[3],
            .collctype = collation[3],
        });
    }

    fn addLanguages(self: *Rows) !void {
        try self.add(.pg_language, .{
            .oid = internal_language,
            .lanname = "internal",
            .lanowner = system_catalog.owner,
        });
        try self.add(.pg_language, .{
            .oid = sql_language,
            .lanname = "sql",
            .lanowner = system_catalog.owner,
            .lanpltrusted = true,
            .lanacl = try self.privilegesOf(.language, "", "sql"),
        });
        try self.add(.pg_language, .{
            .oid = plpgsql_language,
            .lanname = "plpgsql",
            .lanowner = system_catalog.owner,
            .lanispl = true,
            .lanpltrusted = true,
            .lanacl = try self.privilegesOf(.language, "", "plpgsql"),
        });
    }

    /// The advisory locks of all sessions.
    fn addLocks(self: *Rows) !void {
        const db = self.snapshot.db;
        const advisory = &db.storage.advisory_locks;
        for (try advisory.list(db.io, self.arena)) |lock| try self.add(.pg_locks, .{
            .locktype = "advisory",
            .database = system_catalog.database_number,
            .classid = lock.key.class,
            .objid = lock.key.object,
            .objsubid = if (lock.key.has_two_numbers) @as(u8, 2) else 1,
            .pid = lock.session,
            .mode = if (lock.mode == .exclusive) "ExclusiveLock" else "ShareLock",
            .granted = !lock.is_waiting,
            .fastpath = false,
        });
        const sessions = try advisory.activities(db.io, self.arena);
        const transaction = for (sessions) |*doing| {
            if (doing.facts.transaction) |number| break number;
        } else null;
        for (sessions) |*doing| {
            const facts = &doing.facts;
            if (facts.transaction == null and facts.wait != .turn) continue;
            const has_it = facts.transaction != null;
            try self.add(.pg_locks, .{
                .locktype = "transactionid",
                .transactionid = facts.transaction orelse transaction,
                .pid = doing.session,
                .mode = if (has_it) "ExclusiveLock" else "ShareLock",
                .granted = has_it,
                .fastpath = false,
                .waitstart = if (has_it) null else momentOf(facts.wait_began_at),
            });
        }
    }

    /// The ones of this session.
    fn addCursors(self: *Rows) !void {
        for (self.snapshot.db.cursors.list.items) |cursor| try self.add(.pg_cursors, .{
            .name = try self.arena.dupe(u8, cursor.name),
            .statement = try self.arena.dupe(u8, cursor.statement),
            .is_holdable = cursor.is_held,
            .is_binary = cursor.is_binary,
            .is_scrollable = cursor.canGoBack(),
            .creation_time = momentOf(cursor.declared_at),
        });
    }

    /// The ones of this session.
    fn addPreparedStatements(self: *Rows) !void {
        for (self.snapshot.db.named.statements.values()) |named| {
            const parameters = try self.arena.alloc(Value, named.parameters.len);
            for (parameters, named.parameters) |*to, target| to.* = self.typeValue(target);
            const columns = named.columns orelse &.{};
            const results = try self.arena.alloc(Value, columns.len);
            for (results, columns) |*to, *column| to.* = self.typeValue(column.type);
            // PostgreSQL makes one plan for all values if there are none.
            const is_generic = parameters.len == 0;
            try self.add(.pg_prepared_statements, .{
                .name = try self.arena.dupe(u8, named.name),
                .statement = try self.arena.dupe(u8, named.text),
                .prepare_time = momentOf(named.prepared_at),
                .parameter_types = Value{ .array = parameters },
                .result_types = if (named.columns == null) null else Value{ .array = results },
                .from_sql = named.is_sql,
                .generic_plans = if (is_generic) named.use_count else 0,
                .custom_plans = if (is_generic) 0 else named.use_count,
            });
        }
    }

    fn typeValue(self: *const Rows, target: cast.Target) Value {
        const shown: cast.Target = if (target.column_type == .untyped)
            .{ .column_type = .text }
        else
            target;
        return .{ .integer = self.snapshot.typeNumber(shown) };
    }

    fn addSessions(self: *Rows) !void {
        const db = self.snapshot.db;
        for (try db.storage.advisory_locks.activities(db.io, self.arena)) |*doing| {
            const facts = &doing.facts;
            const is_own = facts.kind == .server;
            const user = if (facts.kind == .client) facts.user.slice() else system_catalog.own_name;
            const may_see = try access.isRole(db, user) or
                try access.isRole(db, predefined_role.read_all_stats);
            if (!may_see) {
                try self.add(.pg_stat_activity, .{
                    .datid = system_catalog.database_number,
                    .datname = system_catalog.own_name,
                    .pid = doing.session,
                    .usesysid = if (is_own) null else system_text.roleNamed(self.snapshot, user),
                    .usename = if (is_own) null else user,
                    .application_name = facts.application.slice(),
                    .query = "<insufficient privilege>",
                });
                continue;
            }
            // -1 is for a client that has not come over the network.
            const port: ?i32 = switch (facts.kind) {
                .program => -1,
                .client => facts.port,
                .server => null,
            };
            const wait: [2]?[]const u8 = if (facts.wait) |wait| switch (wait) {
                .turn => .{ "Lock", "transactionid" },
                .advisory_lock => .{ "Lock", "advisory" },
                .sleep => .{ "Timeout", "PgSleep" },
            } else if (facts.kind == .client and facts.state != .active)
                .{ "Client", "ClientRead" }
            else
                .{ null, null };
            try self.add(.pg_stat_activity, .{
                .datid = system_catalog.database_number,
                .datname = system_catalog.own_name,
                .pid = doing.session,
                .usesysid = if (is_own) null else system_text.roleNamed(self.snapshot, user),
                .usename = if (is_own) null else user,
                .application_name = facts.application.slice(),
                .client_addr = addressOf(facts),
                .client_port = port,
                .backend_start = momentOf(facts.began_at),
                .xact_start = momentOf(facts.transaction_began_at),
                .query_start = momentOf(facts.query_began_at),
                .state_change = if (is_own) null else momentOf(facts.state_began_at),
                .wait_event_type = wait[0],
                .wait_event = wait[1],
                .backend_xid = facts.transaction,
                .state = if (is_own) null else stateName(facts.state),
                .query = facts.query.slice(),
                .backend_type = if (is_own) "background worker" else "client backend",
            });
        }
    }

    fn addressOf(facts: *const Facts) Value {
        if (facts.kind != .client) return .null_value;
        const address = Network.parseInet(facts.address.slice()) catch return .null_value;
        return .{ .inet = address };
    }

    fn momentOf(micros: ?i64) Value {
        return if (micros) |moment| .{ .timestamptz = moment } else .null_value;
    }

    fn stateName(state: activity.State) []const u8 {
        return switch (state) {
            .active => "active",
            .idle => "idle",
            .idle_in_transaction => "idle in transaction",
            .idle_in_failed_transaction => "idle in transaction (aborted)",
        };
    }

    /// The lines of `silica.conf` as they were when the session began.
    fn addFileLines(self: *Rows) !void {
        const lines = self.snapshot.db.config.file_lines.items;
        for (lines, 1..) |*line, number| {
            // The last one of a name counts.
            const is_last = for (lines[number..]) |*other| {
                if (other.problem == null and std.ascii.eqlIgnoreCase(other.name, line.name)) {
                    break false;
                }
            } else true;
            try self.add(.pg_file_settings, .{
                .sourcefile = line.path,
                .sourceline = line.number,
                .seqno = number,
                .name = if (line.problem == .syntax) null else @as(?[]const u8, line.name),
                .setting = if (line.problem == .syntax) null else @as(?[]const u8, line.value),
                .applied = line.problem == null and is_last,
                .@"error" = if (line.problem) |problem| problem.text() else null,
            });
        }
    }

    fn addSettings(self: *Rows) !void {
        const db = self.snapshot.db;
        const asker = try access.Asker.ofRole(db, db.catalog.user.current);
        // Where the files of the server are is for superusers.
        const has_files = asker == null;
        for ([_][]const Definition{ &settings.all, &settings.of_transaction }) |definitions| {
            for (definitions) |*definition| {
                self.addSetting(definition, has_files) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => unreachable, // SAFETY: SHOW prints only what the settings take.
                };
            }
        }
    }

    fn addSetting(self: *Rows, definition: *const Definition, has_files: bool) !void {
        const db = self.snapshot.db;
        const value = db.settingValue(definition.name) orelse return;
        const initial = if (db.config.find(definition.name)) |setting| setting.initial else value;
        const shown: SettingShown = try .of(self.arena, definition, value, initial);
        const is_initial = std.mem.eql(u8, value, initial);
        const line = if (is_initial) db.config.lineOf(definition.name) else null;
        const shown_line = if (has_files) line else null;
        try self.add(.pg_settings, .{
            .name = definition.name,
            .setting = shown.setting,
            .unit = shown.unit,
            .category = "Silica",
            .short_desc = definition.description,
            .context = shown.context,
            .vartype = shown.vartype,
            .source = if (line != null) "configuration file" else shown.source,
            .min_val = shown.min_val,
            .max_val = shown.max_val,
            .enumvals = shown.enumvals,
            .boot_val = shown.boot_val,
            .reset_val = shown.reset_val,
            .sourcefile = if (shown_line) |own| own.path else null,
            .sourceline = if (shown_line) |own| own.number else null,
            .pending_restart = false,
        });
    }

    /// What clocks show now, wherever they are.
    fn addTimeZones(self: *Rows, id: Id) !void {
        const now = std.Io.Clock.real.now(self.snapshot.db.io).toMicroseconds();
        const now_s = @divFloor(now, calendar.micros_per_second);
        if (id == .pg_timezone_abbrevs) {
            for (time_zone_abbreviations.names()) |name| {
                // SAFETY: it is one of them.
                const clock = time_zone_abbreviations.clockOf(name, now_s, .utc) orelse unreachable;
                try self.add(.pg_timezone_abbrevs, .{
                    .abbrev = name,
                    .utc_offset = offsetOf(&clock),
                    .is_dst = clock.is_summer,
                });
            }
            return;
        }
        for (0..time_zone.Names.count()) |i| {
            const zone: time_zone.Zone = .at(i);
            const clock = zone.clockAt(now_s);
            try self.add(.pg_timezone_names, .{
                .name = time_zone.Names.at(i),
                .abbrev = try self.arena.dupe(u8, clock.abbreviation.text()),
                .utc_offset = offsetOf(&clock),
                .is_dst = clock.is_summer,
            });
        }
    }

    fn offsetOf(clock: *const time_zone.Clock) Value {
        return .{ .interval = .{ .months = 0, .days = 0, .micros = clock.offset() } };
    }
};

/// How PostgreSQL has a value of a type in memory.
const Shape = struct {
    size: i16,
    alignment: []const u8,
    collation: u32,
    storage: []const u8,
    is_by_value: bool,

    /// The one of the values of a type, which can be a domain.
    fn ofValues(snapshot: *const Snapshot, target: cast.Target) Shape {
        if (target.column_type == .citext) return .of(system_types.text);
        const number = snapshot.typeNumber(target.withoutDomain());
        // An array of a type that somebody has made is like an array of numbers.
        const is_array = target.column_type == .array and system_types.find(number) == null;
        if (target.modifier.composite != null) return row;
        if (target.column_type == .extended) return long;
        return .of(if (is_array) system_types.integer_array else number);
    }

    /// Of a composite type and an array of them.
    const row: Shape = .{
        .size = -1,
        .alignment = "d",
        .collation = 0,
        .storage = "x",
        .is_by_value = false,
    };

    /// Of a type of an extension, as `vector` has it.
    const long: Shape = .{
        .size = -1,
        .alignment = "i",
        .collation = 0,
        .storage = "e",
        .is_by_value = false,
    };

    fn of(type_number: u32) Shape {
        const found = system_types.find(type_number) orelse return .{
            .size = 4,
            .alignment = "i",
            .collation = 0,
            .storage = "p",
            .is_by_value = true,
        };
        const collation: u32 = switch (found.type.number) {
            system_types.name => 950,
            else => if (found.type.hasCollation()) 100 else 0,
        };
        return .{
            .size = if (found.is_array) -1 else found.type.size,
            .alignment = if (found.is_array) "i" else switch (found.type.alignment) {
                'c' => "c",
                's' => "s",
                'i' => "i",
                'd' => "d",
                else => unreachable,
            },
            .collation = collation,
            .storage = if (found.is_array) "x" else found.type.storage(),
            .is_by_value = !found.is_array and found.type.isByValue(),
        };
    }
};

/// The access method of tables.
const heap = 2;
const internal_language = 12;
const sql_language = 14;
const plpgsql_language = 13_600;
/// The number of the encoding.
const utf8 = 6;

fn methodNumber(index: *const catalog.IndexInfo) u32 {
    return numberOfMethod(index.index_type);
}

fn numberOfMethod(index_type: catalog.IndexType) u32 {
    return switch (index_type) {
        .btree => 403,
        .hash => 405,
        .gist => 783,
        .gin => 2742,
        .brin => 3580,
        .hnsw => 13_696,
        .ivfflat => 13_697,
    };
}

pub fn numberOfTable(id: Id) u32 {
    return system_tables.tables[@backingInt(id)].number;
}

pub fn constraintNumber(
    snapshot: *Snapshot,
    table: []const u8,
    name: []const u8,
) Allocator.Error!u32 {
    return snapshot.numberFor("constraint", table, name);
}

pub fn domainCheckNumber(
    snapshot: *Snapshot,
    domain: []const u8,
    name: []const u8,
) Allocator.Error!u32 {
    return snapshot.numberFor("domain constraint", domain, name);
}
