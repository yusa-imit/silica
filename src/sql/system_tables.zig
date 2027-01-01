//! The tables of the system that a query can read, as PostgreSQL has them: their names, their
//! numbers and their columns. `system_rows.zig` has their rows.

const std = @import("std");
const assert = std.debug.assert;

const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const extended = @import("extended.zig");
const ObjectType = catalog.ObjectType;
const Target = cast.Target;
const TypeModifier = catalog.TypeModifier;

pub const Table = struct {
    id: Id,
    /// The number of the table in `pg_class`.
    number: u32,
    columns: []const ColumnInfo,
    /// The places of the columns that can be NULL.
    nullable: []const bool,

    pub fn name(self: *const Table) []const u8 {
        return @tagName(self.id);
    }

    /// Whether PostgreSQL has a view with this name.
    pub fn isView(self: *const Table) bool {
        return switch (self.id) {
            .pg_locks,
            .pg_cursors,
            .pg_file_settings,
            .pg_prepared_statements,
            .pg_roles,
            .pg_settings,
            .pg_stat_activity,
            .pg_stat_all_indexes,
            .pg_stat_all_tables,
            .pg_stat_archiver,
            .pg_stat_bgwriter,
            .pg_stat_database,
            .pg_stat_replication,
            .pg_stat_wal_receiver,
            .pg_stat_xact_all_tables,
            .pg_stats,
            .pg_timezone_abbrevs,
            .pg_timezone_names,
            => true,
            else => false,
        };
    }

    /// `text` has the name of each column, and its type with a `?` behind it if it can be NULL.
    fn of(comptime id: Id, comptime number: u32, comptime text: []const u8) Table {
        @setEvalBranchQuota(400_000);
        comptime var columns: []const ColumnInfo = &.{};
        comptime var nullable: []const bool = &.{};
        comptime var definitions = std.mem.tokenizeAny(u8, text, ",\n");
        inline while (comptime definitions.next()) |definition| {
            const column, const type_text = comptime std.mem.cutScalar(
                u8,
                std.mem.trim(u8, definition, " "),
                ' ',
            ).?;
            const target = comptime typeNamed(std.mem.trimEnd(u8, type_text, "?"));
            columns = columns ++ .{ColumnInfo{
                .name = column,
                .column_type = target.column_type,
                .modifier = target.modifier,
                .flags = .{},
            }};
            nullable = nullable ++ .{std.mem.endsWith(u8, type_text, "?")};
        }
        return .{ .id = id, .number = number, .columns = columns, .nullable = nullable };
    }
};

/// The type of a column here. The names are those of PostgreSQL.
fn typeNamed(comptime name: []const u8) Target {
    if (std.mem.endsWith(u8, name, "vector")) {
        const array = typeNamed(name[0 .. name.len - "vector".len] ++ "[]");
        var modifier = array.modifier;
        modifier.scale = TypeModifier.vector;
        return .{ .column_type = .array, .modifier = modifier };
    }
    if (std.mem.endsWith(u8, name, "[]")) {
        const element = typeNamed(name[0 .. name.len - "[]".len]);
        var modifier = element.modifier;
        modifier.element = element.column_type;
        return .{ .column_type = .array, .modifier = modifier };
    }
    if (std.meta.stringToEnum(ObjectType, name)) |object| {
        return .{ .column_type = .integer, .modifier = .{ .precision = @backingInt(object) } };
    }
    return switch (std.meta.stringToEnum(PlainType, name).?) {
        .bool => .{ .column_type = .boolean },
        .bytea => .{ .column_type = .blob },
        .char => .{ .column_type = .text, .modifier = .{ .precision = TypeModifier.code } },
        .float8 => .{ .column_type = .real },
        .float4 => .{ .column_type = .real, .modifier = .{ .precision = TypeModifier.real } },
        .inet => .{ .column_type = .inet },
        .int2 => .{ .column_type = .integer, .modifier = .{ .precision = 2 } },
        .int4 => .{ .column_type = .integer, .modifier = .{ .precision = 4 } },
        .int8 => .{ .column_type = .integer },
        .interval => .{ .column_type = .interval },
        .name => .{ .column_type = .text, .modifier = .{ .precision = TypeModifier.name } },
        .pg_lsn => extended.Kind.pg_lsn.target(0),
        .text => .{ .column_type = .text },
        .timestamptz => .{ .column_type = .timestamptz },
    };
}

const PlainType = enum {
    bool,
    bytea,
    char,
    float4,
    float8,
    inet,
    int2,
    int4,
    int8,
    interval,
    name,
    pg_lsn,
    text,
    timestamptz,
};

/// The table with a name, or null.
pub fn find(name: []const u8) ?*const Table {
    const id = std.meta.stringToEnum(Id, name) orelse return null;
    const table = &tables[@backingInt(id)];
    assert(table.id == id);
    return table;
}

pub const Id = enum {
    pg_aggregate,
    pg_am,
    pg_amop,
    pg_amproc,
    pg_attrdef,
    pg_attribute,
    pg_authid,
    pg_auth_members,
    pg_cast,
    pg_class,
    pg_collation,
    pg_constraint,
    pg_conversion,
    pg_database,
    pg_db_role_setting,
    pg_default_acl,
    pg_depend,
    pg_description,
    pg_enum,
    pg_event_trigger,
    pg_extension,
    pg_foreign_data_wrapper,
    pg_foreign_server,
    pg_foreign_table,
    pg_index,
    pg_inherits,
    pg_init_privs,
    pg_language,
    pg_largeobject,
    pg_largeobject_metadata,
    pg_namespace,
    pg_opclass,
    pg_operator,
    pg_opfamily,
    pg_parameter_acl,
    pg_partitioned_table,
    pg_policy,
    pg_proc,
    pg_publication,
    pg_publication_namespace,
    pg_publication_rel,
    pg_range,
    pg_rewrite,
    pg_seclabel,
    pg_sequence,
    pg_shdepend,
    pg_shdescription,
    pg_shseclabel,
    pg_statistic_ext,
    pg_subscription,
    pg_subscription_rel,
    pg_tablespace,
    pg_transform,
    pg_trigger,
    pg_ts_config,
    pg_ts_config_map,
    pg_ts_dict,
    pg_ts_parser,
    pg_ts_template,
    pg_type,
    pg_user_mapping,
    pg_locks,
    pg_cursors,
    pg_file_settings,
    pg_prepared_statements,
    pg_roles,
    pg_settings,
    pg_stat_activity,
    pg_stat_all_indexes,
    pg_stat_all_tables,
    pg_stat_archiver,
    pg_stat_bgwriter,
    pg_stat_database,
    pg_stat_replication,
    pg_stat_wal_receiver,
    pg_stat_xact_all_tables,
    pg_stats,
    pg_timezone_abbrevs,
    pg_timezone_names,
};

/// In the order of `Id`. A tree of an expression is a TEXT here, a list of privileges is a TEXT[],
/// and the number of a transaction is an OID.
pub const tables = [_]Table{
    .of(.pg_aggregate, 2600,
        \\aggfnoid regproc, aggkind char, aggnumdirectargs int2, aggtransfn regproc,
        \\aggfinalfn regproc, aggcombinefn regproc, aggserialfn regproc,
        \\aggdeserialfn regproc, aggmtransfn regproc, aggminvtransfn regproc,
        \\aggmfinalfn regproc, aggfinalextra bool, aggmfinalextra bool, aggfinalmodify char,
        \\aggmfinalmodify char, aggsortop oid, aggtranstype oid, aggtransspace int4,
        \\aggmtranstype oid, aggmtransspace int4, agginitval text?, aggminitval text?
    ),
    .of(.pg_am, 2601,
        \\oid oid, amname name, amhandler regproc, amtype char
    ),
    .of(.pg_amop, 2602,
        \\oid oid, amopfamily oid, amoplefttype oid, amoprighttype oid, amopstrategy int2,
        \\amoppurpose char, amopopr oid, amopmethod oid, amopsortfamily oid
    ),
    .of(.pg_amproc, 2603,
        \\oid oid, amprocfamily oid, amproclefttype oid, amprocrighttype oid, amprocnum int2,
        \\amproc regproc
    ),
    .of(.pg_attrdef, 2604,
        \\oid oid, adrelid oid, adnum int2, adbin text
    ),
    .of(.pg_attribute, 1249,
        \\attrelid oid, attname name, atttypid oid, attlen int2, attnum int2, attcacheoff int4,
        \\atttypmod int4, attndims int2, attbyval bool, attalign char, attstorage char,
        \\attcompression char, attnotnull bool, atthasdef bool, atthasmissing bool,
        \\attidentity char, attgenerated char, attisdropped bool, attislocal bool,
        \\attinhcount int2, attstattarget int2, attcollation oid, attacl text[]?,
        \\attoptions text[]?, attfdwoptions text[]?, attmissingval text?
    ),
    .of(.pg_authid, 1260,
        \\oid oid, rolname name, rolsuper bool, rolinherit bool, rolcreaterole bool,
        \\rolcreatedb bool, rolcanlogin bool, rolreplication bool, rolbypassrls bool,
        \\rolconnlimit int4, rolpassword text?, rolvaliduntil timestamptz?
    ),
    .of(.pg_auth_members, 1261,
        \\oid oid, roleid oid, member oid, grantor oid, admin_option bool, inherit_option bool,
        \\set_option bool
    ),
    .of(.pg_cast, 2605,
        \\oid oid, castsource oid, casttarget oid, castfunc oid, castcontext char,
        \\castmethod char
    ),
    .of(.pg_class, 1259,
        \\oid oid, relname name, relnamespace oid, reltype oid, reloftype oid, relowner oid,
        \\relam oid, relfilenode oid, reltablespace oid, relpages int4, reltuples float4,
        \\relallvisible int4, reltoastrelid oid, relhasindex bool, relisshared bool,
        \\relpersistence char, relkind char, relnatts int2, relchecks int2, relhasrules bool,
        \\relhastriggers bool, relhassubclass bool, relrowsecurity bool,
        \\relforcerowsecurity bool, relispopulated bool, relreplident char, relispartition bool,
        \\relrewrite oid, relfrozenxid xid, relminmxid xid, relacl text[]?, reloptions text[]?,
        \\relpartbound text?
    ),
    .of(.pg_collation, 3456,
        \\oid oid, collname name, collnamespace oid, collowner oid, collprovider char,
        \\collisdeterministic bool, collencoding int4, collcollate text?, collctype text?,
        \\colliculocale text?, collicurules text?, collversion text?
    ),
    .of(.pg_constraint, 2606,
        \\oid oid, conname name, connamespace oid, contype char, condeferrable bool,
        \\condeferred bool, convalidated bool, conrelid oid, contypid oid, conindid oid,
        \\conparentid oid, confrelid oid, confupdtype char, confdeltype char,
        \\confmatchtype char, conislocal bool, coninhcount int2, connoinherit bool,
        \\conkey int2[]?, confkey int2[]?, conpfeqop oid[]?, conppeqop oid[]?, conffeqop oid[]?,
        \\confdelsetcols int2[]?, conexclop oid[]?, conbin text?
    ),
    .of(.pg_conversion, 2607,
        \\oid oid, conname name, connamespace oid, conowner oid, conforencoding int4,
        \\contoencoding int4, conproc regproc, condefault bool
    ),
    .of(.pg_database, 1262,
        \\oid oid, datname name, datdba oid, encoding int4, datlocprovider char,
        \\datistemplate bool, datallowconn bool, datconnlimit int4, datfrozenxid xid,
        \\datminmxid xid, dattablespace oid, datcollate text, datctype text, daticulocale text?,
        \\daticurules text?, datcollversion text?, datacl text[]?
    ),
    .of(.pg_db_role_setting, 2964,
        \\setdatabase oid, setrole oid, setconfig text[]?
    ),
    .of(.pg_default_acl, 826,
        \\oid oid, defaclrole oid, defaclnamespace oid, defaclobjtype char, defaclacl text[]
    ),
    .of(.pg_depend, 2608,
        \\classid oid, objid oid, objsubid int4, refclassid oid, refobjid oid, refobjsubid int4,
        \\deptype char
    ),
    .of(.pg_description, 2609,
        \\objoid oid, classoid oid, objsubid int4, description text
    ),
    .of(.pg_enum, 3501,
        \\oid oid, enumtypid oid, enumsortorder float4, enumlabel name
    ),
    .of(.pg_event_trigger, 3466,
        \\oid oid, evtname name, evtevent name, evtowner oid, evtfoid oid, evtenabled char,
        \\evttags text[]?
    ),
    .of(.pg_extension, 3079,
        \\oid oid, extname name, extowner oid, extnamespace oid, extrelocatable bool,
        \\extversion text, extconfig oid[]?, extcondition text[]?
    ),
    .of(.pg_foreign_data_wrapper, 2328,
        \\oid oid, fdwname name, fdwowner oid, fdwhandler oid, fdwvalidator oid, fdwacl text[]?,
        \\fdwoptions text[]?
    ),
    .of(.pg_foreign_server, 1417,
        \\oid oid, srvname name, srvowner oid, srvfdw oid, srvtype text?, srvversion text?,
        \\srvacl text[]?, srvoptions text[]?
    ),
    .of(.pg_foreign_table, 3118,
        \\ftrelid oid, ftserver oid, ftoptions text[]?
    ),
    .of(.pg_index, 2610,
        \\indexrelid oid, indrelid oid, indnatts int2, indnkeyatts int2, indisunique bool,
        \\indnullsnotdistinct bool, indisprimary bool, indisexclusion bool, indimmediate bool,
        \\indisclustered bool, indisvalid bool, indcheckxmin bool, indisready bool,
        \\indislive bool, indisreplident bool, indkey int2vector, indcollation oidvector,
        \\indclass oidvector, indoption int2vector, indexprs text?, indpred text?
    ),
    .of(.pg_inherits, 2611,
        \\inhrelid oid, inhparent oid, inhseqno int4, inhdetachpending bool
    ),
    .of(.pg_init_privs, 3394,
        \\objoid oid, classoid oid, objsubid int4, privtype char, initprivs text[]
    ),
    .of(.pg_language, 2612,
        \\oid oid, lanname name, lanowner oid, lanispl bool, lanpltrusted bool,
        \\lanplcallfoid oid, laninline oid, lanvalidator oid, lanacl text[]?
    ),
    .of(.pg_largeobject, 2613,
        \\loid oid, pageno int4, data bytea
    ),
    .of(.pg_largeobject_metadata, 2995,
        \\oid oid, lomowner oid, lomacl text[]?
    ),
    .of(.pg_namespace, 2615,
        \\oid oid, nspname name, nspowner oid, nspacl text[]?
    ),
    .of(.pg_opclass, 2616,
        \\oid oid, opcmethod oid, opcname name, opcnamespace oid, opcowner oid, opcfamily oid,
        \\opcintype oid, opcdefault bool, opckeytype oid
    ),
    .of(.pg_operator, 2617,
        \\oid oid, oprname name, oprnamespace oid, oprowner oid, oprkind char, oprcanmerge bool,
        \\oprcanhash bool, oprleft oid, oprright oid, oprresult oid, oprcom oid, oprnegate oid,
        \\oprcode regproc, oprrest regproc, oprjoin regproc
    ),
    .of(.pg_opfamily, 2753,
        \\oid oid, opfmethod oid, opfname name, opfnamespace oid, opfowner oid
    ),
    .of(.pg_parameter_acl, 6243,
        \\oid oid, parname text, paracl text[]?
    ),
    .of(.pg_partitioned_table, 3350,
        \\partrelid oid, partstrat char, partnatts int2, partdefid oid, partattrs int2vector,
        \\partclass oidvector, partcollation oidvector, partexprs text?
    ),
    .of(.pg_policy, 3256,
        \\oid oid, polname name, polrelid oid, polcmd char, polpermissive bool, polroles oid[],
        \\polqual text?, polwithcheck text?
    ),
    .of(.pg_proc, 1255,
        \\oid oid, proname name, pronamespace oid, proowner oid, prolang oid, procost float4,
        \\prorows float4, provariadic oid, prosupport regproc, prokind char, prosecdef bool,
        \\proleakproof bool, proisstrict bool, proretset bool, provolatile char,
        \\proparallel char, pronargs int2, pronargdefaults int2, prorettype oid,
        \\proargtypes oidvector, proallargtypes oid[]?, proargmodes char[]?,
        \\proargnames text[]?, proargdefaults text?, protrftypes oid[]?, prosrc text,
        \\probin text?, prosqlbody text?, proconfig text[]?, proacl text[]?
    ),
    .of(.pg_publication, 6104,
        \\oid oid, pubname name, pubowner oid, puballtables bool, pubinsert bool,
        \\pubupdate bool, pubdelete bool, pubtruncate bool, pubviaroot bool
    ),
    .of(.pg_publication_namespace, 6237,
        \\oid oid, pnpubid oid, pnnspid oid
    ),
    .of(.pg_publication_rel, 6106,
        \\oid oid, prpubid oid, prrelid oid, prqual text?, prattrs int2vector?
    ),
    .of(.pg_range, 3541,
        \\rngtypid oid, rngsubtype oid, rngmultitypid oid, rngcollation oid, rngsubopc oid,
        \\rngcanonical regproc, rngsubdiff regproc
    ),
    .of(.pg_rewrite, 2618,
        \\oid oid, rulename name, ev_class oid, ev_type char, ev_enabled char, is_instead bool,
        \\ev_qual text, ev_action text
    ),
    .of(.pg_seclabel, 3596,
        \\objoid oid, classoid oid, objsubid int4, provider text, label text
    ),
    .of(.pg_sequence, 2224,
        \\seqrelid oid, seqtypid oid, seqstart int8, seqincrement int8, seqmax int8,
        \\seqmin int8, seqcache int8, seqcycle bool
    ),
    .of(.pg_shdepend, 1214,
        \\dbid oid, classid oid, objid oid, objsubid int4, refclassid oid, refobjid oid,
        \\deptype char
    ),
    .of(.pg_shdescription, 2396,
        \\objoid oid, classoid oid, description text
    ),
    .of(.pg_shseclabel, 3592,
        \\objoid oid, classoid oid, provider text, label text
    ),
    .of(.pg_statistic_ext, 3381,
        \\oid oid, stxrelid oid, stxname name, stxnamespace oid, stxowner oid,
        \\stxstattarget int4, stxkeys int2vector, stxkind char[], stxexprs text?
    ),
    .of(.pg_subscription, 6100,
        \\oid oid, subdbid oid, subskiplsn pg_lsn, subname name, subowner oid, subenabled bool,
        \\subbinary bool, substream char, subtwophasestate char, subdisableonerr bool,
        \\subpasswordrequired bool, subrunasowner bool, subconninfo text, subslotname name?,
        \\subsynccommit text, subpublications text[], suborigin text?
    ),
    .of(.pg_subscription_rel, 6102,
        \\srsubid oid, srrelid oid, srsubstate char, srsublsn pg_lsn?
    ),
    .of(.pg_tablespace, 1213,
        \\oid oid, spcname name, spcowner oid, spcacl text[]?, spcoptions text[]?
    ),
    .of(.pg_transform, 3576,
        \\oid oid, trftype oid, trflang oid, trffromsql regproc, trftosql regproc
    ),
    .of(.pg_trigger, 2620,
        \\oid oid, tgrelid oid, tgparentid oid, tgname name, tgfoid oid, tgtype int2,
        \\tgenabled char, tgisinternal bool, tgconstrrelid oid, tgconstrindid oid,
        \\tgconstraint oid, tgdeferrable bool, tginitdeferred bool, tgnargs int2,
        \\tgattr int2vector, tgargs bytea, tgqual text?, tgoldtable name?, tgnewtable name?
    ),
    .of(.pg_ts_config, 3602,
        \\oid oid, cfgname name, cfgnamespace oid, cfgowner oid, cfgparser oid
    ),
    .of(.pg_ts_config_map, 3603,
        \\mapcfg oid, maptokentype int4, mapseqno int4, mapdict oid
    ),
    .of(.pg_ts_dict, 3600,
        \\oid oid, dictname name, dictnamespace oid, dictowner oid, dicttemplate oid,
        \\dictinitoption text?
    ),
    .of(.pg_ts_parser, 3601,
        \\oid oid, prsname name, prsnamespace oid, prsstart regproc, prstoken regproc,
        \\prsend regproc, prsheadline regproc, prslextype regproc
    ),
    .of(.pg_ts_template, 3764,
        \\oid oid, tmplname name, tmplnamespace oid, tmplinit regproc, tmpllexize regproc
    ),
    .of(.pg_type, 1247,
        \\oid oid, typname name, typnamespace oid, typowner oid, typlen int2, typbyval bool,
        \\typtype char, typcategory char, typispreferred bool, typisdefined bool, typdelim char,
        \\typrelid oid, typsubscript regproc, typelem oid, typarray oid, typinput regproc,
        \\typoutput regproc, typreceive regproc, typsend regproc, typmodin regproc,
        \\typmodout regproc, typanalyze regproc, typalign char, typstorage char,
        \\typnotnull bool, typbasetype oid, typtypmod int4, typndims int4, typcollation oid,
        \\typdefaultbin text?, typdefault text?, typacl text[]?
    ),
    .of(.pg_user_mapping, 1418,
        \\oid oid, umuser oid, umserver oid, umoptions text[]?
    ),
    .of(.pg_locks, 12073,
        \\locktype text?, database oid?, relation oid?, page int4?, tuple int8?, virtualxid text?,
        \\transactionid xid?, classid oid?, objid oid?, objsubid int2?, virtualtransaction text?,
        \\pid int4?, mode text?, granted bool?, fastpath bool?, waitstart timestamptz?
    ),
    .of(.pg_cursors, 12077,
        \\name text?, statement text?, is_holdable bool?, is_binary bool?, is_scrollable bool?,
        \\creation_time timestamptz?
    ),
    .of(.pg_file_settings, 12110,
        \\sourcefile text?, sourceline int4?, seqno int4?, name text?, setting text?,
        \\applied bool?, error text?
    ),
    .of(.pg_prepared_statements, 12095,
        \\name text?, statement text?, prepare_time timestamptz?, parameter_types regtype[]?,
        \\result_types regtype[]?, from_sql bool?, generic_plans int8?, custom_plans int8?
    ),
    .of(.pg_roles, 12000,
        \\rolname name?, rolsuper bool?, rolinherit bool?, rolcreaterole bool?,
        \\rolcreatedb bool?, rolcanlogin bool?, rolreplication bool?, rolconnlimit int4?,
        \\rolpassword text?, rolvaliduntil timestamptz?, rolbypassrls bool?, rolconfig text[]?,
        \\oid oid?
    ),
    .of(.pg_settings, 12104,
        \\name text?, setting text?, unit text?, category text?, short_desc text?,
        \\extra_desc text?, context text?, vartype text?, source text?, min_val text?,
        \\max_val text?, enumvals text[]?, boot_val text?, reset_val text?, sourcefile text?,
        \\sourceline int4?, pending_restart bool?
    ),
    .of(.pg_stat_activity, 12222,
        \\datid oid?, datname name?, pid int4?, leader_pid int4?, usesysid oid?, usename name?,
        \\application_name text?, client_addr inet?, client_hostname text?, client_port int4?,
        \\backend_start timestamptz?, xact_start timestamptz?, query_start timestamptz?,
        \\state_change timestamptz?, wait_event_type text?, wait_event text?, state text?,
        \\backend_xid xid?, backend_xmin xid?, query_id int8?, query text?, backend_type text?
    ),
    .of(.pg_stat_all_indexes, 12183,
        \\relid oid?, indexrelid oid?, schemaname name?, relname name?, indexrelname name?,
        \\idx_scan int8?, last_idx_scan timestamptz?, idx_tup_read int8?, idx_tup_fetch int8?
    ),
    .of(.pg_stat_all_tables, 12142,
        \\relid oid?, schemaname name?, relname name?, seq_scan int8?, last_seq_scan timestamptz?,
        \\seq_tup_read int8?, idx_scan int8?, last_idx_scan timestamptz?, idx_tup_fetch int8?,
        \\n_tup_ins int8?, n_tup_upd int8?, n_tup_del int8?, n_tup_hot_upd int8?,
        \\n_tup_newpage_upd int8?, n_live_tup int8?, n_dead_tup int8?, n_mod_since_analyze int8?,
        \\n_ins_since_vacuum int8?, last_vacuum timestamptz?, last_autovacuum timestamptz?,
        \\last_analyze timestamptz?, last_autoanalyze timestamptz?, vacuum_count int8?,
        \\autovacuum_count int8?, analyze_count int8?, autoanalyze_count int8?
    ),
    .of(.pg_stat_archiver, 12285,
        \\archived_count int8?, last_archived_wal text?, last_archived_time timestamptz?,
        \\failed_count int8?, last_failed_wal text?, last_failed_time timestamptz?,
        \\stats_reset timestamptz?
    ),
    .of(.pg_stat_bgwriter, 12289,
        \\checkpoints_timed int8?, checkpoints_req int8?, checkpoint_write_time float8?,
        \\checkpoint_sync_time float8?, buffers_checkpoint int8?, buffers_clean int8?,
        \\maxwritten_clean int8?, buffers_backend int8?, buffers_backend_fsync int8?,
        \\buffers_alloc int8?, stats_reset timestamptz?
    ),
    .of(.pg_stat_database, 12266,
        \\datid oid?, datname name?, numbackends int4?, xact_commit int8?, xact_rollback int8?,
        \\blks_read int8?, blks_hit int8?, tup_returned int8?, tup_fetched int8?,
        \\tup_inserted int8?, tup_updated int8?, tup_deleted int8?, conflicts int8?,
        \\temp_files int8?, temp_bytes int8?, deadlocks int8?, checksum_failures int8?,
        \\checksum_last_failure timestamptz?, blk_read_time float8?, blk_write_time float8?,
        \\session_time float8?, active_time float8?, idle_in_transaction_time float8?,
        \\sessions int8?, sessions_abandoned int8?, sessions_fatal int8?, sessions_killed int8?,
        \\stats_reset timestamptz?
    ),
    .of(.pg_stat_replication, 12227,
        \\pid int4?, usesysid oid?, usename name?, application_name text?, client_addr inet?,
        \\client_hostname text?, client_port int4?, backend_start timestamptz?, backend_xmin xid?,
        \\state text?, sent_lsn pg_lsn?, write_lsn pg_lsn?, flush_lsn pg_lsn?, replay_lsn pg_lsn?,
        \\write_lag interval?, flush_lag interval?, replay_lag interval?, sync_priority int4?,
        \\sync_state text?, reply_time timestamptz?
    ),
    .of(.pg_stat_wal_receiver, 12236,
        \\pid int4?, status text?, receive_start_lsn pg_lsn?, receive_start_tli int4?,
        \\written_lsn pg_lsn?, flushed_lsn pg_lsn?, received_tli int4?,
        \\last_msg_send_time timestamptz?, last_msg_receipt_time timestamptz?,
        \\latest_end_lsn pg_lsn?, latest_end_time timestamptz?, slot_name text?,
        \\sender_host text?, sender_port int4?, conninfo text?
    ),
    .of(.pg_stat_xact_all_tables, 12147,
        \\relid oid?, schemaname name?, relname name?, seq_scan int8?, seq_tup_read int8?,
        \\idx_scan int8?, idx_tup_fetch int8?, n_tup_ins int8?, n_tup_upd int8?, n_tup_del int8?,
        \\n_tup_hot_upd int8?, n_tup_newpage_upd int8?
    ),
    .of(.pg_stats, 12053,
        \\schemaname name?, tablename name?, attname name?, inherited bool?, null_frac float4?,
        \\avg_width int4?, n_distinct float4?, most_common_vals text?, most_common_freqs float4[]?,
        \\histogram_bounds text?, correlation float4?, most_common_elems text?,
        \\most_common_elem_freqs float4[]?, elem_count_histogram float4[]?
    ),
    .of(.pg_timezone_abbrevs, 12122,
        \\abbrev text?, utc_offset interval?, is_dst bool?
    ),
    .of(.pg_timezone_names, 12126,
        \\name text?, abbrev text?, utc_offset interval?, is_dst bool?
    ),
};
