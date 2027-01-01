//! The views of the system: queries over the tables in `system_tables.zig`, as PostgreSQL has them.
//! No database has them in its file.

const std = @import("std");

const extension = @import("extension.zig");

pub const View = struct {
    name: []const u8,
    columns: []const []const u8,
    /// The query whose columns these are.
    query: []const u8,

    pub const Entry = struct { []const u8, View };

    fn of(
        comptime name: []const u8,
        comptime columns: []const u8,
        comptime query: []const u8,
    ) Entry {
        return .{ name, .{ .name = name, .columns = namesIn(columns), .query = query } };
    }

    /// The view `family_part`, as `pg_stat_user_tables`: what `family_all_...` has of the
    /// user's schemas, or of those of the system.
    fn part(
        comptime family: []const u8,
        comptime name: []const u8,
        comptime columns: []const u8,
    ) Entry {
        const whose, const kind = comptime std.mem.cutScalar(u8, name, '_').?;
        const where = if (std.mem.eql(u8, whose, "user")) users else systems;
        const query = "SELECT * FROM " ++ family ++ "_all_" ++ kind ++ "\n" ++ where;
        return of(family ++ "_" ++ name, columns, query);
    }

    /// A view of what no database here has. `columns` has the type of each too.
    fn empty(comptime name: []const u8, comptime columns: []const u8) Entry {
        @setEvalBranchQuota(100_000);
        var names: []const []const u8 = &.{};
        var query: []const u8 = "SELECT ";
        var definitions = std.mem.tokenizeAny(u8, columns, ",\n");
        while (definitions.next()) |definition| {
            const column, const target =
                std.mem.cutScalar(u8, std.mem.trim(u8, definition, " "), ' ').?;
            if (names.len > 0) query = query ++ ", ";
            query = query ++ "NULL::" ++ target;
            names = names ++ .{column};
        }
        return .{ name, .{ .name = name, .columns = names, .query = query ++ " WHERE false" } };
    }

    /// A view of `information_schema`. A line of `columns` is `name, name: value`, and goes on
    /// in the next one if that begins with spaces.
    pub fn standard(
        comptime name: []const u8,
        comptime columns: []const u8,
        comptime tables: []const u8,
    ) Entry {
        @setEvalBranchQuota(100_000);
        const full = information_schema ++ name;
        var names: []const []const u8 = &.{};
        var query: []const u8 = "SELECT ";
        var lines = std.mem.splitScalar(u8, columns, '\n');
        while (lines.next()) |line| {
            if (line[0] == ' ') {
                query = query ++ "\n" ++ line;
                continue;
            }
            const left, const value = std.mem.cut(u8, line, ": ").?;
            for (namesIn(left)) |column| {
                if (names.len > 0) query = query ++ ",\n";
                query = query ++ value;
                names = names ++ .{column};
            }
        }
        return .{ full, .{
            .name = full,
            .columns = names,
            .query = query ++ "\n" ++ tables,
        } };
    }

    fn namesIn(comptime text: []const u8) []const []const u8 {
        @setEvalBranchQuota(20_000);
        var names: []const []const u8 = &.{};
        var rest = std.mem.tokenizeAny(u8, text, ", \n");
        while (rest.next()) |name| names = names ++ .{name};
        return names;
    }
};

/// What the names of the views in `information_schema` begin with.
pub const information_schema = "information_schema.";

pub const views = std.StaticStringMap(View).initComptime(own ++
    @import("information_schema.zig").views);

const table_statistics =
    \\relid, schemaname, relname, seq_scan, last_seq_scan, seq_tup_read, idx_scan, last_idx_scan,
    \\idx_tup_fetch, n_tup_ins, n_tup_upd, n_tup_del, n_tup_hot_upd, n_tup_newpage_upd, n_live_tup,
    \\n_dead_tup, n_mod_since_analyze, n_ins_since_vacuum, last_vacuum, last_autovacuum,
    \\last_analyze, last_autoanalyze, vacuum_count, autovacuum_count, analyze_count,
    \\autoanalyze_count
;

const transaction_statistics =
    \\relid, schemaname, relname, seq_scan, seq_tup_read, idx_scan, idx_tup_fetch, n_tup_ins,
    \\n_tup_upd, n_tup_del, n_tup_hot_upd, n_tup_newpage_upd
;

const users =
    \\WHERE schemaname NOT IN ('pg_catalog', 'information_schema') AND schemaname !~ '^pg_toast'
;

const systems =
    \\WHERE schemaname IN ('pg_catalog', 'information_schema') OR schemaname ~ '^pg_toast'
;

const index_statistics =
    \\relid, indexrelid, schemaname, relname, indexrelname, idx_scan, last_idx_scan,
    \\idx_tup_read, idx_tup_fetch
;

/// What CREATE EXTENSION takes.
const extensions = rows: {
    var rows: []const u8 = "";
    for (&extension.all) |*each| {
        const start = if (rows.len > 0) ", ('" else "('";
        rows = rows ++ start ++ each.name ++ "', '" ++ each.version ++ "', '" ++
            each.description ++ "')";
    }
    break :rows rows;
};

const page_statistics =
    \\relid, schemaname, relname, heap_blks_read, heap_blks_hit, idx_blks_read, idx_blks_hit,
    \\toast_blks_read, toast_blks_hit, tidx_blks_read, tidx_blks_hit
;

const index_pages =
    \\relid, indexrelid, schemaname, relname, indexrelname, idx_blks_read, idx_blks_hit
;

const own = [_]View.Entry{
    View.of(
        "pg_available_extensions",
        "name, default_version, installed_version, comment",
        "SELECT a.name::NAME, a.version, e.extversion, a.comment\nFROM (VALUES " ++ extensions ++
            ") AS a (name, version, comment)\nLEFT JOIN pg_extension e ON e.extname = a.name",
    ),
    View.of(
        "pg_policies",
        "schemaname, tablename, policyname, permissive, roles, cmd, qual, with_check",
        \\SELECT n.nspname, c.relname, p.polname,
        \\  CASE WHEN p.polpermissive THEN 'PERMISSIVE' ELSE 'RESTRICTIVE' END,
        \\  CASE WHEN p.polroles = '{0}' THEN '{public}'::name[] ELSE ARRAY(SELECT r.rolname
        \\    FROM pg_roles r WHERE r.oid = ANY (p.polroles) ORDER BY 1) END,
        \\  CASE p.polcmd WHEN 'r' THEN 'SELECT' WHEN 'a' THEN 'INSERT' WHEN 'w' THEN 'UPDATE'
        \\    WHEN 'd' THEN 'DELETE' ELSE 'ALL' END,
        \\  p.polqual, p.polwithcheck
        \\FROM pg_policy p JOIN pg_class c ON c.oid = p.polrelid
        \\  LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        ,
    ),
    View.of("pg_indexes", "schemaname, tablename, indexname, tablespace, indexdef",
        \\SELECT n.nspname, c.relname, i.relname, t.spcname, pg_get_indexdef(i.oid)
        \\FROM pg_index x
        \\JOIN pg_class c ON c.oid = x.indrelid
        \\JOIN pg_class i ON i.oid = x.indexrelid
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\LEFT JOIN pg_tablespace t ON t.oid = i.reltablespace
        \\WHERE c.relkind IN ('r', 'm', 'p') AND i.relkind IN ('i', 'I')
    ),
    View.of(
        "pg_matviews",
        "schemaname, matviewname, matviewowner, tablespace, hasindexes, ispopulated, definition",
        \\SELECT n.nspname, c.relname, pg_get_userbyid(c.relowner), t.spcname, c.relhasindex,
        \\    c.relispopulated, pg_get_viewdef(c.oid)
        \\FROM pg_class c
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\LEFT JOIN pg_tablespace t ON t.oid = c.reltablespace
        \\WHERE c.relkind = 'm'
        ,
    ),
    View.of(
        "pg_seclabels",
        "objoid, classoid, objsubid, objtype, objnamespace, objname, provider, label",
        \\SELECT objoid, classoid, objsubid, ''::text, 0::oid, ''::text, provider, label
        \\FROM pg_seclabel
        ,
    ),
    View.of("pg_sequences",
        \\schemaname, sequencename, sequenceowner, data_type, start_value, min_value, max_value,
        \\increment_by, cycle, cache_size, last_value
    ,
        \\SELECT n.nspname, c.relname, pg_get_userbyid(c.relowner), s.seqtypid::regtype, s.seqstart,
        \\    s.seqmin, s.seqmax, s.seqincrement, s.seqcycle, s.seqcache,
        \\    pg_sequence_last_value(c.oid)
        \\FROM pg_sequence s
        \\JOIN pg_class c ON c.oid = s.seqrelid
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
    ),
    // Nobody counts for which table a page was read.
    View.of("pg_statio_all_tables", page_statistics,
        \\SELECT c.oid, n.nspname, c.relname, NULL::bigint, NULL::bigint, NULL::bigint,
        \\    NULL::bigint, NULL::bigint, NULL::bigint, NULL::bigint, NULL::bigint
        \\FROM pg_class c
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE c.relkind IN ('r', 't', 'm')
    ),
    View.part("pg_statio", "user_tables", page_statistics),
    View.part("pg_statio", "sys_tables", page_statistics),
    View.of("pg_statio_all_indexes", index_pages,
        \\SELECT relid, indexrelid, schemaname, relname, indexrelname, NULL::bigint, NULL::bigint
        \\FROM pg_stat_all_indexes
    ),
    View.part("pg_statio", "user_indexes", index_pages),
    View.part("pg_statio", "sys_indexes", index_pages),
    View.part("pg_stat", "user_tables", table_statistics),
    View.part("pg_stat", "sys_tables", table_statistics),
    View.part("pg_stat_xact", "user_tables", transaction_statistics),
    View.part("pg_stat_xact", "sys_tables", transaction_statistics),
    View.part("pg_stat", "user_indexes", index_statistics),
    View.part("pg_stat", "sys_indexes", index_statistics),
    View.of("pg_stat_database_conflicts",
        \\datid, datname, confl_tablespace, confl_lock, confl_snapshot, confl_bufferpin,
        \\confl_deadlock, confl_active_logicalslot
    ,
        \\SELECT oid, datname, 0::bigint, 0::bigint, 0::bigint, 0::bigint, 0::bigint, 0::bigint
        \\FROM pg_database
    ),
    View.of("pg_stat_ssl", "pid, ssl, version, cipher, bits, client_dn, client_serial, issuer_dn",
        \\SELECT pid, false, NULL::text, NULL::text, NULL::integer, NULL::text, NULL::numeric,
        \\    NULL::text
        \\FROM pg_stat_activity
        \\WHERE client_port IS NOT NULL
    ),
    View.of("pg_stat_gssapi",
        \\pid, gss_authenticated, principal, encrypted, credentials_delegated
    ,
        \\SELECT pid, false, NULL::text, false, false
        \\FROM pg_stat_activity
        \\WHERE client_port IS NOT NULL
    ),
    View.of("pg_stat_wal",
        \\wal_records, wal_fpi, wal_bytes, wal_buffers_full, wal_write, wal_sync, wal_write_time,
        \\wal_sync_time, stats_reset
    ,
        \\SELECT NULL::bigint, NULL::bigint, NULL::numeric, NULL::bigint, NULL::bigint,
        \\    NULL::bigint, NULL::float8, NULL::float8, stats_reset
        \\FROM pg_stat_bgwriter
    ),
    View.empty("pg_stat_io",
        \\backend_type text, object text, context text, reads int8, read_time float8, writes int8,
        \\write_time float8, writebacks int8, writeback_time float8, extends int8,
        \\extend_time float8, op_bytes int8, hits int8, evictions int8, reuses int8, fsyncs int8,
        \\fsync_time float8, stats_reset timestamptz
    ),
    View.empty("pg_stat_slru",
        \\name text, blks_zeroed int8, blks_hit int8, blks_read int8, blks_written int8,
        \\blks_exists int8, flushes int8, truncates int8, stats_reset timestamptz
    ),
    View.empty("pg_hba_file_rules",
        \\rule_number int4, file_name text, line_number int4, type text, database text[],
        \\user_name text[], address text, netmask text, auth_method text, options text[],
        \\error text
    ),
    View.empty("pg_publication_tables",
        \\pubname name, schemaname name, tablename name, attnames name[], rowfilter text
    ),
    View.empty("pg_replication_slots",
        \\slot_name name, plugin name, slot_type text, datoid oid, database name, temporary bool,
        \\active bool, active_pid int4, xmin xid, catalog_xmin xid, restart_lsn pg_lsn,
        \\confirmed_flush_lsn pg_lsn, wal_status text, safe_wal_size int8, two_phase bool,
        \\conflicting bool
    ),
    View.empty("pg_stat_replication_slots",
        \\slot_name text, spill_txns int8, spill_count int8, spill_bytes int8, stream_txns int8,
        \\stream_count int8, stream_bytes int8, total_txns int8, total_bytes int8,
        \\stats_reset timestamptz
    ),
    View.empty("pg_replication_origin_status",
        \\local_id oid, external_id text, remote_lsn pg_lsn, local_lsn pg_lsn
    ),
    View.empty("pg_stat_subscription",
        \\subid oid, subname name, pid int4, leader_pid int4, relid oid, received_lsn pg_lsn,
        \\last_msg_send_time timestamptz, last_msg_receipt_time timestamptz,
        \\latest_end_lsn pg_lsn, latest_end_time timestamptz
    ),
    View.empty("pg_stat_subscription_stats",
        \\subid oid, subname name, apply_error_count int8, sync_error_count int8,
        \\stats_reset timestamptz
    ),
    View.empty("pg_prepared_xacts",
        \\transaction xid, gid text, prepared timestamptz, owner name, database name
    ),
    View.empty("pg_stat_user_functions",
        \\funcid oid, schemaname name, funcname name, calls int8, total_time float8,
        \\self_time float8
    ),
    View.empty("pg_stat_progress_analyze",
        \\pid int4, datid oid, datname name, relid oid, phase text, sample_blks_total int8,
        \\sample_blks_scanned int8, ext_stats_total int8, ext_stats_computed int8,
        \\child_tables_total int8, child_tables_done int8, current_child_table_relid oid
    ),
    View.empty("pg_stat_progress_basebackup",
        \\pid int4, phase text, backup_total int8, backup_streamed int8, tablespaces_total int8,
        \\tablespaces_streamed int8
    ),
    View.empty("pg_stat_progress_cluster",
        \\pid int4, datid oid, datname name, relid oid, command text, phase text,
        \\cluster_index_relid oid, heap_tuples_scanned int8, heap_tuples_written int8,
        \\heap_blks_total int8, heap_blks_scanned int8, index_rebuild_count int8
    ),
    View.empty("pg_stat_progress_copy",
        \\pid int4, datid oid, datname name, relid oid, command text, type text,
        \\bytes_processed int8, bytes_total int8, tuples_processed int8, tuples_excluded int8
    ),
    View.empty("pg_stat_progress_create_index",
        \\pid int4, datid oid, datname name, relid oid, index_relid oid, command text, phase text,
        \\lockers_total int8, lockers_done int8, current_locker_pid int8, blocks_total int8,
        \\blocks_done int8, tuples_total int8, tuples_done int8, partitions_total int8,
        \\partitions_done int8
    ),
    View.empty("pg_stat_progress_vacuum",
        \\pid int4, datid oid, datname name, relid oid, phase text, heap_blks_total int8,
        \\heap_blks_scanned int8, heap_blks_vacuumed int8, index_vacuum_count int8,
        \\max_dead_tuples int8, num_dead_tuples int8
    ),
    View.of("pg_tables",
        \\schemaname, tablename, tableowner, tablespace, hasindexes, hasrules, hastriggers,
        \\rowsecurity
    ,
        \\SELECT n.nspname, c.relname, pg_get_userbyid(c.relowner), t.spcname, c.relhasindex,
        \\    c.relhasrules, c.relhastriggers, c.relrowsecurity
        \\FROM pg_class c
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\LEFT JOIN pg_tablespace t ON t.oid = c.reltablespace
        \\WHERE c.relkind IN ('r', 'p')
    ),
    View.of("pg_group", "groname, grosysid, grolist",
        \\SELECT rolname, oid, ARRAY(SELECT member FROM pg_auth_members m WHERE m.roleid = r.oid)
        \\FROM pg_roles r
        \\WHERE NOT rolcanlogin
    ),
    View.of("pg_shadow",
        \\usename, usesysid, usecreatedb, usesuper, userepl, usebypassrls, passwd, valuntil,
        \\useconfig
    ,
        \\SELECT rolname, oid, rolcreatedb, rolsuper, rolreplication, rolbypassrls, rolpassword,
        \\    rolvaliduntil, NULL::text[]
        \\FROM pg_authid
        \\WHERE rolcanlogin
    ),
    View.of("pg_user",
        \\usename, usesysid, usecreatedb, usesuper, userepl, usebypassrls, passwd, valuntil,
        \\useconfig
    ,
        \\SELECT rolname, oid, rolcreatedb, rolsuper, rolreplication, rolbypassrls,
        \\    '********'::text, rolvaliduntil, rolconfig
        \\FROM pg_roles
        \\WHERE rolcanlogin
    ),
    View.of("pg_views", "schemaname, viewname, viewowner, definition",
        \\SELECT n.nspname, c.relname, pg_get_userbyid(c.relowner), pg_get_viewdef(c.oid)
        \\FROM pg_class c
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE c.relkind = 'v'
    ),
};

/// The view with a name, or null.
pub fn find(name: []const u8) ?*const View {
    const index = views.getIndex(name) orelse return null;
    return &views.kvs.values[index];
}
