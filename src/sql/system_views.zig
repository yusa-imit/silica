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

const user_tables =
    \\SELECT * FROM pg_stat_all_tables
    \\WHERE schemaname NOT IN ('pg_catalog', 'information_schema') AND schemaname !~ '^pg_toast'
;

const system_tables =
    \\SELECT * FROM pg_stat_all_tables
    \\WHERE schemaname IN ('pg_catalog', 'information_schema') OR schemaname ~ '^pg_toast'
;

const index_statistics =
    \\relid, indexrelid, schemaname, relname, indexrelname, idx_scan, last_idx_scan,
    \\idx_tup_read, idx_tup_fetch
;

// Nothing here counts what is read.
const all_indexes =
    \\SELECT c.oid, i.oid, n.nspname, c.relname, i.relname, NULL::bigint,
    \\  NULL::timestamptz, NULL::bigint, NULL::bigint
    \\FROM pg_class c JOIN pg_index x ON c.oid = x.indrelid JOIN pg_class i ON i.oid = x.indexrelid
    \\  LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
    \\WHERE c.relkind IN ('r', 't', 'm')
;

const user_indexes = all_indexes ++
    \\ AND n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname !~ '^pg_toast'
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
    // Nothing here counts what is read.
    View.of("pg_statio_all_tables",
        \\relid, schemaname, relname, heap_blks_read, heap_blks_hit, idx_blks_read, idx_blks_hit,
        \\toast_blks_read, toast_blks_hit, tidx_blks_read, tidx_blks_hit
    ,
        \\SELECT c.oid, n.nspname, c.relname, NULL::bigint, NULL::bigint, NULL::bigint,
        \\    NULL::bigint, NULL::bigint, NULL::bigint, NULL::bigint, NULL::bigint
        \\FROM pg_class c
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE c.relkind IN ('r', 't', 'm')
    ),
    View.of("pg_stat_user_tables", table_statistics, user_tables),
    View.of("pg_stat_sys_tables", table_statistics, system_tables),
    View.of("pg_stat_all_indexes", index_statistics, all_indexes),
    View.of("pg_stat_user_indexes", index_statistics, user_indexes),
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
