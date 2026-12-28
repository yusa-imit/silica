//! The views of the system: queries over the tables in `system_tables.zig`, as PostgreSQL has them.
//! No database has them in its file.

const std = @import("std");

pub const View = struct {
    name: []const u8,
    columns: []const []const u8,
    /// The query whose columns these are.
    query: []const u8,

    fn of(
        comptime name: []const u8,
        comptime columns: []const u8,
        comptime query: []const u8,
    ) struct { []const u8, View } {
        @setEvalBranchQuota(20_000);
        var names: []const []const u8 = &.{};
        var rest = std.mem.tokenizeAny(u8, columns, ", \n");
        while (rest.next()) |column| names = names ++ .{column};
        return .{ name, .{ .name = name, .columns = names, .query = query } };
    }
};

pub const views = std.StaticStringMap(View).initComptime(.{
    View.of("pg_indexes", "schemaname, tablename, indexname, tablespace, indexdef",
        \\SELECT n.nspname, c.relname, i.relname, t.spcname, pg_get_indexdef(i.oid)
        \\FROM pg_index x
        \\JOIN pg_class c ON c.oid = x.indrelid
        \\JOIN pg_class i ON i.oid = x.indexrelid
        \\LEFT JOIN pg_namespace n ON n.oid = c.relnamespace
        \\LEFT JOIN pg_tablespace t ON t.oid = i.reltablespace
        \\WHERE c.relkind = 'r' AND i.relkind = 'i'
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
});

/// The view with a name, or null.
pub fn find(name: []const u8) ?*const View {
    const index = views.getIndex(name) orelse return null;
    return &views.kvs.values[index];
}
