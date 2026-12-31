//! The views of `information_schema`, which the standard has and other databases too. They are
//! queries over the tables of `pg_catalog`, and answer as those of PostgreSQL.

const View = @import("system_views.zig").View;

/// `table_catalog, table_schema: NULL` are two columns. The value of a column goes on in the lines
/// after it that begin with spaces.
pub const views = [_]View.Entry{
    View.standard("information_schema_catalog_name", "catalog_name: current_database()", ""),
    View.standard("enabled_roles", "role_name: rolname", "FROM pg_roles"),
    View.standard("applicable_roles", memberships, all_memberships),
    View.standard("administrable_role_authorizations", memberships, all_memberships ++
        " WHERE m.admin_option"),
    View.standard("schemata",
        \\catalog_name: current_database()
        \\schema_name: n.nspname
        \\schema_owner: pg_get_userbyid(n.nspowner)
        \\default_character_set_catalog, default_character_set_schema: NULL
        \\default_character_set_name, sql_path: NULL
    , "FROM pg_namespace n"),
    View.standard("tables",
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\table_type: CASE WHEN c.relpersistence = 't' THEN 'LOCAL TEMPORARY'
        \\    WHEN c.relkind = 'v' THEN 'VIEW' ELSE 'BASE TABLE' END
        \\self_referencing_column_name, reference_generation, user_defined_type_catalog: NULL
        \\user_defined_type_schema, user_defined_type_name: NULL
        \\is_insertable_into: CASE WHEN pg_relation_is_updatable(c.oid, false) & 8 = 8
        \\    THEN 'YES' ELSE 'NO' END
        \\is_typed: 'NO'
        \\commit_action: NULL
    ,
        \\FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE c.relkind IN ('r', 'v', 'p')
    ),
    View.standard("columns", columns ++ "\n" ++
        \\is_self_referencing: 'NO'
        \\is_identity: CASE WHEN a.attidentity <> '' THEN 'YES' ELSE 'NO' END
        \\identity_generation: CASE a.attidentity WHEN 'a' THEN 'ALWAYS'
        \\    WHEN 'd' THEN 'BY DEFAULT' END
        \\identity_start: s.seqstart::text
        \\identity_increment: s.seqincrement::text
        \\identity_maximum: s.seqmax::text
        \\identity_minimum: s.seqmin::text
        \\identity_cycle: CASE WHEN s.seqcycle THEN 'YES' ELSE 'NO' END
        \\is_generated: CASE WHEN a.attgenerated <> '' THEN 'ALWAYS' ELSE 'NEVER' END
        \\generation_expression: CASE WHEN a.attgenerated <> ''
        \\    THEN pg_get_expr(d.adbin, d.adrelid) END
        \\is_updatable: CASE WHEN pg_column_is_updatable(c.oid, a.attnum, false)
        \\    THEN 'YES' ELSE 'NO' END
    ,
        \\FROM pg_attribute a
        \\JOIN pg_class c ON c.oid = a.attrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN pg_type o ON o.oid = a.atttypid
        \\JOIN pg_namespace on_ ON on_.oid = o.typnamespace
        \\CROSS JOIN LATERAL (SELECT
        \\    CASE WHEN o.typtype = 'd' THEN o.typbasetype ELSE a.atttypid END AS type,
        \\    CASE WHEN o.typtype = 'd' THEN o.typtypmod ELSE a.atttypmod END AS modifier) v
        \\JOIN pg_type t ON t.oid = v.type
        \\JOIN pg_namespace tn ON tn.oid = t.typnamespace
        \\LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        \\LEFT JOIN pg_collation l ON l.oid = a.attcollation AND l.collname <> 'default'
        \\LEFT JOIN (
        \\    pg_depend p JOIN pg_sequence s ON s.seqrelid = p.objid
        \\) ON a.attidentity <> '' AND p.deptype = 'i' AND p.refobjid = a.attrelid
        \\    AND p.refobjsubid = a.attnum
        \\WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'v', 'p')
    ),
    View.standard("table_constraints",
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: o.conname
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\constraint_type: CASE o.contype WHEN 'c' THEN 'CHECK' WHEN 'f' THEN 'FOREIGN KEY'
        \\    WHEN 'p' THEN 'PRIMARY KEY' WHEN 'u' THEN 'UNIQUE' END
        \\is_deferrable: CASE WHEN o.condeferrable THEN 'YES' ELSE 'NO' END
        \\initially_deferred: CASE WHEN o.condeferred THEN 'YES' ELSE 'NO' END
        \\enforced: 'YES'
        \\nulls_distinct: CASE WHEN o.contype = 'u' THEN 'YES' END
    ,
        \\FROM pg_constraint o
        \\JOIN pg_class c ON c.oid = o.conrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE o.contype NOT IN ('x', 't')
        \\UNION ALL
        \\SELECT current_database(), n.nspname,
    ++ not_null_name ++
        \\, current_database(), n.nspname, c.relname, 'CHECK', 'NO', 'NO', 'YES', NULL
    ++ not_null_columns),
    View.standard("check_constraints",
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: o.conname
        \\check_clause: substring(pg_get_constraintdef(o.oid) FROM 7)
    ,
        \\FROM pg_constraint o JOIN pg_namespace n ON n.oid = o.connamespace
        \\WHERE o.contype = 'c'
        \\UNION ALL
        \\SELECT current_database(), n.nspname,
    ++ not_null_name ++ ", a.attname || ' IS NOT NULL'" ++ not_null_columns),
    View.standard("key_column_usage",
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: o.conname
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\column_name: a.attname
        \\ordinal_position: k.place::integer
        \\position_in_unique_constraint: CASE WHEN o.contype = 'f' THEN (
        \\    SELECT u.place::integer
        \\    FROM pg_index i, unnest(i.indkey) WITH ORDINALITY AS u (attnum, place)
        \\    WHERE i.indexrelid = o.conindid AND u.attnum = o.confkey[k.place]
        \\    ) END
    ,
        \\FROM pg_constraint o
        \\CROSS JOIN LATERAL unnest(o.conkey) WITH ORDINALITY AS k (attnum, place)
        \\JOIN pg_class c ON c.oid = o.conrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = k.attnum
        \\WHERE o.contype IN ('p', 'u', 'f')
    ),
    View.standard("constraint_column_usage",
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\column_name: a.attname
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: o.conname
    ,
        \\FROM pg_constraint o
        \\CROSS JOIN LATERAL unnest(
        \\    CASE WHEN o.contype = 'f' THEN o.confkey ELSE o.conkey END
        \\) AS k (attnum)
        \\JOIN pg_class c ON c.oid = CASE WHEN o.contype = 'f' THEN o.confrelid ELSE o.conrelid END
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = k.attnum
    ),
    View.standard("constraint_table_usage",
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: o.conname
    ,
        \\FROM pg_constraint o
        \\JOIN pg_class c ON c.oid = CASE WHEN o.contype = 'f' THEN o.confrelid ELSE o.conrelid END
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE o.contype IN ('p', 'u', 'f')
    ),
    View.standard("referential_constraints",
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: o.conname
        \\unique_constraint_catalog: CASE WHEN u.oid IS NOT NULL THEN current_database() END
        \\unique_constraint_schema: un.nspname
        \\unique_constraint_name: u.conname
        \\match_option: CASE o.confmatchtype WHEN 'f' THEN 'FULL' ELSE 'NONE' END
    ++ "\nupdate_rule: CASE o.confupdtype" ++ rules ++
        "\ndelete_rule: CASE o.confdeltype" ++ rules,
        \\FROM pg_constraint o
        \\JOIN pg_namespace n ON n.oid = o.connamespace
        \\LEFT JOIN pg_constraint u ON u.conindid = o.conindid AND u.contype IN ('p', 'u')
        \\LEFT JOIN pg_namespace un ON un.oid = u.connamespace
        \\WHERE o.contype = 'f'
    ),
    View.standard("views",
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\view_definition: pg_get_viewdef(c.oid)
        \\check_option: CASE WHEN 'check_option=cascaded' = ANY (c.reloptions) THEN 'CASCADED'
        \\    WHEN 'check_option=local' = ANY (c.reloptions) THEN 'LOCAL' ELSE 'NONE' END
        \\is_updatable: CASE WHEN pg_relation_is_updatable(c.oid, false) & 20 = 20
        \\    THEN 'YES' ELSE 'NO' END
        \\is_insertable_into: CASE WHEN pg_relation_is_updatable(c.oid, false) & 8 = 8
        \\    THEN 'YES' ELSE 'NO' END
    ++ "\nis_trigger_updatable" ++ hasTrigger("81") ++ "\nis_trigger_deletable" ++
        hasTrigger("73") ++ "\nis_trigger_insertable_into" ++ hasTrigger("69"),
        \\FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE c.relkind = 'v'
    ),
    View.standard("sequences",
        \\sequence_catalog: current_database()
        \\sequence_schema: n.nspname
        \\sequence_name: c.relname
        \\data_type: format_type(s.seqtypid, NULL)
        \\numeric_precision: CASE s.seqtypid WHEN 21 THEN 16 WHEN 23 THEN 32 ELSE 64 END
        \\numeric_precision_radix: 2
        \\numeric_scale: 0
        \\start_value: s.seqstart::text
        \\minimum_value: s.seqmin::text
        \\maximum_value: s.seqmax::text
        \\increment: s.seqincrement::text
        \\cycle_option: CASE WHEN s.seqcycle THEN 'YES' ELSE 'NO' END
    ,
        \\FROM pg_sequence s
        \\JOIN pg_class c ON c.oid = s.seqrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE NOT EXISTS (
        \\    SELECT 1 FROM pg_depend p WHERE p.objid = c.oid AND p.deptype = 'i'
        \\)
    ),
    View.standard("routines",
        \\specific_catalog: current_database()
        \\specific_schema: n.nspname
        \\specific_name: p.proname || '_' || p.oid
        \\routine_catalog: current_database()
        \\routine_schema: n.nspname
        \\routine_name: p.proname
        \\routine_type: CASE p.prokind WHEN 'p' THEN 'PROCEDURE' WHEN 'f' THEN 'FUNCTION' END
        \\module_catalog, module_schema, module_name, udt_catalog, udt_schema, udt_name: NULL
        \\data_type: CASE WHEN p.prokind = 'p' THEN NULL
        \\    WHEN t.typelem <> 0 AND t.typlen = -1 THEN 'ARRAY'
        \\    WHEN tn.nspname = 'pg_catalog' THEN format_type(t.oid, NULL)
        \\    ELSE 'USER-DEFINED' END
        \\character_maximum_length, character_octet_length, character_set_catalog: NULL::integer
        \\character_set_schema, character_set_name, collation_catalog, collation_schema: NULL
        \\collation_name: NULL
        \\numeric_precision, numeric_precision_radix, numeric_scale: NULL::integer
        \\datetime_precision: NULL::integer
        \\interval_type, interval_precision: NULL
        \\type_udt_catalog: CASE WHEN p.prokind <> 'p' THEN current_database() END
        \\type_udt_schema: CASE WHEN p.prokind <> 'p' THEN tn.nspname END
        \\type_udt_name: CASE WHEN p.prokind <> 'p' THEN t.typname END
        \\scope_catalog, scope_schema, scope_name, maximum_cardinality: NULL
        \\dtd_identifier: CASE WHEN p.prokind <> 'p' THEN '0' END
        \\routine_body: CASE WHEN l.lanname = 'sql' THEN 'SQL' ELSE 'EXTERNAL' END
        \\routine_definition: p.prosrc
        \\external_name: NULL
        \\external_language: upper(l.lanname)
        \\parameter_style: 'GENERAL'
        \\is_deterministic: CASE WHEN p.provolatile = 'i' THEN 'YES' ELSE 'NO' END
        \\sql_data_access: 'MODIFIES'
        \\is_null_call: CASE WHEN p.prokind = 'p' THEN NULL
        \\    WHEN p.proisstrict THEN 'YES' ELSE 'NO' END
        \\sql_path: NULL
        \\schema_level_routine: 'YES'
        \\max_dynamic_result_sets: 0
        \\is_user_defined_cast, is_implicitly_invocable: NULL
        \\security_type: CASE WHEN p.prosecdef THEN 'DEFINER' ELSE 'INVOKER' END
        \\to_sql_specific_catalog, to_sql_specific_schema, to_sql_specific_name: NULL
        \\as_locator: 'NO'
        \\created, last_altered, new_savepoint_level: NULL
        \\is_udt_dependent: 'NO'
        \\result_cast_from_data_type, result_cast_as_locator, result_cast_char_max_length: NULL
        \\result_cast_char_octet_length, result_cast_char_set_catalog: NULL
        \\result_cast_char_set_schema, result_cast_char_set_name: NULL
        \\result_cast_collation_catalog, result_cast_collation_schema: NULL
        \\result_cast_collation_name, result_cast_numeric_precision: NULL
        \\result_cast_numeric_precision_radix, result_cast_numeric_scale: NULL
        \\result_cast_datetime_precision, result_cast_interval_type: NULL
        \\result_cast_interval_precision, result_cast_type_udt_catalog: NULL
        \\result_cast_type_udt_schema, result_cast_type_udt_name, result_cast_scope_catalog: NULL
        \\result_cast_scope_schema, result_cast_scope_name, result_cast_maximum_cardinality: NULL
        \\result_cast_dtd_identifier: NULL
    ,
        \\FROM pg_proc p
        \\JOIN pg_namespace n ON n.oid = p.pronamespace
        \\JOIN pg_language l ON l.oid = p.prolang
        \\JOIN pg_type t ON t.oid = p.prorettype
        \\JOIN pg_namespace tn ON tn.oid = t.typnamespace
    ),
    View.standard("parameters",
        \\specific_catalog: current_database()
        \\specific_schema: n.nspname
        \\specific_name: p.proname || '_' || p.oid
        \\ordinal_position: k.place::integer
        \\parameter_mode: CASE coalesce(p.proargmodes[k.place], 'i') WHEN 'o' THEN 'OUT'
        \\    WHEN 'b' THEN 'INOUT' WHEN 't' THEN 'OUT' ELSE 'IN' END
        \\is_result, as_locator: 'NO'
        \\parameter_name: nullif(p.proargnames[k.place], '')
        \\data_type: CASE WHEN t.typelem <> 0 AND t.typlen = -1 THEN 'ARRAY'
        \\    WHEN tn.nspname = 'pg_catalog' THEN format_type(t.oid, NULL)
        \\    ELSE 'USER-DEFINED' END
        \\character_maximum_length, character_octet_length: NULL::integer
        \\character_set_catalog, character_set_schema, character_set_name: NULL
        \\collation_catalog, collation_schema, collation_name: NULL
        \\numeric_precision, numeric_precision_radix, numeric_scale: NULL::integer
        \\datetime_precision: NULL::integer
        \\interval_type, interval_precision: NULL
        \\udt_catalog: current_database()
        \\udt_schema: tn.nspname
        \\udt_name: t.typname
        \\scope_catalog, scope_schema, scope_name, maximum_cardinality: NULL
        \\dtd_identifier: k.place::text
        \\parameter_default: pg_get_function_arg_default(p.oid, k.place::integer)
    ,
        \\FROM pg_proc p
        \\CROSS JOIN LATERAL unnest(coalesce(p.proallargtypes, p.proargtypes::oid[]))
        \\    WITH ORDINALITY AS k (type, place)
        \\JOIN pg_namespace n ON n.oid = p.pronamespace
        \\JOIN pg_type t ON t.oid = k.type
        \\JOIN pg_namespace tn ON tn.oid = t.typnamespace
    ),
    View.standard("triggers",
        \\trigger_catalog: current_database()
        \\trigger_schema: n.nspname
        \\trigger_name: t.tgname
        \\event_manipulation: e.name
        \\event_object_catalog: current_database()
        \\event_object_schema: n.nspname
        \\event_object_table: c.relname
        \\action_order: (rank() OVER (PARTITION BY c.oid, e.bit, t.tgtype & 1, t.tgtype & 66
        \\    ORDER BY t.tgname))::integer
        \\action_condition: (regexp_match(pg_get_triggerdef(t.oid),
        \\    '.{35,} WHEN \((.+)\) EXECUTE FUNCTION'))[1]
        \\action_statement: substring(pg_get_triggerdef(t.oid) FROM
        \\    position('EXECUTE FUNCTION' IN pg_get_triggerdef(t.oid)))
        \\action_orientation: CASE t.tgtype & 1 WHEN 1 THEN 'ROW' ELSE 'STATEMENT' END
        \\action_timing: CASE t.tgtype & 66 WHEN 2 THEN 'BEFORE' WHEN 64 THEN 'INSTEAD OF'
        \\    ELSE 'AFTER' END
        \\action_reference_old_table: t.tgoldtable
        \\action_reference_new_table: t.tgnewtable
        \\action_reference_old_row, action_reference_new_row: NULL
        \\created: NULL::timestamptz
    ,
        \\FROM pg_trigger t
        \\JOIN pg_class c ON c.oid = t.tgrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN (VALUES (4, 'INSERT'), (8, 'DELETE'), (16, 'UPDATE')) AS e (bit, name)
        \\    ON t.tgtype & e.bit <> 0
        \\WHERE NOT t.tgisinternal
    ),
    View.standard("table_privileges", table_grants, granted_tables),
    View.standard("role_table_grants", table_grants, granted_tables),
    View.standard("column_privileges", column_grants, granted_columns),
    View.standard("role_column_grants", column_grants, granted_columns),
    View.standard("routine_privileges", routine_grants, granted_routines),
    View.standard("role_routine_grants", routine_grants, granted_routines),
    View.standard("usage_privileges", usage_grants, granted_usages),
    View.standard("role_usage_grants", usage_grants, granted_usages),
    View.standard("user_defined_types",
        \\user_defined_type_catalog: current_database()
        \\user_defined_type_schema: n.nspname
        \\user_defined_type_name: c.relname
        \\user_defined_type_category: 'STRUCTURED'
        \\is_instantiable: 'YES'
        \\is_final, ordering_form, ordering_category, ordering_routine_catalog: NULL
        \\ordering_routine_schema, ordering_routine_name, reference_type, data_type: NULL
        \\character_maximum_length, character_octet_length: NULL::integer
        \\character_set_catalog, character_set_schema, character_set_name: NULL
        \\collation_catalog, collation_schema, collation_name: NULL
        \\numeric_precision, numeric_precision_radix, numeric_scale: NULL::integer
        \\datetime_precision: NULL::integer
        \\interval_type: NULL
        \\interval_precision: NULL::integer
        \\source_dtd_identifier, ref_dtd_identifier: NULL
    ,
        \\FROM pg_class c
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\WHERE c.relkind = 'c'
    ),
    View.standard("attributes",
        \\udt_catalog: current_database()
        \\udt_schema: n.nspname
        \\udt_name: c.relname
        \\attribute_name: a.attname
        \\ordinal_position: a.attnum
        \\attribute_default: NULL
        \\is_nullable: 'YES'
        \\
    ++ data_type ++ character_limits ++ collation ++ number_limits ++
        \\attribute_udt_catalog: current_database()
        \\attribute_udt_schema: tn.nspname
        \\attribute_udt_name: t.typname
        \\
    ++ no_scope ++
        \\dtd_identifier: a.attnum::text
        \\is_derived_reference_attribute: 'NO'
    ,
        \\FROM pg_attribute a
        \\JOIN pg_class c ON c.oid = a.attrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN pg_type t ON t.oid = a.atttypid
        \\JOIN pg_namespace tn ON tn.oid = t.typnamespace
        \\CROSS JOIN LATERAL (SELECT a.atttypid, a.atttypmod) AS v (type, modifier)
        \\LEFT JOIN pg_collation l ON l.oid = a.attcollation AND l.collname <> 'default'
        \\WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind = 'c'
    ),
    View.standard("domains", domain_name ++ data_type ++ character_limits ++ collation ++
        number_limits ++ "domain_default: o.typdefault\n" ++ type_name ++ no_scope ++
        "dtd_identifier: '1'", domains ++
        \\CROSS JOIN LATERAL (SELECT o.typbasetype, o.typtypmod) AS v (type, modifier)
        \\LEFT JOIN pg_collation l ON l.oid = o.typcollation AND l.collname <> 'default'
        \\WHERE o.typtype = 'd'
    ),
    View.standard("domain_constraints",
        \\constraint_catalog: current_database()
        \\constraint_schema: n.nspname
        \\constraint_name: k.conname
        \\
    ++ domain_name ++
        \\is_deferrable, initially_deferred: 'NO'
    , domains ++ "JOIN pg_constraint k ON k.contypid = o.oid"),
    View.standard("domain_udt_usage", type_name ++ domain_name[0 .. domain_name.len - 1], domains ++
        "WHERE o.typtype = 'd'"),
    View.standard("column_domain_usage", domain_name ++
        \\table_catalog: current_database()
        \\table_schema: nc.nspname
        \\table_name: c.relname
        \\column_name: a.attname
    , domains ++
        \\JOIN pg_attribute a ON a.atttypid = o.oid
        \\JOIN pg_class c ON c.oid = a.attrelid
        \\JOIN pg_namespace nc ON nc.oid = c.relnamespace
        \\WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'v', 'p')
    ),
    View.standard("column_udt_usage", type_name ++
        \\table_catalog: current_database()
        \\table_schema: n.nspname
        \\table_name: c.relname
        \\column_name: a.attname
    ,
        \\FROM pg_attribute a
        \\JOIN pg_class c ON c.oid = a.attrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN pg_type o ON o.oid = a.atttypid
        \\JOIN pg_type t ON t.oid = CASE o.typtype WHEN 'd' THEN o.typbasetype ELSE o.oid END
        \\JOIN pg_namespace tn ON tn.oid = t.typnamespace
        \\WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'v', 'p')
    ),
    View.standard("element_types",
        \\object_catalog: current_database()
        \\object_schema: n.nspname
        \\object_name: c.relname
        \\object_type: CASE c.relkind WHEN 'v' THEN 'VIEW' ELSE 'TABLE' END
        \\collection_type_identifier: a.attnum::text
        \\data_type: CASE WHEN tn.nspname = 'pg_catalog' THEN format_type(e.oid, NULL)
        \\    ELSE 'USER-DEFINED' END
        \\character_maximum_length, character_octet_length: NULL::integer
        \\character_set_catalog, character_set_schema, character_set_name: NULL
        \\collation_catalog, collation_schema, collation_name: NULL
        \\numeric_precision, numeric_precision_radix, numeric_scale: NULL::integer
        \\datetime_precision: NULL::integer
        \\interval_type, interval_precision, domain_default: NULL
        \\udt_catalog: current_database()
        \\udt_schema: tn.nspname
        \\udt_name: e.typname
        \\scope_catalog, scope_schema, scope_name, maximum_cardinality: NULL
        \\dtd_identifier: 'a' || a.attnum
    ,
        \\FROM pg_attribute a
        \\JOIN pg_class c ON c.oid = a.attrelid
        \\JOIN pg_namespace n ON n.oid = c.relnamespace
        \\JOIN pg_type t ON t.oid = a.atttypid AND t.typelem <> 0 AND t.typlen = -1
        \\JOIN pg_type e ON e.oid = t.typelem
        \\JOIN pg_namespace tn ON tn.oid = e.typnamespace
        \\WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'v', 'p')
    ),
};

/// Of the type `t` in `tn`, or an array of one.
const data_type =
    \\data_type: CASE WHEN t.typelem <> 0 AND t.typlen = -1 THEN 'ARRAY'
    \\    WHEN tn.nspname = 'pg_catalog' THEN format_type(t.oid, NULL)
    \\    ELSE 'USER-DEFINED' END
    \\
;
/// `v` has the number of the type and its limits.
const character_limits =
    \\character_maximum_length: CASE WHEN v.type IN (1042, 1043) AND v.modifier <> -1
    \\    THEN v.modifier - 4 WHEN v.type IN (1560, 1562) AND v.modifier <> -1 THEN v.modifier END
    \\character_octet_length: CASE WHEN v.type NOT IN (25, 1042, 1043) THEN NULL
    \\    WHEN v.modifier = -1 THEN 1073741824 ELSE (v.modifier - 4) * 4 END
    \\
;
const number_limits =
    \\numeric_precision: CASE v.type WHEN 21 THEN 16 WHEN 23 THEN 32 WHEN 20 THEN 64
    \\    WHEN 700 THEN 24 WHEN 701 THEN 53
    \\    WHEN 1700 THEN CASE WHEN v.modifier <> -1 THEN (v.modifier - 4) >> 16 & 65535 END END
    \\numeric_precision_radix: CASE WHEN v.type IN (20, 21, 23, 700, 701) THEN 2
    \\    WHEN v.type = 1700 THEN 10 END
    \\numeric_scale: CASE WHEN v.type IN (20, 21, 23) THEN 0
    \\    WHEN v.type = 1700 AND v.modifier <> -1 THEN (v.modifier - 4) & 65535 END
    \\datetime_precision: CASE WHEN v.type = 1082 THEN 0
    \\    WHEN v.type IN (1083, 1114, 1184)
    \\    THEN CASE WHEN v.modifier < 0 THEN 6 ELSE v.modifier END
    \\    WHEN v.type = 1186
    \\    THEN CASE WHEN v.modifier < 0 OR v.modifier & 65535 = 65535 THEN 6
    \\    ELSE v.modifier & 65535 END END
    \\interval_type: NULL
    \\interval_precision: NULL::integer
    \\
;
const collation =
    \\character_set_catalog, character_set_schema, character_set_name: NULL
    \\collation_catalog: CASE WHEN l.oid IS NOT NULL THEN current_database() END
    \\collation_schema: CASE WHEN l.oid IS NOT NULL THEN 'pg_catalog' END
    \\collation_name: l.collname
    \\
;
const type_name =
    \\udt_catalog: current_database()
    \\udt_schema: tn.nspname
    \\udt_name: t.typname
    \\
;
const no_scope =
    \\scope_catalog, scope_schema, scope_name: NULL
    \\maximum_cardinality: NULL::integer
    \\
;

/// Of `a` in `c` and `n`, with the type `o` in `on_`, the default `d` and the collation `l`. For a
/// domain, `t` and `v` are its base.
const columns =
    \\table_catalog: current_database()
    \\table_schema: n.nspname
    \\table_name: c.relname
    \\column_name: a.attname
    \\ordinal_position: a.attnum
    \\column_default: CASE WHEN a.attgenerated = '' THEN pg_get_expr(d.adbin, d.adrelid) END
    \\is_nullable: CASE WHEN a.attnotnull OR o.typnotnull THEN 'NO' ELSE 'YES' END
    \\
++ data_type ++ character_limits ++ number_limits ++ collation ++
    \\domain_catalog: CASE WHEN o.typtype = 'd' THEN current_database() END
    \\domain_schema: CASE WHEN o.typtype = 'd' THEN on_.nspname END
    \\domain_name: CASE WHEN o.typtype = 'd' THEN o.typname END
    \\
++ type_name ++ no_scope ++ "dtd_identifier: a.attnum::text";

const domain_name =
    \\domain_catalog: current_database()
    \\domain_schema: n.nspname
    \\domain_name: o.typname
    \\
;
/// The domain `o` in `n`, and its base `t` in `tn`.
const domains =
    \\FROM pg_type o
    \\JOIN pg_namespace n ON n.oid = o.typnamespace
    \\JOIN pg_type t ON t.oid = o.typbasetype
    \\JOIN pg_namespace tn ON tn.oid = t.typnamespace
    \\
;

/// NOT NULL is a CHECK here, with a name of its own.
const not_null_name = " n.oid || '_' || c.oid || '_' || a.attnum || '_not_null'";
const not_null_columns =
    \\
    \\FROM pg_attribute a
    \\JOIN pg_class c ON c.oid = a.attrelid
    \\JOIN pg_namespace n ON n.oid = c.relnamespace
    \\WHERE a.attnotnull AND a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'p')
;

const rules = " WHEN 'c' THEN 'CASCADE' WHEN 'n' THEN 'SET NULL' WHEN 'd' THEN 'SET DEFAULT'" ++
    " WHEN 'r' THEN 'RESTRICT' ELSE 'NO ACTION' END";

/// `bits` says that a trigger is there for each row, in the place of a kind of change.
fn hasTrigger(comptime bits: []const u8) []const u8 {
    return ": CASE WHEN EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid = c.oid" ++
        " AND tgtype & " ++ bits ++ " = " ++ bits ++ ") THEN 'YES' ELSE 'NO' END";
}

const memberships =
    \\grantee: pg_get_userbyid(m.member)
    \\role_name: pg_get_userbyid(m.roleid)
    \\is_grantable: CASE WHEN m.admin_option THEN 'YES' ELSE 'NO' END
;
const all_memberships = "FROM pg_auth_members m";

/// Of a row `g` of `aclexplode`.
const grant_roles =
    \\grantor: pg_get_userbyid(g.grantor)
    \\grantee: CASE WHEN g.grantee = 0 THEN 'PUBLIC' ELSE pg_get_userbyid(g.grantee) END
    \\
;

/// Whoever is the owner can always give a privilege to others.
fn isGrantable(comptime owner: []const u8) []const u8 {
    return "is_grantable: CASE WHEN g.is_grantable OR g.grantee = " ++ owner ++
        " OR pg_has_role(g.grantee, " ++ owner ++ ", 'USAGE') THEN 'YES' ELSE 'NO' END";
}

const table_grants = grant_roles ++
    \\table_catalog: current_database()
    \\table_schema: n.nspname
    \\table_name: c.relname
    \\privilege_type: g.privilege_type
    \\
++ isGrantable("c.relowner") ++
    \\
    \\with_hierarchy: CASE g.privilege_type WHEN 'SELECT' THEN 'YES' ELSE 'NO' END
;
const granted_tables =
    \\FROM pg_class c
    \\JOIN pg_namespace n ON n.oid = c.relnamespace
    \\CROSS JOIN LATERAL aclexplode(coalesce(c.relacl, acldefault('r', c.relowner))) AS g
    \\WHERE c.relkind IN ('r', 'v', 'p')
;

const column_grants = grant_roles ++
    \\table_catalog: current_database()
    \\table_schema: n.nspname
    \\table_name: c.relname
    \\column_name: a.attname
    \\privilege_type: g.privilege_type
    \\
++ isGrantable("c.relowner");
/// A column has the privileges of its table and those of its own.
const granted_columns =
    \\FROM pg_attribute a
    \\JOIN pg_class c ON c.oid = a.attrelid
    \\JOIN pg_namespace n ON n.oid = c.relnamespace
    \\CROSS JOIN LATERAL (
    \\    SELECT * FROM aclexplode(coalesce(c.relacl, acldefault('r', c.relowner)))
    \\    UNION SELECT * FROM aclexplode(a.attacl)
    \\) AS g
    \\WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'v', 'p')
    \\    AND g.privilege_type IN ('INSERT', 'SELECT', 'UPDATE', 'REFERENCES')
;

const routine_grants = grant_roles ++
    \\specific_catalog: current_database()
    \\specific_schema: n.nspname
    \\specific_name: p.proname || '_' || p.oid
    \\routine_catalog: current_database()
    \\routine_schema: n.nspname
    \\routine_name: p.proname
    \\privilege_type: 'EXECUTE'
    \\
++ isGrantable("p.proowner");
const granted_routines =
    \\FROM pg_proc p
    \\JOIN pg_namespace n ON n.oid = p.pronamespace
    \\CROSS JOIN LATERAL aclexplode(coalesce(p.proacl, acldefault('f', p.proowner))) AS g
;

/// Of domains and sequences.
const usage_grants = grant_roles ++
    \\object_catalog: current_database()
    \\object_schema: n.nspname
    \\object_name: o.name
    \\object_type: o.kind
    \\privilege_type: 'USAGE'
    \\
++ isGrantable("o.owner");
const granted_usages =
    \\FROM (
    \\    SELECT typname, typnamespace, typowner, 'DOMAIN',
    \\        coalesce(typacl, acldefault('T', typowner))
    \\    FROM pg_type WHERE typtype = 'd'
    \\    UNION ALL SELECT relname, relnamespace, relowner, 'SEQUENCE',
    \\        coalesce(relacl, acldefault('s', relowner))
    \\    FROM pg_class WHERE relkind = 'S'
    \\) AS o (name, schema, owner, kind, privileges)
    \\JOIN pg_namespace n ON n.oid = o.schema
    \\CROSS JOIN LATERAL aclexplode(o.privileges) AS g
    \\WHERE g.privilege_type = 'USAGE'
;
