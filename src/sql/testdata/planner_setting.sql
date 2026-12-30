SET enable_seqscan = off;
SHOW enable_seqscan;
--> off
SET enable_seqscan TO 'maybe';
--> ERROR 22023: parameter "enable_seqscan" requires a Boolean value
SET random_page_cost = 1.1;
SHOW random_page_cost;
--> 1.1
SET random_page_cost = -1;
--> ERROR 22023: -1 is outside the valid range for parameter "random_page_cost" (0 .. 1.79769e+308)
SET effective_cache_size = '8GB';
SHOW effective_cache_size;
--> 8GB
SET effective_cache_size = 1000;
SHOW effective_cache_size;
--> 8000kB
SELECT setting, unit FROM pg_settings WHERE name = 'effective_cache_size';
--> 1000|8kB
SET max_parallel_workers_per_gather = 0;
SET max_parallel_workers_per_gather = 2000;
--> ERROR 22023: 2000 is outside the valid range for parameter "max_parallel_workers_per_gather" (0 .. 1024)
SET plan_cache_mode = force_custom_plan;
SHOW plan_cache_mode;
--> force_custom_plan
SET plan_cache_mode = 'x';
--> ERROR 22023: invalid value for parameter "plan_cache_mode": "x"
SET constraint_exclusion = 'on';
SHOW constraint_exclusion;
--> on
RESET ALL;
SHOW constraint_exclusion;
--> partition
SELECT name, setting, unit, vartype, min_val, max_val, enumvals, boot_val, reset_val FROM pg_settings WHERE name LIKE 'enable%' OR name LIKE '%cost' OR name LIKE 'geqo%' OR name IN ('effective_cache_size', 'temp_buffers', 'plan_cache_mode', 'constraint_exclusion', 'cursor_tuple_fraction', 'default_statistics_target', 'from_collapse_limit', 'join_collapse_limit', 'hash_mem_multiplier', 'min_parallel_table_scan_size', 'max_parallel_workers') ORDER BY name;
--> constraint_exclusion|partition|NULL|enum|NULL|NULL|{partition,on,off}|partition|partition
--> cpu_index_tuple_cost|0.005|NULL|real|0|1.79769e+308|NULL|0.005|0.005
--> cpu_operator_cost|0.0025|NULL|real|0|1.79769e+308|NULL|0.0025|0.0025
--> cpu_tuple_cost|0.01|NULL|real|0|1.79769e+308|NULL|0.01|0.01
--> cursor_tuple_fraction|0.1|NULL|real|0|1|NULL|0.1|0.1
--> default_statistics_target|100|NULL|integer|1|10000|NULL|100|100
--> effective_cache_size|524288|8kB|integer|1|2147483647|NULL|524288|524288
--> enable_async_append|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_bitmapscan|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_gathermerge|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_hashagg|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_hashjoin|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_incremental_sort|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_indexonlyscan|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_indexscan|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_material|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_memoize|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_mergejoin|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_nestloop|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_parallel_append|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_parallel_hash|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_partition_pruning|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_partitionwise_aggregate|off|NULL|bool|NULL|NULL|NULL|off|off
--> enable_partitionwise_join|off|NULL|bool|NULL|NULL|NULL|off|off
--> enable_presorted_aggregate|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_seqscan|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_sort|on|NULL|bool|NULL|NULL|NULL|on|on
--> enable_tidscan|on|NULL|bool|NULL|NULL|NULL|on|on
--> from_collapse_limit|8|NULL|integer|1|2147483647|NULL|8|8
--> geqo|on|NULL|bool|NULL|NULL|NULL|on|on
--> geqo_effort|5|NULL|integer|1|10|NULL|5|5
--> geqo_generations|0|NULL|integer|0|2147483647|NULL|0|0
--> geqo_pool_size|0|NULL|integer|0|2147483647|NULL|0|0
--> geqo_seed|0|NULL|real|0|1|NULL|0|0
--> geqo_selection_bias|2|NULL|real|1.5|2|NULL|2|2
--> geqo_threshold|12|NULL|integer|2|2147483647|NULL|12|12
--> hash_mem_multiplier|2|NULL|real|1|1000|NULL|2|2
--> jit_above_cost|100000|NULL|real|-1|1.79769e+308|NULL|100000|100000
--> jit_inline_above_cost|500000|NULL|real|-1|1.79769e+308|NULL|500000|500000
--> jit_optimize_above_cost|500000|NULL|real|-1|1.79769e+308|NULL|500000|500000
--> join_collapse_limit|8|NULL|integer|1|2147483647|NULL|8|8
--> max_parallel_workers|8|NULL|integer|0|1024|NULL|8|8
--> min_parallel_table_scan_size|1024|8kB|integer|0|715827882|NULL|1024|1024
--> parallel_setup_cost|1000|NULL|real|0|1.79769e+308|NULL|1000|1000
--> parallel_tuple_cost|0.1|NULL|real|0|1.79769e+308|NULL|0.1|0.1
--> plan_cache_mode|auto|NULL|enum|NULL|NULL|{auto,force_generic_plan,force_custom_plan}|auto|auto
--> random_page_cost|4|NULL|real|0|1.79769e+308|NULL|4|4
--> seq_page_cost|1|NULL|real|0|1.79769e+308|NULL|1|1
--> temp_buffers|1024|8kB|integer|100|1073741823|NULL|1024|1024
