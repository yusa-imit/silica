//! Silica: a relational database in one file, to use in a program or through a server.
//!
//! `Database` opens a file, and `examples/embedded.zig` shows how to use it. `testing` is for the
//! tests of a program that uses it. The other modules are public for the shell, the server and the
//! benchmarks, and change without notice.

const std = @import("std");

/// The version of the package, from build.zig.zon.
pub const version = @import("build_options").version;

pub const Database = engine.Database;
pub const OpenOptions = engine.OpenOptions;
pub const PreparedStatement = engine.PreparedStatement;
pub const QueryResult = engine.QueryResult;
pub const Row = executor.Row;
pub const Value = executor.Value;
pub const testing = @import("testing.zig");

// Utility modules
pub const checksum = @import("util/checksum.zig");
pub const varint = @import("util/varint.zig");
pub const uncancelable = @import("util/uncancelable.zig");
pub const slab_allocator = @import("util/slab_allocator.zig");

// Build tooling — `zig build tidy` mechanical checks
pub const tidy = @import("tidy.zig");

// Storage modules
pub const page = @import("storage/page.zig");
pub const buffer_pool = @import("storage/buffer_pool.zig");
pub const pages = @import("storage/pages.zig");
pub const file_info = @import("storage/file_info.zig");
pub const quorum = @import("storage/quorum.zig");
pub const storage = @import("storage/storage.zig");
pub const btree = @import("storage/btree.zig");
pub const hash_index = @import("storage/hash_index.zig");
pub const gist_index = @import("storage/gist_index.zig");
pub const gin_index = @import("storage/gin_index.zig");
pub const entry_batch = @import("storage/entry_batch.zig");
pub const overflow = @import("storage/overflow.zig");
pub const fsm = @import("storage/fsm.zig");
pub const fuzz = @import("storage/fuzz.zig");

// SQL modules
pub const schema = @import("sql/schema.zig");
pub const default_privilege = @import("sql/default_privilege.zig");
pub const grant = @import("sql/grant.zig");
pub const keyword = @import("sql/keyword.zig");
pub const maintenance = @import("sql/maintenance.zig");
pub const privilege = @import("sql/privilege.zig");
pub const role = @import("sql/role.zig");
pub const scram = @import("sql/scram.zig");
pub const storage_option = @import("sql/storage_option.zig");
pub const temporary = @import("sql/temporary.zig");
pub const materialized_view = @import("sql/materialized_view.zig");
pub const cursor = @import("sql/cursor.zig");
pub const named_statement = @import("sql/named_statement.zig");
pub const view = @import("sql/view.zig");
pub const view_text = @import("sql/view_text.zig");
pub const tokenizer = @import("sql/tokenizer.zig");
pub const tokenizer_fuzz = @import("sql/tokenizer_fuzz.zig");
pub const ast = @import("sql/ast.zig");
pub const parser = @import("sql/parser.zig");
pub const parser_fuzz = @import("sql/parser_fuzz.zig");
pub const parser_error_tests = @import("sql/parser_error_tests.zig");
pub const catalog = @import("sql/catalog.zig");
pub const arrange = @import("sql/arrange.zig");
pub const using = @import("sql/using.zig");
pub const cascade = @import("sql/cascade.zig");
pub const array_part = @import("sql/array_part.zig");
pub const cast = @import("sql/cast.zig");
pub const copy = @import("sql/copy.zig");
pub const copy_test = @import("sql/copy_test.zig");
pub const copy_text = @import("sql/copy_text.zig");
pub const csv = @import("sql/csv.zig");
pub const foreign_key = @import("sql/foreign_key.zig");
pub const function_rows = @import("sql/function_rows.zig");
pub const merge = @import("sql/merge.zig");
pub const network = @import("sql/network.zig");
pub const network_function = @import("sql/network_function.zig");
pub const range = @import("sql/range.zig");
pub const extended = @import("sql/extended.zig");
pub const range_function = @import("sql/range_function.zig");
pub const notice = @import("sql/notice.zig");
pub const condition_names = @import("sql/condition_names.zig");
pub const plpgsql = @import("sql/plpgsql.zig");
pub const plpgsql_parser = @import("sql/plpgsql_parser.zig");
pub const own_setting = @import("sql/own_setting.zig");
pub const policy = @import("sql/policy.zig");
pub const predefined_role = @import("sql/predefined_role.zig");
pub const rewrite = @import("sql/rewrite.zig");
pub const english_stem = @import("sql/english_stem.zig");
pub const search_entries = @import("sql/search_entries.zig");
pub const search_function = @import("sql/search_function.zig");
pub const search_headline = @import("sql/search_headline.zig");
pub const search_query = @import("sql/search_query.zig");
pub const search_rank = @import("sql/search_rank.zig");
pub const search_test = @import("sql/search_test.zig");
pub const search_token = @import("sql/search_token.zig");
pub const search_vector = @import("sql/search_vector.zig");
pub const single_byte = @import("sql/single_byte.zig");
pub const search_words = @import("sql/search_words.zig");
pub const select_plan = @import("sql/select_plan.zig");
pub const sort_key = @import("sql/sort_key.zig");
pub const stable_sort = @import("sql/stable_sort.zig");
pub const crypto_function = @import("sql/crypto_function.zig");
pub const interrupt = @import("sql/interrupt.zig");
pub const table_index = @import("sql/table_index.zig");
pub const stored_row = @import("sql/stored_row.zig");
pub const record = @import("sql/record.zig");
pub const table_record = @import("sql/table_record.zig");
pub const upgrade = @import("sql/upgrade.zig");
pub const comment = @import("sql/comment.zig");
pub const constraint = @import("sql/constraint.zig");
pub const table_rules = @import("sql/table_rules.zig");
pub const rule_text = @import("sql/rule_text.zig");
pub const stored_setting = @import("sql/stored_setting.zig");
pub const value_key = @import("sql/value_key.zig");
pub const sql_function = @import("sql/sql_function.zig");
pub const stack_depth = @import("sql/stack_depth.zig");
pub const system_types = @import("sql/system_types.zig");
pub const hidden_column = @import("sql/hidden_column.zig");
pub const trigger = @import("sql/trigger.zig");
pub const typing = @import("sql/typing.zig");
pub const arithmetic = @import("sql/arithmetic.zig");
pub const function = @import("sql/function.zig");
pub const joining = @import("sql/joining.zig");
pub const json = @import("sql/json.zig");
pub const json_function = @import("sql/json_function.zig");
pub const alter_function = @import("sql/alter_function.zig");
pub const json_fields = @import("sql/json_fields.zig");
pub const json_record = @import("sql/json_record.zig");
pub const math_function = @import("sql/math_function.zig");
pub const array_function = @import("sql/array_function.zig");
pub const text_function = @import("sql/text_function.zig");
pub const text_hash = @import("sql/text_hash.zig");
pub const calendar = @import("sql/calendar.zig");
pub const infinity = @import("sql/infinity.zig");
pub const number_format = @import("sql/number_format.zig");
pub const time_format = @import("sql/time_format.zig");
pub const time_zone = @import("sql/time_zone.zig");
pub const time_zone_abbreviations = @import("sql/time_zone_abbreviations.zig");
pub const time_function = @import("sql/time_function.zig");
pub const time_scan = @import("sql/time_scan.zig");
pub const time_template = @import("sql/time_template.zig");
pub const numeric = @import("sql/numeric.zig");
pub const numeric_function = @import("sql/numeric_function.zig");
pub const statement_shape = @import("sql/statement_shape.zig");
pub const series = @import("sql/series.zig");
pub const aggregate = @import("sql/aggregate.zig");
pub const window = @import("sql/window.zig");
pub const analyzer = @import("sql/analyzer.zig");
pub const planner = @import("sql/planner.zig");
pub const optimizer = @import("sql/optimizer.zig");
pub const push_down = @import("sql/push_down.zig");
pub const executor = @import("sql/executor.zig");
pub const engine = @import("sql/engine.zig");
pub const dump = @import("sql/dump.zig");
pub const failure = @import("sql/failure.zig");
pub const pattern_match = @import("sql/pattern_match.zig");
pub const stats = @import("sql/stats.zig");
pub const selectivity = @import("sql/selectivity.zig");
pub const cost = @import("sql/cost.zig");
pub const index_entry = @import("sql/index_entry.zig");
pub const bitmap = @import("sql/bitmap.zig");
// Fixed: Tests now use unique DB paths instead of shared :memory: (Session 58)
pub const conformance_test = @import("sql/conformance_test.zig");
pub const backup_test = @import("sql/backup_test.zig");
pub const alter_table = @import("sql/alter_table.zig");
pub const array_entries = @import("sql/array_entries.zig");
pub const domain = @import("sql/domain.zig");
pub const domain_test = @import("sql/domain_test.zig");
pub const uuid_function_test = @import("sql/uuid_function_test.zig");
pub const privilege_test = @import("sql/privilege_test.zig");
pub const partition_test = @import("sql/partition_test.zig");
pub const composite = @import("sql/composite.zig");
pub const composite_type = @import("sql/composite_type.zig");
pub const composite_test = @import("sql/composite_test.zig");
pub const part_change = @import("sql/part_change.zig");
pub const domain_type = @import("sql/domain_type.zig");
pub const enumeration = @import("sql/enumeration.zig");
pub const enum_type = @import("sql/enum_type.zig");
pub const type_change = @import("sql/type_change.zig");
pub const type_literal = @import("sql/type_literal.zig");
pub const stored_text = @import("sql/stored_text.zig");
pub const enum_type_test = @import("sql/enum_type_test.zig");
pub const character_test = @import("sql/character_test.zig");
pub const integer_test = @import("sql/integer_test.zig");
pub const column_names = @import("sql/column_names.zig");
pub const constraint_test = @import("sql/constraint_test.zig");
pub const activity_test = @import("sql/activity_test.zig");
pub const statistics_test = @import("sql/statistics_test.zig");
pub const advisory_lock_test = @import("sql/advisory_lock_test.zig");
pub const channel_test = @import("sql/channel_test.zig");
pub const cursor_test = @import("sql/cursor_test.zig");
pub const extension_test = @import("sql/extension_test.zig");
pub const schema_test = @import("sql/schema_test.zig");
pub const temporary_test = @import("sql/temporary_test.zig");
pub const materialized_view_test = @import("sql/materialized_view_test.zig");
pub const view_test = @import("sql/view_test.zig");
pub const alter_table_test = @import("sql/alter_table_test.zig");
pub const constraint_name_test = @import("sql/constraint_name_test.zig");
pub const deferred_test = @import("sql/deferred_test.zig");
pub const sequence_test = @import("sql/sequence_test.zig");
pub const relation_test = @import("sql/relation_test.zig");
pub const failure_test = @import("sql/failure_test.zig");
pub const foreign_key_test = @import("sql/foreign_key_test.zig");
pub const open_test = @import("sql/open_test.zig");
pub const caseless_test = @import("sql/caseless_test.zig");
pub const answer_file_test = @import("sql/answer_file_test.zig");
pub const analyze = @import("sql/analyze.zig");
pub const analyze_test = @import("sql/analyze_test.zig");
pub const answer_test = @import("sql/answer_test.zig");
pub const policy_test = @import("sql/policy_test.zig");
pub const quorum_test = @import("sql/quorum_test.zig");
pub const group_commit_test = @import("sql/group_commit_test.zig");
pub const session_test = @import("sql/session_test.zig");
pub const new_rows_test = @import("sql/new_rows_test.zig");
pub const lent_row = @import("sql/lent_row.zig");
pub const setting_test = @import("sql/setting_test.zig");
pub const upgrade_test = @import("sql/upgrade_test.zig");
pub const subquery_test = @import("sql/subquery_test.zig");
pub const trigger_test = @import("sql/trigger_test.zig");
pub const array_function_test = @import("sql/array_function_test.zig");
pub const index_lookup = @import("sql/index_lookup.zig");
pub const list_search = @import("sql/list_search.zig");
pub const trigram = @import("sql/trigram.zig");
pub const trigram_function = @import("sql/trigram_function.zig");
pub const trigram_test = @import("sql/trigram_test.zig");
pub const list_search_test = @import("sql/list_search_test.zig");
pub const json_path_test = @import("sql/json_path_test.zig");
pub const index_join = @import("sql/index_join.zig");
pub const needed_columns = @import("sql/needed_columns.zig");
pub const query_once = @import("sql/query_once.zig");
pub const row_names = @import("sql/row_names.zig");
pub const query_once_test = @import("sql/query_once_test.zig");
pub const index_join_test = @import("sql/index_join_test.zig");
pub const partition_hash = @import("sql/partition_hash.zig");
pub const inner_index_test = @import("sql/inner_index_test.zig");
pub const index_search = @import("sql/index_search.zig");
pub const index_build_test = @import("sql/index_build_test.zig");
pub const grouped_query_test = @import("sql/grouped_query_test.zig");
pub const index_only_test = @import("sql/index_only_test.zig");
pub const index_rule_test = @import("sql/index_rule_test.zig");
pub const index_search_test = @import("sql/index_search_test.zig");
pub const exclusion_test = @import("sql/exclusion_test.zig");
pub const range_index_test = @import("sql/range_index_test.zig");
pub const index_test = @import("sql/index_test.zig");
pub const insert_select_test = @import("sql/insert_select_test.zig");
pub const interrupt_test = @import("sql/interrupt_test.zig");
pub const row_lock_test = @import("sql/row_lock_test.zig");
pub const join_test = @import("sql/join_test.zig");
pub const join_side_test = @import("sql/join_side_test.zig");
pub const json_function_test = @import("sql/json_function_test.zig");
pub const shared_type_test = @import("sql/shared_type_test.zig");
pub const pattern_test = @import("sql/pattern_test.zig");
pub const text_function_test = @import("sql/text_function_test.zig");
pub const time_function_test = @import("sql/time_function_test.zig");
pub const timestamptz_test = @import("sql/timestamptz_test.zig");
pub const literal_test = @import("sql/literal_test.zig");
pub const standard_test = @import("sql/standard_test.zig");
pub const depth_test = @import("sql/depth_test.zig");
pub const explain_test = @import("sql/explain_test.zig");
pub const typing_test = @import("sql/typing_test.zig");
pub const with_query_test = @import("sql/with_query_test.zig");
pub const long_definition_test = @import("sql/long_definition_test.zig");
pub const name_test = @import("sql/name_test.zig");
pub const named_statement_test = @import("sql/named_statement_test.zig");
pub const change_test = @import("sql/change_test.zig");
pub const with_change_test = @import("sql/with_change_test.zig");
pub const set_function_test = @import("sql/set_function_test.zig");
pub const system_catalog_test = @import("sql/system_catalog_test.zig");
pub const using_test = @import("sql/using_test.zig");
pub const query_form_test = @import("sql/query_form_test.zig");
pub const arithmetic_test = @import("sql/arithmetic_test.zig");
pub const numeric_test = @import("sql/numeric_test.zig");

// Transaction modules
pub const wal = @import("tx/wal.zig");
pub const wal_fuzz = @import("tx/wal_fuzz.zig");
pub const crash_test = @import("tx/crash_test.zig");
pub const disk_fault_test = @import("tx/disk_fault_test.zig");
pub const power_cut_test = @import("tx/power_cut_test.zig");
pub const mvcc = @import("tx/mvcc.zig");
pub const lock = @import("tx/lock.zig");
pub const activity = @import("tx/activity.zig");
pub const statement_statistics = @import("tx/statement_statistics.zig");
pub const advisory_lock = @import("tx/advisory_lock.zig");
pub const notification = @import("tx/notification.zig");
pub const vacuum = @import("tx/vacuum.zig");
pub const jepsen_test = @import("tx/jepsen_test.zig");

// Configuration modules
pub const config_manager = @import("config/manager.zig");
pub const config_file = @import("config/file.zig");

// Replication modules
pub const replication_protocol = @import("replication/protocol.zig");
pub const replication_slot = @import("replication/slot.zig");
pub const replication_sender = @import("replication/sender.zig");
pub const replication_receiver = @import("replication/receiver.zig");
pub const replication_standby = @import("replication/standby.zig");
pub const replication_sync = @import("replication/sync.zig");
pub const replication_promotion = @import("replication/promotion.zig");
pub const replication_cascade = @import("replication/cascade.zig");
pub const replication_backup = @import("replication/backup.zig");
pub const replication_monitor = @import("replication/monitor.zig");
pub const replication_switchover = @import("replication/switchover.zig");
pub const replication_transport = @import("replication/transport.zig");
pub const replication_integration_test = @import("replication/integration_test.zig");

// The modules of the server are not here, because they import this one as "silica". Their tests are
// in the run of `src/server/query_test.zig`.

test {
    // Pull in tests from all imported modules
    std.testing.refAllDecls(@This());
}
