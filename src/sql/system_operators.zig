//! The operator classes of indexes, with the numbers that PostgreSQL gives to them in its
//! `pg_opclass.dat`. A class says which operators an index of a type works for.
//!
//! All indexes here compare the bytes of keys, so another class than the usual one changes nothing.
//! CREATE INDEX takes them, because Django makes an index with `varchar_pattern_ops` for each
//! unique text. The one exception are the classes of `pg_trgm`, which make an index of trigrams.

const std = @import("std");
const assert = std.debug.assert;

const extended = @import("extended.zig");
const IndexType = @import("catalog.zig").IndexType;
const system_types = @import("system_types.zig");

/// The extension with the classes for a GiST index of numbers, texts and so on.
pub const btree_gin = "btree_gin";
pub const btree_gist = "btree_gist";

pub const Class = struct {
    method: IndexType,
    name: []const u8,
    number: u32,
    /// Classes whose operators work with the values of each other.
    family: []const u8,
    family_number: u32,
    /// The number of the type. A pseudo-type stands for all arrays, or for all enums.
    of_type: u32,
    /// The type of the keys, if it is another one.
    key_type: u32,
    /// The extension that it comes with.
    extension: ?[]const u8 = null,

    fn of(
        method: IndexType,
        name: []const u8,
        number: u32,
        family: []const u8,
        family_number: u32,
        of_type: u32,
        key_type: u32,
    ) Class {
        return .{
            .method = method,
            .name = name,
            .number = number,
            .family = family,
            .family_number = family_number,
            .of_type = of_type,
            .key_type = key_type,
        };
    }

    /// The keys have types of their own in PostgreSQL.
    fn ofBtreeGist(name: []const u8, number: u32, of_type: u32) Class {
        return Class.of(.gist, name, number, name, number + 1, of_type, 0).with(btree_gist);
    }

    fn ofBtreeGin(name: []const u8, number: u32, of_type: u32) Class {
        return Class.of(.gin, name, number, name, number + 1, of_type, 0).with(btree_gin);
    }

    fn ofVector(method: IndexType, name: []const u8, number: u32, kind: extended.Kind) Class {
        const of_type = kind.numbers().type;
        return Class.of(method, name, number, name, number + 1, of_type, 0).with("vector");
    }

    fn ofHstore(method: IndexType, name: []const u8, number: u32, key_type: u32) Class {
        const of_type = extended.Kind.hstore.numbers().type;
        const own = Class.of(method, name, number, name, number + 1, of_type, key_type);
        return own.with("hstore");
    }

    fn with(self: Class, extension: []const u8) Class {
        var result = self;
        result.extension = extension;
        return result;
    }

    /// Whether an index has it if nobody names one.
    pub fn isDefault(self: *const Class) bool {
        if (self.extension) |extension| {
            const is_of_btree = std.mem.eql(u8, extension, btree_gin) or
                std.mem.eql(u8, extension, btree_gist);
            const is_of_type = self.method == .btree or std.mem.eql(u8, extension, "hstore") or
                self.method == .ivfflat and std.mem.endsWith(u8, self.name, "_l2_ops");
            if (!is_of_btree and !is_of_type) return false;
        }
        if (self.method == .brin) return !std.mem.endsWith(u8, self.name, "_bloom_ops") and
            !std.mem.endsWith(u8, self.name, "_multi_ops") and
            !std.mem.eql(u8, self.name, "inet_minmax_ops");
        return !std.mem.eql(u8, self.name, "varchar_ops") and
            !std.mem.endsWith(u8, self.name, "cidr_ops") and
            !std.mem.endsWith(u8, self.name, "_pattern_ops") and
            !std.mem.endsWith(u8, self.name, "_path_ops");
    }

    /// Whether an index of values of this type can have it.
    pub fn takes(self: *const Class, type_number: u32) bool {
        return self.of_type == standardType(type_number);
    }

    /// Whether no class before this one in the list has its family.
    pub fn isFirstOfFamily(self: *const Class) bool {
        return for (&classes) |*class| {
            if (class.family_number == self.family_number) break class == self;
        } else unreachable; // It is in the list itself.
    }
};

pub const classes = [_]Class{
    .of(.btree, "bool_ops", 10003, "bool_ops", 424, 16, 0),
    .of(.btree, "bytea_ops", 10006, "bytea_ops", 428, 17, 0),
    .of(.btree, "char_ops", 10007, "char_ops", 429, 18, 0),
    .of(.btree, "name_ops", 10028, "text_ops", 1994, 19, 2275),
    .of(.btree, "int8_ops", 3124, "integer_ops", 1976, 20, 0),
    .of(.btree, "int2_ops", 1979, "integer_ops", 1976, 21, 0),
    .of(.btree, "int4_ops", 1978, "integer_ops", 1976, 23, 0),
    .of(.btree, "text_ops", 3126, "text_ops", 1994, 25, 0),
    .of(.btree, "varchar_ops", 10044, "text_ops", 1994, 25, 0),
    .of(.btree, "oid_ops", 1981, "oid_ops", 1989, 26, 0),
    .of(.btree, "oidvector_ops", 10032, "oidvector_ops", 1991, 30, 0),
    .of(.btree, "float4_ops", 10012, "float_ops", 1970, 700, 0),
    .of(.btree, "float8_ops", 3123, "float_ops", 1970, 701, 0),
    .of(.btree, "bpchar_ops", 10004, "bpchar_ops", 426, 1042, 0),
    .of(.btree, "date_ops", 3122, "datetime_ops", 434, 1082, 0),
    .of(.btree, "time_ops", 10038, "time_ops", 1996, 1083, 0),
    .of(.btree, "timestamp_ops", 3128, "datetime_ops", 434, 1114, 0),
    .of(.btree, "timestamptz_ops", 3127, "datetime_ops", 434, 1184, 0),
    .of(.btree, "interval_ops", 10022, "interval_ops", 1982, 1186, 0),
    .of(.btree, "bit_ops", 10002, "bit_ops", 423, 1560, 0),
    .of(.btree, "varbit_ops", 10043, "varbit_ops", 2002, 1562, 0),
    .of(.btree, "numeric_ops", 3125, "numeric_ops", 1988, 1700, 0),
    .of(.btree, "array_ops", 10000, "array_ops", 397, 2277, 0),
    .of(.btree, "money_ops", 10047, "money_ops", 2099, 790, 0),
    .of(.btree, "macaddr_ops", 10024, "macaddr_ops", 1984, 829, 0),
    .of(.btree, "pg_lsn_ops", 10067, "pg_lsn_ops", 3253, 3220, 0),
    .of(.btree, "macaddr8_ops", 10026, "macaddr8_ops", 3371, 774, 0),
    .of(.btree, "uuid_ops", 10065, "uuid_ops", 2968, 2950, 0),
    .of(.btree, "enum_ops", 10069, "enum_ops", 3522, 3500, 0),
    .of(.btree, "tsvector_ops", 10071, "tsvector_ops", 3626, 3614, 0),
    .of(.btree, "tsquery_ops", 10074, "tsquery_ops", 3683, 3615, 0),
    .of(.btree, "jsonb_ops", 10088, "jsonb_ops", 4033, 3802, 0),
    .of(.btree, "cidr_ops", 10009, "network_ops", 1974, 869, 0),
    .of(.btree, "inet_ops", 10015, "network_ops", 1974, 869, 0),
    .of(.btree, "range_ops", 10076, "range_ops", 3901, any_range, 0),
    .of(.btree, "multirange_ops", 10080, "multirange_ops", 4199, any_multirange, 0),
    .of(.btree, "text_pattern_ops", 4217, "text_pattern_ops", 2095, 25, 0),
    .of(.btree, "varchar_pattern_ops", 4218, "text_pattern_ops", 2095, 25, 0),
    .of(.btree, "bpchar_pattern_ops", 4219, "bpchar_pattern_ops", 2097, 1042, 0),
    .of(.hash, "bool_ops", 10048, "bool_ops", 2222, 16, 0),
    .of(.hash, "bytea_ops", 10049, "bytea_ops", 2223, 17, 0),
    .of(.hash, "char_ops", 10008, "char_ops", 431, 18, 0),
    .of(.hash, "name_ops", 10029, "text_ops", 1995, 19, 0),
    .of(.hash, "int8_ops", 10021, "integer_ops", 1977, 20, 0),
    .of(.hash, "int2_ops", 10019, "integer_ops", 1977, 21, 0),
    .of(.hash, "int4_ops", 10020, "integer_ops", 1977, 23, 0),
    .of(.hash, "text_ops", 10037, "text_ops", 1995, 25, 0),
    .of(.hash, "varchar_ops", 10045, "text_ops", 1995, 25, 0),
    .of(.hash, "oid_ops", 10031, "oid_ops", 1990, 26, 0),
    .of(.hash, "oidvector_ops", 10033, "oidvector_ops", 1992, 30, 0),
    .of(.hash, "float4_ops", 10013, "float_ops", 1971, 700, 0),
    .of(.hash, "float8_ops", 10014, "float_ops", 1971, 701, 0),
    .of(.hash, "bpchar_ops", 10005, "bpchar_ops", 427, 1042, 0),
    .of(.hash, "date_ops", 10011, "date_ops", 435, 1082, 0),
    .of(.hash, "time_ops", 10039, "time_ops", 1997, 1083, 0),
    .of(.hash, "timestamp_ops", 10046, "timestamp_ops", 2040, 1114, 0),
    .of(.hash, "timestamptz_ops", 10040, "timestamptz_ops", 1999, 1184, 0),
    .of(.hash, "interval_ops", 10023, "interval_ops", 1983, 1186, 0),
    .of(.hash, "numeric_ops", 10030, "numeric_ops", 1998, 1700, 0),
    .of(.hash, "array_ops", 10001, "array_ops", 627, 2277, 0),
    .of(.hash, "macaddr_ops", 10025, "macaddr_ops", 1985, 829, 0),
    .of(.hash, "pg_lsn_ops", 10068, "pg_lsn_ops", 3254, 3220, 0),
    .of(.hash, "macaddr8_ops", 10027, "macaddr8_ops", 3372, 774, 0),
    .of(.hash, "uuid_ops", 10066, "uuid_ops", 2969, 2950, 0),
    .of(.hash, "enum_ops", 10070, "enum_ops", 3523, 3500, 0),
    .of(.hash, "jsonb_ops", 10089, "jsonb_ops", 4034, 3802, 0),
    .of(.hash, "cidr_ops", 10010, "network_ops", 1975, 869, 0),
    .of(.hash, "inet_ops", 10016, "network_ops", 1975, 869, 0),
    .of(.hash, "range_ops", 10077, "range_ops", 3903, any_range, 0),
    .of(.hash, "multirange_ops", 10081, "multirange_ops", 4225, any_multirange, 0),
    .of(.hash, "text_pattern_ops", 10056, "text_pattern_ops", 2229, 25, 0),
    .of(.hash, "varchar_pattern_ops", 10057, "text_pattern_ops", 2229, 25, 0),
    .of(.hash, "bpchar_pattern_ops", 10058, "bpchar_pattern_ops", 2231, 1042, 0),
    .of(.gist, "point_ops", 10061, "point_ops", 1029, 600, 603),
    .of(.gist, "tsvector_ops", 10072, "tsvector_ops", 3655, 3614, 3642),
    .of(.gist, "tsquery_ops", 10075, "tsquery_ops", 3702, 3615, 20),
    .of(.gist, "range_ops", 10078, "range_ops", 3919, any_range, 0),
    .of(.gist, "multirange_ops", 10082, "multirange_ops", 6158, any_multirange, any_range),
    .of(.gin, "array_ops", 10064, "array_ops", 2745, 2277, 2283),
    .of(.gin, "tsvector_ops", 10073, "tsvector_ops", 3659, 3614, 25),
    .of(.gin, "jsonb_ops", 10090, "jsonb_ops", 4036, 3802, 25),
    .of(.gin, "jsonb_path_ops", 10091, "jsonb_path_ops", 4037, 3802, 23),
    .of(.brin, "bytea_minmax_ops", 10092, "bytea_minmax_ops", 4064, 17, 0),
    .of(.brin, "bytea_bloom_ops", 10093, "bytea_bloom_ops", 4578, 17, 0),
    .of(.brin, "char_minmax_ops", 10094, "char_minmax_ops", 4062, 18, 0),
    .of(.brin, "char_bloom_ops", 10095, "char_bloom_ops", 4577, 18, 0),
    .of(.brin, "name_minmax_ops", 10096, "name_minmax_ops", 4065, 19, 0),
    .of(.brin, "name_bloom_ops", 10097, "name_bloom_ops", 4579, 19, 0),
    .of(.brin, "int8_minmax_ops", 10098, "integer_minmax_ops", 4054, 20, 0),
    .of(.brin, "int8_minmax_multi_ops", 10099, "integer_minmax_multi_ops", 4602, 20, 0),
    .of(.brin, "int8_bloom_ops", 10100, "integer_bloom_ops", 4572, 20, 0),
    .of(.brin, "int2_minmax_ops", 10101, "integer_minmax_ops", 4054, 21, 0),
    .of(.brin, "int2_minmax_multi_ops", 10102, "integer_minmax_multi_ops", 4602, 21, 0),
    .of(.brin, "int2_bloom_ops", 10103, "integer_bloom_ops", 4572, 21, 0),
    .of(.brin, "int4_minmax_ops", 10104, "integer_minmax_ops", 4054, 23, 0),
    .of(.brin, "int4_minmax_multi_ops", 10105, "integer_minmax_multi_ops", 4602, 23, 0),
    .of(.brin, "int4_bloom_ops", 10106, "integer_bloom_ops", 4572, 23, 0),
    .of(.brin, "text_minmax_ops", 10107, "text_minmax_ops", 4056, 25, 0),
    .of(.brin, "text_bloom_ops", 10108, "text_bloom_ops", 4573, 25, 0),
    .of(.brin, "oid_minmax_ops", 10109, "oid_minmax_ops", 4068, 26, 0),
    .of(.brin, "oid_minmax_multi_ops", 10110, "oid_minmax_multi_ops", 4606, 26, 0),
    .of(.brin, "oid_bloom_ops", 10111, "oid_bloom_ops", 4580, 26, 0),
    .of(.brin, "tid_minmax_ops", 10112, "tid_minmax_ops", 4069, 27, 0),
    .of(.brin, "tid_bloom_ops", 10113, "tid_bloom_ops", 4581, 27, 0),
    .of(.brin, "tid_minmax_multi_ops", 10114, "tid_minmax_multi_ops", 4607, 27, 0),
    .of(.brin, "float4_minmax_ops", 10115, "float_minmax_ops", 4070, 700, 0),
    .of(.brin, "float4_minmax_multi_ops", 10116, "float_minmax_multi_ops", 4608, 700, 0),
    .of(.brin, "float4_bloom_ops", 10117, "float_bloom_ops", 4582, 700, 0),
    .of(.brin, "float8_minmax_ops", 10118, "float_minmax_ops", 4070, 701, 0),
    .of(.brin, "float8_minmax_multi_ops", 10119, "float_minmax_multi_ops", 4608, 701, 0),
    .of(.brin, "float8_bloom_ops", 10120, "float_bloom_ops", 4582, 701, 0),
    .of(.brin, "inet_minmax_ops", 10127, "network_minmax_ops", 4075, 869, 0),
    .of(.brin, "inet_minmax_multi_ops", 10128, "network_minmax_multi_ops", 4611, 869, 0),
    .of(.brin, "inet_bloom_ops", 10129, "network_bloom_ops", 4585, 869, 0),
    .of(.brin, "inet_inclusion_ops", 10130, "network_inclusion_ops", 4102, 869, 0),
    .of(.brin, "bpchar_minmax_ops", 10131, "bpchar_minmax_ops", 4076, 1042, 0),
    .of(.brin, "bpchar_bloom_ops", 10132, "bpchar_bloom_ops", 4586, 1042, 0),
    .of(.brin, "time_minmax_ops", 10133, "time_minmax_ops", 4077, 1083, 0),
    .of(.brin, "time_minmax_multi_ops", 10134, "time_minmax_multi_ops", 4612, 1083, 0),
    .of(.brin, "time_bloom_ops", 10135, "time_bloom_ops", 4587, 1083, 0),
    .of(.brin, "date_minmax_ops", 10136, "datetime_minmax_ops", 4059, 1082, 0),
    .of(.brin, "date_minmax_multi_ops", 10137, "datetime_minmax_multi_ops", 4605, 1082, 0),
    .of(.brin, "date_bloom_ops", 10138, "datetime_bloom_ops", 4576, 1082, 0),
    .of(.brin, "timestamp_minmax_ops", 10139, "datetime_minmax_ops", 4059, 1114, 0),
    .of(.brin, "timestamp_minmax_multi_ops", 10140, "datetime_minmax_multi_ops", 4605, 1114, 0),
    .of(.brin, "timestamp_bloom_ops", 10141, "datetime_bloom_ops", 4576, 1114, 0),
    .of(.brin, "timestamptz_minmax_ops", 10142, "datetime_minmax_ops", 4059, 1184, 0),
    .of(.brin, "timestamptz_minmax_multi_ops", 10143, "datetime_minmax_multi_ops", 4605, 1184, 0),
    .of(.brin, "timestamptz_bloom_ops", 10144, "datetime_bloom_ops", 4576, 1184, 0),
    .of(.brin, "interval_minmax_ops", 10145, "interval_minmax_ops", 4078, 1186, 0),
    .of(.brin, "interval_minmax_multi_ops", 10146, "interval_minmax_multi_ops", 4613, 1186, 0),
    .of(.brin, "interval_bloom_ops", 10147, "interval_bloom_ops", 4588, 1186, 0),
    .of(.brin, "bit_minmax_ops", 10151, "bit_minmax_ops", 4079, 1560, 0),
    .of(.brin, "varbit_minmax_ops", 10152, "varbit_minmax_ops", 4080, 1562, 0),
    .of(.brin, "numeric_minmax_ops", 10153, "numeric_minmax_ops", 4055, 1700, 0),
    .of(.brin, "numeric_minmax_multi_ops", 10154, "numeric_minmax_multi_ops", 4603, 1700, 0),
    .of(.brin, "numeric_bloom_ops", 10155, "numeric_bloom_ops", 4574, 1700, 0),
    .of(.brin, "macaddr_minmax_ops", 10121, "macaddr_minmax_ops", 4074, 829, 0),
    .of(.brin, "macaddr_minmax_multi_ops", 10122, "macaddr_minmax_multi_ops", 4609, 829, 0),
    .of(.brin, "macaddr_bloom_ops", 10123, "macaddr_bloom_ops", 4583, 829, 0),
    .of(.brin, "pg_lsn_minmax_ops", 10160, "pg_lsn_minmax_ops", 4082, 3220, 0),
    .of(.brin, "pg_lsn_minmax_multi_ops", 10161, "pg_lsn_minmax_multi_ops", 4615, 3220, 0),
    .of(.brin, "pg_lsn_bloom_ops", 10162, "pg_lsn_bloom_ops", 4590, 3220, 0),
    .of(.brin, "macaddr8_minmax_ops", 10124, "macaddr8_minmax_ops", 4109, 774, 0),
    .of(.brin, "macaddr8_minmax_multi_ops", 10125, "macaddr8_minmax_multi_ops", 4610, 774, 0),
    .of(.brin, "macaddr8_bloom_ops", 10126, "macaddr8_bloom_ops", 4584, 774, 0),
    .of(.brin, "uuid_minmax_ops", 10156, "uuid_minmax_ops", 4081, 2950, 0),
    .of(.brin, "uuid_minmax_multi_ops", 10157, "uuid_minmax_multi_ops", 4614, 2950, 0),
    .of(.brin, "uuid_bloom_ops", 10158, "uuid_bloom_ops", 4589, 2950, 0),
    .of(.brin, "range_inclusion_ops", 10159, "range_inclusion_ops", 4103, any_range, 0),
    // PostgreSQL gives numbers from 16384 on to what comes with an extension, but here these are
    // for the objects of a user.
    Class.of(.gin, "gin_trgm_ops", 13_610, "gin_trgm_ops", 13_611, 25, 23).with("pg_trgm"),
    Class.of(.gist, "gist_trgm_ops", 13_612, "gist_trgm_ops", 13_613, 25, 0).with("pg_trgm"),
    .ofBtreeGist("gist_bool_ops", 13_614, 16),
    .ofBtreeGist("gist_bpchar_ops", 13_616, 1042),
    .ofBtreeGist("gist_bytea_ops", 13_618, 17),
    .ofBtreeGist("gist_date_ops", 13_620, 1082),
    .ofBtreeGist("gist_enum_ops", 13_622, 3500),
    .ofBtreeGist("gist_float4_ops", 13_624, 700),
    .ofBtreeGist("gist_float8_ops", 13_626, 701),
    .ofBtreeGist("gist_inet_ops", 13_628, 869),
    .ofBtreeGist("gist_cidr_ops", 13_630, 869),
    .ofBtreeGist("gist_int2_ops", 13_632, 21),
    .ofBtreeGist("gist_int4_ops", 13_634, 23),
    .ofBtreeGist("gist_int8_ops", 13_636, 20),
    .ofBtreeGist("gist_interval_ops", 13_638, 1186),
    .ofBtreeGist("gist_numeric_ops", 13_640, 1700),
    .ofBtreeGist("gist_oid_ops", 13_642, 26),
    .ofBtreeGist("gist_text_ops", 13_644, 25),
    .ofBtreeGist("gist_time_ops", 13_646, 1083),
    .ofBtreeGist("gist_timestamp_ops", 13_648, 1114),
    .ofBtreeGist("gist_timestamptz_ops", 13_650, 1184),
    .ofBtreeGist("gist_uuid_ops", 13_652, 2950),
    .ofBtreeGin("bool_ops", 13_654, 16),
    .ofBtreeGin("bpchar_ops", 13_656, 1042),
    .ofBtreeGin("bytea_ops", 13_658, 17),
    .ofBtreeGin("cidr_ops", 13_660, 869),
    .ofBtreeGin("date_ops", 13_662, 1082),
    .ofBtreeGin("enum_ops", 13_664, 3500),
    .ofBtreeGin("float4_ops", 13_666, 700),
    .ofBtreeGin("float8_ops", 13_668, 701),
    .ofBtreeGin("inet_ops", 13_670, 869),
    .ofBtreeGin("int2_ops", 13_672, 21),
    .ofBtreeGin("int4_ops", 13_674, 23),
    .ofBtreeGin("int8_ops", 13_676, 20),
    .ofBtreeGin("interval_ops", 13_678, 1186),
    .ofBtreeGin("numeric_ops", 13_680, 1700),
    .ofBtreeGin("oid_ops", 13_682, 26),
    .ofBtreeGin("text_ops", 13_684, 25),
    .ofBtreeGin("time_ops", 13_686, 1083),
    .ofBtreeGin("timestamp_ops", 13_688, 1114),
    .ofBtreeGin("timestamptz_ops", 13_690, 1184),
    .ofBtreeGin("uuid_ops", 13_692, 2950),
    .ofBtreeGin("varchar_ops", 13_694, 25),
    // 13_696 and 13_697 are the methods `hnsw` and `ivfflat`.
    .ofVector(.btree, "vector_ops", 13_698, .vector),
    .ofVector(.btree, "halfvec_ops", 13_700, .halfvec),
    .ofVector(.hnsw, "vector_l2_ops", 13_702, .vector),
    .ofVector(.hnsw, "vector_ip_ops", 13_704, .vector),
    .ofVector(.hnsw, "vector_cosine_ops", 13_706, .vector),
    .ofVector(.hnsw, "vector_l1_ops", 13_708, .vector),
    .ofVector(.hnsw, "halfvec_l2_ops", 13_710, .halfvec),
    .ofVector(.hnsw, "halfvec_ip_ops", 13_712, .halfvec),
    .ofVector(.hnsw, "halfvec_cosine_ops", 13_714, .halfvec),
    .ofVector(.hnsw, "halfvec_l1_ops", 13_716, .halfvec),
    .ofVector(.ivfflat, "vector_l2_ops", 13_718, .vector),
    .ofVector(.ivfflat, "vector_ip_ops", 13_720, .vector),
    .ofVector(.ivfflat, "vector_cosine_ops", 13_722, .vector),
    .ofVector(.ivfflat, "halfvec_l2_ops", 13_724, .halfvec),
    .ofVector(.ivfflat, "halfvec_ip_ops", 13_726, .halfvec),
    .ofVector(.ivfflat, "halfvec_cosine_ops", 13_728, .halfvec),
    .ofHstore(.btree, "btree_hstore_ops", 13_730, 0),
    .ofHstore(.hash, "hash_hstore_ops", 13_732, 0),
    .ofHstore(.gist, "gist_hstore_ops", 13_734, 0),
    .ofHstore(.gin, "gin_hstore_ops", 13_736, 25),
};

const any_array = 2277;
const any_enum = 3500;
const any_range = 3831;
const any_multirange = 4537;

/// The number of the class of an index of a type. 0 if there is none.
pub fn numberFor(method: IndexType, type_number: u32) u32 {
    const wanted = standardType(type_number);
    return for (&classes) |*class| {
        if (class.method != method or class.of_type != wanted) continue;
        if (class.isDefault()) break class.number;
    } else 0;
}

pub fn findNumber(number: u32) ?*const Class {
    return for (&classes) |*class| {
        if (class.number == number) break class;
    } else null;
}

pub fn find(method: IndexType, name: []const u8) ?*const Class {
    return for (&classes) |*class| {
        if (class.method == method and std.mem.eql(u8, class.name, name)) break class;
    } else null;
}

/// The type that has the classes for the values of another one.
fn standardType(number: u32) u32 {
    if (extended.Kind.ofNumber(number) != null) return number;
    const found = system_types.find(number) orelse return any_enum;
    if (found.is_array) return any_array;
    return switch (found.type.number) {
        system_types.varchar => system_types.text,
        system_types.cidr => system_types.inet,
        else => switch (found.type.letter()[0]) {
            'r' => any_range,
            'm' => any_multirange,
            else => if (found.type.isObject()) system_types.oid else number,
        },
    };
}

test numberFor {
    const expect = std.testing.expectEqual;
    try expect(1978, numberFor(.btree, system_types.int4));
    try expect(3126, numberFor(.btree, system_types.varchar));
    try expect(1981, numberFor(.btree, 2205)); // regclass
    try expect(10000, numberFor(.btree, 1007)); // integer[]
    try expect(10069, numberFor(.btree, 40_000)); // The number of an enum.
    try expect(10037, numberFor(.hash, system_types.text));
    try expect(10015, numberFor(.btree, system_types.cidr));
    try expect(10076, numberFor(.btree, 3904)); // int4range
    try expect(10081, numberFor(.hash, 4451)); // int4multirange
    try expect(10078, numberFor(.gist, 3904));
    try expect(find(.brin, "timestamptz_minmax_ops").?.number, numberFor(.brin, 1184));
    try expect(find(.brin, "inet_inclusion_ops").?.number, numberFor(.brin, system_types.cidr));
    const vector: u32 = extended.Kind.vector.numbers().type;
    try expect(find(.btree, "vector_ops").?.number, numberFor(.btree, vector));
    try expect(find(.ivfflat, "vector_l2_ops").?.number, numberFor(.ivfflat, vector));
    try expect(0, numberFor(.hnsw, vector)); // A statement has to say how it measures.
    try expect(find(.gist, "gist_int4_ops").?.number, numberFor(.gist, system_types.int4));
    try expect(10090, numberFor(.gin, system_types.jsonb));
    try expect(13_674, numberFor(.gin, system_types.int4));
    try expect(13_684, numberFor(.gin, system_types.varchar));
}
