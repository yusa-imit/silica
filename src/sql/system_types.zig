//! The types that every database has, with the numbers that PostgreSQL gives to them in its
//! `pg_type.dat`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Range = @import("interval_text.zig").Range;
const ObjectType = catalog.ObjectType;
const polymorphic = @import("polymorphic.zig");
const range = @import("range.zig");
const Target = cast.Target;
const TypeModifier = catalog.TypeModifier;

pub const Type = struct {
    number: u32,
    /// In `pg_type`. An array has a `_` before it.
    name: []const u8,
    /// How the standard writes it.
    long_name: []const u8,
    /// How many bytes a value has in memory, or -1 if that differs.
    size: i16,
    /// The letter for the kind, as in `typcategory`.
    category: u8,
    /// The number of the type of arrays of it. 0 if there is none.
    array: u32,
    alignment: u8,

    fn of(
        number: u32,
        own_name: []const u8,
        long_name: []const u8,
        size: i16,
        category: u8,
        array: u32,
        alignment: u8,
    ) Type {
        return .{
            .number = number,
            .name = own_name,
            .long_name = long_name,
            .size = size,
            .category = category,
            .array = array,
            .alignment = alignment,
        };
    }

    fn ofRange(kind: range.Kind) Type {
        const numbers = kind.numbers();
        const own_name = kind.name();
        const alignment = alignmentOf(kind);
        return .of(numbers.range, own_name, own_name, -1, 'R', numbers.ranges, alignment);
    }

    fn ofMultirange(kind: range.Kind) Type {
        const numbers = kind.numbers();
        const own_name = kind.multirangeName();
        const alignment = alignmentOf(kind);
        return .of(numbers.multirange, own_name, own_name, -1, 'R', numbers.multiranges, alignment);
    }

    fn alignmentOf(kind: range.Kind) u8 {
        return switch (kind) {
            .int4, .num, .date => 'i',
            .int8, .ts, .tstz => 'd',
        };
    }

    /// What `typtype` has: `p` for a pseudo-type, `r` for a range, `m` for a multirange, or `b`.
    pub fn letter(self: *const Type) []const u8 {
        if (self.isPseudo()) return "p";
        if (!self.sharesFunctions()) return "b";
        return if (std.mem.endsWith(u8, self.name, "multirange")) "m" else "r";
    }

    /// Whether the names of its functions are those of all such types: `range_in`.
    pub fn sharesFunctions(self: *const Type) bool {
        return self.category == 'R';
    }

    /// Whether the names of its functions have a `_` before their last word: `date_in`, `int4in`.
    pub fn hasLongFunctionNames(self: *const Type) bool {
        return switch (self.number) {
            json, date, time, timestamp, timestamptz, interval, numeric, record, 2278 => true,
            2279, uuid, jsonb => true,
            else => self.category == 'P',
        };
    }

    /// The type of the elements of `int2vector` and `oidvector`, or 0.
    pub fn element(self: *const Type) u32 {
        return switch (self.number) {
            int2vector => int2,
            oidvector => oid,
            name => code,
            point => float8,
            else => 0,
        };
    }

    /// Whether a value fits into a word.
    pub fn isByValue(self: *const Type) bool {
        return switch (self.size) {
            1, 2, 4, 8 => true,
            else => false,
        };
    }

    /// How PostgreSQL keeps a long value: `x` packs it or puts it aside, `m` only packs it, and `p`
    /// leaves it as it is.
    pub fn storage(self: *const Type) []const u8 {
        return switch (self.number) {
            numeric => "m",
            int2vector, oidvector => "p",
            else => if (self.size == -1) "x" else "p",
        };
    }

    /// Whether its values are the numbers of objects: `regclass`, `regtype` and so on.
    pub fn isObject(self: *const Type) bool {
        return std.mem.startsWith(u8, self.name, "reg");
    }

    pub fn isPseudo(self: *const Type) bool {
        return self.category == 'P' or self.category == 'X';
    }

    /// As in PostgreSQL, of the types with the same category.
    pub fn isPreferred(self: *const Type) bool {
        return switch (self.number) {
            boolean, text, oid, float8, timestamptz, interval, inet, varbit => true,
            else => false,
        };
    }

    pub fn hasCollation(self: *const Type) bool {
        return self.category == 'S';
    }
};

pub const boolean = 16;
pub const bytea = 17;
pub const code = 18;
pub const name = 19;
pub const int8 = 20;
pub const int2 = 21;
pub const int2vector = 22;
pub const int4 = 23;
pub const text = 25;
pub const text_array = 1009;
pub const integer_array = 1007;
pub const oid = 26;
pub const tid = 27;
pub const xid = 28;
pub const cid = 29;
pub const oidvector = 30;
pub const json = 114;
pub const cidr = 650;
pub const point = 600;
pub const macaddr8 = 774;
pub const money = 790;
pub const pg_lsn = 3220;
pub const macaddr = 829;
pub const float4 = 700;
pub const float8 = 701;
pub const unknown = 705;
pub const inet = 869;
pub const bpchar = 1042;
pub const varchar = 1043;
pub const date = 1082;
pub const time = 1083;
pub const timestamp = 1114;
pub const timestamptz = 1184;
pub const interval = 1186;
pub const bit = 1560;
pub const varbit = 1562;
pub const numeric = 1700;
pub const refcursor = 1790;
pub const record = 2249;
pub const void_type = 2278;
pub const trigger = 2279;
pub const uuid = 2950;
pub const jsonb = 3802;

/// In the order of their numbers.
pub const types = [_]Type{
    .of(boolean, "bool", "boolean", 1, 'B', 1000, 'c'),
    .of(bytea, "bytea", "bytea", -1, 'U', 1001, 'i'),
    .of(code, "char", "\"char\"", 1, 'Z', 1002, 'c'),
    .of(name, "name", "name", 64, 'S', 1003, 'c'),
    .of(int8, "int8", "bigint", 8, 'N', 1016, 'd'),
    .of(int2, "int2", "smallint", 2, 'N', 1005, 's'),
    .of(int2vector, "int2vector", "int2vector", -1, 'A', 1006, 'i'),
    .of(int4, "int4", "integer", 4, 'N', 1007, 'i'),
    .of(24, "regproc", "regproc", 4, 'N', 1008, 'i'),
    .of(text, "text", "text", -1, 'S', 1009, 'i'),
    .of(oid, "oid", "oid", 4, 'N', 1028, 'i'),
    .of(tid, "tid", "tid", 6, 'U', 1010, 's'),
    .of(xid, "xid", "xid", 4, 'U', 1011, 'i'),
    .of(cid, "cid", "cid", 4, 'U', 1012, 'i'),
    .of(oidvector, "oidvector", "oidvector", -1, 'A', 1013, 'i'),
    .of(json, "json", "json", -1, 'U', 199, 'i'),
    .of(cidr, "cidr", "cidr", -1, 'I', 651, 'i'),
    .of(float4, "float4", "real", 4, 'N', 1021, 'i'),
    .of(float8, "float8", "double precision", 8, 'N', 1022, 'd'),
    .of(unknown, "unknown", "unknown", -2, 'X', 0, 'c'),
    .of(point, "point", "point", 16, 'G', 1017, 'd'),
    .of(macaddr8, "macaddr8", "macaddr8", 8, 'U', 775, 'i'),
    .of(money, "money", "money", 8, 'N', 791, 'd'),
    .of(pg_lsn, "pg_lsn", "pg_lsn", 8, 'U', 3221, 'd'),
    .of(macaddr, "macaddr", "macaddr", 6, 'U', 1040, 'i'),
    .of(inet, "inet", "inet", -1, 'I', 1041, 'i'),
    .of(bpchar, "bpchar", "character", -1, 'S', 1014, 'i'),
    .of(varchar, "varchar", "character varying", -1, 'S', 1015, 'i'),
    .of(date, "date", "date", 4, 'D', 1182, 'i'),
    .of(time, "time", "time without time zone", 8, 'D', 1183, 'd'),
    .of(timestamp, "timestamp", "timestamp without time zone", 8, 'D', 1115, 'd'),
    .of(timestamptz, "timestamptz", "timestamp with time zone", 8, 'D', 1185, 'd'),
    .of(interval, "interval", "interval", 16, 'T', 1187, 'd'),
    .of(bit, "bit", "bit", -1, 'V', 1561, 'i'),
    .of(varbit, "varbit", "bit varying", -1, 'V', 1563, 'i'),
    .of(numeric, "numeric", "numeric", -1, 'N', 1231, 'i'),
    .of(refcursor, "refcursor", "refcursor", -1, 'U', 2201, 'i'),
    .of(2202, "regprocedure", "regprocedure", 4, 'N', 2207, 'i'),
    .of(2205, "regclass", "regclass", 4, 'N', 2210, 'i'),
    .of(2206, "regtype", "regtype", 4, 'N', 2211, 'i'),
    .of(record, "record", "record", -1, 'P', 2287, 'd'),
    .of(2276, "any", "\"any\"", 4, 'P', 0, 'i'),
    .of(2277, "anyarray", "anyarray", -1, 'P', 0, 'd'),
    .of(void_type, "void", "void", 4, 'P', 0, 'i'),
    .of(trigger, "trigger", "trigger", 4, 'P', 0, 'i'),
    .of(2283, "anyelement", "anyelement", 4, 'P', 0, 'i'),
    .of(2776, "anynonarray", "anynonarray", 4, 'P', 0, 'i'),
    .of(uuid, "uuid", "uuid", 16, 'U', 2951, 'c'),
    .of(3500, "anyenum", "anyenum", 4, 'P', 0, 'i'),
    .of(3614, "tsvector", "tsvector", -1, 'U', 3643, 'i'),
    .of(3615, "tsquery", "tsquery", -1, 'U', 3645, 'i'),
    .of(jsonb, "jsonb", "jsonb", -1, 'U', 3807, 'i'),
    .of(3831, "anyrange", "anyrange", -1, 'P', 0, 'd'),
    .ofRange(.int4),
    .ofRange(.num),
    .ofRange(.ts),
    .ofRange(.tstz),
    .ofRange(.date),
    .ofRange(.int8),
    .of(4072, "jsonpath", "jsonpath", -1, 'U', 4073, 'i'),
    .of(4089, "regnamespace", "regnamespace", 4, 'N', 4090, 'i'),
    .of(4096, "regrole", "regrole", 4, 'N', 4097, 'i'),
    .ofMultirange(.int4),
    .ofMultirange(.num),
    .ofMultirange(.ts),
    .ofMultirange(.tstz),
    .ofMultirange(.date),
    .ofMultirange(.int8),
    .of(4537, "anymultirange", "anymultirange", -1, 'P', 0, 'd'),
    .of(4538, "anycompatiblemultirange", "anycompatiblemultirange", -1, 'P', 0, 'd'),
    .of(5077, "anycompatible", "anycompatible", 4, 'P', 0, 'i'),
    .of(5078, "anycompatiblearray", "anycompatiblearray", -1, 'P', 0, 'd'),
    .of(5079, "anycompatiblenonarray", "anycompatiblenonarray", 4, 'P', 0, 'i'),
    .of(5080, "anycompatiblerange", "anycompatiblerange", -1, 'P', 0, 'd'),
};

/// What a number stands for: a type of the list, or an array of values of one.
pub const Found = struct { type: *const Type, is_array: bool };

pub fn find(number: u32) ?Found {
    if (number == 0) return null;
    return for (&types) |*each| {
        if (each.number == number) break .{ .type = each, .is_array = false };
        if (each.array == number) break .{ .type = each, .is_array = true };
    } else null;
}

/// By one of its names, in small letters.
pub fn findNamed(wanted: []const u8) ?*const Type {
    return for (&types) |*each| {
        if (std.mem.eql(u8, each.name, wanted)) break each;
    } else null;
}

fn arrayOf(element: u32) u32 {
    return for (types) |each| {
        if (each.number == element) break each.array;
    } else 0;
}

/// The number of a type, or null for an enum, for an array of them, and for no type.
pub fn numberOf(target: Target) ?u32 {
    const modifier = target.modifier;
    return switch (target.column_type) {
        .@"enum", .citext => null,
        .extended => {
            const kind = target.extendedKind() orelse return null;
            return if (kind.isOfSystem()) kind.numbers().type else null;
        },
        .untyped => if (polymorphic.Kind.of(target)) |kind| kind.number() else null,
        .integer => if (target.objectType()) |object| switch (object) {
            .oid => oid,
            .regclass => 2205,
            .regnamespace => 4089,
            .regproc => 24,
            .regprocedure => 2202,
            .regrole => 4096,
            .regtype => 2206,
            .tid => tid,
            .xid => xid,
            .cid => cid,
        } else switch (modifier.precision) {
            2 => int2,
            4 => int4,
            else => int8,
        },
        .real => if (modifier.precision == TypeModifier.real) float4 else float8,
        .text => switch (modifier.precision) {
            TypeModifier.varchar => varchar,
            TypeModifier.character => bpchar,
            TypeModifier.name => name,
            TypeModifier.code => code,
            TypeModifier.place => tid,
            TypeModifier.cursor => refcursor,
            else => text,
        },
        .blob => bytea,
        .boolean => boolean,
        .date => date,
        .time => time,
        .timestamp => timestamp,
        .timestamptz => timestamptz,
        .interval => interval,
        .numeric => numeric,
        .uuid => uuid,
        .inet => inet,
        .cidr => cidr,
        .range => if (target.rangeKind()) |kind| kind.numbers().range else null,
        .multirange => if (target.rangeKind()) |kind| kind.numbers().multirange else null,
        .json => json,
        .jsonb => jsonb,
        .jsonpath => 4072,
        .tsvector => 3614,
        .tsquery => 3615,
        .record => record,
        .array => {
            const element = numberOf(target.element()) orelse return null;
            if (!target.isVector()) return arrayOf(element);
            return if (element == int2) int2vector else oidvector;
        },
    };
}

/// The letter of `pg_type.typcategory`. Values of two categories have no type in common.
pub fn categoryOf(target: Target) u8 {
    return switch (target.column_type) {
        .@"enum" => 'E',
        .citext => 'S',
        .array => if (target.isVector()) 'V' else 'A',
        .record => if (target.modifier.composite == null) 'P' else 'C',
        else => {
            const number = numberOf(target) orelse return 'U';
            return if (find(number)) |found| found.type.category else 'U';
        },
    };
}

/// The number for the limits of a type, as in `pg_attribute.atttypmod`. -1 for none.
pub fn limitsOf(target: Target) i32 {
    const modifier = target.modifier;
    const kind = if (target.column_type == .array) modifier.element else target.column_type;
    const has_precision = modifier.precision > 0;
    return switch (kind) {
        .text => if (modifier.length > 0) @intCast(header + modifier.length) else -1,
        .numeric => if (has_precision)
            header + (@as(i32, modifier.precision) << 16 | (@as(i32, modifier.scale) & 0x7ff))
        else
            -1,
        .time, .timestamp, .timestamptz => if (has_precision) modifier.scale else -1,
        // The upper half says which units it can have.
        .interval => if (has_precision) limits: {
            const units: i32 = if (modifier.length > 0) @intCast(modifier.length) else 0x7fff;
            const digits: i32 = if (modifier.hasDigits()) modifier.scale else 0xffff;
            break :limits units << 16 | digits;
        } else -1,
        .extended => if (modifier.length > 0) @intCast(modifier.length) else -1,
        else => -1,
    };
}

/// PostgreSQL counts the bytes of the length of a value.
const header = 4;

/// Writes a type as `format_type` does. `limits` is null if nobody asks for them, and then a CHAR
/// is a `character`, which without limits is a `bpchar`, and a BIT is not a `"bit"`.
pub fn write(out: *std.Io.Writer, number: u32, limits: ?i32) std.Io.Writer.Error!bool {
    const found = find(number) orelse return false;
    const limit = limits orelse -1;
    try writeName(out, found.type, limits);
    if (limit >= 0) switch (found.type.number) {
        bpchar, varchar => if (limit > header) try out.print("({d})", .{limit - header}),
        numeric => if (limit >= header) {
            const both = limit - header;
            const scale: i11 = @bitCast(@as(u11, @truncate(@as(u32, @bitCast(both)))));
            try out.print("({d},{d})", .{ both >> 16 & 0xffff, scale });
        },
        interval => {
            if (limit >> 16 != Range.all) {
                try Range.write(@bitCast(@as(u16, @intCast(limit >> 16))), out);
            }
            if (limit & 0xffff != 0xffff) try out.print("({d})", .{limit & 0xffff});
        },
        bit, varbit => try out.print("({d})", .{limit}),
        time, timestamp, timestamptz => {}, // `writeName` has it before the zone.
        else => {},
    };
    if (found.is_array) try out.writeAll("[]");
    return true;
}

fn writeName(out: *std.Io.Writer, found: *const Type, limits: ?i32) std.Io.Writer.Error!void {
    const limit = limits orelse -1;
    switch (found.number) {
        bpchar => if (limits != null and limit < 0) return out.writeAll(found.name),
        bit => if (limits != null and limit < 0) return out.writeAll("\"bit\""),
        time, timestamp, timestamptz => if (limit >= 0) {
            const first, const rest = std.mem.cutScalar(u8, found.long_name, ' ').?;
            return out.print("{s}({d}) {s}", .{ first, limit, rest });
        },
        else => {},
    }
    try out.writeAll(found.long_name);
}
