//! Values in the text and binary formats, checked against the send functions of PostgreSQL 16.

const std = @import("std");
const allocator = std.testing.allocator;
const silica = @import("silica");
const Target = silica.cast.Target;
const ColumnType = @FieldType(Target, "column_type");
const value = @import("value.zig");
const oid = value.oid;

/// A type, the type of its elements if it is an array, the text of a value, and its binary form as
/// hexadecimal digits.
const Case = struct { ColumnType, ColumnType, []const u8, []const u8 };

const cases = [_]Case{
    .{ .integer, .untyped, "0", "0000000000000000" },
    .{ .integer, .untyped, "-1", "ffffffffffffffff" },
    .{ .integer, .untyped, "9223372036854775807", "7fffffffffffffff" },
    .{ .integer, .untyped, "-9223372036854775808", "8000000000000000" },
    .{ .real, .untyped, "0", "0000000000000000" },
    .{ .real, .untyped, "-0", "8000000000000000" },
    .{ .real, .untyped, "0.1", "3fb999999999999a" },
    .{ .real, .untyped, "NaN", "7ff8000000000000" },
    .{ .real, .untyped, "Infinity", "7ff0000000000000" },
    .{ .real, .untyped, "-Infinity", "fff0000000000000" },
    .{ .boolean, .untyped, "t", "01" },
    .{ .jsonpath, .untyped, "$.\"a\"?(@ > 1)", "01242e2261223f2840203e203129" },
    .{ .boolean, .untyped, "f", "00" },
    .{ .text, .untyped, "", "" },
    .{ .text, .untyped, "a", "61" },
    .{ .text, .untyped, "한 \"x\"", "ed959c20227822" },
    .{ .text, .untyped, "NULL", "4e554c4c" },
    .{ .blob, .untyped, "\\x", "" },
    .{ .blob, .untyped, "\\x00ff5c", "00ff5c" },
    .{ .date, .untyped, "2000-01-01", "00000000" },
    .{ .date, .untyped, "1970-01-01", "ffffd533" },
    .{ .date, .untyped, "2024-02-29", "00002279" },
    .{ .date, .untyped, "0001-01-01", "fff4dbf9" },
    .{ .date, .untyped, "9999-12-31", "002c95d3" },
    .{ .date, .untyped, "infinity", "7fffffff" },
    .{ .date, .untyped, "-infinity", "80000000" },
    .{ .time, .untyped, "00:00:00", "0000000000000000" },
    .{ .time, .untyped, "13:14:15.123456", "0000000b18777a00" },
    .{ .time, .untyped, "23:59:59.999999", "000000141dd75fff" },
    .{ .timestamp, .untyped, "2000-01-01 00:00:00", "0000000000000000" },
    .{ .timestamp, .untyped, "1969-12-31 23:59:59.999999", "fffca2fec4c81fff" },
    .{ .timestamp, .untyped, "2024-02-29 13:14:15.5", "0002b583ce0998e0" },
    .{ .timestamp, .untyped, "infinity", "7fffffffffffffff" },
    .{ .timestamp, .untyped, "-infinity", "8000000000000000" },
    .{ .timestamptz, .untyped, "2000-01-01 00:00:00+00", "0000000000000000" },
    .{ .timestamptz, .untyped, "2024-02-29 13:14:15.5+00", "0002b583ce0998e0" },
    .{ .timestamptz, .untyped, "infinity", "7fffffffffffffff" },
    .{ .interval, .untyped, "00:00:00", "00000000000000000000000000000000" },
    .{ .interval, .untyped, "1 mon 2 days 03:04:05.6", "00000002925e7b000000000200000001" },
    .{
        .interval,
        .untyped,
        "-1 years -2 mons +3 days -00:00:01",
        "fffffffffff0bdc000000003fffffff2",
    },
    .{ .numeric, .untyped, "0", "0000000000000000" },
    .{ .numeric, .untyped, "0.00", "0000000000000002" },
    .{ .numeric, .untyped, "1", "00010000000000000001" },
    .{ .numeric, .untyped, "-1", "00010000400000000001" },
    .{ .numeric, .untyped, "10000", "00010001000000000001" },
    .{ .numeric, .untyped, "1000000000000", "00010003000000000001" },
    .{ .numeric, .untyped, "0.0001", "0001ffff000000040001" },
    .{ .numeric, .untyped, "0.00001", "0001fffe0000000503e8" },
    .{ .numeric, .untyped, "-12345.678", "0003000140000003000109291a7c" },
    .{ .numeric, .untyped, "99999999.99990", "0003000100000005270f270f270f" },
    .{
        .numeric,
        .untyped,
        "170141183460469231731687303715884105727",
        "000a00090000000000aa0583209a01d5090d0c601c871bf620da165f",
    },
    .{ .numeric, .untyped, "-0.00000000000000000000000000000000000001", "0001fff6400000260064" },
    .{ .numeric, .untyped, "1.00000", "00010000000000050001" },
    .{ .numeric, .untyped, "NaN", "00000000c0000000" },
    .{ .numeric, .untyped, "Infinity", "00000000d0000020" },
    .{ .numeric, .untyped, "-Infinity", "00000000f0000020" },
    .{
        .numeric,
        .untyped,
        "100000000000000000000000000000000000000000000000000",
        "0001000c000000000064",
    },
    .{
        .numeric,
        .untyped,
        "-0.00000000000000000000000000000000000000000000000001",
        "0001fff3400000320064",
    },
    .{
        .numeric,
        .untyped,
        "12345678901234567890123456789012345678901234567890.98765",
        "000f000c00000005000c0d801ed204d2162e23340d801ed204d2162e23340d801ed226941388",
    },
    .{ .numeric, .untyped, "123456789.000000000100", "000600020000000c000109291a85000000000064" },
    .{
        .uuid,
        .untyped,
        "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        "a0eebc999c0b4ef8bb6d6bb9bd380a11",
    },
    .{ .json, .untyped, "{\"a\": [1, null]}", "7b2261223a205b312c206e756c6c5d7d" },
    .{ .jsonb, .untyped, "{\"a\": 1}", "017b2261223a20317d" },
    .{ .array, .integer, "{}", "000000000000000000000014" },
    .{
        .array,
        .integer,
        "{1,NULL,-3}",
        "0000000100000001000000140000000300000001000000080000000000000001ffffffff00000008" ++
            "fffffffffffffffd",
    },
    .{
        .array,
        .text,
        "{a,\"b,\\\"c\",NULL,\"\",\"NULL\"}",
        "0000000100000001000000190000000500000001000000016100000004622c2263ffffffff000000" ++
            "00000000044e554c4c",
    },
    .{
        .array,
        .integer,
        "{{1,2,3},{4,NULL,6}}",
        "00000002000000010000001400000002000000010000000300000001000000080000000000000001" ++
            "000000080000000000000002000000080000000000000003000000080000000000000004ffffffff" ++
            "000000080000000000000006",
    },
    .{
        .array,
        .text,
        "{{a},{\"b c\"}}",
        "00000002000000000000001900000002000000010000000100000001000000016100000003622063",
    },
    .{
        .array,
        .boolean,
        "{t,f,NULL}",
        "000000010000000100000010000000030000000100000001010000000100ffffffff",
    },
    .{
        .array,
        .numeric,
        "{1.50,-2}",
        "0000000100000000000006a400000002000000010000000c0002000000000002000113880000000a" ++
            "00010000400000000002",
    },
    .{
        .array,
        .timestamp,
        "{\"2024-01-01 00:00:00\"}",
        "00000001000000000000045a0000000100000001000000080002b0d5d4e94000",
    },
    .{
        .array,
        .timestamptz,
        "{\"2024-01-01 00:00:00+00\"}",
        "0000000100000000000004a00000000100000001000000080002b0d5d4e94000",
    },
};

test "a value has the binary form that it has in PostgreSQL" {
    for (cases) |case| {
        errdefer std.log.err("{t} {s}", .{ case[0], case[2] });
        var arena_state: std.heap.ArenaAllocator = .init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const target: Target = .{ .column_type = case[0], .modifier = .{ .element = case[1] } };
        const bytes = try arena.alloc(u8, case[3].len / 2);
        _ = try std.fmt.hexToBytes(bytes, case[3]);

        const from_text = try value.decode(arena, case[2], value.oidOf(target), .text);
        const from_binary = try value.decode(arena, bytes, value.oidOf(target), .binary);
        for ([_]silica.executor.Value{ from_text, from_binary }) |read| {
            const binary = (try value.encode(arena, read, target, .binary)).?;
            try std.testing.expectEqualSlices(u8, bytes, binary);
            const text = (try value.encode(arena, read, target, .text)).?;
            try std.testing.expectEqualStrings(case[2], text);
        }
    }
}

fn expectText(expected: []const u8, bytes: []const u8, type_oid: i32, format: value.Format) !void {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const read = try value.decode(arena, bytes, type_oid, format);
    try std.testing.expectEqualStrings(expected, try value.textOf(arena, read));
}

test "the number of a type leads back to it" {
    for (std.enums.values(ColumnType)) |column_type| switch (column_type) {
        // For a client, they are texts or have no number of their own.
        .untyped, .@"enum", .citext, .record => {},
        .range, .multirange => for (std.enums.values(silica.range.Kind)) |kind| {
            const target = if (column_type == .range) kind.range() else kind.multirange();
            try std.testing.expectEqual(target, value.typeOf(value.oidOf(target)));
            try std.testing.expectEqual(kind, value.typeOf(value.oidOf(.{
                .column_type = .array,
                .modifier = .{ .element = column_type, .precision = target.modifier.precision },
            })).rangeKind());
        },
        .array => {
            const back = value.typeOf(value.oidOf(.{
                .column_type = .array,
                .modifier = .{ .element = .jsonpath },
            }));
            try std.testing.expectEqual(column_type, back.column_type);
            try std.testing.expectEqual(ColumnType.jsonpath, back.modifier.element);
        },
        .extended => for (std.enums.values(silica.extended.Kind)) |kind| {
            const target = kind.target(0);
            const back = value.typeOf(value.oidOf(target));
            try std.testing.expectEqual(kind, back.extendedKind());
            const own = target.modifier.precision;
            const list = value.typeOf(value.oidOf(.{
                .column_type = .array,
                .modifier = .{ .element = .extended, .precision = own },
            }));
            try std.testing.expectEqual(ColumnType.extended, list.modifier.element);
            try std.testing.expectEqual(own, list.modifier.precision);
        },
        else => {
            const back = value.typeOf(value.oidOf(.{ .column_type = column_type }));
            try std.testing.expectEqual(column_type, back.column_type);
        },
    };
}

test "a client can send types that silica does not have" {
    try expectText("-2", "\xff\xfe", oid.int2, .binary);
    try expectText("65536", "\x00\x01\x00\x00", oid.int4, .binary);
    try expectText("4294967295", "\xff\xff\xff\xff", oid.object_id, .binary);
    try expectText("1.5", "\x3f\xc0\x00\x00", oid.float4, .binary);
    try expectText("abc", "abc", oid.varchar, .binary);
    try expectText("abc", "abc", 0, .text);
    try expectText("abc", "abc", circle, .text); // It is only a text here.
}

/// A type that silica does not have.
const circle = 718;

test "a client can send addresses and networks" {
    try expectText("127.0.0.1", "\x02\x20\x00\x04\x7f\x00\x00\x01", oid.inet, .binary);
    try expectText("127.0.0.1/8", "\x02\x08\x00\x04\x7f\x00\x00\x01", oid.inet, .binary);
    try expectText("127.0.0.0/8", "\x02\x08\x01\x04\x7f\x00\x00\x00", oid.cidr, .binary);
    try expectText("::1", "::1", oid.inet, .text);
    try expectText("10.0.0.0/8", "10", oid.cidr, .text);
}

test "a client can send times of all time zones" {
    const zone = oid.timestamptz;
    try expectText("2024-01-01 03:00:00+00", "2024-01-01 12:00:00+09", zone, .text);
    try expectText("2024-01-01 17:30:00.5+00", "2024-01-01 12:00:00.5-05:30", zone, .text);
    try expectText("2023-12-31 23:59:50+00", "2024-01-01 00:00:00+00:00:10", zone, .text);
    try expectText("2024-01-01 12:00:00+00", "2024-01-01 12:00:00Z", zone, .text);
    try expectText("2024-01-01 12:00:00+00", "2024-01-01 12:00:00", zone, .text);
    try expectText("2024-01-01 00:00:00+00", "2024-01-01", zone, .text);
}

test "a NUMERIC has no more digits than its scale says" {
    // 0.1234, and 10000 ^ 32767, which has the most digits.
    try expectText("0.12", "\x00\x01\xff\xff\x00\x00\x00\x02\x04\xd2", oid.numeric, .binary);
    try expectText("0.123400", "\x00\x01\xff\xff\x00\x00\x00\x06\x04\xd2", oid.numeric, .binary);
    try expectText("0", "\x00\x01\xff\xff\x00\x00\x00\x00\x04\xd2", oid.numeric, .binary);
    var large: [1 + 4 * 32767]u8 = @splat('0');
    large[0] = '1';
    const bytes = "\x00\x01\x7f\xff\x00\x00\x00\x00\x00\x01";
    try expectText(&large, bytes, oid.numeric, .binary);
}

test "bytes that are no value of their type are an error" {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Refused = struct { anyerror, []const u8, i32, value.Format };
    for ([_]Refused{
        .{ error.InvalidBinaryValue, "\x00\x01", oid.int4, .binary },
        .{ error.InvalidBinaryValue, "", oid.boolean, .binary },
        .{ error.InvalidBinaryValue, "\x02{}", oid.jsonb, .binary },
        .{ error.InvalidBinaryValue, "\x00\x01\x00\x00\x00\x00\x00\x00", oid.numeric, .binary },
        .{ error.InvalidBinaryValue, "\x00\x00\x00\x00\xe0\x00\x00\x00", oid.numeric, .binary },
        .{ error.InvalidBinaryValue, "\x00\x00\x00\x00\x00\x00\x40\x00", oid.numeric, .binary },
        // A group of 10000.
        .{ error.InvalidBinaryValue, "\x00\x01\x00\x00\x00\x00\x00\x00" ++
            "\x27\x10", oid.numeric, .binary },
        .{ error.ValueOutOfRange, "\x7f\xff\xff\xfe", oid.date, .binary }, // A year after 5874897.
        .{ error.InvalidEncoding, "a\x00b", oid.text, .binary },
        .{ error.InvalidEncoding, "\xff", oid.text, .text },
        .{ error.InvalidBinaryValue, "\x02\x20\x00\x04\x7f\x00\x00", oid.inet, .binary },
        .{ error.InvalidBinaryValue, "\x02\x21\x00\x04\x7f\x00\x00\x01", oid.inet, .binary },
        .{ error.InvalidBinaryValue, "\x04\x20\x00\x04\x7f\x00\x00\x01", oid.inet, .binary },
        .{ error.InvalidBinaryValue, "\x02\x08\x01\x04\x7f\x00\x00\x01", oid.cidr, .binary },
        .{ error.UnsupportedBinaryType, "\x08\x00\x2b\x01\x02\x03", circle, .binary },
        .{ error.InvalidValue, "\x08\x00\x2b\x01\x02", 829, .binary },
        .{ error.InvalidValue, "x", oid.int8, .text },
        .{ error.InvalidValue, "2024-01-01 12:00:00+", oid.timestamptz, .text },
        .{ error.InvalidBinaryValue, "\x00\x00\x00\x01", 1016, .binary },
        // Seven dimensions, and two whose lengths are more than there are bytes.
        .{ error.InvalidBinaryValue, "\x00\x00\x00\x07" ++ "\x00\x00\x00\x00" ++
            "\x00\x00\x00\x14", 1016, .binary },
        .{ error.InvalidBinaryValue, "\x00\x00\x00\x02" ++ "\x00\x00\x00\x00" ++
            "\x00\x00\x00\x14" ++ "\x7f\xff\xff\xff\x00\x00\x00\x01" ++
            "\x7f\xff\xff\xff\x00\x00\x00\x01", 1016, .binary },
    }) |refused| {
        errdefer std.log.err("{x} of the type {d}", .{ refused[1], refused[2] });
        const read = value.decode(arena, refused[1], refused[2], refused[3]);
        try std.testing.expectError(refused[0], read);
    }
}

test "a value is not sent as another one" {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const integer: Target = .{ .column_type = .integer };
    const half: silica.executor.Value = .{ .real = 1.5 };
    try std.testing.expectError(error.TypeError, value.encode(arena, half, integer, .text));
    const two = (try value.encode(arena, .{ .real = 2 }, integer, .text)).?;
    try std.testing.expectEqualStrings("2", two);
    const untyped: Target = .{ .column_type = .untyped };
    const text = (try value.encode(arena, half, untyped, .binary)).?;
    try std.testing.expectEqualStrings("1.5", text);
}
