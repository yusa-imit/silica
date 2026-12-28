//! Statistics — table and column statistics for the query optimizer.
//!
//! Statistics are stored in the catalog with a `stats:` key prefix.
//! Key format: `stats:<table_name>:<column_name>` for column stats
//!             `stats:<table_name>` for table stats
//!
//! Serialization format for table statistics:
//!   [row_count: u64][last_analyze_time: i64]
//!
//! Serialization format for column statistics:
//!   [distinct_count: u64][null_fraction: f64][avg_width: f64]
//!   [correlation: f64][mcv_count: u16]
//!   for each MCV:
//!     [value_len: u16][value_bytes...][frequency: f64]
//!   [histogram_bucket_count: u16]
//!   for each bucket:
//!     [lower_len: u16][lower_bytes...][upper_len: u16][upper_bytes...][count: u64]

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

// ── Statistics Structures ──────────────────────

/// Table-level statistics.
pub const TableStats = struct {
    /// Total number of rows in the table.
    row_count: u64,
    /// Unix timestamp (microseconds) of last ANALYZE.
    last_analyze_time: i64,

    pub fn init(io: Io, row_count: u64) TableStats {
        const now = Io.Clock.real.now(io).toMicroseconds();
        return .{
            .row_count = row_count,
            .last_analyze_time = now,
        };
    }
};

/// Most Common Value — a value and its frequency in the column.
pub const MostCommonValue = struct {
    /// Serialized value bytes (tag + data).
    value: []const u8,
    /// Fraction of rows with this value (0.0 to 1.0).
    frequency: f64,

    pub fn deinit(self: MostCommonValue, allocator: Allocator) void {
        allocator.free(self.value);
    }
};

/// How many bytes of a value the histogram keeps. The order of what is left stays the same.
pub const bound_length_max = 1024;

/// Histogram bucket for equi-depth histograms.
pub const HistogramBucket = struct {
    /// Lower bound value (inclusive).
    lower: []const u8,
    /// Upper bound value (inclusive).
    upper: []const u8,
    /// Number of rows in this bucket.
    count: u64,

    pub fn deinit(self: HistogramBucket, allocator: Allocator) void {
        allocator.free(self.lower);
        allocator.free(self.upper);
    }
};

/// Column-level statistics.
pub const ColumnStats = struct {
    /// Number of distinct values in this column.
    distinct_count: u64,
    /// Fraction of rows with NULL values (0.0 to 1.0).
    null_fraction: f64,
    /// Average storage width in bytes.
    avg_width: f64,
    /// Correlation coefficient with physical row order (-1.0 to 1.0).
    /// Values close to 1.0 or -1.0 indicate good correlation with index scans.
    correlation: f64,
    /// Most common values and their frequencies.
    most_common_values: []const MostCommonValue,
    /// Equi-depth histogram buckets.
    histogram_buckets: []const HistogramBucket,

    pub fn deinit(self: ColumnStats, allocator: Allocator) void {
        for (self.most_common_values) |mcv| mcv.deinit(allocator);
        allocator.free(self.most_common_values);
        for (self.histogram_buckets) |bucket| bucket.deinit(allocator);
        allocator.free(self.histogram_buckets);
    }
};

// ── Serialization ─────────────────────────

/// Serialize table statistics to bytes for catalog storage.
pub fn serializeTableStats(allocator: Allocator, stats: TableStats) error{OutOfMemory}![]u8 {
    var buf: Io.Writer.Allocating = .init(allocator);
    errdefer buf.deinit();
    // An Allocating writer can only fail for lack of memory.
    writeTableStats(&buf.writer, stats) catch return error.OutOfMemory;
    return buf.toOwnedSlice();
}

fn writeTableStats(writer: *Io.Writer, stats: TableStats) Io.Writer.Error!void {
    try writer.writeInt(u64, stats.row_count, .little);
    try writer.writeInt(i64, stats.last_analyze_time, .little);
}

/// Deserialize table statistics from catalog bytes.
pub fn deserializeTableStats(data: []const u8) !TableStats {
    if (data.len < 16) return error.InvalidData;

    var pos: usize = 0;
    const row_count = std.mem.readInt(u64, data[pos..][0..8], .little);
    pos += 8;
    const last_analyze_time = std.mem.readInt(i64, data[pos..][0..8], .little);

    return TableStats{
        .row_count = row_count,
        .last_analyze_time = last_analyze_time,
    };
}

/// Serialize column statistics to bytes for catalog storage.
pub fn serializeColumnStats(allocator: Allocator, stats: ColumnStats) error{OutOfMemory}![]u8 {
    var buf: Io.Writer.Allocating = .init(allocator);
    errdefer buf.deinit();
    // An Allocating writer can only fail for lack of memory.
    writeColumnStats(&buf.writer, stats) catch return error.OutOfMemory;
    return buf.toOwnedSlice();
}

fn writeColumnStats(writer: *Io.Writer, stats: ColumnStats) Io.Writer.Error!void {
    // Basic stats
    try writer.writeInt(u64, stats.distinct_count, .little);
    try writer.writeAll(std.mem.asBytes(&stats.null_fraction));
    try writer.writeAll(std.mem.asBytes(&stats.avg_width));
    try writer.writeAll(std.mem.asBytes(&stats.correlation));

    // Most common values
    try writer.writeInt(u16, @intCast(stats.most_common_values.len), .little);
    for (stats.most_common_values) |mcv| {
        try writer.writeInt(u16, @intCast(mcv.value.len), .little);
        try writer.writeAll(mcv.value);
        try writer.writeAll(std.mem.asBytes(&mcv.frequency));
    }

    // Histogram buckets
    try writer.writeInt(u16, @intCast(stats.histogram_buckets.len), .little);
    for (stats.histogram_buckets) |bucket| {
        try writer.writeInt(u16, @intCast(bucket.lower.len), .little);
        try writer.writeAll(bucket.lower);
        try writer.writeInt(u16, @intCast(bucket.upper.len), .little);
        try writer.writeAll(bucket.upper);
        try writer.writeInt(u64, bucket.count, .little);
    }
}

/// Deserialize column statistics from catalog bytes.
pub fn deserializeColumnStats(allocator: Allocator, data: []const u8) !ColumnStats {
    var pos: usize = 0;

    // Minimum size: four 8-byte fields + two 2-byte counts (mcv, bucket) = 36 bytes
    if (data.len < 36) return error.InvalidData;

    const distinct_count = std.mem.readInt(u64, data[pos..][0..8], .little);
    pos += 8;

    // Read f64 values using bytesAsValue to handle potential misalignment
    const null_fraction = std.mem.bytesAsValue(f64, data[pos..][0..8]).*;
    pos += 8;
    const avg_width = std.mem.bytesAsValue(f64, data[pos..][0..8]).*;
    pos += 8;
    const correlation = std.mem.bytesAsValue(f64, data[pos..][0..8]).*;
    pos += 8;

    // Most common values
    if (pos + 2 > data.len) return error.InvalidData;
    const mcv_count = std.mem.readInt(u16, data[pos..][0..2], .little);
    pos += 2;

    var mcvs = std.ArrayListUnmanaged(MostCommonValue).empty;
    errdefer {
        for (mcvs.items) |mcv| mcv.deinit(allocator);
        mcvs.deinit(allocator);
    }

    for (0..mcv_count) |_| {
        const mcv = try readMostCommonValue(allocator, data, &pos);
        errdefer mcv.deinit(allocator);

        try mcvs.append(allocator, mcv);
    }

    // Histogram buckets
    if (pos + 2 > data.len) return error.InvalidData;
    const bucket_count = std.mem.readInt(u16, data[pos..][0..2], .little);
    pos += 2;

    var buckets = std.ArrayListUnmanaged(HistogramBucket).empty;
    errdefer {
        for (buckets.items) |bucket| bucket.deinit(allocator);
        buckets.deinit(allocator);
    }

    for (0..bucket_count) |_| {
        const bucket = try readHistogramBucket(allocator, data, &pos);
        errdefer bucket.deinit(allocator);

        try buckets.append(allocator, bucket);
    }

    return ColumnStats{
        .distinct_count = distinct_count,
        .null_fraction = null_fraction,
        .avg_width = avg_width,
        .correlation = correlation,
        .most_common_values = try mcvs.toOwnedSlice(allocator),
        .histogram_buckets = try buckets.toOwnedSlice(allocator),
    };
}

/// Read a u16-length-prefixed byte string at `pos.*` and return an owned copy.
/// Advances `pos` past the string on success; leaves it unspecified on error.
fn readBytesDup(allocator: Allocator, data: []const u8, pos: *usize) ![]u8 {
    assert(pos.* <= data.len);
    if (pos.* + 2 > data.len) return error.InvalidData;
    const len = std.mem.readInt(u16, data[pos.*..][0..2], .little);
    pos.* += 2;

    if (pos.* + len > data.len) return error.InvalidData;
    const bytes = try allocator.dupe(u8, data[pos.*..][0..len]);
    pos.* += len;
    assert(pos.* <= data.len);
    return bytes;
}

/// Read one serialized most-common-value entry (length-prefixed value + f64 frequency).
fn readMostCommonValue(allocator: Allocator, data: []const u8, pos: *usize) !MostCommonValue {
    const value = try readBytesDup(allocator, data, pos);
    errdefer allocator.free(value);

    if (pos.* + 8 > data.len) return error.InvalidData;
    const frequency = std.mem.bytesAsValue(f64, data[pos.*..][0..8]).*;
    pos.* += 8;
    return .{ .value = value, .frequency = frequency };
}

/// Read one serialized histogram bucket (lower, upper, u64 count).
fn readHistogramBucket(allocator: Allocator, data: []const u8, pos: *usize) !HistogramBucket {
    const lower = try readBytesDup(allocator, data, pos);
    errdefer allocator.free(lower);

    const upper = try readBytesDup(allocator, data, pos);
    errdefer allocator.free(upper);

    if (pos.* + 8 > data.len) return error.InvalidData;
    const count = std.mem.readInt(u64, data[pos.*..][0..8], .little);
    pos.* += 8;
    return .{ .lower = lower, .upper = upper, .count = count };
}

// ── Tests ────────────────────────────

const testing = std.testing;

test "TableStats init and serialize/deserialize" {
    const alloc = testing.allocator;

    const stats = TableStats.init(std.testing.io, 1000);
    try testing.expect(stats.row_count == 1000);
    try testing.expect(stats.last_analyze_time > 0);

    const data = try serializeTableStats(alloc, stats);
    defer alloc.free(data);

    const deserialized = try deserializeTableStats(data);
    try testing.expectEqual(stats.row_count, deserialized.row_count);
    try testing.expectEqual(stats.last_analyze_time, deserialized.last_analyze_time);
}

test "ColumnStats serialize/deserialize with empty MCVs and histograms" {
    const alloc = testing.allocator;

    const stats = ColumnStats{
        .distinct_count = 500,
        .null_fraction = 0.1,
        .avg_width = 12.5,
        .correlation = 0.85,
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(stats.distinct_count, deserialized.distinct_count);
    try testing.expectEqual(stats.null_fraction, deserialized.null_fraction);
    try testing.expectEqual(stats.avg_width, deserialized.avg_width);
    try testing.expectEqual(stats.correlation, deserialized.correlation);
    try testing.expectEqual(@as(usize, 0), deserialized.most_common_values.len);
    try testing.expectEqual(@as(usize, 0), deserialized.histogram_buckets.len);
}

test "ColumnStats serialize/deserialize with MCVs" {
    const alloc = testing.allocator;

    const value1 = try alloc.dupe(u8, &[_]u8{ 0x01, 0x2A, 0x00, 0x00, 0x00 }); // integer 42
    defer alloc.free(value1);
    const value2 = try alloc.dupe(u8, &[_]u8{ 0x01, 0x64, 0x00, 0x00, 0x00 }); // integer 100
    defer alloc.free(value2);

    const mcvs = [_]MostCommonValue{
        .{ .value = value1, .frequency = 0.15 },
        .{ .value = value2, .frequency = 0.10 },
    };

    const stats = ColumnStats{
        .distinct_count = 200,
        .null_fraction = 0.05,
        .avg_width = 8.0,
        .correlation = -0.3,
        .most_common_values = &mcvs,
        .histogram_buckets = &.{},
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(stats.distinct_count, deserialized.distinct_count);
    try testing.expectEqual(@as(usize, 2), deserialized.most_common_values.len);
    try testing.expectEqualSlices(u8, value1, deserialized.most_common_values[0].value);
    try testing.expectEqual(@as(f64, 0.15), deserialized.most_common_values[0].frequency);
}

test "ColumnStats serialize/deserialize with histogram" {
    const alloc = testing.allocator;

    const lower1 = try alloc.dupe(u8, &[_]u8{ 0x01, 0x00, 0x00, 0x00, 0x00 }); // integer 0
    defer alloc.free(lower1);
    const upper1 = try alloc.dupe(u8, &[_]u8{ 0x01, 0x63, 0x00, 0x00, 0x00 }); // integer 99
    defer alloc.free(upper1);

    const buckets = [_]HistogramBucket{
        .{ .lower = lower1, .upper = upper1, .count = 100 },
    };

    const stats = ColumnStats{
        .distinct_count = 100,
        .null_fraction = 0.0,
        .avg_width = 4.0,
        .correlation = 1.0,
        .most_common_values = &.{},
        .histogram_buckets = &buckets,
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(@as(usize, 1), deserialized.histogram_buckets.len);
    try testing.expectEqualSlices(u8, lower1, deserialized.histogram_buckets[0].lower);
    try testing.expectEqualSlices(u8, upper1, deserialized.histogram_buckets[0].upper);
    try testing.expectEqual(@as(u64, 100), deserialized.histogram_buckets[0].count);
}

test "TableStats deserialization with invalid data" {
    try testing.expectError(error.InvalidData, deserializeTableStats(&[_]u8{0x01}));
    try testing.expectError(error.InvalidData, deserializeTableStats(&[_]u8{}));
}

test "ColumnStats deserialization with invalid data" {
    const alloc = testing.allocator;

    // Too short
    try testing.expectError(error.InvalidData, deserializeColumnStats(alloc, &[_]u8{0x01}));

    // Truncated MCV section
    var buf: [40]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], 100, .little);
    @memset(buf[8..40], 0);
    std.mem.writeInt(u16, buf[32..34], 5, .little); // 5 MCVs claimed but no data
    try testing.expectError(error.InvalidData, deserializeColumnStats(alloc, &buf));
}

// ── Comprehensive Edge Case Tests ────────────────────

test "ColumnStats with extreme f64 values" {
    const alloc = testing.allocator;

    const stats = ColumnStats{
        .distinct_count = 0, // Zero distinct values (empty column)
        .null_fraction = 1.0, // All nulls
        .avg_width = 0.0, // Zero width
        .correlation = -1.0, // Negative correlation
        .most_common_values = &.{},
        .histogram_buckets = &.{},
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(@as(u64, 0), deserialized.distinct_count);
    try testing.expectEqual(@as(f64, 1.0), deserialized.null_fraction);
    try testing.expectEqual(@as(f64, 0.0), deserialized.avg_width);
    try testing.expectEqual(@as(f64, -1.0), deserialized.correlation);
}

test "ColumnStats with many MCVs" {
    const alloc = testing.allocator;

    // Create 10 MCVs to test serialization of larger arrays
    var mcv_list = std.ArrayListUnmanaged(MostCommonValue).empty;
    defer {
        for (mcv_list.items) |mcv| mcv.deinit(alloc);
        mcv_list.deinit(alloc);
    }

    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        const value = try alloc.alloc(u8, 5);
        value[0] = 0x01; // integer tag
        std.mem.writeInt(u32, value[1..5], i, .little);
        try mcv_list.append(alloc, .{
            .value = value,
            .frequency = @as(f64, @floatFromInt(i)) / 100.0,
        });
    }

    const stats = ColumnStats{
        .distinct_count = 1000,
        .null_fraction = 0.05,
        .avg_width = 16.0,
        .correlation = 0.5,
        .most_common_values = mcv_list.items,
        .histogram_buckets = &.{},
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(@as(usize, 10), deserialized.most_common_values.len);
    try testing.expectEqual(@as(f64, 0.09), deserialized.most_common_values[9].frequency);
}

test "ColumnStats with many histogram buckets" {
    const alloc = testing.allocator;

    // Create 20 histogram buckets
    var bucket_list = std.ArrayListUnmanaged(HistogramBucket).empty;
    defer {
        for (bucket_list.items) |bucket| bucket.deinit(alloc);
        bucket_list.deinit(alloc);
    }

    var i: u32 = 0;
    while (i < 20) : (i += 1) {
        const lower = try alloc.alloc(u8, 5);
        lower[0] = 0x01;
        std.mem.writeInt(u32, lower[1..5], i * 10, .little);

        const upper = try alloc.alloc(u8, 5);
        upper[0] = 0x01;
        std.mem.writeInt(u32, upper[1..5], (i + 1) * 10 - 1, .little);

        try bucket_list.append(alloc, .{ .lower = lower, .upper = upper, .count = 50 });
    }

    const stats = ColumnStats{
        .distinct_count = 1000,
        .null_fraction = 0.0,
        .avg_width = 4.0,
        .correlation = 0.0,
        .most_common_values = &.{},
        .histogram_buckets = bucket_list.items,
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(@as(usize, 20), deserialized.histogram_buckets.len);
    try testing.expectEqual(@as(u64, 50), deserialized.histogram_buckets[0].count);
}

test "TableStats with zero row count" {
    const alloc = testing.allocator;

    const stats = TableStats{
        .row_count = 0,
        .last_analyze_time = 0,
    };

    const data = try serializeTableStats(alloc, stats);
    defer alloc.free(data);

    const deserialized = try deserializeTableStats(data);
    try testing.expectEqual(@as(u64, 0), deserialized.row_count);
    try testing.expectEqual(@as(i64, 0), deserialized.last_analyze_time);
}

test "TableStats with maximum row count" {
    const alloc = testing.allocator;

    const stats = TableStats{
        .row_count = std.math.maxInt(u64),
        .last_analyze_time = std.math.maxInt(i64),
    };

    const data = try serializeTableStats(alloc, stats);
    defer alloc.free(data);

    const deserialized = try deserializeTableStats(data);
    try testing.expectEqual(std.math.maxInt(u64), deserialized.row_count);
    try testing.expectEqual(std.math.maxInt(i64), deserialized.last_analyze_time);
}

test "ColumnStats truncated histogram bucket data" {
    const alloc = testing.allocator;

    // Create a buffer with a truncated histogram bucket (missing upper bound)
    var buf: std.Io.Writer.Allocating = .init(alloc);
    defer buf.deinit();

    const writer = &buf.writer;
    try writer.writeInt(u64, 100, .little); // distinct_count
    try writer.writeAll(&std.mem.toBytes(@as(f64, 0.1))); // null_fraction
    try writer.writeAll(&std.mem.toBytes(@as(f64, 8.0))); // avg_width
    try writer.writeAll(&std.mem.toBytes(@as(f64, 0.5))); // correlation
    try writer.writeInt(u16, 0, .little); // mcv_count = 0
    try writer.writeInt(u16, 1, .little); // bucket_count = 1
    try writer.writeInt(u16, 5, .little); // lower_len = 5
    try writer.writeAll(&[_]u8{ 0x01, 0x00, 0x00, 0x00, 0x00 }); // lower data
    // Missing upper bound and count

    const data = try buf.toOwnedSlice();
    defer alloc.free(data);

    // deserializeColumnStats will allocate lower bound but fail on upper bound
    // The errdefer in deserializeColumnStats should clean up the partial allocation
    const result = deserializeColumnStats(alloc, data);
    try testing.expectError(error.InvalidData, result);
}

test "ColumnStats with empty value in MCV" {
    const alloc = testing.allocator;

    const empty_value = try alloc.alloc(u8, 0);
    defer alloc.free(empty_value);

    const mcvs = [_]MostCommonValue{
        .{ .value = empty_value, .frequency = 0.5 },
    };

    const stats = ColumnStats{
        .distinct_count = 1,
        .null_fraction = 0.5,
        .avg_width = 0.0,
        .correlation = 0.0,
        .most_common_values = &mcvs,
        .histogram_buckets = &.{},
    };

    const data = try serializeColumnStats(alloc, stats);
    defer alloc.free(data);

    var deserialized = try deserializeColumnStats(alloc, data);
    defer deserialized.deinit(alloc);

    try testing.expectEqual(@as(usize, 1), deserialized.most_common_values.len);
    try testing.expectEqual(@as(usize, 0), deserialized.most_common_values[0].value.len);
    try testing.expectEqual(@as(f64, 0.5), deserialized.most_common_values[0].frequency);
}

test "readBytesDup copies the string and advances pos" {
    const data = [_]u8{ 0xFF, 0x03, 0x00, 'a', 'b', 'c', 0xEE };
    var pos: usize = 1;

    const bytes = try readBytesDup(testing.allocator, &data, &pos);
    defer testing.allocator.free(bytes);

    try testing.expectEqualStrings("abc", bytes);
    try testing.expectEqual(@as(usize, 6), pos);
}

test "readBytesDup rejects truncated length and body" {
    var pos: usize = 0;
    try testing.expectError(error.InvalidData, readBytesDup(testing.allocator, &[_]u8{0x01}, &pos));

    pos = 0;
    const short_body = [_]u8{ 0x04, 0x00, 'a', 'b' };
    try testing.expectError(error.InvalidData, readBytesDup(testing.allocator, &short_body, &pos));
}

test "readMostCommonValue reads value then frequency and frees on truncation" {
    const freq: f64 = 0.25;
    var data: [2 + 2 + 8]u8 = undefined;
    std.mem.writeInt(u16, data[0..2], 2, .little);
    @memcpy(data[2..4], "hi");
    @memcpy(data[4..12], std.mem.asBytes(&freq));
    var pos: usize = 0;

    const mcv = try readMostCommonValue(testing.allocator, &data, &pos);
    defer mcv.deinit(testing.allocator);

    try testing.expectEqualStrings("hi", mcv.value);
    try testing.expectEqual(freq, mcv.frequency);
    try testing.expectEqual(@as(usize, 12), pos);

    // Frequency missing: the duplicated value must not leak (testing.allocator checks).
    pos = 0;
    try testing.expectError(
        error.InvalidData,
        readMostCommonValue(testing.allocator, data[0..11], &pos),
    );
}

test "readHistogramBucket reads both bounds and count, frees on truncation" {
    var data: [2 + 1 + 2 + 2 + 8]u8 = undefined;
    std.mem.writeInt(u16, data[0..2], 1, .little);
    data[2] = 'a';
    std.mem.writeInt(u16, data[3..5], 2, .little);
    @memcpy(data[5..7], "zz");
    std.mem.writeInt(u64, data[7..15], 99, .little);
    var pos: usize = 0;

    const bucket = try readHistogramBucket(testing.allocator, &data, &pos);
    defer bucket.deinit(testing.allocator);

    try testing.expectEqualStrings("a", bucket.lower);
    try testing.expectEqualStrings("zz", bucket.upper);
    try testing.expectEqual(@as(u64, 99), bucket.count);
    try testing.expectEqual(@as(usize, 15), pos);

    // Upper bound truncated, then count truncated: lower/upper allocations must be freed.
    pos = 0;
    const gpa = testing.allocator;
    try testing.expectError(error.InvalidData, readHistogramBucket(gpa, data[0..6], &pos));
    pos = 0;
    try testing.expectError(error.InvalidData, readHistogramBucket(gpa, data[0..14], &pos));
}
