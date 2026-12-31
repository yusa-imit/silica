//! The first page of a database that belongs to Silica: that the file is one of its databases, in
//! which format, and which transaction IDs no row has yet.
//!
//! Layout, little-endian: magic at 0 (8 bytes), format version u32 at 8, zeros up to 16, next
//! transaction ID u64 at 16, ID of the page with the list of servers u32 at 24, 0 if there is none,
//! `folds_names` u8 at 28. The rest is zero, for later versions.

const std = @import("std");
const assert = std.debug.assert;

const magic = "SilicaDB";
/// A file has the number of the newest version that has changed something in it. Every version
/// opens the files with lower numbers and none with a higher one, for there can be things in it
/// that this version does not see, and could write over. A release that writes something new takes
/// the next number.
///
/// 1 and 2 are those of Silica 1, in a header of another kind (`old_file.zig`). 3 is that of 2.0.
pub const format_version: u32 = 4;
const format_version_min = 3;

pub const FileInfo = struct {
    /// That of the file as it was read. `write` makes it the newest.
    version: u32 = format_version,
    /// No row in the file has this transaction ID or a higher one.
    next_transaction: u64,
    /// See `src/server/group.zig`.
    servers_page: u32 = 0,
    /// Whether all names without quotes were read in small letters since the database is there.
    /// Silica 2.0 kept them as they were written, so `CREATE TABLE Users` made "Users".
    folds_names: bool,

    pub fn write(self: FileInfo, page: []u8) void {
        assert(self.next_transaction > 0);
        @memset(page, 0);
        @memcpy(page[0..8], magic);
        std.mem.writeInt(u32, page[8..12], format_version, .little);
        std.mem.writeInt(u64, page[16..24], self.next_transaction, .little);
        std.mem.writeInt(u32, page[24..28], self.servers_page, .little);
        page[28] = @intFromBool(self.folds_names);
    }

    pub fn read(page: []const u8) error{ InvalidMagic, UnsupportedVersion }!FileInfo {
        if (!std.mem.eql(u8, page[0..8], magic)) return error.InvalidMagic;
        const version = std.mem.readInt(u32, page[8..12], .little);
        if (version < format_version_min or version > format_version) {
            return error.UnsupportedVersion;
        }
        const next_transaction = std.mem.readInt(u64, page[16..24], .little);
        if (next_transaction == 0) return error.InvalidMagic;
        return .{
            .version = version,
            .next_transaction = next_transaction,
            .servers_page = std.mem.readInt(u32, page[24..28], .little),
            .folds_names = page[28] == 1,
        };
    }
};

test "FileInfo: what was written is read, and nothing else" {
    var page: [100]u8 = @splat(0xEE);
    const info: FileInfo = .{
        .next_transaction = 1 << 40,
        .servers_page = 7,
        .folds_names = true,
    };
    info.write(&page);
    try std.testing.expectEqual(info, try FileInfo.read(&page));
    page[8] = 3;
    try std.testing.expectEqual(3, (try FileInfo.read(&page)).version);
    for ([_]u8{ 2, format_version + 1 }) |version| {
        page[8] = version;
        try std.testing.expectError(error.UnsupportedVersion, FileInfo.read(&page));
    }
    page[0] = 0;
    try std.testing.expectError(error.InvalidMagic, FileInfo.read(&page));
}
