//! The page with the list of the servers of a group (`group.zig`). `FileInfo.servers_page` says
//! which one it is; there is none as long as the group has the servers that it began with.
//!
//! Layout, little-endian: magic at 0 (8 bytes), length of the list u32 at 8, the list at 12, as
//! `synod.group.Nodes.record` writes it.

const std = @import("std");
const silica = @import("silica");
const synod = @import("synod");

const FileInfo = silica.file_info.FileInfo;
const Nodes = synod.group.Nodes;
const Pages = silica.pages.Pages;
const Storage = silica.storage.Storage;
const assert = std.debug.assert;

/// So that the list has room in a page. This is the usual size.
pub const page_size_min = 4096;

const magic = "silicasv";
const head_size = magic.len + 4;

comptime {
    const strata_header_size = 256;
    assert(head_size + Nodes.record_len_max <= page_size_min - strata_header_size);
}

/// What a page says.
pub const Text = struct {
    buffer: [Nodes.record_len_max]u8,
    len: usize,

    pub const empty: Text = .{ .buffer = undefined, .len = 0 };

    pub fn slice(self: *const Text) []const u8 {
        return self.buffer[0..self.len];
    }
};

/// The list, or null if there is no such page.
pub fn read(pages: *Pages) !?Text {
    const id = (try Storage.readFileInfo(pages)).servers_page;
    if (id == 0) return null;
    const page = try pages.view(id);
    defer pages.release(page);
    if (!std.mem.eql(u8, page.data[0..magic.len], magic)) return error.PageCorrupt;
    const len = std.mem.readInt(u32, page.data[magic.len..][0..4], .little);
    var text: Text = .empty;
    if (len > text.buffer.len) return error.PageCorrupt;
    text.len = len;
    @memcpy(text.buffer[0..len], page.data[head_size..][0..len]);
    return text;
}

/// Precondition: `pages` has a transaction.
pub fn write(pages: *Pages, nodes: *const Nodes) !void {
    const info = try Storage.readFileInfo(pages);
    const page = if (info.servers_page != 0)
        try pages.edit(info.servers_page)
    else
        try pages.create();
    defer pages.releaseEdit(page);
    const list = nodes.record(page.data[head_size..][0..Nodes.record_len_max]);
    page.data[0..magic.len].* = magic.*;
    std.mem.writeInt(u32, page.data[magic.len..][0..4], @intCast(list.len), .little);
    if (info.servers_page != 0) return;

    const first = try pages.edit(silica.pages.info_page_id);
    defer pages.releaseEdit(first);
    var changed: FileInfo = info;
    changed.servers_page = page.id;
    changed.write(first.data);
}
