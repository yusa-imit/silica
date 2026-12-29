//! PostgreSQL Wire Protocol v3 Implementation
//!
//! Reference: https://www.postgresql.org/docs/current/protocol.html
//!
//! Message Format:
//!   [type: u8] [length: i32 (network order)] [payload...]
//!
//! Frontend (Client) Messages:
//!   'Q' - Query (simple query)
//!   'P' - Parse (extended query)
//!   'B' - Bind
//!   'D' - Describe
//!   'E' - Execute
//!   'C' - Close
//!   'S' - Sync
//!   'H' - Flush
//!   'X' - Terminate
//!
//! Backend (Server) Messages:
//!   'R' - Authentication
//!   'K' - BackendKeyData
//!   'Z' - ReadyForQuery
//!   'T' - RowDescription
//!   'D' - DataRow
//!   'C' - CommandComplete
//!   'E' - ErrorResponse
//!   'N' - NoticeResponse
//!   '1' - ParseComplete
//!   '2' - BindComplete
//!   's' - PortalSuspended
//!   'n' - NoData
//!   'S' - ParameterStatus
//!   't' - ParameterDescription

const std = @import("std");
const Allocator = std.mem.Allocator;

// ── Startup ─────────────────────────

/// Version 3.0 of the protocol. The numbers after it stand in its place in a startup message.
pub const version_3_0 = 196_608;
pub const cancel_request = 80_877_102;
pub const ssl_request = 80_877_103;
pub const gssenc_request = 80_877_104;

// ── Message Types ─────────────────────────

/// Frontend message types (client → server)
pub const FrontendMessageType = enum(u8) {
    query = 'Q',
    parse = 'P',
    bind = 'B',
    describe = 'D',
    execute = 'E',
    close = 'C',
    sync = 'S',
    flush = 'H',
    terminate = 'X',
    password = 'p',
    function_call = 'F',
    copy_data = 'd',
    copy_done = 'c',
    copy_fail = 'f',
};

/// Backend message types (server → client)
pub const BackendMessageType = enum(u8) {
    authentication = 'R',
    backend_key_data = 'K',
    ready_for_query = 'Z',
    row_description = 'T',
    data_row = 'D',
    command_complete = 'C',
    empty_query_response = 'I',
    error_response = 'E',
    notice_response = 'N',
    notification_response = 'A',
    parse_complete = '1',
    bind_complete = '2',
    close_complete = '3',
    portal_suspended = 's',
    no_data = 'n',
    parameter_status = 'S',
    parameter_description = 't',
    copy_in_response = 'G',
    copy_out_response = 'H',
    copy_data = 'd',
    copy_done = 'c',
    _,
};

/// Transaction status indicator (for ReadyForQuery)
pub const TransactionStatus = enum(u8) {
    idle = 'I', // not in a transaction block
    in_transaction = 'T', // in a transaction block
    failed_transaction = 'E', // in a failed transaction block (queries ignored until rollback)
};

/// Authentication request types
pub const AuthenticationType = enum(i32) {
    ok = 0,
    cleartext_password = 3,
    md5_password = 5,
    scram_sha_256 = 10,
    _,
};

// ── Message Structures ───────────────────────

/// Query message (simple query protocol)
pub const Query = struct {
    query: []const u8,

    pub fn parse(payload: []const u8) !Query {
        // Payload is null-terminated query string
        if (payload.len == 0) return error.InvalidMessage;
        if (payload[payload.len - 1] != 0) return error.InvalidMessage;
        return Query{ .query = payload[0 .. payload.len - 1] };
    }

    pub fn write(self: Query, writer: anytype) !void {
        try writer.writeByte(@backingInt(FrontendMessageType.query));
        const len: i32 = @intCast(4 + self.query.len + 1); // length + query + null
        try writer.writeInt(i32, len, .big);
        try writer.writeAll(self.query);
        try writer.writeByte(0); // null terminator
    }
};

/// Parse message (extended query protocol)
pub const Parse = struct {
    statement_name: []const u8,
    query: []const u8,
    param_types: []const i32, // OID array

    pub fn parse(payload: []const u8, allocator: Allocator) !Parse {
        var offset: usize = 0;

        // Statement name (null-terminated)
        const stmt_name_end = std.mem.findScalarPos(u8, payload, offset, 0) orelse
            return error.InvalidMessage;
        const stmt_name = payload[offset..stmt_name_end];
        offset = stmt_name_end + 1;

        // Query string (null-terminated)
        const query_end = std.mem.findScalarPos(u8, payload, offset, 0) orelse
            return error.InvalidMessage;
        const query = payload[offset..query_end];
        offset = query_end + 1;

        // Parameter type OIDs
        if (offset + 2 > payload.len) return error.InvalidMessage;
        const param_count = std.mem.readInt(u16, payload[offset..][0..2], .big);
        offset += 2;

        const param_types = try allocator.alloc(i32, param_count);
        errdefer allocator.free(param_types);

        for (param_types) |*oid| {
            if (offset + 4 > payload.len) return error.InvalidMessage;
            oid.* = std.mem.readInt(i32, payload[offset..][0..4], .big);
            offset += 4;
        }

        return Parse{
            .statement_name = stmt_name,
            .query = query,
            .param_types = param_types,
        };
    }

    pub fn deinit(self: Parse, allocator: Allocator) void {
        allocator.free(self.param_types);
    }
};

/// Bind message (extended query protocol)
pub const Bind = struct {
    portal_name: []const u8,
    statement_name: []const u8,
    param_formats: []const i16, // 0 = text, 1 = binary
    param_values: []const ?[]const u8, // null = NULL
    result_formats: []const i16,

    pub fn parse(payload: []const u8, allocator: Allocator) !Bind {
        var offset: usize = 0;

        // Portal name (null-terminated)
        const portal_name_end = std.mem.findScalarPos(u8, payload, offset, 0) orelse
            return error.InvalidMessage;
        const portal_name = payload[offset..portal_name_end];
        offset = portal_name_end + 1;

        // Statement name (null-terminated)
        const stmt_name_end = std.mem.findScalarPos(u8, payload, offset, 0) orelse
            return error.InvalidMessage;
        const stmt_name = payload[offset..stmt_name_end];
        offset = stmt_name_end + 1;

        // Parameter formats
        if (offset + 2 > payload.len) return error.InvalidMessage;
        const format_count = std.mem.readInt(u16, payload[offset..][0..2], .big);
        offset += 2;

        const param_formats = try allocator.alloc(i16, format_count);
        errdefer allocator.free(param_formats);

        for (param_formats) |*fmt| {
            if (offset + 2 > payload.len) return error.InvalidMessage;
            fmt.* = std.mem.readInt(i16, payload[offset..][0..2], .big);
            offset += 2;
        }

        // Parameter values
        if (offset + 2 > payload.len) return error.InvalidMessage;
        const param_count = std.mem.readInt(u16, payload[offset..][0..2], .big);
        offset += 2;

        const param_values = try allocator.alloc(?[]const u8, param_count);
        errdefer allocator.free(param_values);

        for (param_values) |*val| {
            if (offset + 4 > payload.len) return error.InvalidMessage;
            const val_len = std.mem.readInt(i32, payload[offset..][0..4], .big);
            offset += 4;

            if (val_len == -1) {
                val.* = null;
            } else if (val_len < 0) {
                // Invalid negative length (other than -1 which means NULL)
                return error.InvalidMessage;
            } else {
                const len: usize = @intCast(val_len);
                if (offset + len > payload.len) return error.InvalidMessage;
                val.* = payload[offset .. offset + len];
                offset += len;
            }
        }

        // Result column formats
        if (offset + 2 > payload.len) return error.InvalidMessage;
        const result_format_count = std.mem.readInt(u16, payload[offset..][0..2], .big);
        offset += 2;

        const result_formats = try allocator.alloc(i16, result_format_count);
        errdefer allocator.free(result_formats);

        for (result_formats) |*fmt| {
            if (offset + 2 > payload.len) return error.InvalidMessage;
            fmt.* = std.mem.readInt(i16, payload[offset..][0..2], .big);
            offset += 2;
        }

        return Bind{
            .portal_name = portal_name,
            .statement_name = stmt_name,
            .param_formats = param_formats,
            .param_values = param_values,
            .result_formats = result_formats,
        };
    }

    pub fn deinit(self: Bind, allocator: Allocator) void {
        allocator.free(self.param_formats);
        allocator.free(self.param_values);
        allocator.free(self.result_formats);
    }
};

/// Execute message (execute portal)
pub const Execute = struct {
    portal_name: []const u8,
    max_rows: i32,

    pub fn parse(payload: []const u8) !Execute {
        // Portal name (null-terminated string)
        const name_end = std.mem.findScalar(u8, payload, 0) orelse return error.InvalidMessage;
        const portal_name = payload[0..name_end];

        // Maximum rows (0 = unlimited), after the portal name and null terminator
        const rest = payload[name_end + 1 ..];
        if (rest.len < 4) return error.EndOfStream;
        const max_rows = std.mem.readInt(i32, rest[0..4], .big);

        return Execute{
            .portal_name = portal_name,
            .max_rows = max_rows,
        };
    }
};

/// Close message (close statement or portal)
pub const Close = struct {
    close_type: u8, // 'S' for statement, 'P' for portal
    name: []const u8,

    pub fn parse(payload: []const u8) !Close {
        if (payload.len < 2) return error.InvalidMessage;

        // Close type ('S' or 'P')
        const close_type = payload[0];

        // Name (null-terminated string)
        const name_start = 1;
        const name_end = std.mem.findScalar(u8, payload[name_start..], 0) orelse
            return error.InvalidMessage;
        const name = payload[name_start .. name_start + name_end];

        return Close{
            .close_type = close_type,
            .name = name,
        };
    }
};

/// Describe message (describe statement or portal)
pub const Describe = struct {
    target_type: u8, // 'S' for statement, 'P' for portal
    name: []const u8,

    pub fn parse(payload: []const u8) !Describe {
        if (payload.len < 2) return error.InvalidMessage;

        // Describe type ('S' or 'P')
        const target_type = payload[0];

        // Validate target type
        if (target_type != 'S' and target_type != 'P') return error.InvalidMessage;

        // Name (null-terminated string)
        const name_start = 1;
        const name_end = std.mem.findScalar(u8, payload[name_start..], 0) orelse
            return error.InvalidMessage;
        const name = payload[name_start .. name_start + name_end];

        return Describe{
            .target_type = target_type,
            .name = name,
        };
    }
};

/// ParameterDescription message (backend → client, list of parameter types)
pub const ParameterDescription = struct {
    param_types: []const i32, // OID array

    pub fn write(self: ParameterDescription, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.parameter_description));

        // Calculate total length
        const total_len: i32 = 4 + 2 + (@as(i32, @intCast(self.param_types.len)) * 4);
        try writer.writeInt(i32, total_len, .big);

        // Parameter count
        try writer.writeInt(u16, @intCast(self.param_types.len), .big);

        // Parameter OIDs
        for (self.param_types) |oid| {
            try writer.writeInt(i32, oid, .big);
        }
    }
};

/// NoData message (backend → client, response when Describe returns no result columns)
pub const NoData = struct {
    pub fn write(self: NoData, writer: anytype) !void {
        _ = self;
        try writer.writeByte(@backingInt(BackendMessageType.no_data));
        try writer.writeInt(i32, 4, .big); // length field only (no payload)
    }
};

/// RowDescription message (column metadata)
pub const RowDescription = struct {
    pub const Field = struct {
        name: []const u8,
        table_oid: i32,
        column_attr_number: i16,
        type_oid: i32,
        type_size: i16,
        type_modifier: i32,
        format_code: i16, // 0 = text, 1 = binary
    };

    fields: []const Field,

    pub fn write(self: RowDescription, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.row_description));

        // Calculate total length
        var total_len: i32 = 4 + 2; // length field + field count
        for (self.fields) |field| {
            total_len += @intCast(field.name.len + 1 + 4 + 2 + 4 + 2 + 4 + 2);
        }
        try writer.writeInt(i32, total_len, .big);

        // Field count
        try writer.writeInt(i16, @intCast(self.fields.len), .big);

        // Fields
        for (self.fields) |field| {
            try writer.writeAll(field.name);
            try writer.writeByte(0); // null terminator
            try writer.writeInt(i32, field.table_oid, .big);
            try writer.writeInt(i16, field.column_attr_number, .big);
            try writer.writeInt(i32, field.type_oid, .big);
            try writer.writeInt(i16, field.type_size, .big);
            try writer.writeInt(i32, field.type_modifier, .big);
            try writer.writeInt(i16, field.format_code, .big);
        }
    }

    pub fn deinit(self: RowDescription, allocator: Allocator) void {
        allocator.free(self.fields);
    }
};

/// DataRow message (single row of query results)
pub const DataRow = struct {
    columns: []const ?[]const u8, // null = NULL

    pub fn write(self: DataRow, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.data_row));

        // Calculate total length
        var total_len: i32 = 4 + 2; // length field + column count
        for (self.columns) |col| {
            total_len += 4 + @as(i32, @intCast(if (col) |bytes| bytes.len else 0));
        }
        try writer.writeInt(i32, total_len, .big);

        // Column count
        try writer.writeInt(i16, @intCast(self.columns.len), .big);

        // Column values
        for (self.columns) |col| {
            const bytes = col orelse {
                try writer.writeInt(i32, -1, .big);
                continue;
            };
            try writer.writeInt(i32, @intCast(bytes.len), .big);
            try writer.writeAll(bytes);
        }
    }
};

/// CommandComplete message (query finished)
pub const CommandComplete = struct {
    tag: []const u8, // e.g., "SELECT 5", "INSERT 0 3", "UPDATE 2"

    pub fn write(self: CommandComplete, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.command_complete));
        const len: i32 = @intCast(4 + self.tag.len + 1);
        try writer.writeInt(i32, len, .big);
        try writer.writeAll(self.tag);
        try writer.writeByte(0); // null terminator
    }
};

/// EmptyQueryResponse message (instead of CommandComplete, for a query without a statement)
pub const EmptyQueryResponse = struct {
    pub fn write(_: EmptyQueryResponse, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.empty_query_response));
        try writer.writeInt(i32, 4, .big);
    }
};

/// ReadyForQuery message (ready for next command)
pub const ReadyForQuery = struct {
    status: TransactionStatus,

    pub fn write(self: ReadyForQuery, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.ready_for_query));
        try writer.writeInt(i32, 5, .big); // length = 4 + 1
        try writer.writeByte(@backingInt(self.status));
    }
};

/// ErrorResponse message, or a NoticeResponse, which has the same fields
pub const ErrorResponse = struct {
    pub const Field = struct {
        code: u8, // 'S' = severity, 'C' = SQLSTATE, 'M' = message, etc.
        value: []const u8,
    };

    message_type: BackendMessageType = .error_response,
    fields: []const Field,

    pub fn write(self: ErrorResponse, writer: anytype) !void {
        try writer.writeByte(@backingInt(self.message_type));

        // Calculate total length
        var total_len: i32 = 4 + 1; // length field + terminator
        for (self.fields) |field| {
            total_len += 1 + @as(i32, @intCast(field.value.len)) + 1;
        }
        try writer.writeInt(i32, total_len, .big);

        // Fields
        for (self.fields) |field| {
            try writer.writeByte(field.code);
            try writer.writeAll(field.value);
            try writer.writeByte(0); // null terminator
        }

        try writer.writeByte(0); // final terminator
    }

    pub fn deinit(self: ErrorResponse, allocator: Allocator) void {
        allocator.free(self.fields);
    }
};

/// Startup message (special untagged message sent at connection start)
/// Format: length (i32) | protocol_version (i32) | params (key=value pairs, null-terminated)
pub const Startup = struct {
    protocol_version: i32,
    user: []const u8,
    database: []const u8,
    params: std.StringHashMapUnmanaged([]const u8),

    pub fn parse(payload: []const u8, allocator: Allocator) !Startup {
        if (payload.len < 4) return error.InvalidMessage;

        // Read protocol version
        const protocol_version = std.mem.readInt(i32, payload[0..4], .big);

        var user: ?[]const u8 = null;
        var database: ?[]const u8 = null;
        var params = std.StringHashMapUnmanaged([]const u8).empty;
        errdefer params.deinit(allocator);

        // Parse key-value pairs
        var offset: usize = 4;
        while (offset < payload.len) {
            // Key (null-terminated)
            const key_end = std.mem.findScalarPos(u8, payload, offset, 0) orelse break;
            if (key_end == offset) break; // Empty key = end of params
            const key = payload[offset..key_end];
            offset = key_end + 1;

            // Value (null-terminated)
            if (offset >= payload.len) return error.InvalidMessage;
            const value_end = std.mem.findScalarPos(u8, payload, offset, 0) orelse
                return error.InvalidMessage;
            const value = payload[offset..value_end];
            offset = value_end + 1;

            // Special handling for user and database
            if (std.mem.eql(u8, key, "user")) {
                user = value;
            } else if (std.mem.eql(u8, key, "database")) {
                database = value;
            } else {
                try params.put(allocator, key, value);
            }
        }

        return Startup{
            .protocol_version = protocol_version,
            .user = user orelse return error.MissingUser,
            .database = database orelse user orelse return error.MissingDatabase,
            .params = params,
        };
    }

    pub fn deinit(self: *Startup, allocator: Allocator) void {
        self.params.deinit(allocator);
    }
};

/// NegotiateProtocolVersion message: the server goes on with version 3.0
pub const NegotiateProtocolVersion = struct {
    pub fn write(_: NegotiateProtocolVersion, writer: anytype) !void {
        try writer.writeByte('v');
        try writer.writeInt(i32, 4 + 4 + 4, .big);
        try writer.writeInt(i32, 0, .big); // The newest minor version
        try writer.writeInt(i32, 0, .big); // Options that the server does not know
    }
};

/// PasswordMessage (client response to authentication request)
pub const PasswordMessage = struct {
    password: []const u8,

    pub fn parse(payload: []const u8) !PasswordMessage {
        // Payload is null-terminated password string
        if (payload.len == 0) return error.InvalidMessage;
        if (payload[payload.len - 1] != 0) return error.InvalidMessage;
        return PasswordMessage{ .password = payload[0 .. payload.len - 1] };
    }
};

/// Authentication message
pub const Authentication = struct {
    auth_type: AuthenticationType,
    salt: ?[4]u8, // for MD5

    pub fn write(self: Authentication, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.authentication));

        if (self.salt) |salt| {
            try writer.writeInt(i32, 12, .big); // length = 4 + 4 + 4
            try writer.writeInt(i32, @backingInt(self.auth_type), .big);
            try writer.writeAll(&salt);
        } else {
            try writer.writeInt(i32, 8, .big); // length = 4 + 4
            try writer.writeInt(i32, @backingInt(self.auth_type), .big);
        }
    }
};

/// ParameterStatus message (server → client runtime parameter notification)
pub const ParameterStatus = struct {
    name: []const u8,
    value: []const u8,

    pub fn write(self: ParameterStatus, writer: anytype) !void {
        try writer.writeByte(@backingInt(BackendMessageType.parameter_status));
        const len: i32 = @intCast(4 + self.name.len + 1 + self.value.len + 1);
        try writer.writeInt(i32, len, .big);
        try writer.writeAll(self.name);
        try writer.writeByte(0);
        try writer.writeAll(self.value);
        try writer.writeByte(0);
    }
};

/// What another session has told this one with NOTIFY.
pub const NotificationResponse = struct {
    /// `pg_backend_pid()` of the session that has sent it.
    session: u32,
    channel: []const u8,
    payload: []const u8,

    pub fn write(self: NotificationResponse, writer: *std.Io.Writer) !void {
        try writer.writeByte(@backingInt(BackendMessageType.notification_response));
        const len = 4 + 4 + self.channel.len + 1 + self.payload.len + 1;
        try writer.writeInt(i32, @intCast(len), .big);
        try writer.writeInt(u32, self.session, .big);
        for ([_][]const u8{ self.channel, self.payload }) |text| {
            try writer.writeAll(text);
            try writer.writeByte(0);
        }
    }
};

/// What a client needs to stop its statement: it sends it back on another connection.
pub const BackendKeyData = struct {
    /// The one that `pg_backend_pid()` gives.
    number: u32,
    secret: u32,

    pub fn write(self: BackendKeyData, writer: *std.Io.Writer) !void {
        try writer.writeByte(@backingInt(BackendMessageType.backend_key_data));
        try writer.writeInt(i32, 12, .big);
        try writer.writeInt(u32, self.number, .big);
        try writer.writeInt(u32, self.secret, .big);
    }

    /// Of a message that asks for it, without its length and its code.
    pub fn parse(payload: []const u8) !BackendKeyData {
        if (payload.len != 8) return error.InvalidMessage;
        return .{
            .number = std.mem.readInt(u32, payload[0..4], .big),
            .secret = std.mem.readInt(u32, payload[4..8], .big),
        };
    }
};

// ── Message Reader ─────────────────────────

/// A message as it came. Whoever has read it owns the payload.
pub const RawMessage = struct { msg_type: u8, payload: []u8 };

/// Read a message from a reader. The reader needs a buffer of at least 4 bytes.
pub fn readMessage(reader: *std.Io.Reader, allocator: Allocator) !RawMessage {
    const msg_type = try reader.takeByte();
    return .{
        .msg_type = msg_type,
        .payload = try readPayload(reader, allocator, message_size_max),
    };
}

/// Read startup message (no type byte, just length + payload).
/// The reader needs a buffer of at least 4 bytes.
pub fn readStartupMessage(reader: *std.Io.Reader, allocator: Allocator) ![]u8 {
    return readPayload(reader, allocator, startup_message_size_max);
}

/// The limits of PostgreSQL. A client sends the startup message before it has given a password.
const message_size_max = 1 << 30;
const startup_message_size_max = 10_000;

/// Reads the length of a message, and then the rest in pieces: a length without the bytes must not
/// cost memory.
fn readPayload(reader: *std.Io.Reader, allocator: Allocator, size_max: usize) ![]u8 {
    const length = try reader.takeInt(i32, .big);
    if (length < 4) return error.InvalidMessage; // It includes itself.
    var rest: usize = @intCast(length - 4);
    if (rest > size_max) return error.InvalidMessage;

    const piece_size = 64 * 1024;
    var payload: std.ArrayList(u8) = .empty;
    errdefer payload.deinit(allocator);
    try payload.ensureTotalCapacityPrecise(allocator, @min(rest, piece_size));
    while (rest > 0) {
        const piece = try payload.addManyAsSlice(allocator, @min(rest, piece_size));
        if (try reader.readSliceShort(piece) != piece.len) return error.UnexpectedEof;
        rest -= piece.len;
    }
    return payload.toOwnedSlice(allocator);
}

// ── Tests ────────────────────────────

test "Query message serialization" {
    const allocator = std.testing.allocator;
    const query = Query{ .query = "SELECT 1" };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try query.write(&buf.writer);

    // Expected: 'Q' + length(4) + "SELECT 1\0"
    try std.testing.expectEqual(@as(u8, 'Q'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 13), len); // 4 + 8 + 1
    try std.testing.expectEqualStrings("SELECT 1", buf.written()[5 .. buf.written().len - 1]);
    try std.testing.expectEqual(@as(u8, 0), buf.written()[buf.written().len - 1]);
}

test "Query message parsing" {
    const payload = "SELECT 1\x00";
    const query = try Query.parse(payload);
    try std.testing.expectEqualStrings("SELECT 1", query.query);
}

test "RowDescription serialization" {
    const allocator = std.testing.allocator;

    const fields = try allocator.alloc(RowDescription.Field, 2);
    defer allocator.free(fields);

    fields[0] = .{
        .name = "id",
        .table_oid = 16384,
        .column_attr_number = 1,
        .type_oid = 23, // INT4
        .type_size = 4,
        .type_modifier = -1,
        .format_code = 0,
    };
    fields[1] = .{
        .name = "name",
        .table_oid = 16384,
        .column_attr_number = 2,
        .type_oid = 25, // TEXT
        .type_size = -1,
        .type_modifier = -1,
        .format_code = 0,
    };

    const row_desc = RowDescription{ .fields = fields };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try row_desc.write(&buf.writer);

    // Verify message type
    try std.testing.expectEqual(@as(u8, 'T'), buf.written()[0]);
    // Verify field count
    const field_count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 2), field_count);
}

test "DataRow serialization" {
    const allocator = std.testing.allocator;

    const columns = &[_]?[]const u8{ "1", "Alice" };
    const data_row = DataRow{ .columns = columns };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try data_row.write(&buf.writer);

    // Verify message type
    try std.testing.expectEqual(@as(u8, 'D'), buf.written()[0]);
    // Verify column count
    const col_count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 2), col_count);
}

test "CommandComplete serialization" {
    const allocator = std.testing.allocator;
    const cmd_complete = CommandComplete{ .tag = "SELECT 5" };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try cmd_complete.write(&buf.writer);

    // Verify message type
    try std.testing.expectEqual(@as(u8, 'C'), buf.written()[0]);
    // Verify tag
    const tag_start = 5;
    const tag_end = buf.written().len - 1;
    try std.testing.expectEqualStrings("SELECT 5", buf.written()[tag_start..tag_end]);
}

test "ReadyForQuery serialization" {
    const allocator = std.testing.allocator;
    const ready = ReadyForQuery{ .status = .idle };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try ready.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'Z'), buf.written()[0]);
    try std.testing.expectEqual(@as(u8, 'I'), buf.written()[5]);
}

test "ErrorResponse serialization" {
    const allocator = std.testing.allocator;

    const fields = try allocator.alloc(ErrorResponse.Field, 3);
    defer allocator.free(fields);

    fields[0] = .{ .code = 'S', .value = "ERROR" };
    fields[1] = .{ .code = 'C', .value = "42P01" };
    fields[2] = .{ .code = 'M', .value = "table does not exist" };

    const err_resp = ErrorResponse{ .fields = fields };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try err_resp.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
    // Verify fields are present
    try std.testing.expect(std.mem.find(u8, buf.written(), "ERROR") != null);
    try std.testing.expect(std.mem.find(u8, buf.written(), "42P01") != null);
    try std.testing.expect(std.mem.find(u8, buf.written(), "table does not exist") != null);
}

test "Parse message parsing" {
    const allocator = std.testing.allocator;

    // Construct payload: stmt_name + query + param_count + oids
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeAll("SELECT $1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 param
    try payload.writer.writeInt(i32, 23, .big); // INT4 OID

    const parse_msg = try Parse.parse(payload.written(), allocator);
    defer parse_msg.deinit(allocator);

    try std.testing.expectEqualStrings("stmt1", parse_msg.statement_name);
    try std.testing.expectEqualStrings("SELECT $1", parse_msg.query);
    try std.testing.expectEqual(@as(usize, 1), parse_msg.param_types.len);
    try std.testing.expectEqual(@as(i32, 23), parse_msg.param_types[0]);
}

test "Bind message parsing" {
    const allocator = std.testing.allocator;

    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    try payload.writer.writeInt(i16, 1, .big); // 1 param value
    try payload.writer.writeInt(i32, 2, .big); // length
    try payload.writer.writeAll("42");
    try payload.writer.writeInt(i16, 1, .big); // 1 result format
    try payload.writer.writeInt(i16, 0, .big); // text format

    const bind_msg = try Bind.parse(payload.written(), allocator);
    defer bind_msg.deinit(allocator);

    try std.testing.expectEqualStrings("portal1", bind_msg.portal_name);
    try std.testing.expectEqualStrings("stmt1", bind_msg.statement_name);
    try std.testing.expectEqual(@as(usize, 1), bind_msg.param_values.len);
    try std.testing.expectEqualStrings("42", bind_msg.param_values[0].?);
}

test "readMessage helper" {
    const allocator = std.testing.allocator;

    // Construct a Query message: 'Q' + length + "SELECT 1\0"
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try buf.writer.writeByte('Q');
    try buf.writer.writeInt(i32, 13, .big); // 4 + 9
    try buf.writer.writeAll("SELECT 1\x00");

    var reader: std.Io.Reader = .fixed(buf.written());
    const msg = try readMessage(&reader, allocator);
    defer allocator.free(msg.payload);

    try std.testing.expectEqual(@as(u8, 'Q'), msg.msg_type);
    try std.testing.expectEqualStrings("SELECT 1\x00", msg.payload);
}

// ── Edge Case & Error Path Tests ────────────────────

test "Query parse - empty payload" {
    const result = Query.parse(&[_]u8{});
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Query parse - missing null terminator" {
    const result = Query.parse("SELECT 1");
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Parse message - truncated statement name" {
    const allocator = std.testing.allocator;
    const payload = "stmt1"; // missing null terminator
    const result = Parse.parse(payload, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Parse message - truncated query" {
    const allocator = std.testing.allocator;
    const payload = "stmt1\x00SELECT"; // query missing null terminator
    const result = Parse.parse(payload, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Parse message - truncated param count" {
    const allocator = std.testing.allocator;
    const payload = "stmt1\x00SELECT 1\x00"; // missing param count
    const result = Parse.parse(payload, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Parse message - truncated param types" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeAll("SELECT $1\x00");
    try payload.writer.writeInt(i16, 2, .big); // claims 2 params
    try payload.writer.writeInt(i32, 23, .big); // only 1 param OID

    const result = Parse.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated portal name" {
    const allocator = std.testing.allocator;
    const payload = "portal1"; // missing null terminator
    const result = Bind.parse(payload, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated statement name" {
    const allocator = std.testing.allocator;
    const payload = "portal1\x00stmt1"; // stmt missing null terminator
    const result = Bind.parse(payload, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated format count" {
    const allocator = std.testing.allocator;
    const payload = "portal1\x00stmt1\x00"; // missing format count
    const result = Bind.parse(payload, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated param formats" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 2, .big); // claims 2 formats
    try payload.writer.writeInt(i16, 0, .big); // only 1 format

    const result = Bind.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated param value count" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    // missing param value count

    const result = Bind.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated param value length" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    try payload.writer.writeInt(i16, 1, .big); // 1 param value
    // missing param value length

    const result = Bind.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated param value data" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    try payload.writer.writeInt(i16, 1, .big); // 1 param value
    try payload.writer.writeInt(i32, 10, .big); // length 10
    try payload.writer.writeAll("short"); // only 5 bytes

    const result = Bind.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - NULL param value" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    try payload.writer.writeInt(i16, 1, .big); // 1 param value
    try payload.writer.writeInt(i32, -1, .big); // NULL value
    try payload.writer.writeInt(i16, 1, .big); // 1 result format
    try payload.writer.writeInt(i16, 0, .big); // text format

    const bind_msg = try Bind.parse(payload.written(), allocator);
    defer bind_msg.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), bind_msg.param_values.len);
    // NULL represented as empty slice
    try std.testing.expectEqual(null, bind_msg.param_values[0]);
}

test "Bind message - truncated result format count" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    try payload.writer.writeInt(i16, 1, .big); // 1 param value
    try payload.writer.writeInt(i32, 2, .big); // length
    try payload.writer.writeAll("42");
    // missing result format count

    const result = Bind.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Bind message - truncated result formats" {
    const allocator = std.testing.allocator;
    var payload: std.Io.Writer.Allocating = .init(allocator);
    defer payload.deinit();

    try payload.writer.writeAll("portal1\x00");
    try payload.writer.writeAll("stmt1\x00");
    try payload.writer.writeInt(i16, 1, .big); // 1 format
    try payload.writer.writeInt(i16, 0, .big); // text format
    try payload.writer.writeInt(i16, 1, .big); // 1 param value
    try payload.writer.writeInt(i32, 2, .big); // length
    try payload.writer.writeAll("42");
    try payload.writer.writeInt(i16, 2, .big); // claims 2 result formats
    try payload.writer.writeInt(i16, 0, .big); // only 1 format

    const result = Bind.parse(payload.written(), allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "readMessage - invalid length (too small)" {
    const allocator = std.testing.allocator;

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try buf.writer.writeByte('Q');
    try buf.writer.writeInt(i32, 3, .big); // invalid: less than 4

    var reader: std.Io.Reader = .fixed(buf.written());
    const result = readMessage(&reader, allocator);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "readMessage - unexpected EOF" {
    const allocator = std.testing.allocator;

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try buf.writer.writeByte('Q');
    try buf.writer.writeInt(i32, 100, .big); // claims 100 bytes
    try buf.writer.writeAll("short"); // only 5 bytes

    var reader: std.Io.Reader = .fixed(buf.written());
    const result = readMessage(&reader, allocator);
    try std.testing.expectError(error.UnexpectedEof, result);
}

test "Authentication message - with salt" {
    const allocator = std.testing.allocator;
    const auth = Authentication{
        .auth_type = .md5_password,
        .salt = [4]u8{ 0x12, 0x34, 0x56, 0x78 },
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try auth.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'R'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 12), len);
    const auth_type = std.mem.readInt(i32, buf.written()[5..9], .big);
    try std.testing.expectEqual(@as(i32, 5), auth_type); // MD5
    try std.testing.expectEqual([4]u8{ 0x12, 0x34, 0x56, 0x78 }, buf.written()[9..13].*);
}

test "Authentication message - without salt" {
    const allocator = std.testing.allocator;
    const auth = Authentication{
        .auth_type = .ok,
        .salt = null,
    };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try auth.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'R'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 8), len);
    const auth_type = std.mem.readInt(i32, buf.written()[5..9], .big);
    try std.testing.expectEqual(@as(i32, 0), auth_type); // OK
}

test "DataRow - empty columns" {
    const allocator = std.testing.allocator;
    const data_row = DataRow{ .columns = &.{} };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try data_row.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'D'), buf.written()[0]);
    const col_count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 0), col_count);
}

test "RowDescription - zero fields" {
    const allocator = std.testing.allocator;
    const row_desc = RowDescription{ .fields = &[_]RowDescription.Field{} };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try row_desc.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'T'), buf.written()[0]);
    const field_count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 0), field_count);
}

test "ErrorResponse - empty fields" {
    const allocator = std.testing.allocator;
    const err_resp = ErrorResponse{ .fields = &[_]ErrorResponse.Field{} };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try err_resp.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'E'), buf.written()[0]);
    // Should have final terminator
    try std.testing.expectEqual(@as(u8, 0), buf.written()[buf.written().len - 1]);
}

test "Query write - empty query string" {
    const allocator = std.testing.allocator;
    const query = Query{ .query = "" };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try query.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'Q'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 5), len); // 4 + 1 (null terminator only)
}

test "CommandComplete - empty tag" {
    const allocator = std.testing.allocator;
    const cmd_complete = CommandComplete{ .tag = "" };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try cmd_complete.write(&buf.writer);

    try std.testing.expectEqual(@as(u8, 'C'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 5), len); // 4 + 1 (null terminator only)
}

test "Startup message parsing" {
    const allocator = std.testing.allocator;

    // Build a startup message payload
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    // Protocol version 3.0 = 196608 (0x00030000)
    try buf.writer.writeInt(i32, 196608, .big);
    // user=alice\0database=testdb\0application_name=psql\0\0
    try buf.writer.writeAll(
        "user\x00alice\x00database\x00testdb\x00application_name\x00psql\x00\x00",
    );

    var startup = try Startup.parse(buf.written(), allocator);
    defer startup.deinit(allocator);

    try std.testing.expectEqual(@as(i32, 196608), startup.protocol_version);
    try std.testing.expectEqualStrings("alice", startup.user);
    try std.testing.expectEqualStrings("testdb", startup.database);
    try std.testing.expectEqualStrings("psql", startup.params.get("application_name").?);
}

test "Startup message - missing user" {
    const allocator = std.testing.allocator;

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try buf.writer.writeInt(i32, 196608, .big);
    try buf.writer.writeAll("database\x00testdb\x00\x00");

    const result = Startup.parse(buf.written(), allocator);
    try std.testing.expectError(error.MissingUser, result);
}

test "Startup message - user without database uses user as database" {
    const allocator = std.testing.allocator;

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try buf.writer.writeInt(i32, 196608, .big);
    try buf.writer.writeAll("user\x00alice\x00\x00");

    var startup = try Startup.parse(buf.written(), allocator);
    defer startup.deinit(allocator);

    try std.testing.expectEqualStrings("alice", startup.user);
    try std.testing.expectEqualStrings("alice", startup.database); // Falls back to user
}

test "PasswordMessage parsing" {
    const payload = "secret\x00";
    const pwd_msg = try PasswordMessage.parse(payload);
    try std.testing.expectEqualStrings("secret", pwd_msg.password);
}

test "PasswordMessage - empty password" {
    const payload = "\x00";
    const pwd_msg = try PasswordMessage.parse(payload);
    try std.testing.expectEqualStrings("", pwd_msg.password);
}

test "PasswordMessage - missing null terminator" {
    const payload = "secret";
    const result = PasswordMessage.parse(payload);
    try std.testing.expectError(error.InvalidMessage, result);
}

// ── Describe, ParameterDescription, NoData Tests ───────────────

test "Describe.parse - statement target" {
    const allocator = std.testing.allocator;

    // Payload: 'S' + "stmt1\0"
    var payload = std.ArrayListUnmanaged(u8).empty;
    defer payload.deinit(allocator);

    try payload.append(allocator, 'S');
    try payload.appendSlice(allocator, "stmt1\x00");

    const describe = try Describe.parse(payload.items);
    try std.testing.expectEqual(@as(u8, 'S'), describe.target_type);
    try std.testing.expectEqualStrings("stmt1", describe.name);
}

test "Describe.parse - portal target" {
    const allocator = std.testing.allocator;

    // Payload: 'P' + "portal1\0"
    var payload = std.ArrayListUnmanaged(u8).empty;
    defer payload.deinit(allocator);

    try payload.append(allocator, 'P');
    try payload.appendSlice(allocator, "portal1\x00");

    const describe = try Describe.parse(payload.items);
    try std.testing.expectEqual(@as(u8, 'P'), describe.target_type);
    try std.testing.expectEqualStrings("portal1", describe.name);
}

test "Describe.parse - unnamed statement (empty name)" {
    const payload = "S\x00";
    const describe = try Describe.parse(payload);
    try std.testing.expectEqual(@as(u8, 'S'), describe.target_type);
    try std.testing.expectEqual(@as(usize, 0), describe.name.len);
}

test "Describe.parse - truncated (missing null terminator)" {
    const payload = "Sstmt1"; // missing null terminator
    const result = Describe.parse(payload);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Describe.parse - truncated (too short)" {
    const payload = "";
    const result = Describe.parse(payload);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "Describe.parse - invalid target type" {
    const payload = "X\x00"; // 'X' is not 'S' or 'P'
    const result = Describe.parse(payload);
    try std.testing.expectError(error.InvalidMessage, result);
}

test "ParameterDescription.write - zero parameters" {
    const allocator = std.testing.allocator;

    const param_desc = ParameterDescription{ .param_types = &.{} };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try param_desc.write(&buf.writer);

    // Expected: 't' + length(4) + count(0) = 6 bytes
    try std.testing.expectEqual(@as(u8, 't'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 6), len); // 4 + 2 (count only)
    const count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 0), count);
}

test "ParameterDescription.write - single parameter" {
    const allocator = std.testing.allocator;

    const param_types = [_]i32{23}; // INT4 OID
    const param_desc = ParameterDescription{ .param_types = &param_types };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try param_desc.write(&buf.writer);

    // Expected: 't' + length(4) + count(1) + oid(23) = 11 bytes
    try std.testing.expectEqual(@as(u8, 't'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 10), len); // 4 + 2 + 4
    const count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 1), count);
    const oid = std.mem.readInt(i32, buf.written()[7..11], .big);
    try std.testing.expectEqual(@as(i32, 23), oid);
}

test "ParameterDescription.write - multiple parameters" {
    const allocator = std.testing.allocator;

    const param_types = [_]i32{ 23, 25, 16 }; // INT4, TEXT, BOOL
    const param_desc = ParameterDescription{ .param_types = &param_types };

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try param_desc.write(&buf.writer);

    // Parse and verify
    try std.testing.expectEqual(@as(u8, 't'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 18), len); // 4 + 2 + 4*3
    const count = std.mem.readInt(i16, buf.written()[5..7], .big);
    try std.testing.expectEqual(@as(i16, 3), count);

    const oid1 = std.mem.readInt(i32, buf.written()[7..11], .big);
    const oid2 = std.mem.readInt(i32, buf.written()[11..15], .big);
    const oid3 = std.mem.readInt(i32, buf.written()[15..19], .big);
    try std.testing.expectEqual(@as(i32, 23), oid1);
    try std.testing.expectEqual(@as(i32, 25), oid2);
    try std.testing.expectEqual(@as(i32, 16), oid3);
}

test "NoData.write - produces correct 5-byte message" {
    const allocator = std.testing.allocator;

    const no_data = NoData{};

    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();

    try no_data.write(&buf.writer);

    // Expected: 'n' + length(4) = 5 bytes total
    try std.testing.expectEqual(@as(usize, 5), buf.written().len);
    try std.testing.expectEqual(@as(u8, 'n'), buf.written()[0]);
    const len = std.mem.readInt(i32, buf.written()[1..5], .big);
    try std.testing.expectEqual(@as(i32, 4), len); // length field only
}

test "Close message distinguishes Describe from Close (sanity check)" {
    const allocator = std.testing.allocator;

    // Close is 'C' + 'S'/'P' + name
    var close_payload = std.ArrayListUnmanaged(u8).empty;
    defer close_payload.deinit(allocator);
    try close_payload.append(allocator, 'S');
    try close_payload.appendSlice(allocator, "stmt1\x00");

    // Describe is 'D' but payload is 'S' + name (no Close prefix)
    var describe_payload = std.ArrayListUnmanaged(u8).empty;
    defer describe_payload.deinit(allocator);
    try describe_payload.append(allocator, 'S');
    try describe_payload.appendSlice(allocator, "stmt1\x00");

    // Both should parse (Close.parse and Describe.parse are different)
    const close = try Close.parse(close_payload.items);
    try std.testing.expectEqual(@as(u8, 'S'), close.close_type);
    try std.testing.expectEqualStrings("stmt1", close.name);

    const describe = try Describe.parse(describe_payload.items);
    try std.testing.expectEqual(@as(u8, 'S'), describe.target_type);
    try std.testing.expectEqualStrings("stmt1", describe.name);
}

test "a message of many pieces is whole, and a length without bytes costs no memory" {
    const allocator = std.testing.allocator;
    const size = 200_000;
    const bytes = try allocator.alloc(u8, 5 + size);
    defer allocator.free(bytes);
    for (bytes, 0..) |*byte, i| byte.* = @truncate(i * 7);
    bytes[0] = 'd';
    std.mem.writeInt(i32, bytes[1..5], size + 4, .big);
    var whole: std.Io.Reader = .fixed(bytes);
    const message = try readMessage(&whole, allocator);
    defer allocator.free(message.payload);
    try std.testing.expectEqualSlices(u8, bytes[5..], message.payload);

    var buffer: [100_000]u8 = undefined;
    var little: std.heap.FixedBufferAllocator = .init(&buffer);
    var no_bytes: std.Io.Reader = .fixed("Q\x3f\xff\xff\xff");
    const missing = readMessage(&no_bytes, little.allocator());
    try std.testing.expectError(error.UnexpectedEof, missing);
    var too_long: std.Io.Reader = .fixed("\x00\x00\x27\x15");
    const refused = readStartupMessage(&too_long, allocator);
    try std.testing.expectError(error.InvalidMessage, refused);
}
