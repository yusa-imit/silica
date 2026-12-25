//! What a connection keeps about its client: who it is and the runtime parameters.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Session state holds per-connection runtime parameters and settings
pub const SessionState = struct {
    /// Current user/role (empty for trust authentication)
    user: []const u8,
    /// Current database name
    database: []const u8,
    /// Schema search path (comma-separated, default "public")
    search_path: []const u8,
    /// Client encoding (default "UTF8")
    client_encoding: []const u8,
    /// Statement timeout in milliseconds (0 = disabled)
    statement_timeout: u32,
    /// Application name (for logging/monitoring)
    application_name: []const u8,
    allocator: Allocator,

    pub fn init(allocator: Allocator, user: []const u8, database: []const u8) !SessionState {
        return .{
            .user = try allocator.dupe(u8, user),
            .database = try allocator.dupe(u8, database),
            .search_path = try allocator.dupe(u8, "public"),
            .client_encoding = try allocator.dupe(u8, "UTF8"),
            .statement_timeout = 0,
            .application_name = try allocator.dupe(u8, "silica"),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SessionState) void {
        self.allocator.free(self.user);
        self.allocator.free(self.database);
        self.allocator.free(self.search_path);
        self.allocator.free(self.client_encoding);
        self.allocator.free(self.application_name);
    }

    /// Set a runtime parameter
    pub fn setParameter(self: *SessionState, name: []const u8, value: []const u8) !void {
        if (std.mem.eql(u8, name, "search_path")) {
            self.allocator.free(self.search_path);
            self.search_path = try self.allocator.dupe(u8, value);
        } else if (std.mem.eql(u8, name, "client_encoding")) {
            self.allocator.free(self.client_encoding);
            self.client_encoding = try self.allocator.dupe(u8, value);
        } else if (std.mem.eql(u8, name, "statement_timeout")) {
            self.statement_timeout = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, name, "application_name")) {
            self.allocator.free(self.application_name);
            self.application_name = try self.allocator.dupe(u8, value);
        }
        // Ignore unknown parameters for now
    }

    /// Get a runtime parameter
    pub fn getParameter(self: *const SessionState, name: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, "search_path")) {
            return self.search_path;
        } else if (std.mem.eql(u8, name, "client_encoding")) {
            return self.client_encoding;
        } else if (std.mem.eql(u8, name, "application_name")) {
            return self.application_name;
        }
        return null;
    }
};

test "SessionState - init with defaults" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "testuser", "testdb");
    defer session.deinit();

    try std.testing.expectEqualStrings("testuser", session.user);
    try std.testing.expectEqualStrings("testdb", session.database);
    try std.testing.expectEqualStrings("public", session.search_path);
    try std.testing.expectEqualStrings("UTF8", session.client_encoding);
    try std.testing.expectEqual(@as(u32, 0), session.statement_timeout);
    try std.testing.expectEqualStrings("silica", session.application_name);
}

test "SessionState - set search_path parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("search_path", "myschema,public");
    try std.testing.expectEqualStrings("myschema,public", session.search_path);
}

test "SessionState - set client_encoding parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("client_encoding", "LATIN1");
    try std.testing.expectEqualStrings("LATIN1", session.client_encoding);
}

test "SessionState - set statement_timeout parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("statement_timeout", "5000");
    try std.testing.expectEqual(@as(u32, 5000), session.statement_timeout);
}

test "SessionState - set application_name parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("application_name", "myapp");
    try std.testing.expectEqualStrings("myapp", session.application_name);
}

test "SessionState - get parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    try session.setParameter("search_path", "custom");

    const value = session.getParameter("search_path");
    try std.testing.expect(value != null);
    try std.testing.expectEqualStrings("custom", value.?);
}

test "SessionState - get unknown parameter" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    const value = session.getParameter("unknown_param");
    try std.testing.expect(value == null);
}

test "SessionState - set unknown parameter (ignored)" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // Should not error, just ignore
    try session.setParameter("unknown_param", "value");
}

test "SessionState - invalid statement_timeout value" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // Invalid timeout should return error
    const result = session.setParameter("statement_timeout", "not_a_number");
    try std.testing.expectError(error.InvalidCharacter, result);
}

test "SessionState - statement_timeout boundary values" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // Zero timeout (disabled)
    try session.setParameter("statement_timeout", "0");
    try std.testing.expectEqual(@as(u32, 0), session.statement_timeout);

    // Maximum valid timeout (u32 max)
    try session.setParameter("statement_timeout", "4294967295");
    try std.testing.expectEqual(@as(u32, 4294967295), session.statement_timeout);

    // Negative should error
    const result = session.setParameter("statement_timeout", "-1");
    try std.testing.expectError(error.Overflow, result);
}

test "SessionState - parameter case sensitivity" {
    const allocator = std.testing.allocator;

    var session = try SessionState.init(allocator, "user", "db");
    defer session.deinit();

    // All parameters should update (parameter names are currently case-sensitive in our
    // implementation)
    try session.setParameter("search_path", "public");
    try std.testing.expectEqualStrings("public", session.search_path);

    try session.setParameter("search_path", "schema1");
    try std.testing.expectEqualStrings("schema1", session.search_path);
}
