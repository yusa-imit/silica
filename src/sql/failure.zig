//! What a failed statement tells its user: a SQLSTATE of PostgreSQL and a sentence.
//! The shell, the TUI and the server say the same.

const std = @import("std");
const assert = std.debug.assert;

pub const Failure = struct {
    /// The code that drivers and applications look at, as in PostgreSQL.
    sqlstate: *const [5:0]u8,
    message: []const u8,
};

pub fn describe(err: anyerror) Failure {
    const failure = describeStatement(err) orelse describeTransaction(err) orelse
        describeSetting(err) orelse describeClient(err) orelse describeGroup(err) orelse
        Failure{ .sqlstate = "XX000", .message = "internal error" };
    assert(failure.message.len > 0);
    return failure;
}

/// The errors in a statement and in the values that it works with.
fn describeStatement(err: anyerror) ?Failure {
    return switch (err) {
        error.ParseError => .{ .sqlstate = "42601", .message = "syntax error" },
        error.AnalysisError => .{
            .sqlstate = "42000",
            .message = "the statement has a name that does not exist or types that do not fit",
        },
        error.PlanError => .{ .sqlstate = "0A000", .message = "the statement is not supported" },
        error.ExecutionError => .{ .sqlstate = "XX000", .message = "the statement failed" },
        error.UnsupportedExpression => .{
            .sqlstate = "0A000",
            .message = "the expression is not supported here",
        },
        error.TableNotFound => .{ .sqlstate = "42P01", .message = "table does not exist" },
        error.TableAlreadyExists => .{ .sqlstate = "42P07", .message = "table already exists" },
        error.ColumnNotFound => .{ .sqlstate = "42703", .message = "column does not exist" },
        error.IndexNotFound => .{ .sqlstate = "42704", .message = "index does not exist" },
        error.InvalidForeignKey => .{
            .sqlstate = "42830",
            .message = "a foreign key has to name all columns of a PRIMARY KEY or UNIQUE",
        },
        error.DependentObjects => .{
            .sqlstate = "2BP01",
            .message = "a foreign key of another table needs it",
        },
        error.ViewNotUpdatable => .{ .sqlstate = "55000", .message = "the view cannot be changed" },
        error.UnboundParameter => .{ .sqlstate = "42P02", .message = "a parameter has no value" },
        error.InvalidArgument => .{
            .sqlstate = "22023",
            .message = "the function has no value for this argument",
        },
        error.DivisionByZero => .{ .sqlstate = "22012", .message = "division by zero" },
        error.InvalidValue => .{ .sqlstate = "22P02", .message = "invalid text for the type" },
        error.InvalidCsv => .{
            .sqlstate = "22P04",
            .message = "the CSV has a quote without an end or a wrong number of fields in a row",
        },
        error.InvalidPattern => .{ .sqlstate = "2201B", .message = "the pattern is not valid" },
        error.UnsupportedPattern => .{
            .sqlstate = "0A000",
            .message = "the regular expression has a part that is not supported, or is too large",
        },
        error.ValueOutOfRange => .{
            .sqlstate = "22003",
            .message = "the value is too big or too long for the type",
        },
        error.TypeMismatch, error.TypeError => .{
            .sqlstate = "42804",
            .message = "the value has the wrong type",
        },
        else => null,
    };
}

/// The errors of constraints, transactions and storage.
fn describeTransaction(err: anyerror) ?Failure {
    return switch (err) {
        error.ConstraintViolation => .{
            .sqlstate = "23502",
            .message = "NULL in a column that is NOT NULL",
        },
        error.UniqueConstraintViolation, error.DuplicateKey => .{
            .sqlstate = "23505",
            .message = "the key exists already in a column that is UNIQUE",
        },
        error.CheckConstraintViolation => .{
            .sqlstate = "23514",
            .message = "the row violates a CHECK constraint",
        },
        error.ForeignKeyViolation => .{
            .sqlstate = "23503",
            .message = "a foreign key would name a row that is not there",
        },
        error.CheckOptionViolation => .{
            .sqlstate = "44000",
            .message = "the row violates the CHECK OPTION of the view",
        },
        error.GeneratedColumnViolation => .{
            .sqlstate = "428C9",
            .message = "a generated column takes no value",
        },
        error.TriggeredDataChange => .{
            .sqlstate = "27000",
            .message = "a trigger has changed the row already",
        },
        error.CardinalityViolation => .{
            .sqlstate = "21000",
            .message = "more than one row where only one can be",
        },
        error.RecursionTooLong => .{
            .sqlstate = "54000",
            .message = "a query of WITH RECURSIVE has too many rows, or no end",
        },
        error.RlsPolicyViolation => .{
            .sqlstate = "42501",
            .message = "the row violates a row security policy",
        },
        error.NoActiveTransaction => .{ .sqlstate = "25P01", .message = "no transaction is open" },
        error.SavepointNotFound => .{ .sqlstate = "3B001", .message = "savepoint does not exist" },
        error.SerializationFailure => .{
            .sqlstate = "40001",
            .message = "another transaction changed the same data, run this one again",
        },
        error.DeadlockDetected => .{ .sqlstate = "40P01", .message = "deadlock detected" },
        error.LockConflict => .{
            .sqlstate = "55P03",
            .message = "another transaction holds the lock",
        },
        error.TransactionAborted => .{
            .sqlstate = "25P02",
            .message = "an error has ended the transaction, only ROLLBACK is left",
        },
        error.TransactionError => .{ .sqlstate = "25000", .message = "the transaction failed" },
        error.StorageError => .{
            .sqlstate = "58030",
            .message = "reading or writing the database file failed",
        },
        error.OutOfMemory => .{ .sqlstate = "53200", .message = "out of memory" },
        else => null,
    };
}

/// The errors of settings, those of a transaction included.
fn describeSetting(err: anyerror) ?Failure {
    return switch (err) {
        error.UnknownParameter => .{ .sqlstate = "42704", .message = "setting does not exist" },
        error.InvalidParameterValue => .{
            .sqlstate = "22023",
            .message = "the setting cannot have this value",
        },
        error.FixedParameter => .{
            .sqlstate = "55P02",
            .message = "the setting cannot be changed",
        },
        error.TransactionInProgress => .{
            .sqlstate = "25001",
            .message = "not possible in a transaction, or not after its first query",
        },
        error.ReadOnlyTransaction => .{
            .sqlstate = "25006",
            .message = "the transaction can only read",
        },
        else => null,
    };
}

/// The errors that only a client of the server can see.
fn describeClient(err: anyerror) ?Failure {
    return switch (err) {
        error.StatementNotFound => .{
            .sqlstate = "26000",
            .message = "prepared statement does not exist",
        },
        error.PortalNotFound => .{ .sqlstate = "34000", .message = "portal does not exist" },
        error.PortalDone => .{ .sqlstate = "55000", .message = "the portal has run already" },
        error.ParameterCountMismatch => .{
            .sqlstate = "07001",
            .message = "wrong number of parameters",
        },
        error.StatementExists => .{
            .sqlstate = "42P05",
            .message = "a prepared statement has that name already",
        },
        error.PortalExists => .{ .sqlstate = "42P03", .message = "a portal has that name already" },
        error.UnsupportedBinaryType => .{
            .sqlstate = "0A000",
            .message = "the binary format of the type is not supported",
        },
        error.InvalidBinaryValue => .{
            .sqlstate = "22P03",
            .message = "the binary value does not fit its type",
        },
        error.InvalidEncoding => .{
            .sqlstate = "22021",
            .message = "the text is not UTF-8 or has a zero byte",
        },
        error.UnexpectedRows => .{
            .sqlstate = "0A000",
            .message = "the columns of the result have changed since the statement was prepared",
        },
        error.InvalidMessage, error.UnsupportedMessage => .{
            .sqlstate = "08P01",
            .message = "the message is not valid or not supported",
        },
        else => null,
    };
}

/// The errors of a server that is one of a group (`src/server/group.zig`).
fn describeGroup(err: anyerror) ?Failure {
    return switch (err) {
        error.NotLeader => .{
            .sqlstate = "57P01",
            .message = "this server does not lead its group, connect to the one that does",
        },
        error.CommitLost => .{
            .sqlstate = "40001",
            .message = "another server leads now and does not have the transaction, repeat it",
        },
        error.CommitUnknown => .{
            .sqlstate = "08007",
            .message = "another server leads now, and may have the transaction or not",
        },
        error.TransactionTooLarge => .{
            .sqlstate = "54000",
            .message = "the transaction has changed more than raft-log-size allows",
        },
        error.NotInGroup => .{
            .sqlstate = "55000",
            .message = "the server is not one of a group",
        },
        error.InvalidNodes, error.InvalidNumber => .{
            .sqlstate = "22023",
            .message = "a server has to be written like this: 4=10.0.0.4:5433",
        },
        error.TooManyNodes => .{ .sqlstate = "54000", .message = "the group has no room for more" },
        error.AddressTaken => .{
            .sqlstate = "42710",
            .message = "another server of the group has this address",
        },
        error.NumberUsed => .{
            .sqlstate = "42710",
            .message = "a new server needs a number that is higher than all before",
        },
        error.NodeLeaving => .{ .sqlstate = "55000", .message = "the server is about to go" },
        error.UnknownNode => .{ .sqlstate = "42704", .message = "the group has no such server" },
        error.NoMajority => .{
            .sqlstate = "55000",
            .message = "without it, most of the servers that stay would not be there",
        },
        error.Timeout => .{
            .sqlstate = "55P03",
            .message = "another transaction did not end in time",
        },
        error.StorageFailed => .{
            .sqlstate = "58030",
            .message = "reading or writing the database file failed",
        },
        else => null,
    };
}

test "an error has the code of PostgreSQL" {
    const expected = [_]struct { anyerror, []const u8 }{
        .{ error.ParseError, "42601" },
        .{ error.TableNotFound, "42P01" },
        .{ error.TableAlreadyExists, "42P07" },
        .{ error.ColumnNotFound, "42703" },
        .{ error.DivisionByZero, "22012" },
        .{ error.InvalidValue, "22P02" },
        .{ error.UniqueConstraintViolation, "23505" },
        .{ error.DuplicateKey, "23505" },
        .{ error.ForeignKeyViolation, "23503" },
        .{ error.InvalidForeignKey, "42830" },
        .{ error.DependentObjects, "2BP01" },
        .{ error.SerializationFailure, "40001" },
        .{ error.DeadlockDetected, "40P01" },
        .{ error.OutOfMemory, "53200" },
        .{ error.StatementNotFound, "26000" },
        .{ error.PortalNotFound, "34000" },
        .{ error.PortalDone, "55000" },
        .{ error.ParameterCountMismatch, "07001" },
        .{ error.CommitUnknown, "08007" },
        .{ error.Unexpected, "XX000" },
    };
    for (expected) |pair| try std.testing.expectEqualStrings(pair[1], describe(pair[0]).sqlstate);
}
