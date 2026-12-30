//! What a failed statement tells its user: a SQLSTATE of PostgreSQL and a sentence.
//! The shell, the TUI and the server say the same.

const std = @import("std");
const assert = std.debug.assert;
const Writer = std.Io.Writer;

pub const Failure = struct {
    /// The code that drivers and applications look at, as in PostgreSQL.
    sqlstate: *const [5:0]u8,
    message: []const u8,
    /// The byte of the statement where the mistake is, if one place has it.
    position: ?usize = null,
    /// More about it, such as the values that are there twice. Empty if there is no more.
    detail: []const u8 = "",
    /// What the user can do about it. Empty if nothing comes to mind.
    hint: []const u8 = "",
    /// Where it happened, if that is not a place in the statement. Empty otherwise.
    context: []const u8 = "",
    /// What of the database the statement would have broken, for programs.
    object: Object = .{},
};

/// The names are empty where they say nothing.
pub const Object = struct {
    table: []const u8 = "",
    column: []const u8 = "",
    constraint: []const u8 = "",
};

/// What is known of the last statement that failed, such as the name that does not exist and where
/// the statement has it. The error alone says only that there is one.
pub const Detail = struct {
    /// Another error than this one came from somewhere else.
    err: ?anyerror = null,
    sqlstate: [5:0]u8 = "XX000".*,
    position: ?usize = null,
    text: [512]u8 = undefined,
    text_len: usize = 0,
    /// The other texts of the failure. They are in `room`, because a `Detail` can be copied.
    explanation: Part = .{},
    hint: Part = .{},
    table: Part = .{},
    column: Part = .{},
    constraint: Part = .{},
    room: [1024]u8 = undefined,
    room_len: usize = 0,
    /// Lines that say where it happened, the innermost place first.
    context: [2048]u8 = undefined,
    context_len: usize = 0,

    const Part = struct { start: usize = 0, len: usize = 0 };

    /// A message that is longer than the room for it ends early.
    pub fn set(
        self: *Detail,
        err: anyerror,
        sqlstate: *const [5:0]u8,
        position: ?usize,
        comptime format: []const u8,
        args: anytype,
    ) void {
        var writer: Writer = .fixed(&self.text);
        const is_whole = if (writer.print(format, args)) |_| true else |_| false;
        const text = writer.buffered();
        self.text_len = if (is_whole) text.len else wholeCharacters(text);
        assert(self.text_len > 0);
        self.err = known(err);
        self.sqlstate = sqlstate.*;
        self.position = position;
        self.explanation = .{};
        self.hint = .{};
        self.context_len = 0;
        self.table = .{};
        self.column = .{};
        self.constraint = .{};
        self.room_len = 0;
    }

    /// The rows have another name for one of the errors than the statements.
    fn known(err: anyerror) anyerror {
        return if (err == error.TypeError) error.TypeMismatch else err;
    }

    /// Whether the last `set` was about this error.
    pub fn isAbout(self: *const Detail, err: anyerror) bool {
        return self.err != null and self.err.? == known(err);
    }

    /// What the failure of the last `set` was about.
    pub fn about(self: *Detail, object: Object) void {
        self.table = self.keep("{s}", .{object.table});
        self.column = self.keep("{s}", .{object.column});
        self.constraint = self.keep("{s}", .{object.constraint});
    }

    /// The failure goes on with another error, because where it goes has not the one that it had.
    pub fn rename(self: *Detail, from: anyerror, to: anyerror) void {
        if (self.err != null and self.err.? == from) self.err = to;
    }

    pub fn explain(self: *Detail, comptime format: []const u8, args: anytype) void {
        self.explanation = self.keep(format, args);
    }

    pub fn suggest(self: *Detail, comptime format: []const u8, args: anytype) void {
        self.hint = self.keep(format, args);
    }

    /// The place of the mistake is one in a part of the statement, which begins at `start`. Make it
    /// one in the statement. If `start` is null, the part does not come from there.
    pub fn moveBy(self: *Detail, start: ?usize) void {
        const position = self.position orelse return;
        self.position = if (start) |first| first + position else null;
    }

    /// Say where it happened, behind the places that are there already. One that there is no room
    /// for is left out.
    pub fn place(self: *Detail, comptime format: []const u8, args: anytype) void {
        const room = self.context[self.context_len..];
        const separator = if (self.context_len > 0) "\n" else "";
        const text = std.fmt.bufPrint(room, "{s}" ++ format, .{separator} ++ args) catch return;
        self.context_len += text.len;
    }

    /// Empty if there is no room for all of it.
    fn keep(self: *Detail, comptime format: []const u8, args: anytype) Part {
        const start = self.room_len;
        const text = std.fmt.bufPrint(self.room[start..], format, args) catch return .{};
        self.room_len += text.len;
        return .{ .start = start, .len = text.len };
    }

    fn textOf(self: *const Detail, part: Part) []const u8 {
        return self.room[part.start..][0..part.len];
    }

    /// What to tell the user about `err`, which a statement has just returned.
    pub fn failure(self: *const Detail, err: anyerror) Failure {
        if (!self.isAbout(err)) return describe(err);
        return .{
            .sqlstate = &self.sqlstate,
            .message = self.text[0..self.text_len],
            .position = self.position,
            .detail = self.textOf(self.explanation),
            .hint = self.textOf(self.hint),
            .context = self.context[0..self.context_len],
            .object = .{
                .table = self.textOf(self.table),
                .column = self.textOf(self.column),
                .constraint = self.textOf(self.constraint),
            },
        };
    }
};

/// The length of `text` without the last character, of which a part can be missing.
fn wholeCharacters(text: []const u8) usize {
    var len = text.len;
    while (len > 0) {
        len -= 1;
        if (!isContinuation(text[len])) break;
    }
    return len;
}

/// The start of a text of the user, which can be as long as it wants, for a message of one line.
pub fn shortened(text: []const u8) []const u8 {
    const line = text[0 .. std.mem.findScalar(u8, text, '\n') orelse text.len];
    return line[0..after(line, 0, 40)];
}

/// The whole characters in the first `bytes_max` bytes.
pub fn clipped(text: []const u8, bytes_max: usize) []const u8 {
    if (text.len <= bytes_max) return text;
    var end = bytes_max;
    while (end > 0 and isContinuation(text[end])) end -= 1;
    return text[0..end];
}

/// The byte of `statement` where `name` begins, or null if it is no part of it. The names of a
/// parsed statement are parts of its text, and so are its literals, but without their quotes.
pub fn positionOf(statement: []const u8, name: []const u8) ?usize {
    if (name.len == 0) return null;
    const start = @intFromPtr(statement.ptr);
    const address = @intFromPtr(name.ptr);
    if (address < start or address + name.len > start + statement.len) return null;
    const position = address - start;
    const is_literal = position > 0 and statement[position - 1] == '\'';
    return if (is_literal) position - 1 else position;
}

/// Writes the line of `statement` that has a mistake at the byte `position`, and under it a mark
/// below the place, as psql does.
pub fn writePlace(writer: *Writer, statement: []const u8, position: usize) Writer.Error!void {
    assert(position <= statement.len);
    const line_number = 1 + std.mem.countScalar(u8, statement[0..position], '\n');
    const line_start = if (std.mem.findScalarLast(u8, statement[0..position], '\n')) |newline|
        newline + 1
    else
        0;
    const line_end = std.mem.findScalarPos(u8, statement, position, '\n') orelse statement.len;

    // Of a long line, only the text around the place.
    const start = @max(line_start, before(statement, position, 50));
    const end = @min(line_end, after(statement, position, 30));
    const dots = "...";
    var buffer: [32]u8 = undefined;
    // SAFETY: the number has 20 digits at most.
    const label = std.fmt.bufPrint(&buffer, "LINE {d}: ", .{line_number}) catch unreachable;
    try writer.writeAll(label);
    if (start > line_start) try writer.writeAll(dots);
    try writeInOneLine(writer, statement[start..end]);
    if (end < line_end) try writer.writeAll(dots);
    try writer.writeByte('\n');
    const indent = label.len + @as(usize, if (start > line_start) dots.len else 0);
    try writer.splatByteAll(' ', indent + columnsOf(statement[start..position]));
    try writer.writeAll("^\n");
}

/// Where the last `count` characters before `position` begin.
fn before(text: []const u8, position: usize, count: usize) usize {
    var start = position;
    for (0..count) |_| {
        if (start == 0) break;
        start -= 1;
        while (start > 0 and isContinuation(text[start])) start -= 1;
    }
    return start;
}

/// Where the first `count` characters from `position` on end.
fn after(text: []const u8, position: usize, count: usize) usize {
    var end = position;
    for (0..count) |_| {
        if (end == text.len) break;
        end += 1;
        while (end < text.len and isContinuation(text[end])) end += 1;
    }
    return end;
}

/// Tabs and other control characters would move the mark to another place.
fn writeInOneLine(writer: *Writer, text: []const u8) Writer.Error!void {
    for (text) |byte| try writer.writeByte(if (std.ascii.isControl(byte)) ' ' else byte);
}

/// How many columns of a terminal a text takes. The characters of Korean, Chinese and Japanese
/// take two.
fn columnsOf(text: []const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        const len = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        const end = @min(text.len, i + len);
        const character = std.unicode.utf8Decode(text[i..end]) catch 0;
        count += if (isWide(character)) 2 else 1;
        i = end;
    }
    return count;
}

fn isWide(character: u21) bool {
    return switch (character) {
        0x1100...0x115F, // Hangul Jamo
        0x2E80...0x303E, // Radicals, punctuation
        0x3041...0xA4CF, // Kana, Han
        0xAC00...0xD7A3, // Hangul
        0xF900...0xFAFF, // Han
        0xFE30...0xFE6F,
        0xFF00...0xFF60, // Wide forms of Latin letters
        0xFFE0...0xFFE6,
        0x1F300...0x1F64F, // Pictures
        0x1F900...0x1F9FF,
        0x20000...0x3FFFD, // Han
        => true,
        else => false,
    };
}

/// Whether a byte belongs to the character before it, in UTF-8.
fn isContinuation(byte: u8) bool {
    return byte & 0xC0 == 0x80;
}

pub fn describe(err: anyerror) Failure {
    const failure = describeStatement(err) orelse describeConstraint(err) orelse
        describeTransaction(err) orelse describeSetting(err) orelse describeClient(err) orelse
        describeGroup(err) orelse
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
        error.FunctionFailed => .{ .sqlstate = "P0001", .message = "a function has failed" },
        error.ViewNotFilled => .{ .sqlstate = "55000", .message = "the view has no rows yet" },
        error.PermissionDenied => .{ .sqlstate = "42501", .message = "permission denied" },
        error.Stopped => .{ .sqlstate = "57014", .message = "the statement had to stop" },
        error.InvalidValue => .{ .sqlstate = "22P02", .message = "invalid text for the type" },
        error.InvalidCsv => .{
            .sqlstate = "22P04",
            .message = "the CSV has a quote without an end or a wrong number of fields in a row",
        },
        error.InvalidPattern => .{ .sqlstate = "2201B", .message = "the pattern is not valid" },
        error.InvalidSearchText => .{
            .sqlstate = "42601",
            .message = "syntax error in the text of a tsvector or tsquery",
        },
        error.UnknownSearchConfig => .{
            .sqlstate = "42704",
            .message = "text search configuration does not exist: there are simple and english",
        },
        error.UnknownTimeZone => .{
            .sqlstate = "22023",
            .message = "time zone not recognized: pg_timezone_names has all of them",
        },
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

/// The errors of constraints, and of a statement that runs.
fn describeConstraint(err: anyerror) ?Failure {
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
            .message = "tuple to be updated was already modified by an operation triggered by " ++
                "the current command",
        },
        error.StackTooDeep => .{
            .sqlstate = "54001",
            .message = "stack depth limit exceeded",
        },
        error.CardinalityViolation => .{
            .sqlstate = "21000",
            .message = "more than one row returned by a subquery used as an expression",
        },
        error.RecursionTooLong => .{
            .sqlstate = "54000",
            .message = "a query of WITH RECURSIVE has too many rows, or no end",
        },
        error.DefinitionTooLarge => .{
            .sqlstate = "54000",
            .message = "the definition is too large: a name, an expression or a list is too long",
        },
        error.RlsPolicyViolation => .{
            .sqlstate = "42501",
            .message = "the row violates a row security policy",
        },
        else => null,
    };
}

/// The errors of transactions and storage.
fn describeTransaction(err: anyerror) ?Failure {
    return switch (err) {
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
            .message = "current transaction is aborted, commands ignored until end of " ++
                "transaction block",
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
        error.InvalidParameterName => .{
            .sqlstate = "42602",
            .message = "invalid configuration parameter name",
        },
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
            .message = @import("named_statement.zig").changed_text,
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
