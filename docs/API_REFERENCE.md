# Silica API Reference

A program in Zig can have a database in itself, without a server.
[Getting Started](GETTING_STARTED.md#in-a-program) shows how to begin, and this page has the functions. The code here
is a part of [`examples/api.zig`](../examples/api.zig), which the tests run. Other languages use the
[server](GETTING_STARTED.md#the-server).

## Table of Contents

- [Opening a Database](#opening-a-database)
- [Statements](#statements)
- [Values](#values)
- [Prepared Statements](#prepared-statements)
- [Transactions](#transactions)
- [Threads and Sessions](#threads-and-sessions)
- [Copies and COPY](#copies-and-copy)
- [Notifications](#notifications)
- [Errors](#errors)

`silica.testing` is for your tests: see [Test Your Program Against Power Cuts](CRASH_TESTS.md). What the module has
besides it and `Database`, `OpenOptions`, `PreparedStatement`, `QueryResult`, `Row`, `Value` and `version` are its own
parts, which change from one version to the next.

---

## Opening a Database

```zig signature
pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8, options: OpenOptions) !Database
pub fn close(self: *Database) void
```

`open` makes the file if there is none. The path `:memory:` gives a database that ends with `close`. The program gets an
`io` from `main(init: std.process.Init)` as `init.io`; it has to stay until `close`, and so has the allocator.

| Option | Default | Meaning |
|---|---|---|
| `page_size` | 4096 | Bytes of a page of a new file, a power of two from 512 to 65536. An entry of an index has room in half of one |
| `cache_size` | 2000 | How many pages stay in memory, 8 MB. A transaction keeps as many changed ones there |
| `wal_mode` | `true` | Whether a commit waits for the disk: see [What a Commit Promises](../README.md#what-a-commit-promises) |
| `full_fsync` | `false` | Whether it waits for the cache of the drive too, on macOS |
| `exclusive` | `true` | Whether `open` fails if the file is open already. If all of a process say `false`, they share it |
| `write_back_pages` | 1000 | How many changed pages can be in the log until a commit copies them to the file, while others go on writing |
| `lock_timeout_ms` | `null` | How long a change waits for the transaction of another session: what `silica.conf` says, or 5 seconds |
| `has_stored_settings` | `true` | The session begins with what [ALTER ROLE and ALTER DATABASE](CONFIGURATION.md#the-statements) have stored |
| `environ_map` | `null` | Finds `~/.config/silica/silica.conf`. Pass `init.environ_map` if the program wants it |

It fails with `error.FileLocked` if the file is open already, with `error.InvalidMagic` or `error.Corrupted` if it is no
database or a damaged one, with `error.UnsupportedVersion` if a newer Silica has written it, and with the errors of the
file system.

`close` takes back a transaction that is open. The last session copies the log to the file and deletes it. If that
fails, for example because the disk is full, the log stays, and the next `open` does it.

Calls on a `Database` do not return `error.Canceled`. When the task that calls is canceled, the statement or the commit
finishes first, and the task sees the request at its next point of cancelation.

## Statements

```zig signature
pub fn exec(self: *Database, sql: []const u8) EngineError!QueryResult

pub const QueryResult = struct {
    rows: ?RowIterator, // of a statement that gives rows
    rows_affected: u64, // of one that changes some
    message: []const u8, // such as "CREATE TABLE"
    pub fn close(self: *QueryResult, allocator: Allocator) void
};
pub const Row = struct { columns: []const []const u8, values: []Value };
```

`exec` runs one statement. `close` its result with the allocator of the database, also if it has no rows. Values belong
into [parameters](#prepared-statements) and never into the text of the statement.

```zig
/// Prints each row of a query with the names of its columns.
fn printRows(gpa: std.mem.Allocator, db: *silica.Database, sql: []const u8, out: *std.Io.Writer) !void {
    var result = try db.exec(sql);
    defer result.close(gpa);
    const rows = result.rows orelse return out.print("{d} rows changed\n", .{result.rows_affected});
    while (try rows.next()) |next| {
        var row = next;
        defer row.deinit();
        for (row.columns, row.values) |name, value| {
            try out.print("{s} = ", .{name});
            try printValue(value, out);
            try out.writeAll("\n");
        }
    }
}
```

The rows are read from the file one after the other, so a large result does not have to fit into memory. `next` can
fail too, for example at a division by zero in the hundredth row. A row and its values are gone after `deinit` and
after the next `next`: copy what has to stay.

`db.notices.items` has what the statement has told on the way, such as `relation "users" already exists, skipping`.

## Values

`Value` is a union with a field for each kind of type:

| Field | Of | What it is |
|---|---|---|
| `.null_value` | all types | NULL |
| `.integer` | SMALLINT, INTEGER, BIGINT | An `i64` |
| `.real` | REAL, DOUBLE PRECISION | An `f64` |
| `.numeric` | NUMERIC | `value`, an `i128`, and `scale`: 123.45 is 12345 with the scale 2 |
| `.text` | TEXT, VARCHAR, CHAR | UTF-8. `.citext` for CITEXT |
| `.blob` | BLOB, BYTEA | Bytes |
| `.boolean` | BOOLEAN | A `bool` |
| `.date` | DATE | Days since 1970-01-01 |
| `.time` | TIME | Microseconds since midnight |
| `.timestamp`, `.timestamptz` | TIMESTAMP, TIMESTAMPTZ | Microseconds since 1970-01-01, for the second one in UTC |
| `.interval` | INTERVAL | `months`, `days` and `micros` |
| `.uuid` | UUID | 16 bytes |
| `.json`, `.jsonb`, `.jsonpath` | JSON, JSONB, JSONPATH | The text |
| `.array` | arrays | A slice of values |
| `.range`, `.multirange` | INT4RANGE and the others | The ends |
| `.@"enum"` | what CREATE TYPE ... AS ENUM has made | `text` |
| `.record` | rows as one value | The values |
| `.inet`, `.cidr`, `.tsvector`, `.tsquery` | the types of that name | Read them as texts with `column::TEXT` |

```zig
fn printValue(value: silica.Value, out: *std.Io.Writer) !void {
    switch (value) {
        .null_value => try out.writeAll("NULL"),
        .integer => |number| try out.print("{d}", .{number}),
        .real => |number| try out.print("{d}", .{number}),
        .text => |text| try out.writeAll(text),
        .boolean => |is_true| try out.print("{}", .{is_true}),
        .date => |days| try out.print("{d} days since 1970", .{days}),
        else => try out.print("a {t}", .{value}),
    }
}
```

A cast in the statement is the simplest way to get a text of anything: `SELECT total::TEXT`.

## Prepared Statements

```zig signature
pub fn prepare(self: *Database, allocator: Allocator, sql: []const u8) !PreparedStatement

pub fn bind(self: *PreparedStatement, index: usize, value: Value) !void
pub fn execute(self: *PreparedStatement) !QueryResult
pub fn close(self: *PreparedStatement) void
```

`$1`, `$2` and so on, or `?` for the next one, stand for values that `bind` gives. **The first index is 0.** `bind`
keeps a copy, and the value stays for the next `execute`. All have to be bound, or it is `error.UnboundParameter`.

```zig
/// Adds rows with one statement that is read once, all of them or none.
fn addLines(gpa: std.mem.Allocator, db: *silica.Database, lines: []const []const u8) !void {
    try db.beginTransaction(.read_committed);
    errdefer db.rollbackTransaction() catch {};
    var insert = try db.prepare(gpa, "INSERT INTO log (line, length) VALUES ($1, $2)");
    defer insert.close();
    for (lines) |line| {
        try insert.bind(0, .{ .text = line });
        try insert.bind(1, .{ .integer = @intCast(line.len) });
        var result = try insert.execute();
        result.close(gpa);
    }
    try db.commitTransaction();
}
```

The statement is read and planned once, so many calls are faster than with `exec`. After an ALTER TABLE, prepare it
again.

## Transactions

A statement alone is a transaction of its own. BEGIN, COMMIT, ROLLBACK and SAVEPOINT work through `exec`, and there are
functions:

```zig signature
pub fn beginTransaction(self: *Database, isolation: IsolationLevel) EngineError!void
pub fn commitTransaction(self: *Database) EngineError!void
pub fn rollbackTransaction(self: *Database) EngineError!void
pub fn createSavepoint(self: *Database, name: []const u8) EngineError!void
pub fn releaseSavepoint(self: *Database, name: []const u8) EngineError!void
pub fn rollbackToSavepoint(self: *Database, name: []const u8) EngineError!void
```

**A statement that fails does not end the transaction** in a program, other than on the server: COMMIT keeps what the
others did. So roll it back with `errdefer`. After an error of `commitTransaction`, it has ended and nothing of it is
left.

| | `.read_committed` | `.repeatable_read`, `.serializable` |
|---|---|---|
| Sees changes that are not committed | Never | Never |
| Two SELECTs can see different commits | Yes, until the transaction changes something | No |
| `UPDATE t SET n = n + 1` can lose the change of another session | No | No |
| A number that the program reads, changes and writes back can lose one | Yes, without SELECT ... FOR UPDATE | No |
| Fails with `error.SerializationFailure` | Never | At its first change, if anybody has committed a change since BEGIN |

From its first change or SELECT ... FOR UPDATE on, a transaction is the only one that can change something, and it reads
the newest state. The others go on reading what is committed. Theirs wait to change something, and fail with
`error.LockConflict` after `lock_timeout_ms`.

```zig
/// Adds one to a counter. Runs again if somebody else was faster.
fn addOne(gpa: std.mem.Allocator, db: *silica.Database) !void {
    while (true) {
        addOneOnce(gpa, db) catch |err| switch (err) {
            error.SerializationFailure => continue,
            else => return err,
        };
        return;
    }
}

fn addOneOnce(gpa: std.mem.Allocator, db: *silica.Database) !void {
    try db.beginTransaction(.repeatable_read);
    errdefer db.rollbackTransaction() catch {};
    var result = try db.exec("UPDATE counter SET n = n + 1");
    result.close(gpa);
    try db.commitTransaction();
}
```

## Threads and Sessions

```zig signature
pub fn openSession(self: *Database, allocator: Allocator, options: OpenOptions) !Database

pub fn acquire(self: *Database) Exclusive
pub fn release(self: Exclusive) void
```

**Give each thread a session of its own** with `openSession`. It has transactions and settings of its own, sees what
the others have committed, and never waits to read. That also works for `:memory:` and with `exclusive = true`. Of the
options, only `lock_timeout_ms`, `has_stored_settings` and `environ_map` have an effect. Close each session, in any
order. The allocator of the first session has to be safe for all threads.

Threads can share one `Database` too. Then `acquire` holds it from a statement until its rows are read, as
[Getting Started](GETTING_STARTED.md#in-a-program) shows. While it is held, use the functions `execSQL`, `prepare` and
`execute` of what `acquire` gives, because those of `Database` would wait for ever.

## Copies and COPY

```zig signature
pub fn backup(self: *Database, path: []const u8) !void
pub fn copyFrom(self: *Database, sql: []const u8, reader: *std.Io.Reader) EngineError!u64
pub fn copyTo(self: *Database, sql: []const u8, out: *std.Io.Writer) EngineError!u64
```

`backup` writes all that is committed to a new file while the program goes on, and waits until the copy is on the disk.
It fails with `error.PathAlreadyExists` if there is a file at `path` or a log for it, and with
`error.TransactionInProgress` in a transaction.

`copyFrom` is the fastest way to bring many rows in, and `copyTo` writes the rows of a table or a query. Both give the
number of rows. The formats are those of [COPY](SQL_REFERENCE.md#copy).

```zig
/// Reads a CSV file into a table, and gives the number of its rows.
fn load(db: *silica.Database, file: *std.Io.Reader) !u64 {
    return db.copyFrom("COPY log (line, length) FROM STDIN WITH (FORMAT csv, HEADER)", file);
}
```

## Notifications

```zig signature
pub fn awaitNotification(self: *Database, arena: Allocator, timeout: std.Io.Timeout) !?Received
pub fn takeNotification(self: *Database, arena: Allocator) !?Received
```

A session that has said LISTEN hears what others send with [NOTIFY](SQL_REFERENCE.md#listen-and-notify).
`awaitNotification` waits for it, and gives null when `timeout` is over. `takeNotification` gives what is there without
waiting. The result has the `channel`, the `payload` and the number of the `session` that has sent it, and `arena` owns
the texts. Nothing comes while the session has a transaction.

```zig
/// Does each job as soon as somebody says that there is one.
fn work(arena: std.mem.Allocator, db: *silica.Database, out: *std.Io.Writer) !void {
    var result = try db.exec("LISTEN jobs");
    result.close(db.allocator);
    while (try db.awaitNotification(arena, .none)) |received| {
        if (std.mem.eql(u8, received.payload, "stop")) return;
        try out.print("{s}\n", .{received.payload});
    }
}
```

## Errors

```zig signature
pub fn failure(self: *const Database, err: anyerror) Failure
```

The error itself is one of `EngineError`, and `failure` says the rest, until the next statement, ROLLBACK included:

| Field | |
|---|---|
| `sqlstate` | The code of PostgreSQL, such as `23505` |
| `message` | `duplicate key value violates unique constraint "users_pkey"` |
| `detail`, `hint` | `Key (id)=(1) already exists.` or `Failing row contains (1, null).`, and what to do about it. Empty if there is none |
| `position` | The byte of the statement where the mistake is, or null |
| `context` | The lines of the functions where it happened |
| `object` | The names of the `table`, the `column` and the `constraint` |

These are the errors that programs handle most:

| Error | When |
|---|---|
| `UniqueConstraintViolation` | The key is there already |
| `ForeignKeyViolation`, `CheckConstraintViolation`, `ConstraintViolation` | A foreign key, a CHECK or a NOT NULL does not hold |
| `LockConflict` | Another session has changed something and not ended its transaction. Try again |
| `SerializationFailure` | Somebody was faster. Run the transaction again from its beginning |
| `ParseError`, `AnalysisError`, `TableNotFound`, `ColumnNotFound` | The statement is wrong |
| `InvalidValue`, `ValueOutOfRange`, `TypeMismatch`, `DivisionByZero` | A value is |
| `StorageError` | The disk is full or has failed. Nothing of the statement is left |

[`src/sql/engine.zig`](../src/sql/engine.zig) has all of them.
