# Silica API Reference

> **Much of this page is a plan.** It was written before the features were there, and names programs,
> settings and functions that do not exist. [Getting Started](GETTING_STARTED.md) has what works today,
> and [the README](../README.md#what-is-not-there) what does not.

Comprehensive reference for the Silica Zig embedded API.

---

## Table of Contents

- [Database](#database)
  - [Database.open()](#databaseopen)
  - [Database.close()](#databaseclose)
  - [Database.awaitNotification()](#databaseawaitnotification)
  - [Database.exec()](#databaseexec)
  - [Database.prepare()](#databaseprepare)
  - [Database.begin()](#databasebegin)
  - [Database.commit()](#databasecommit)
  - [Database.rollback()](#databaserollback)
  - [Database.savepoint()](#databasesavepoint)
  - [Database.releaseSavepoint()](#databasereleasesavepoint)
  - [Database.rollbackToSavepoint()](#databaserollbacktosavepoint)
- [PreparedStatement](#preparedstatement)
  - [PreparedStatement.bind()](#preparedstatementbind)
  - [PreparedStatement.execute()](#preparedstatementexecute)
  - [PreparedStatement.close()](#preparedstatementclose)
- [QueryResult](#queryresult)
  - [QueryResult.deinit()](#queryresultdeinit)
- [RowIterator](#rowiterator)
  - [RowIterator.next()](#rowiteratornext)
- [Row](#row)
  - [Row.deinit()](#rowdeinit)
- [Value](#value)
- [Isolation Levels](#isolation-levels)
- [Error Types](#error-types)
- [Configuration](#configuration)
- [C FFI API](#c-ffi-api)

---

## Database

The `Database` struct is the main entry point for embedded database access. It manages connections, transactions, and query execution.

### Database.open()

Opens or creates a database file.

```zig
pub fn open(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    options: OpenOptions,
) !Database
```

**Parameters:**
- `io`: The `std.Io` used for files, clocks, locks and randomness; kept until `close()`, so it must
  outlive the database. A program gets one from `main(init: std.process.Init)` as `init.io`; silica
  never creates its own
- `allocator`: Memory allocator for database operations
- `path`: Database file path (use `":memory:"` for in-memory database)
- `options`: Configuration options

**OpenOptions:**
```zig
pub const OpenOptions = struct {
    page_size: u32 = 4096,           // Page size in bytes (512-65536)
    cache_size: u32 = 2000,          // Pages kept in memory, and changed ones of a transaction
    wal_mode: bool = true,           // Commits wait for the disk: see "What a Commit Promises"
                                     // in the README
    full_fsync: bool = false,        // On macOS, commits wait for the cache of the drive too
    exclusive: bool = true,          // Fail if the file is open already. If all say `false`, each
                                     // Database of the process is a session of its own
    write_back_pages: u32 = 1000,    // Pages in the log until a commit copies them to the file
    lock_timeout_ms: ?u32 = null,    // How long to wait for the transaction of another session: 5 seconds
    // Finds ~/.config/silica/silica.conf; null skips it. Read only by open().
    environ_map: ?*const std.process.Environ.Map = null,
};
```

**Returns:** `Database` instance

**Cancelation:** calls on a `Database` do not return `error.Canceled`. When the calling task is
canceled, the running statement, commit or checkpoint finishes first and the request is seen at the
task's next cancelation point.

**Errors:**
- `error.FileNotFound` — Database file doesn't exist and creation failed
- `error.InvalidPageSize` — Page size not power of 2 or out of range
- `error.CorruptDatabase` — Database file header invalid
- `error.FileLocked` — The file is open already, in this or another process
- `error.OutOfMemory` — Allocation failed

**Example:**
```zig
var db = try Database.open(io, allocator, "myapp.db", .{
    .page_size = 8192,
    .cache_size = 5000,
});
defer db.close();
```

---

### Database.openSession()

Opens one more session on the same database, for example for another thread.

```zig
pub fn openSession(self: *Database, allocator: Allocator, opts: OpenOptions) !Database
```

The new `Database` has transactions and settings of its own. It sees what the others have committed, and
none of them waits to read. This also works for `:memory:` and with `exclusive = true`. Of the options,
only `lock_timeout_ms` and `environ_map` have an effect. Each session has to be closed, in any order.

The allocator of the first session has to be safe for all threads that have one.

**Example:**
```zig
var other = try db.openSession(allocator, .{});
defer other.close();
```

---

### Database.close()

Closes the database, flushing pending writes and releasing resources.

```zig
pub fn close(self: *Database) void
```

**Notes:**
- Rolls back a transaction that is still open
- The last session copies the log to the file and deletes it. If that fails, for example because the
  disk is full, the log stays, and the next `open` does it
- Must be called once

**Example:**
```zig
db.close();
```

---

### Database.backup()

Writes a copy of everything that is committed to a new file, while the database stays open.

```zig
pub fn backup(self: *Database, path: []const u8) !void
```

When it returns, the copy is on the disk. Copying the file by other means misses changes that are only
in the log.

**Errors:**
- `error.TransactionInProgress` — Run COMMIT or ROLLBACK first
- `error.PathAlreadyExists` — There is a file at `path`, or a log for it

---

### Database.awaitNotification()

Waits for what another session tells this one with [NOTIFY](SQL_REFERENCE.md#listen-and-notify).

```zig
pub fn awaitNotification(self: *Database, arena: Allocator, timeout: Io.Timeout) !?Received
```

The session hears only of the channels that it has named in LISTEN. The result has the `channel`, the `payload` and
the number of the `session` that has sent it, and `arena` owns the texts. It is null when `timeout` is over.
`takeNotification(arena)` gives what is there without waiting.

**Example:**
```zig
_ = try db.exec("LISTEN jobs");
while (try db.awaitNotification(arena, .none)) |received| {
    std.debug.print("{s}\n", .{received.payload});
}
```

**Errors:**
- `error.TransactionInProgress` — Nothing comes before COMMIT or ROLLBACK

---

### Database.exec()

Executes a SQL statement and returns results.

```zig
pub fn exec(
    self: *Database,
    sql: []const u8,
    params: anytype,
) !QueryResult
```

**Parameters:**
- `sql`: SQL statement (supports `?` placeholders)
- `params`: Tuple of parameter values (must match placeholder count)

**Returns:** `QueryResult` containing rows (for SELECT) or affected row count (for DML)

**Errors:**
- `error.SyntaxError` — SQL parsing failed
- `error.UnknownTable` — Table doesn't exist
- `error.UnknownColumn` — Column doesn't exist
- `error.TypeMismatch` — Parameter type doesn't match expected type
- `error.UniqueViolation` — Unique constraint violated
- `error.ForeignKeyViolation` — Foreign key constraint violated
- `error.LockConflict` — Row locked by another transaction
- `error.SerializationFailure` — Transaction conflict (retry required)

**Example:**
```zig
// DDL
_ = try db.exec("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)", .{});

// INSERT
_ = try db.exec("INSERT INTO users VALUES (?, ?)", .{ 1, "Alice" });

// SELECT
var result = try db.exec("SELECT id, name FROM users WHERE id = ?", .{1});
defer result.deinit();

if (result.rows) |*rows| {
    while (try rows.next()) |row| {
        defer row.deinit();
        const id = row.values[0].integer;
        const name = row.values[1].text;
        std.debug.print("User: {}, {s}\n", .{ id, name });
    }
}

// UPDATE
const update_result = try db.exec("UPDATE users SET name = ? WHERE id = ?", .{ "Bob", 1 });
defer update_result.deinit();
std.debug.print("Updated {} rows\n", .{update_result.rows_affected});
```

---

### Database.prepare()

Prepares a SQL statement for repeated execution with different parameters (46x-52x faster than `exec()`).

```zig
pub fn prepare(
    self: *Database,
    sql: []const u8,
) !PreparedStatement
```

**Parameters:**
- `sql`: SQL statement with `?` placeholders

**Returns:** `PreparedStatement` handle

**Errors:** Same as `exec()` (syntax errors detected at prepare time)

**Example:**
```zig
var stmt = try db.prepare("INSERT INTO users VALUES (?, ?)");
defer stmt.close();

try stmt.bind(0, .{ .integer = 1 });
try stmt.bind(1, .{ .text = "Alice" });
_ = try stmt.execute();

try stmt.bind(0, .{ .integer = 2 });
try stmt.bind(1, .{ .text = "Bob" });
_ = try stmt.execute();
```

---

### Database.begin()

Starts a new transaction.

```zig
pub fn begin(self: *Database, isolation_level: ?IsolationLevel) !void
```

**Parameters:**
- `isolation_level`: Override default isolation level for this transaction (optional)

**Errors:**
- `error.TransactionAlreadyActive` — Cannot nest transactions (use savepoints instead)

**Example:**
```zig
try db.begin(.serializable);
defer db.rollback() catch {};  // Ensure cleanup on error

try db.exec("INSERT INTO accounts VALUES (1, 100)", .{});
try db.exec("INSERT INTO accounts VALUES (2, 200)", .{});

try db.commit();
```

---

### Database.commit()

Commits the active transaction, making changes durable.

```zig
pub fn commit(self: *Database) !void
```

**Errors:**
- `error.NoActiveTransaction` — No transaction to commit
- `error.SerializationFailure` — Conflict detected (SERIALIZABLE only)

**Example:**
```zig
try db.begin(null);
_ = try db.exec("UPDATE accounts SET balance = balance - 100 WHERE id = 1", .{});
try db.commit();
```

---

### Database.rollback()

Aborts the active transaction, discarding all changes.

```zig
pub fn rollback(self: *Database) !void
```

**Errors:**
- `error.NoActiveTransaction` — No transaction to rollback

**Example:**
```zig
try db.begin(null);
_ = try db.exec("DELETE FROM users", .{});
try db.rollback();  // No changes persisted
```

---

### Database.savepoint()

Creates a savepoint within a transaction (allows partial rollback).

```zig
pub fn savepoint(self: *Database, name: []const u8) !void
```

**Parameters:**
- `name`: Savepoint identifier

**Errors:**
- `error.NoActiveTransaction` — Must be called within a transaction

**Example:**
```zig
try db.begin(null);
_ = try db.exec("INSERT INTO users VALUES (1, 'Alice')", .{});

try db.savepoint("sp1");
_ = try db.exec("INSERT INTO users VALUES (2, 'Bob')", .{});

try db.rollbackToSavepoint("sp1");  // Bob not inserted
try db.commit();  // Only Alice committed
```

---

### Database.releaseSavepoint()

Releases a savepoint, keeping its changes but freeing resources.

```zig
pub fn releaseSavepoint(self: *Database, name: []const u8) !void
```

**Parameters:**
- `name`: Savepoint identifier

**Errors:**
- `error.UnknownSavepoint` — Savepoint doesn't exist

---

### Database.rollbackToSavepoint()

Rolls back to a savepoint, discarding changes made after it.

```zig
pub fn rollbackToSavepoint(self: *Database, name: []const u8) !void
```

**Parameters:**
- `name`: Savepoint identifier

**Errors:**
- `error.UnknownSavepoint` — Savepoint doesn't exist

---

## PreparedStatement

Represents a pre-compiled SQL statement with parameter placeholders.

### PreparedStatement.bind()

Binds a parameter value to a placeholder position.

```zig
pub fn bind(self: *PreparedStatement, index: u32, value: Value) !void
```

**Parameters:**
- `index`: Zero-based placeholder index
- `value`: Parameter value (tagged union)

**Errors:**
- `error.IndexOutOfBounds` — Invalid parameter index
- `error.TypeMismatch` — Value type doesn't match expected type

**Example:**
```zig
var stmt = try db.prepare("SELECT * FROM users WHERE id = ? AND name = ?");
defer stmt.close();

try stmt.bind(0, .{ .integer = 42 });
try stmt.bind(1, .{ .text = "Alice" });

var result = try stmt.execute();
defer result.deinit();
```

---

### PreparedStatement.execute()

Executes the prepared statement with bound parameters.

```zig
pub fn execute(self: *PreparedStatement) !QueryResult
```

**Returns:** `QueryResult` (same as `Database.exec()`)

**Errors:** Same as `Database.exec()` (runtime errors)

**Example:**
```zig
var stmt = try db.prepare("INSERT INTO logs (timestamp, message) VALUES (?, ?)");
defer stmt.close();

for (events) |event| {
    try stmt.bind(0, .{ .integer = event.timestamp });
    try stmt.bind(1, .{ .text = event.message });
    _ = try stmt.execute();
}
```

---

### PreparedStatement.close()

Frees resources associated with the prepared statement.

```zig
pub fn close(self: *PreparedStatement) void
```

**Notes:**
- Must be called to avoid memory leaks
- Safe to call multiple times (idempotent)

---

## QueryResult

Represents the result of a SQL query (rows or affected row count).

```zig
pub const QueryResult = struct {
    rows: ?RowIterator,      // SELECT results (null for DML)
    rows_affected: u64,       // DML affected row count (0 for SELECT)
    columns: []const []const u8,  // Column names (SELECT only)
};
```

### QueryResult.deinit()

Frees memory associated with the query result.

```zig
pub fn deinit(self: *QueryResult) void
```

**Example:**
```zig
var result = try db.exec("SELECT * FROM users", .{});
defer result.deinit();
```

---

## RowIterator

Iterator for result rows (cursor).

### RowIterator.next()

Fetches the next row from the result set.

```zig
pub fn next(self: *RowIterator) !?Row
```

**Returns:**
- `Row` if more rows available
- `null` if end of result set

**Errors:**
- `error.IoError` — Disk read failed

**Example:**
```zig
var result = try db.exec("SELECT id, name FROM users", .{});
defer result.deinit();

if (result.rows) |*rows| {
    while (try rows.next()) |row| {
        defer row.deinit();
        std.debug.print("id={}, name={s}\n", .{ row.values[0].integer, row.values[1].text });
    }
}
```

---

## Row

Represents a single result row.

```zig
pub const Row = struct {
    values: []Value,  // Column values (array length = column count)
};
```

### Row.deinit()

Frees memory for the row (required for TEXT/BLOB values).

```zig
pub fn deinit(self: *Row) void
```

**Example:**
```zig
while (try rows.next()) |row| {
    defer row.deinit();  // MUST call to avoid leaks
    // ... use row
}
```

---

## Value

Tagged union representing a SQL value.

```zig
pub const Value = union(enum) {
    null,
    integer: i64,
    real: f64,
    text: []const u8,
    blob: []const u8,
    boolean: bool,
};
```

**Access Pattern:**
```zig
switch (value) {
    .null => std.debug.print("NULL\n", .{}),
    .integer => |n| std.debug.print("{}\n", .{n}),
    .real => |f| std.debug.print("{d}\n", .{f}),
    .text => |s| std.debug.print("{s}\n", .{s}),
    .blob => |b| std.debug.print("BLOB({} bytes)\n", .{b.len}),
    .boolean => |b| std.debug.print("{}\n", .{b}),
}
```

---

## Isolation Levels

```zig
pub const IsolationLevel = enum {
    read_committed,    // Each statement reads the last commit
    repeatable_read,   // All statements read the commit that was the last one at BEGIN
    serializable,      // The same as repeatable_read
};
```

**What each level does:**

| | READ COMMITTED | REPEATABLE READ, SERIALIZABLE |
|---|---|---|
| Sees changes that are not committed | Never | Never |
| Two SELECTs can see different commits | Yes, until the transaction changes something | No |
| `UPDATE t SET n = n + 1` can lose the change of another session | No | No |
| A number that the program reads, changes and writes back can lose one | Yes, without SELECT ... FOR UPDATE | No |
| Fails with `SerializationFailure` | Never | At its first change, if anybody has committed a change since BEGIN |

From its first change or SELECT ... FOR UPDATE on, a transaction is the only one that can change
something, and it reads the newest state. The others go on reading what is committed.

---

## Error Types

```zig
pub const DatabaseError = error{
    // File I/O
    FileNotFound,
    PermissionDenied,
    IoError,

    // Database format
    CorruptDatabase,
    InvalidPageSize,
    IncompatibleVersion,

    // SQL parsing
    SyntaxError,
    UnknownTable,
    UnknownColumn,
    UnknownFunction,

    // Type system
    TypeMismatch,
    InvalidCast,

    // Constraints
    UniqueViolation,
    ForeignKeyViolation,
    NotNullViolation,
    CheckViolation,

    // Transactions
    NoActiveTransaction,
    TransactionAlreadyActive,
    LockConflict,
    DeadlockDetected,
    SerializationFailure,
    UnknownSavepoint,

    // Prepared statements
    IndexOutOfBounds,
    ParameterNotBound,

    // System
    OutOfMemory,
    Overflow,
};
```

**Retry Logic (Serialization Failures):**
```zig
const max_retries = 3;
var attempt: u32 = 0;

while (attempt < max_retries) : (attempt += 1) {
    try db.begin(.serializable);

    db.exec("UPDATE accounts SET balance = balance - 100 WHERE id = 1", .{}) catch |err| {
        try db.rollback();
        if (err == error.SerializationFailure and attempt < max_retries - 1) {
            try io.sleep(.fromMilliseconds(100), .awake);  // Backoff
            continue;
        }
        return err;
    };

    try db.commit();
    break;
}
```

---

## Configuration

Runtime configuration via SQL:

```zig
// Set parameter
_ = try db.exec("SET work_mem = '64MB'", .{});

// Show current value
var result = try db.exec("SHOW work_mem", .{});
defer result.deinit();

// Reset to default
_ = try db.exec("RESET work_mem", .{});

// Show all parameters
var all = try db.exec("SHOW ALL", .{});
defer all.deinit();
```

See [Settings](CONFIGURATION.md) for all of them.

---

## C FFI API

Silica provides a C-compatible API for interoperability.

### Example (C)

```c
#include "silica.h"

int main(void) {
    // Open database
    silica_db_t *db = silica_open("mydb.db", NULL);
    if (!db) {
        fprintf(stderr, "Failed to open database\n");
        return 1;
    }

    // Execute SQL
    char *errmsg = NULL;
    int rc = silica_exec(db, "CREATE TABLE users (id INTEGER, name TEXT)", &errmsg);
    if (rc != SILICA_OK) {
        fprintf(stderr, "Error: %s\n", errmsg);
        silica_free(errmsg);
        silica_close(db);
        return 1;
    }

    // Prepared statement
    silica_stmt_t *stmt = silica_prepare(db, "INSERT INTO users VALUES (?, ?)", &errmsg);
    if (!stmt) {
        fprintf(stderr, "Prepare error: %s\n", errmsg);
        silica_free(errmsg);
        silica_close(db);
        return 1;
    }

    silica_bind_int(stmt, 0, 1);
    silica_bind_text(stmt, 1, "Alice", -1);
    silica_execute(stmt);

    silica_finalize(stmt);
    silica_close(db);
    return 0;
}
```

### C API Functions

```c
// Database management
silica_db_t* silica_open(const char *path, const char *options);
void silica_close(silica_db_t *db);

// Direct execution
int silica_exec(silica_db_t *db, const char *sql, char **errmsg);

// Prepared statements
silica_stmt_t* silica_prepare(silica_db_t *db, const char *sql, char **errmsg);
int silica_bind_int(silica_stmt_t *stmt, int index, int64_t value);
int silica_bind_double(silica_stmt_t *stmt, int index, double value);
int silica_bind_text(silica_stmt_t *stmt, int index, const char *value, int len);
int silica_bind_blob(silica_stmt_t *stmt, int index, const void *value, int len);
int silica_bind_null(silica_stmt_t *stmt, int index);

int silica_execute(silica_stmt_t *stmt);
int silica_step(silica_stmt_t *stmt);  // SILICA_ROW, SILICA_DONE, or error
int silica_finalize(silica_stmt_t *stmt);

// Column access
int silica_column_count(silica_stmt_t *stmt);
const char* silica_column_name(silica_stmt_t *stmt, int index);
int silica_column_type(silica_stmt_t *stmt, int index);
int64_t silica_column_int(silica_stmt_t *stmt, int index);
double silica_column_double(silica_stmt_t *stmt, int index);
const char* silica_column_text(silica_stmt_t *stmt, int index);
const void* silica_column_blob(silica_stmt_t *stmt, int index);
int silica_column_bytes(silica_stmt_t *stmt, int index);

// Transactions
int silica_begin(silica_db_t *db);
int silica_commit(silica_db_t *db);
int silica_rollback(silica_db_t *db);

// Memory management
void silica_free(void *ptr);

// Return codes
#define SILICA_OK 0
#define SILICA_ERROR 1
#define SILICA_ROW 100
#define SILICA_DONE 101

// Type codes
#define SILICA_INTEGER 1
#define SILICA_REAL 2
#define SILICA_TEXT 3
#define SILICA_BLOB 4
#define SILICA_NULL 5
```

**Build C FFI:**
```bash
zig build-lib src/ffi.zig -dynamic -OReleaseSafe -femit-h=silica.h
```

---

## Performance Tips

1. **Use Prepared Statements**: 46x-52x faster than `exec()` for repeated queries
2. **Batch Inserts in Transactions**: Wrap multiple INSERTs in a single transaction
3. **Index Hot Columns**: Create indexes on columns used in WHERE/JOIN clauses
4. **Tune work_mem**: Increase for complex sorts/aggregates (default 4MB)
5. **Use COPY for Bulk Loads**: Faster than individual INSERTs (server mode)
6. **No VACUUM**: The pages of deleted rows and dropped tables are free for new ones at once. The file does
   not get smaller. VACUUM only checks a table

**Batch Insert Example:**
```zig
try db.begin(null);
defer db.rollback() catch {};

var stmt = try db.prepare("INSERT INTO logs VALUES (?, ?)");
defer stmt.close();

for (0..10000) |i| {
    try stmt.bind(0, .{ .integer = @intCast(i) });
    try stmt.bind(1, .{ .text = "log entry" });
    _ = try stmt.execute();
}

try db.commit();  // 10K inserts in one transaction
```

---

## Next Steps

- **[Getting Started Guide](GETTING_STARTED.md)** — Comprehensive tutorial
- **[SQL Reference](SQL_REFERENCE.md)** — Supported SQL syntax
- **[Operations Guide](OPERATIONS_GUIDE.md)** — Backup, restore, monitoring
