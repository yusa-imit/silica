# Known Issues

## Current Known Issues

Lost data in v1.0.x, fixed after v1.0.1 and not released yet:

### Statements delete, change or find the wrong rows

**Affects**: v1.0.0, v1.0.1

They report success, so nothing but the rows shows it:

- DELETE and UPDATE take **every row** if WHERE has a column that does not exist, such as a typo.
- `name LIKE 'a%' AND x = 1` and `NOT a = 1` are read as another condition, so that DELETE and UPDATE
  take the wrong rows.
- DELETE and UPDATE with a subquery change nothing.
- `INSERT INTO t (b, a) VALUES (...)` stores the values in the order of the table, not of the list.
- Values are stored that do not have the type of their column.
- Most constraints are not kept: UNIQUE and PRIMARY KEY of more than one column, CHECK after the
  columns, and all foreign keys.
- Triggers that fail do so without an error, and row-level security does not hold for joins, subqueries
  and views.
- Of two statements in one text, only the first runs.
- Many functions, joins and aggregates give wrong answers.

The [changelog](../CHANGELOG.md) has the whole list under "Fixed". A newer version cannot know which rows
are wrong, so look at tables that such statements have written.

### Commits are lost when the process is killed

**Affects**: v1.0.0, v1.0.1

By default, a commit is only in memory until the database is closed. After a crash or `kill -9`, the
rows are gone, and often their tables too. Open the database with `wal_mode = true`. The `silica`
program has no option for it.

### A commit that failed is reported as a success

**Affects**: v1.0.0, v1.0.1, with `wal_mode`

When the disk is full or has an error, COMMIT and statements outside a transaction can report
success although nothing was saved.

### Two processes lose each other's rows

**Affects**: v1.0.0, v1.0.1

Nothing stops two processes from opening one file. Each keeps pages in memory and writes them over
those of the other. Let only one process use a file at a time: stop the server before you open its
database in the shell.

### Clients of a server share one transaction

**Affects**: v1.0.0, v1.0.1

While a client is in a transaction, the statements of the others are a part of it. They report
success, and are gone if that client rolls back. If it disconnects without COMMIT, nothing is
committed any more until somebody sends a COMMIT. Use BEGIN only while one client is connected.

### The server changes values on the way

**Affects**: v1.0.0, v1.0.1

A client of `silica server` gets NULL as the text `NULL`, and a date or a time as a number. A
parameter that looks like a number is stored as one, so `007` becomes `7` in a TEXT column, the text
`null` becomes NULL, and NULL becomes an empty text. Parameters in the binary format, which many
drivers use for numbers, are stored as garbage. The rows cannot be repaired: load them again after
the update if programs wrote them with parameters.

### Copies of an open database are incomplete

**Affects**: v1.0.0, v1.0.1

`.backup`, `.save` and any other copy of the file miss the changes that the running process has only
in memory. Close the database first, and copy the `-wal` file too if there is one.

### Commits of a process with `wal_mode` are missing without it

**Affects**: v1.0.0, v1.0.1

After a process with `wal_mode` was killed, its last commits are only in the `-wal` file. A process
without `wal_mode` ignores that file. Open and close the database once with `wal_mode` before.

### DELETE and UPDATE do nothing after a reopen

**Affects**: v1.0.0, v1.0.1

A process does not see the rows that an earlier process wrote, except in a SELECT outside a
transaction. DELETE and UPDATE report success and change nothing.

A newer version opens files of v1.0.x. Rows that a DELETE left behind are still there, and DELETE works
on them now. An UPDATE that did nothing has to be run again.

### Pages of deleted rows are used twice

**Affects**: v1.0.0, v1.0.1

After many rows were deleted or rolled back, new rows can overwrite others. Rows get lost or show
up twice, tables disappear, or a statement never ends.

Tables that disappeared come back when a newer version opens the file. Rows that were overwritten
are gone. Dump the tables and load them into a new file if a file shows signs of this.

### Tables larger than the page cache cannot be read

**Affects**: v1.0.0, v1.0.1

A query that reads all rows of a table with more than about 8 MB fails with `StorageError`. The rows
are in the file. A newer version reads them, and so does a larger `cache_size`.

### Hash and GIN indexes are empty after a reopen

**Affects**: v1.0.0, v1.0.1

Queries that use such an index miss rows. Run `REINDEX DATABASE` once after the update.

### Rejected and rolled back changes are in the file

**Affects**: v1.0.0, v1.0.1

After a reopen, the row of an INSERT that failed with a UNIQUE or PRIMARY KEY error is there. So are
the changes of a transaction that was open when the database was closed. Such rows look like all
others, so a newer version cannot remove them by itself. Look for duplicates with a query like
`SELECT id, count(*) FROM t GROUP BY id HAVING count(*) > 1` and delete what does not belong there.

### Indexes miss rows after CREATE INDEX or UPDATE

**Affects**: v1.0.0, v1.0.1

CREATE INDEX leaves out the rows that the table has. An index that is not unique has only one row for
each value. UPDATE does not check UNIQUE, and then the index is wrong too. Run `REINDEX DATABASE`
once after the update. It fails with `UniqueConstraintViolation` while a unique column has
duplicates.

---

## Resolved Issues

### Multi-Row INSERT DuplicateKey Bug (GitHub #1) — ✅ RESOLVED

**Status**: ✅ Fixed in v0.4.0 (Closed: 2026-03-02)
**Severity**: High
**Affects**: Multi-row INSERT operations

#### Description
Creating 2+ tables and inserting many rows caused `BTreeError.DuplicateKey` errors. The issue was related to:
- `findNextRowKey()` implementation
- `updateTableRootPage()` buffer pool integration
- Buffer pool cache staleness

#### Resolution
Fixed by improving B+Tree root page tracking and buffer pool consistency during catalog updates.

---

### MVCC Concurrent UPDATE Limitation (GitHub #20) — ✅ RESOLVED

**Status**: ✅ Fixed in v0.7.0 (Closed: 2026-03-27)
**Severity**: Medium
**Affects**: SERIALIZABLE isolation with concurrent UPDATEs

#### Description
Silica's original UPDATE implementation used a delete+insert pattern which caused visibility issues during concurrent operations. When a transaction:
1. UPDATEs a row (delete old + insert new)
2. ABORTs or is in-flight

The old row was gone (physically deleted from B+Tree) and the new row was invisible (xmin=uncommitted XID). Result: NoRows errors!

#### Resolution
Implemented proper MVCC with:
- **Version Chains**: Store multiple tuple versions per key
- **Delayed Deletion**: Mark tuples deleted (`xmax` set) but keep in B+Tree until VACUUM
- **MVCC-Aware UPDATE**: In-place modification preserving old versions for concurrent readers
- **Shared Transaction Manager**: Coordination across connections

All SERIALIZABLE isolation tests now pass, including:
- Bank transfer atomicity tests
- Lost update prevention
- Write skew detection
- Dirty read prevention

---

## Deferred Enhancements (Non-Blocking)

### GIN Index Posting Tree — Single-Page Limit (GitHub #54 — Partially Resolved)

**Status**: Partially resolved (basic posting tree implemented)
**Severity**: Low
**Affects**: GIN indexes with very high-cardinality keys (>509 rows per key on 4096-byte pages)

#### Description
GIN indexes now support posting trees for keys appearing in >16 rows (up to ~509 rows per 4096-byte page). The posting tree is a flat sorted array of u64 tuple IDs stored on a single page. When the posting tree page fills up, `error.PageFull` is returned.

#### Remaining Limitation
- Single-page posting tree only — does not support multi-page (B+Tree) posting trees
- Max ~509 tuples per posting tree on 4096-byte pages (`(page_size - 20) / 8`)
- Workaround for >509 occurrences: Use regular B+Tree index

#### Current Behavior (as of Session 316)
- Keys appearing in ≤16 rows: inline posting list (fast, in entry page)
- Keys appearing in 17–509 rows: posting tree page (single sorted page)
- Keys appearing in >509 rows: `error.PageFull` on insert

#### Next Steps
Multi-page posting trees will be implemented in a future release for very high-cardinality scenarios.

---

### Power Cuts on macOS and Windows

**Status**: Open
**Affects**: Commits just before a power cut

On macOS, Silica calls `fsync`, which does not wait for the cache of the drive (`F_FULLFSYNC` would).
The power cut tests simulate a disk that keeps what an fsync has reported. On macOS and Windows, only
the build is checked in CI.

---

## Reporting New Issues

If you encounter any bugs or unexpected behavior, please report them at:
https://github.com/yusa-imit/silica/issues

Include:
- Silica version (`silica --version`)
- Zig version (`zig version`)
- Operating system and architecture
- Minimal reproduction case (SQL statements or code)
- Expected vs actual behavior
- Error messages or stack traces
