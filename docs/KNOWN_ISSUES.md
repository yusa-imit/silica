# Known Issues

## In This Version

What Silica does not have at all is in the [README](../README.md#what-is-not-there).

### Power cuts on macOS and Windows

On macOS, Silica calls `fsync`, which does not wait for the cache of the drive, so a power cut can take the last
commits. `--full-fsync` or `OpenOptions.full_fsync` waits for it (`F_FULLFSYNC`). The power cut tests simulate a disk
that keeps what an fsync has reported. On macOS and Windows, CI only checks the build.

## In v2.0.0

### GIN indexes are small

A GIN index has room for a few dozen different elements, and for one element in about 500 rows. An INSERT
that goes over that fails, and one with an element of more than 65,535 bytes ends the server. A query that uses
the index also misses equal elements that look different, such as 1.0 for `prices @> '{1.00}'`. Drop the index
then: queries work without it.

### Full-text search takes every query for a list of words

A query finds the rows with all of its words, also if it says something else: `cat | dog` wants both, and `!`, `<->`
and `:*` are not looked at. Words with letters other than A to Z are lost, so nothing finds a text in Korean.
Many words have another stem than in PostgreSQL. A TSVECTOR that v2.0.0 has stored needs an
`UPDATE articles SET document = to_tsvector(body)` in a later version.

## In v1.0.0 and v1.0.1

All of these are fixed in v2.0.0. The first `open` with v2.0.0 writes such a file anew, with all its indexes,
and keeps the old one as `<database>-v1`.

### Statements delete, change or find the wrong rows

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

The [changelog](../CHANGELOG.md) has the whole list under "Fixed". v2.0.0 cannot know which rows
are wrong, so look at tables that such statements have written.

### Commits are lost when the process is killed

By default, a commit is only in memory until the database is closed. After a crash or `kill -9`, the
rows are gone, and often their tables too. Open the database with `wal_mode = true`. The `silica`
program has no option for it.

### A commit that failed is reported as a success

With `wal_mode`, and a disk that is full or has an error, COMMIT and statements outside a transaction can
report success although nothing was saved.

### Two processes lose each other's rows

Nothing stops two processes from opening one file. Each keeps pages in memory and writes them over
those of the other. Let only one process use a file at a time: stop the server before you open its
database in the shell.

### Clients of a server share one transaction

While a client is in a transaction, the statements of the others are a part of it. They report
success, and are gone if that client rolls back. If it disconnects without COMMIT, nothing is
committed any more until somebody sends a COMMIT. Use BEGIN only while one client is connected.

### The server changes values on the way

A client of `silica server` gets NULL as the text `NULL`, and a date or a time as a number. A
parameter that looks like a number is stored as one, so `007` becomes `7` in a TEXT column, the text
`null` becomes NULL, and NULL becomes an empty text. Parameters in the binary format, which many
drivers use for numbers, are stored as garbage. The rows cannot be repaired: load them again after
the update if programs wrote them with parameters.

### Copies of an open database are incomplete

`.backup`, `.save` and any other copy of the file miss the changes that the running process has only
in memory. Close the database first, and copy the `-wal` file too if there is one.

### Commits of a process with `wal_mode` are missing without it

After a process with `wal_mode` was killed, its last commits are only in the `-wal` file. A process
without `wal_mode` ignores that file. Open and close the database once with `wal_mode` before.

### DELETE and UPDATE do nothing after a reopen

A process does not see the rows that an earlier process wrote, except in a SELECT outside a
transaction. DELETE and UPDATE report success and change nothing.

Rows that a DELETE left behind are still there, and DELETE works
on them in v2.0.0. An UPDATE that did nothing has to be run again.

### Pages of deleted rows are used twice

After many rows were deleted or rolled back, new rows can overwrite others. Rows get lost or show
up twice, tables disappear, or a statement never ends.

Tables that disappeared come back when v2.0.0 opens the file. Rows that were overwritten
are gone. Dump the tables and load them into a new file if a file shows signs of this.

### Tables larger than the page cache cannot be read

A query that reads all rows of a table with more than about 8 MB fails with `StorageError`. The rows
are in the file. v2.0.0 reads them, and so does a larger `cache_size`.

### Hash and GIN indexes are empty after a reopen

Queries that use such an index miss rows.

### Rejected and rolled back changes are in the file

After a reopen, the row of an INSERT that failed with a UNIQUE or PRIMARY KEY error is there. So are
the changes of a transaction that was open when the database was closed. Such rows look like all
others, so v2.0.0 cannot remove them by itself. Look for duplicates with a query like
`SELECT id, count(*) FROM t GROUP BY id HAVING count(*) > 1` and delete what does not belong there.

### Indexes miss rows after CREATE INDEX or UPDATE

CREATE INDEX leaves out the rows that the table has. An index that is not unique has only one row for
each value. UPDATE does not check UNIQUE, and then the index is wrong too. v2.0.0 keeps the
duplicates that a unique column has, and warns about them. `REINDEX` fails with
`UniqueConstraintViolation` until they are gone.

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
