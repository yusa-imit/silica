# Silica

A relational database in one file, written in Zig. A program can use it as a library, and
`silica server` serves it to PostgreSQL clients.

[![CI](https://github.com/yusa-imit/silica/workflows/CI/badge.svg)](https://github.com/yusa-imit/silica/actions)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Zig](https://img.shields.io/badge/zig-0.17.x-orange.svg)](https://ziglang.org)

> **Silica is experimental.** Do not keep data in it that you have nowhere else, and expect the file
> format to change again.
>
> **Versions 1.0.0 and 1.0.1 lose data**, even without a crash. If you have one of them, see
> [Files of Older Versions](#files-of-older-versions) and [Known Issues](docs/KNOWN_ISSUES.md).

Its SQL follows PostgreSQL. What Silica cannot do is meant to be an error and not a wrong answer: CI
runs random statements in Silica and in PostgreSQL 16, and one different answer makes it fail.

## What Works

- **Statements**: SELECT with inner and outer joins, subqueries, recursive CTEs, window functions,
  GROUPING SETS, UNION, INTERSECT and EXCEPT. INSERT with ON CONFLICT and RETURNING, UPDATE, DELETE,
  MERGE, COPY from and to files and clients. Files that `pg_dump` made of PostgreSQL can be read.
- **Types**: SMALLINT, INTEGER, BIGINT, REAL, DOUBLE PRECISION, NUMERIC, BOOLEAN, TEXT, VARCHAR, CHAR,
  BLOB, DATE, TIME, TIMESTAMP, TIMESTAMPTZ, INTERVAL, UUID, INET, CIDR, JSON, JSONB, TSVECTOR, TSQUERY,
  ranges such as TSTZRANGE, multiranges, arrays, and enums, domains and composite types of your own.
- **Constraints**: PRIMARY KEY, UNIQUE, NOT NULL, CHECK, foreign keys with their actions, defaults,
  generated columns.
- **Schema**: schemas with a search path, views that can be written to, triggers and functions in SQL and
  PL/pgSQL, row-level security policies, partitions, temporary tables, CREATE TABLE AS, and ALTER TABLE
  for columns, their types, defaults and constraints.
- **Transactions**: BEGIN, COMMIT, ROLLBACK and savepoints. A commit survives a crash, see
  [What a Commit Promises](#what-a-commit-promises).
- **Indexes** for `column = value`, and GIN indexes for `@>`, `@@` and `LIKE '%word%'`. PRIMARY KEY and UNIQUE have one.
- **Full-text search** with `to_tsvector`, all forms of queries, ranks and headlines, for English and for words as
  they are.
- **Server**: version 3 of PostgreSQL's protocol, with psql and the drivers for Python. See
  [What the Server Supports](docs/GETTING_STARTED.md#what-the-server-supports).
- **Backups** of a running server with `pg_dump`, `pg_dumpall` and `pg_restore`. See
  [Backup & Restore](docs/OPERATIONS_GUIDE.md#backup--restore).
- **Back to any moment**, such as the one before a wrong `DELETE`, with `silica server --archive DIR` and
  `silica restore`. See [An Archive](docs/OPERATIONS_GUIDE.md#an-archive-back-to-any-moment).
- **Three servers** with the same database, that go on without one of them and lose no commit. See
  [Three Servers](docs/THREE_SERVERS.md).
- **Shell**: `silica mydb.db`, with `.dump`, `.backup` and `.import`.

## What Is Not There

- **No TLS.** What goes over the network is not encrypted. And without `--auth scram-sha-256`, everyone
  who can reach the port of the server can read and write everything. It listens on 127.0.0.1 unless
  `--host` says otherwise.
- **One writer at a time.** Reading never waits. But while a transaction that has changed something is
  open, the changes of all others wait up to five seconds and then fail.
- **No recovery to a point in time**, and no way to send the changes of one database to another one.
- **SQL that is an error**: inheritance other than that of partitions, rules and arrays of a domain.
- **In the library and the shell, a statement that fails in a transaction does not end it.** COMMIT keeps
  what the others did. The server undoes all of them, as PostgreSQL does.
- **No interface for C** or other languages. They can use the server.

## A Database in Your Program

```
zig fetch --save https://github.com/yusa-imit/silica/archive/refs/tags/v2.0.0.tar.gz
```

In `build.zig`:

```zig build.zig
const silica = b.dependency("silica", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("silica", silica.module("silica"));
```

And in the program, which is [`examples/embedded.zig`](examples/embedded.zig):

```zig
const std = @import("std");
const silica = @import("silica");

pub fn main(init: std.process.Init) !void {
    var buffer: [256]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buffer);
    try printUsers(init.io, init.gpa, "myapp.db", &stdout.interface);
    try stdout.interface.flush();
}

/// Opens the database at `path`, and makes it if there is none.
fn printUsers(io: std.Io, gpa: std.mem.Allocator, path: []const u8, out: *std.Io.Writer) !void {
    var db = try silica.Database.open(io, gpa, path, .{});
    defer db.close();
    try run(&db, "CREATE TABLE IF NOT EXISTS users (id SERIAL PRIMARY KEY, name TEXT NOT NULL)");

    // A value goes in as a parameter, never as a part of the text of the statement
    var insert = try db.prepare(gpa, "INSERT INTO users (name) VALUES ($1)");
    defer insert.close();
    for ([_][]const u8{ "Alice", "Bob" }) |name| {
        try insert.bind(0, .{ .text = name });
        var result = try insert.execute();
        result.close(gpa);
    }

    var users = try db.exec("SELECT id, name FROM users ORDER BY id");
    defer users.close(gpa);
    while (try users.rows.?.next()) |next| {
        var row = next;
        defer row.deinit();
        try out.print("{d} {s}\n", .{ row.values[0].integer, row.values[1].text });
    }
}

/// For a statement whose result does not matter. It can still fail.
fn run(db: *silica.Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(db.allocator);
}
```

Threads can share a `Database`, but then they share its transaction too. For transactions of its own,
a thread gets a session: `db.openSession(allocator, .{})` gives a `Database` like the first one. Sessions
read at the same time, and none of them waits for one that writes. Two that write take turns: the second
one waits until the first has ended its transaction.

## The Program

The [releases](https://github.com/yusa-imit/silica/releases) have it for Linux, macOS and Windows. There are
no packages for `apt` or `brew`. To build it, you need Zig 0.17.1 or a later 0.17.x:

```bash
git clone --branch v2.0.0 https://github.com/yusa-imit/silica.git
cd silica
zig build -Doptimize=safe
sudo cp zig-out/bin/silica /usr/local/bin/
```

The shell reads statements from the terminal or from a file:

```bash
silica mydb.db
silica mydb.db < examples/quickstart.sql
echo 'SELECT * FROM users;' | silica --csv mydb.db > users.csv
```

If nobody types, it writes the answers and nothing else. It goes on after a statement that fails, unless
`.bail on` comes before, and ends with the exit code 1.

The server serves one file. It ignores the name of the user and of the database:

```bash
silica server --port 5433 mydb.db
psql -h localhost -p 5433 -U me mydb
```

## What a Commit Promises

A statement outside a transaction, or a COMMIT, returns when its changes are in the log and the operating
system has reported them as written to the disk. The log is in files of the directory `mydb.db-wal`. With
the default settings:

| | Statements that reported success | The one that was running |
|---|---|---|
| The process crashes or is killed (`kill -9`) | all are there | is there as a whole or not at all |
| The system crashes or loses power, on Linux | all are there | is there as a whole or not at all |
| The same on macOS | the last ones can be missing without `--full-fsync`, see below | |
| The disk is full or has an error | all are there | fails with an error, changes nothing |

- On macOS, `fsync` hands the data to the drive and does not wait until the drive has written it from
  its cache. A power cut can take the last commits and, if the drive has changed the order, damage the
  file. SQLite and PostgreSQL have the same default there. With `--full-fsync`, or
  `OpenOptions.full_fsync` in a program, each commit waits for the drive too and takes many times as long.
  [Three servers](docs/THREE_SERVERS.md) always do.
- A disk with errors can also refuse to take a failed statement back out of the log. If the process ends
  before that has worked, the statement can be there after the next `open`.
- No database can keep more than the disk does. Some disks report data as written that is still in a
  cache without a battery.
- `mydb.db` and `mydb.db-wal` belong together. After a crash, the last commits are in the log until the
  next `open`, which puts them into the file. A clean close deletes the log. Do not delete or move only
  one of them, and use `pg_dump`, `.backup` or `Database.backup` to copy a database that is open.
- One process can have a file open at a time. Others get `error.FileLocked`.

### What It Costs

Each commit waits for the disk once, so many small commits are slow and rows in one transaction are
not. Rows per second, with one INSERT for each row:

| Rows in one commit | Default | `wal_mode = false` |
|---|---|---|
| 1 | 11,000 | 49,000 |
| 100 | 96,000 | 125,000 |
| 10,000 | 132,000 | 131,000 |

Measured with `zig build bench -Doptimize=ReleaseFast` on a cloud machine where an `fsync` of the log
takes 0.08 ms. The first line depends on that time most of all: with an `fsync` of 5 ms, it is about 200.

Connections of a server that commit at the same time wait together, because one `fsync` is for all of
them. INSERT statements per second on that machine, each a commit of its own, with `pgbench`:

| Connections | Statements per second |
|---|---|
| 1 | 6,000 |
| 8 | 11,000 |
| 32 | 11,500 |

`OpenOptions.wal_mode = false` is for data that can be made again. A commit then survives the end of the
process, also if it is killed, but it does not wait for the disk: a power cut can take the last commits or
leave a damaged file.

## Files of Older Versions

The first `open` of a file of v1.0.x writes everything in it to a new file and gives that the old name.
The old file stays as `mydb.db-v1`, and there has to be room on the disk for both. Delete it when you do
not want to go back.

That `open` prints a warning for each table with values or rows that v1.0.x should have refused. What it
cannot see are rows that v1.0.x has changed or deleted by mistake. The [changelog](CHANGELOG.md) says what
to look at, under 2.0.0.

Files of v2.0.0 open as they are. After the first change, v2.0.0 does not open them any more and says that a newer
version of Silica has written the file. So copy the file before you try a new version, if you may want to go back.

## Tests

| Command | What it does |
|---|---|
| `zig build test` | All tests that need nothing but Zig, and the examples |
| `zig build test-postgres` | Runs random statements here and in the PostgreSQL of this machine, and compares every answer |
| `zig build test-sqllogictest` | Runs files of SQLite's collection of queries. Syntax that Silica does not have counts as refused, not as wrong |
| `zig build test-sqlite` | Compares random sessions with SQLite, with reopened files between them |
| `zig build test-clients` | Uses the server through psql and libpq, also with many clients that move money at the same time |
| `zig build test-fuzz` | Runs statements and messages that are made by chance, most of them wrong. None may end the process or keep memory |
| `zig build test-kill` | Kills processes at 200 random moments and compares what is left with SQLite |
| `zig build test-group` | Kills, freezes and stops one of three servers, cuts it off and takes its power away, 100 times each, and compares what the clients were told with what is there |
| `zig build bench` | Measures single operations. `tpcc` measures short transactions, and `tpch` questions about many rows |

Other tests let every write and every fsync fail, and open the files that a power cut can leave at every
write.

## Documentation

- [Known Issues](docs/KNOWN_ISSUES.md): what is wrong in the released versions, and how to look at a
  file of theirs
- [Changelog](CHANGELOG.md)
- [Getting Started](docs/GETTING_STARTED.md), [SQL Reference](docs/SQL_REFERENCE.md),
  [settings](docs/CONFIGURATION.md) and [Three Servers](docs/THREE_SERVERS.md)
- [Coming from PostgreSQL or SQLite](docs/SQL_REFERENCE.md#coming-from-another-database)
- [API Reference](docs/API_REFERENCE.md) for programs in Zig
- [Test Your Program Against Power Cuts](docs/CRASH_TESTS.md): your program and its database on a computer that loses
  its power, the same way for the same seed
- [Operations Guide](docs/OPERATIONS_GUIDE.md): a server that starts by itself, backups, monitoring, security
- [Architecture](docs/ARCHITECTURE_GUIDE.md)

The [product document](docs/PRD.md) and the [packaging guide](docs/PACKAGING.md) tell what was planned, as if it were
there.

## License

MIT, see [LICENSE](LICENSE).
