# Getting Started

Silica is experimental: see [what works and what does not](../README.md#what-works) before you build on
it. CI runs the code on this page.

- [Install](#install)
- [The shell](#the-shell)
- [SQL](#sql)
- [In a program](#in-a-program)
- [The server](#the-server)
- [Copies of a database](#copies-of-a-database)
- [When something fails](#when-something-fails)

## Install

Download the archive for your system from the [releases](https://github.com/yusa-imit/silica/releases) and
put the program `silica` where your system finds it. Or build it with Zig 0.17.1 or a later 0.17.x from
[ziglang.org](https://ziglang.org/download/):

```bash
git clone --branch v2.0.0 https://github.com/yusa-imit/silica.git
cd silica
zig build -Doptimize=safe
sudo cp zig-out/bin/silica /usr/local/bin/
silica --version
```

## The Shell

`silica mydb.db` opens a database, and makes it if there is none. Statements end with `;`. Commands of
the shell start with a point, and `.help` lists them:

- `.tables` and `.schema users` show what is there.
- `.mode csv` changes how rows are written: table, csv, json, jsonl or plain.
- `.read file.sql` runs a file, and `.bail on` stops it at the first error.
- `.import people.csv users` reads rows from a CSV file into a table.
- `.quit` closes the database.

The arrow keys go through a statement and bring back the ones before it, also those of earlier days. Tab
completes keywords, functions, commands, and the names of tables and columns. Enter goes to the next line until
the statement has its `;`. Ctrl+C clears what you have typed, or stops the statement that runs.

The statements are kept in `.silica_history` in your home directory, which nobody else can read. Those with a
password are not. `SILICA_HISTORY` names another file, and none if it is empty.

## SQL

The SQL is the one of PostgreSQL as far as it goes. The [SQL Reference](SQL_REFERENCE.md) has all of it.

A table has a type and constraints for each column. They hold for every row, whoever writes it:

```sql
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE posts (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL CHECK (length(title) > 0),
    views INTEGER DEFAULT 0,
    tags JSONB
);
```

RETURNING gives the rows back that a statement has written, with their numbers:

```sql
INSERT INTO users (name) VALUES ('Alice'), ('Bob') RETURNING id, name;

INSERT INTO posts (user_id, title, views, tags) VALUES
    (1, 'Why Zig', 120, '["zig"]'),
    (1, 'Pages and trees', 80, '["zig", "database"]'),
    (2, 'Hello', 3, '[]');

UPDATE posts SET views = views + 1 WHERE title = 'Hello' RETURNING views;
```

Queries can join tables, group rows and look at the rows around each one:

```sql
SELECT users.name, count(*) AS posts, sum(posts.views) AS views
FROM users JOIN posts ON posts.user_id = users.id
GROUP BY users.name
ORDER BY views DESC;

SELECT title, views, rank() OVER (ORDER BY views DESC) AS place FROM posts;

WITH popular AS (SELECT * FROM posts WHERE views > 50)
SELECT title FROM popular WHERE tags @> '["database"]';
```

Statements between BEGIN and COMMIT are saved together. A savepoint takes back only what came after it:

```sql
BEGIN;
INSERT INTO users (name) VALUES ('Carol');
SAVEPOINT before_dave;
INSERT INTO users (name) VALUES ('Dave');
ROLLBACK TO before_dave;
COMMIT;
```

A statement that fails changes nothing, but the transaction goes on, unlike in PostgreSQL. Send ROLLBACK
if the rest makes no sense without it.

Dates and times are written as a text, and converted where the type is not clear:

```sql
SELECT name FROM users WHERE created_at > current_timestamp - INTERVAL '1 day';
SELECT CAST('2026-01-31' AS DATE) + 1;
```

An index makes `column = value` fast. PRIMARY KEY and UNIQUE have one already:

```sql
CREATE INDEX posts_user ON posts (user_id);
DELETE FROM posts WHERE user_id = 2;
```

It can have the value of an expression, and only some of the rows:

```sql
CREATE UNIQUE INDEX users_name ON users (lower(name));
CREATE INDEX posts_long ON posts (user_id) WHERE length(title) > 100;
```

## In a Program

[The README](../README.md#a-database-in-your-program) shows how to add Silica to a project, and a whole
program. The functions here are from [`examples/guide.zig`](../examples/guide.zig).

`Database.exec` runs one statement. For values from outside, prepare the statement with `$1`, `$2` and
bind them, counted from 0. Whoever gets a result closes it, also when there are no rows:

```zig
/// Runs a statement whose rows do not matter, with a value for each of its parameters.
fn execute(db: *silica.Database, sql: []const u8, parameters: []const silica.Value) !void {
    var statement = try db.prepare(db.allocator, sql);
    defer statement.close();
    for (parameters, 0..) |parameter, i| try statement.bind(i, parameter);
    var result = try statement.execute();
    result.close(db.allocator);
}
```

A transaction is made of the same statements:

```zig
/// Moves an amount from one account to another: both updates are saved, or neither is.
fn transfer(db: *silica.Database, from: i64, to: i64, amount: i64) !void {
    try execute(db, "BEGIN", &.{});
    errdefer execute(db, "ROLLBACK", &.{}) catch {};
    const move = "UPDATE accounts SET balance = balance + $1 WHERE id = $2";
    try execute(db, move, &.{ .{ .integer = -amount }, .{ .integer = from } });
    try execute(db, move, &.{ .{ .integer = amount }, .{ .integer = to } });
    try execute(db, "COMMIT", &.{});
}
```

`errdefer` brings the first update back when the second one fails, for example with
`error.CheckConstraintViolation`. The errors are in `EngineError` of
[`src/sql/engine.zig`](../src/sql/engine.zig). `db.failure(err)` says more about the last one: a message with
the name that is wrong or the rule that is broken, the SQLSTATE of PostgreSQL, and the byte of the statement
where the mistake is. Ask before the next statement, ROLLBACK included.

```zig
/// Runs a statement and prints why it has failed.
fn tryStatement(db: *silica.Database, sql: []const u8) !void {
    var result = db.exec(sql) catch |err| {
        const why = db.failure(err);
        std.debug.print("{s}: {s}\n", .{ why.sqlstate, why.message });
        return err;
    };
    result.close(db.allocator);
}
```

Rows are read from the file one after the other. `acquire` keeps other threads out until all are read:

```zig
/// The names of the accounts with at least `balance`. The caller frees each and the slice.
fn namesFrom(gpa: std.mem.Allocator, db: *silica.Database, balance: i64) ![]const []const u8 {
    // Other threads cannot use the database until all rows are read
    const held = db.acquire();
    defer held.release();
    var statement = try held.prepare(gpa, "SELECT name FROM accounts WHERE balance >= $1 ORDER BY id");
    defer statement.close();
    try statement.bind(0, .{ .integer = balance });
    var result = try held.execute(&statement);
    defer result.close(gpa);

    var names: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (names.items) |name| gpa.free(name);
        names.deinit(gpa);
    }
    while (try result.rows.?.next()) |next| {
        var row = next;
        defer row.deinit();
        // The values of a row are gone after `deinit`
        const name = try gpa.dupe(u8, row.values[0].text);
        errdefer gpa.free(name);
        try names.append(gpa, name);
    }
    return names.toOwnedSlice(gpa);
}
```

The fields of `silica.Value` say what a value is: `.integer`, `.real`, `.text`, `.boolean`,
`.null_value` and so on. A `.date` counts days and a `.timestamp` microseconds since 1970-01-01.

`Database.open` takes `OpenOptions`. The most useful ones:

| Option | Default | Meaning |
|---|---|---|
| `cache_size` | 2000 | Pages to keep in memory, of 4096 bytes each |
| `wal_mode` | `true` | With `false`, commits are faster and a power cut can damage the file |
| `full_fsync` | `false` | With `true`, a commit on macOS waits for the cache of the drive too, so that a power cut takes none. It is much slower |
| `exclusive` | `true` | Fail with `error.FileLocked` if the file is open already. With `false` everywhere, each `Database` of one process is a session with its own transactions |

The path `:memory:` makes a database that ends with `close`.

## The Server

The server serves one database file, and makes it if there is none:

```bash
silica server --port 5433 --max-connections 100 mydb.db
```

The server keeps the pages that were read last in memory, 128 MB of them. With a larger database and memory to
spare, give it more: `--cache-size 2gb`. A transaction that changes much takes as much again. `SHOW shared_buffers`
says how much the server has. The shell has the same option.

It does not encrypt, and asks nobody for a password unless you want that. It listens on 127.0.0.1 unless
`--host` says otherwise, and then everyone who reaches the port can read and change everything.

### Passwords

Give the roles that may connect a password, in the shell or through the server as it is:

```sql
CREATE ROLE app LOGIN PASSWORD 'something long';
GRANT CREATE ON SCHEMA public TO app;
```

A role may do what it has a [privilege](SQL_REFERENCE.md#roles-and-privileges) for, and everything with the tables that
it has made. `app` can make some because of the GRANT. For the tables that are there already, it needs others, such as
`GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO app`.

Then start the server so that it asks for them:

```bash
silica server --auth scram-sha-256 mydb.db
psql -h localhost -p 5433 -U app -d mydb
```

This is SCRAM-SHA-256, the way of PostgreSQL to log in, and all its drivers know it. The password does not
go over the network, and the file does not have it. But the statements and their rows do go over the network
as they are. The user `silica`, who may do everything, can log in too once it has a password:
`ALTER ROLE silica PASSWORD '...'`.

### psql

```bash
psql -h localhost -p 5433 -U me -d mydb
```

```text
mydb=> CREATE TABLE users (id SERIAL PRIMARY KEY, name TEXT);
CREATE TABLE
mydb=> INSERT INTO users (name) VALUES ('Alice'), ('Bob');
INSERT 0 2
mydb=> SELECT * FROM users;
 id | name  
----+-------
  1 | Alice
  2 | Bob
(2 rows)
```

The server has one database, whatever name the client gives.

Several servers can have the same database and go on when one of them is gone: see
[Three Servers](THREE_SERVERS.md).

### Drivers

Drivers of PostgreSQL can use the server. Those that have been tried are psycopg 2
and 3, asyncpg and pg8000 for Python.

```python
import psycopg2

conn = psycopg2.connect(host="localhost", port=5433, user="me", dbname="mydb")
cur = conn.cursor()
cur.execute("SELECT id, name FROM users WHERE id = %s", (1,))
for row in cur.fetchall():
    print(row)
conn.close()
```

### What the Server Supports

The server speaks version 3.0 of the PostgreSQL protocol, the simple and the extended one. Its SQL
is the one of silica, so what is missing in the [SQL reference](SQL_REFERENCE.md) is missing here
too.

**Types.** A client gets each column and each parameter with a type of PostgreSQL:

| silica | PostgreSQL | | silica | PostgreSQL |
|---|---|---|---|---|
| SMALLINT, INTEGER, BIGINT | smallint, integer, bigint | | INTERVAL | interval |
| REAL, DOUBLE PRECISION | double precision | | NUMERIC | numeric |
| TEXT, VARCHAR, CHAR | text, character varying, character | | UUID | uuid |
| BLOB | bytea | | JSON, JSONB | json, jsonb |
| BOOLEAN | boolean | | arrays | arrays of these types |
| DATE, TIME, TIMESTAMP | date, time, timestamp | | TSVECTOR, TSQUERY | tsvector, tsquery |
| TIMESTAMPTZ | timestamptz | | INET, CIDR | inet, cidr |
| INT4RANGE, TSTZRANGE, ... | the same | | INT4MULTIRANGE, ... | the same |

Values go in both directions as text or in the binary format. The time zone of a session is UTC, or the one that the program gives when it connects, as the
driver for Java does.

**Errors** have the SQLSTATE of PostgreSQL and name what is wrong, most of them in its words. psql shows the place in
the statement:

```
=> SELECT nme FROM accounts;
ERROR:  column "nme" does not exist
LINE 1: SELECT nme FROM accounts;
               ^
```

**Transactions.** Each connection is a session with transactions and settings of its own. It reads what is committed
and never waits for that. Only one transaction at a time can change something: while it is open, the changes of the
other clients wait up to five seconds and then fail with SQLSTATE 55P03. The statements between two Sync messages are
one transaction, as are those of one simple query, so an error undoes all of them that no COMMIT in between has kept.
After an error between BEGIN and COMMIT, the other statements fail with 25P02 until the client sends ROLLBACK or goes
back to a savepoint, and COMMIT answers ROLLBACK.

**COPY** from and to the client has all three formats, so `\copy` in psql, `copy` in the drivers and
`pg_restore` work. See [COPY](SQL_REFERENCE.md#copy).

**A statement stops** when its client asks for that, as with Ctrl-C in psql, or when its time is over. See
[Stopping a Statement](SQL_REFERENCE.md#stopping-a-statement).

**LISTEN and NOTIFY** wake other clients when something has happened, also those that send nothing. See
[LISTEN and NOTIFY](SQL_REFERENCE.md#listen-and-notify).

**Cursors** give a large result a few rows at a time: `DECLARE`, `FETCH` and what the drivers make of them, such as
`conn.cursor("name")` in psycopg. See [Cursors](SQL_REFERENCE.md#cursors).

**Not there yet:**
- TLS. The server listens on 127.0.0.1 by default.

## A Database of PostgreSQL

Silica reads the files that `pg_dump` writes, in the shell or with psql through the server:

```bash
pg_dump mydb > mydb.sql
silica mydb.db < mydb.sql
```

Functions, procedures and triggers in PL/pgSQL come along. What Silica does not have is an error, and the
rest goes on: a rule or an operator of your own, for example. Look at the errors before you trust the copy.

It goes the other way too: `pg_dump` reads a server of Silica, and PostgreSQL 16 loads the file.

## Copies of a Database

While a database is open, its last commits are in a log, in the directory `mydb.db-wal`. So copy it with
Silica and not with `cp`:

- `.backup copy.db` in the shell, or `Database.backup` in a program, writes a whole new file.
- `.dump` writes the statements that make the database again. Newer versions of Silica can read them,
  also when they cannot read the file. `.output backup.sql` before it writes them to a file.

A server that runs has the file for itself. Take a backup of it with `pg_dump`, or with `pg_dump -Fc` for
`pg_restore`:

```bash
pg_dump -h localhost -p 5433 -U silica silica > backup.sql
silica restored.db < backup.sql
```

See [Backup & Restore](OPERATIONS_GUIDE.md#backup--restore) for the roles, what a dump leaves out, and a
script for every night. With an [archive](OPERATIONS_GUIDE.md#an-archive-back-to-any-moment), a server can
bring back the database as it was at any time, and not only at the time of a backup.

## When Something Fails

- **`error.FileLocked`**, or "Another process has the database open": a file can be open once at a time.
  To use a database from several programs, run the server and connect to it.
- **A statement waits and then fails with 55P03**: another client has changed something and not ended
  its transaction. Try again, and keep transactions short.
- **40001**: a transaction of the level REPEATABLE READ or SERIALIZABLE has read something, and then
  another one has committed a change. Run the transaction again from BEGIN on.
- **`UnsupportedVersion`**: a newer version of Silica has written the file. Version 1 says `InvalidMagic`.
- **`Corrupted`** or `InvalidMagic`: the file is not a Silica database, or it is damaged.
- **`PathAlreadyExists`**: a file of version 1 is kept as `mydb.db-v1` when it gets the new format, but
  there is another file with that name.
- **An answer is wrong**: that is a bug. Please [report it](https://github.com/yusa-imit/silica/issues)
  with the statements that show it. [Known Issues](KNOWN_ISSUES.md) has the ones of the released
  versions.
