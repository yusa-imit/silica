# Silica Operations Guide

How to run a server of Silica, look at what it does, make backups and find out what is wrong.
[Getting Started](GETTING_STARTED.md) has the first steps, and [the README](../README.md#what-is-not-there) what
is missing.

## Table of Contents

1. [Installation](#installation)
2. [A Server That Starts by Itself](#a-server-that-starts-by-itself)
3. [Backup & Restore](#backup--restore)
4. [Monitoring](#monitoring)
5. [Making It Faster](#making-it-faster)
6. [Upkeep](#upkeep)
7. [When Something Is Wrong](#when-something-is-wrong)
8. [Security](#security)

---

## Installation

Each [release](https://github.com/yusa-imit/silica/releases) has programs for Linux, macOS and Windows. There are no
packages for Homebrew, apt or dnf.

From the source, with Zig 0.17.1 or a later 0.17:

```bash
git clone https://github.com/yusa-imit/silica
cd silica
zig build -Doptimize=ReleaseSafe
sudo cp zig-out/bin/silica /usr/local/bin/
silica --version
```

`ReleaseSafe` ends the program where it has a mistake, and `ReleaseFast` would go on with wrong data. The releases are
built that way too.

Such a build takes more than 6 GB of memory for each program, and builds as many of them at a time as there is memory
for. With less than 7 GB, it says so and stops. `--maxrss 7GiB` lets it go on, into the swap space.

It is tested on Linux. On macOS and Windows, CI only checks that it builds.

## A Server That Starts by Itself

On Linux with systemd, give the server a user and a directory of its own:

```bash
sudo useradd --system --home-dir /var/lib/silica --create-home --shell /usr/sbin/nologin silica
sudo chmod 700 /var/lib/silica
```

And `/etc/systemd/system/silica.service`:

```ini
[Unit]
Description=Silica Database Server
After=network.target

[Service]
Type=simple
User=silica
Group=silica
WorkingDirectory=/var/lib/silica
ExecStart=/usr/local/bin/silica server --port 5433 /var/lib/silica/silica.db
Restart=on-failure
RestartSec=5s

NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/silica

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now silica
systemctl status silica
```

**What is where:**

| | |
|---|---|
| `/var/lib/silica/silica.db` | The database |
| `/var/lib/silica/silica.db-wal/` | The log with the last commits. It belongs to the database: never delete or move one of them alone |
| `/etc/silica/silica.conf` | The [settings](CONFIGURATION.md) of a session at its beginning, if you want others |
| `journalctl -u silica` | What the server says. It writes to stderr and has no log file of its own |

`silica --help` lists the options of the server: the port, the address, how many clients there can be, the memory
for pages and the way to log in. They are options and not settings of the file.

**It stops** with `systemctl stop`, Ctrl+C or a `SIGTERM`. The clients get the error 57P01, "terminating connection due
to administrator command", what they have not committed is taken back, and the database is closed. This takes a moment,
or up to 10 seconds if a client does not read its answers. A second signal ends the process at once, and so does
`SIGKILL`. No commit is lost then either, but the next start has to read the log.

**Several servers** with the same database, which go on when one of them is gone: see
[Three Servers](THREE_SERVERS.md).

---

## Backup & Restore

There are three ways, and a file system copy of a running database is none of them: its last commits
are in the log next to the file, so such a copy misses changes and can be damaged.

| | The server runs | The result | Read by |
|---|---|---|---|
| `pg_dump` | yes | SQL text, or an archive for `pg_restore` | every later version of Silica, and PostgreSQL |
| `.dump` of the shell | no | SQL text | every later version of Silica |
| `.backup` of the shell, `Database.backup` of the library | no | a database file | Silica |

### pg_dump: a Backup of a Running Server

The programs of PostgreSQL work with the server: `pg_dump`, `pg_dumpall` and `pg_restore`, tested with
those of PostgreSQL 16. All rows are of the moment at which `pg_dump` begins, and nobody has to wait.

```bash
# The whole database as SQL text
pg_dump -h localhost -p 5433 -U silica silica > backup.sql

# Compressed, for pg_restore, which can take parts out of it
pg_dump -h localhost -p 5433 -U silica -Fc -f backup.dump silica

# Some tables, or no rows
pg_dump -h localhost -p 5433 -U silica -t users -t orders silica > partial.sql
pg_dump -h localhost -p 5433 -U silica --schema-only silica > schema.sql
```

A file of Silica is one database, so its name does not matter. The roles are not part of a dump of a
database. `pg_dumpall` writes them, with their passwords in the form in which the server stores them:

```bash
pg_dumpall -h localhost -p 5433 -U silica --roles-only > roles.sql
```

**Load it into an empty database**, with a server or without:

```bash
silica server --port 5434 restored.db &
psql -h localhost -p 5434 -U silica -f roles.sql silica
psql -h localhost -p 5434 -U silica -v ON_ERROR_STOP=1 -f backup.sql silica

# Or the archive, with three connections
pg_restore -h localhost -p 5434 -U silica -j 3 -d silica backup.dump

# Or without a server
cat roles.sql backup.sql | silica restored.db
```

The roles come first, because the dump gives them their tables and privileges. There is one error, which
is right: `role "silica" already exists`.

What to know:

- With `--auth`, the role has to be `silica` or another superuser. Others may not read everything, and
  `pg_dump` ends with an error when it meets a table that it may not read.
- `ANALYZE` after loading: the numbers for the planner are not in a dump.
- PostgreSQL 16 loads the files too. An operator of an extension in a view or in an index, such as `%`
  of pg_trgm, has no schema in the text. Silica finds it, and PostgreSQL does not.
- `pg_dump -j`, with several connections, is an error: the server cannot give its snapshot to another
  connection. `pg_restore -j` works.
- These are taken by Silica but not kept, so they are not in the dump: `FORCE ROW LEVEL SECURITY`,
  `COLLATE` of a column, `WITH (fillfactor = ...)`, the `CACHE` of a sequence, and `UNLOGGED`.
- To be sure of a backup, load it into a new file and look for other errors. There should be none.

### .dump and .backup: a Database Without a Server

One process at a time can have the file, so stop the server first. Then the shell writes the database as
SQL text:

```bash
printf '.output backup.sql\n.dump\n' | silica my.db
silica restored.db < backup.sql
```

The last line of a complete dump is `COMMIT;`. If the dump stops, the shell shows where. A file of
an older version can have values of another type than their column, and a dump does not take them:
`SELECT * FROM t WHERE typeof(a) <> 'integer'` finds them. Set the passwords of roles again after
loading, because they are not in the dump.

`.backup FILENAME` writes a new database file, which is faster. A program that embeds Silica makes such a
copy with `Database.backup(path)` while it goes on.

To copy the files themselves, stop the server and take both: `my.db` and the directory `my.db-wal`.

To put a copy back, delete the `-wal` directory next to the old database together with the database.
After a crash it is still there. Silica sets the log of another database aside, but do not rely on it.

### An Archive: Back to Any Moment

A dump is the database at one moment. With an archive, a server keeps all moments of the last days:

```bash
silica server --archive /backup/shop shop.db
```

Every second the server writes to `/backup/shop` what has changed, and once a day a new copy of the whole
database. Put the directory on another disk or a network drive, so that a broken disk does not take both.
Somebody has run a wrong `DELETE` at half past nine? This makes a new database, as it was a minute earlier,
while the server goes on:

```bash
$ silica restore /backup/shop
The database can be restored as it was at any time
  from 2027-01-30 02:00:00.12+00 to 2027-01-31 02:00:00.3+00 (1.2GiB)
  from 2027-01-31 02:00:00.3+00 to 2027-01-31 09:41:17.55+00 (1.1GiB)

$ silica restore /backup/shop before.db --until '2027-01-31 09:29:00'
before.db is the database as it was at 2027-01-31 09:28:59.71+00.
```

Take the rows that you miss out of `before.db`. To go back with the whole database instead, stop the server,
move `shop.db` and the directory `shop.db-wal` away, and give `before.db` the name `shop.db`. The archive goes
on with a new copy and keeps the old ones.

What to know:

- A time without an offset, such as `+09`, is one in UTC. Without `--until`, the database is what the archive
  has last. The time of a change is that of its `COMMIT`.
- `--archive-interval` (`1s`) says how often the server writes, so how much is lost with the disk of the
  database. `--archive-copy` (`1d`) says how old the last copy may get: restoring starts with a copy and makes
  the changes since. `--archive-keep` (`7d`, or `forever`) says how far back one can go. Older files are
  deleted then.
- The archive has pages of 4 KB, and each one that has changed since the last look is written once. An archive
  can be larger than the database where many rows in many places change all the time. The server also makes a
  new copy when the changes are larger than the last one.
- Clients wait for nothing. If the archive cannot be written, because its disk is full or gone, the server says so
  in its log and in [`pg_stat_archiver`](#5-what-to-watch), and goes on. It tries again, and what it still has to
  write stays in `shop.db-wal`. When that is more than 1 GB, the server gives up and begins with a new copy later: the
  time between is missing.
- After a crash of the server or a power cut, the last changes before it can be missing in the archive, up to
  one interval, though not in the database. Then too there is a new copy.
- With the unit of systemd above, name the directory in `ReadWritePaths` too.
- An archive belongs to one database, and one server at a time writes to it. Each of
  [three servers](THREE_SERVERS.md) can have one of its own.
- Try it before you need it, as with every backup.

A program that embeds Silica has the same with `silica.archive.Archive` and `silica.restore.Restore`.

Three servers keep the data on three machines, which helps against a broken disk and not against a wrong
`DELETE`: have an archive or make backups there too.

### A Backup Every Night

```bash
#!/bin/bash
# /usr/local/bin/silica-backup.sh
set -euo pipefail

dir=/backup/silica
name="$dir/silica-$(date +%Y%m%d-%H%M%S).dump"

pg_dump -h localhost -p 5433 -U silica -Fc -f "$name.part" silica
pg_restore --list "$name.part" > /dev/null
mv "$name.part" "$name"

# Keep the last 14 days. Only after a good backup: an error above ends the script.
find "$dir" -type f -name 'silica-*.dump' -mtime +14 -delete
```

```cron
# At 2 AM every day
0 2 * * * /usr/local/bin/silica-backup.sh
```

With a password, put it into `~/.pgpass` of the user who runs the script and not into the script.

---

## Monitoring

### 1. Connection Monitoring (`pg_stat_activity`)

```sql
SELECT pid, usename, application_name, client_addr, state, query
FROM pg_stat_activity;
```

It has a row for each session, and all sessions can see all of it. The columns are those of PostgreSQL 16:

| Column | Type | Description |
|--------|------|-------------|
| `pid` | INTEGER | The session, as `pg_backend_pid()` gives it there |
| `usename` | TEXT | The user name of the client. `silica` for a session in a program that has opened the file itself |
| `application_name` | TEXT | What the client has set as `application_name` |
| `client_addr`, `client_port` | TEXT, INTEGER | Where the client is. NULL and -1 without a server |
| `backend_start` | TIMESTAMPTZ | When the session began |
| `xact_start` | TIMESTAMPTZ | When its transaction began, NULL if there is none |
| `query_start` | TIMESTAMPTZ | When its last query began |
| `state_change` | TIMESTAMPTZ | When `state` changed the last time |
| `state` | TEXT | `active`, `idle`, `idle in transaction`, or `idle in transaction (aborted)` after an error |
| `query` | TEXT | The query that runs, or the last one: its first 1024 bytes |
| `wait_event_type`, `wait_event` | TEXT | What the session waits for, or NULL. See below |
| `backend_type` | TEXT | `client backend`, or `background worker` for the session that the server keeps for itself |

`backend_xid` is the number of the transaction while it changes something. `leader_pid`, `client_hostname`,
`backend_xmin` and `query_id` are always NULL.

| `wait_event_type` | `wait_event` | The session waits for |
|--------|------|-------------|
| `Client` | `ClientRead` | The next query of its client |
| `Lock` | `transactionid` | The end of a transaction that changes something, to change something itself |
| `Lock` | `advisory` | An [advisory lock](SQL_REFERENCE.md#advisory-locks) |
| `Timeout` | `PgSleep` | The end of `pg_sleep` |

**Common queries:**

```sql
-- Count connections by state
SELECT state, COUNT(*)
FROM pg_stat_activity
GROUP BY state;

-- Find long-running queries (> 1 minute)
SELECT pid, query, state,
       EXTRACT(EPOCH FROM (NOW() - query_start)) AS duration_seconds
FROM pg_stat_activity
WHERE state = 'active'
  AND query_start < NOW() - INTERVAL '1 minute';

-- Find transactions that somebody has left open
SELECT pid, usename, NOW() - xact_start AS age, query
FROM pg_stat_activity
WHERE state LIKE 'idle in transaction%'
ORDER BY xact_start;

-- Stop the query of a session, or end the session
SELECT pg_cancel_backend(12345);
SELECT pg_terminate_backend(12345);
```

### 2. Lock Monitoring (`pg_locks`)

```sql
SELECT locktype, mode, pid, classid, objid, granted
FROM pg_locks;
```

One session at a time can change the database. It has a row with the `locktype` `transactionid`, and so has each one
that waits for its end. There are no rows for single tables. The [advisory locks](SQL_REFERENCE.md#advisory-locks) of
all sessions are there too.

| Column | Type | Description |
|--------|------|-------------|
| `locktype` | TEXT | `transactionid` or `advisory` |
| `transactionid` | XID | The number of the transaction that changes something, also for those that wait for it |
| `mode` | TEXT | `ExclusiveLock` or `ShareLock` |
| `pid` | INTEGER | The session, as `pg_backend_pid()` gives it there |
| `classid`, `objid` | OID | The upper and the lower half of the number of an advisory lock, or its two numbers |
| `objsubid` | SMALLINT | 1 if the lock is on one number, 2 if it is on two |
| `granted` | BOOLEAN | FALSE while the session waits for the lock |
| `waitstart` | TIMESTAMPTZ | Since when it waits to change something. NULL for an advisory lock |

**Who waits for whom:**

```sql
SELECT waiting.pid, waiting.query, holder.pid AS waits_for, holder.state, holder.query AS its_last_query
FROM pg_stat_activity waiting
JOIN pg_stat_activity holder ON holder.pid = ANY (pg_blocking_pids(waiting.pid));
```

If its `state` is `idle in transaction`, a program has begun a transaction and not ended it.

### 3. What Takes Space

```sql
SELECT table_name,
       pg_size_pretty(pg_relation_size(table_name::regclass)) AS rows,
       pg_size_pretty(pg_indexes_size(table_name::regclass)) AS indexes
FROM information_schema.tables
WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
ORDER BY pg_total_relation_size(table_name::regclass) DESC;
```

### 4. What Is Used

The server counts what statements read and change. The views have the names and the columns of PostgreSQL 16, so
that its tools find them:

```sql
-- Indexes that no statement has used. Each costs time with every INSERT
SELECT relname, indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
JOIN pg_index USING (indexrelid)
WHERE idx_scan = 0 AND NOT indisunique
ORDER BY pg_relation_size(indexrelid) DESC;

-- Tables that are read from end to end, where an index could help
SELECT relname, seq_scan, seq_tup_read / seq_scan AS rows_each_time, idx_scan
FROM pg_stat_user_tables
WHERE seq_scan > 0
ORDER BY seq_tup_read DESC
LIMIT 10;

-- How often a page was in the cache already
SELECT round(100.0 * blks_hit / NULLIF(blks_hit + blks_read, 0), 1) AS percent
FROM pg_stat_database;
```

| View | Columns |
|---|---|
| `pg_stat_user_tables` | Reads of the whole table (`seq_scan`, `seq_tup_read`) and through its indexes (`idx_scan`, `idx_tup_fetch`), changed rows (`n_tup_ins`, `n_tup_upd`, `n_tup_del`), and how many there are (`n_live_tup`) |
| `pg_stat_xact_user_tables` | The same numbers for what the transaction of the session has done until now |
| `pg_stat_user_indexes` | How often an index was used (`idx_scan`), the entries found (`idx_tup_read`) and the rows read for them (`idx_tup_fetch`) |
| `pg_stat_database` | Transactions (`xact_commit`, `xact_rollback`), rows, pages (`blks_hit` from the cache, `blks_read` from the file), and how long sessions were there and had something to do |
| `pg_stat_bgwriter` | How often the log was written back into the file (`checkpoints_req`), and how many pages (`buffers_checkpoint`) |
| `pg_stat_archiver` | How far [the archive](#an-archive-back-to-any-moment) is |

What to know:

- The numbers begin at 0 when the server starts, so judge an index after some days, and after the last of the month if
  a report runs then. `stats_reset` in `pg_stat_database` says since when they count, and `SELECT pg_stat_reset()`
  begins them again. `pg_stat_archiver` and `pg_stat_bgwriter` have a `stats_reset` of their own, for
  `SELECT pg_stat_reset_shared('archiver')` and `SELECT pg_stat_reset_shared('bgwriter')`.
- A transaction adds its numbers when it ends, also if it is taken back.
- Each of [three servers](THREE_SERVERS.md) counts what it does itself. An index that only the queries on another
  server use has 0 on this one.
- The indexes of a PRIMARY KEY and of UNIQUE are needed even if `idx_scan` is 0. Finding a row that has the same key
  does not count.
- `pg_statio_user_tables` and its like have NULL for what nobody counts, and the views of what does not exist here,
  such as `pg_stat_progress_vacuum`, have no rows.

### 5. What to Watch

There is no exporter of its own for Prometheus. A program that asks for these every minute finds most trouble early:

| What | How | What it tells |
|---|---|---|
| An answer at all | `SELECT 1` | The server is there |
| Sessions | `SELECT count(*) FROM pg_stat_activity` | Close to `--max-connections`: a program does not give its connections back |
| The oldest open transaction | `SELECT max(now() - xact_start) FROM pg_stat_activity` | While it has changed something, nobody else can |
| Space on the disk | `df`, `SELECT pg_database_size(current_database())` | A commit without space fails, and changes nothing |
| The archive | `SELECT now() - last_archived_time, failed_count FROM pg_stat_archiver` | The time is how much would be lost with the disk. It is about a second as long as [the archive](#an-archive-back-to-any-moment) can be written |
| The other servers of [a group](THREE_SERVERS.md#watching-the-servers) | `SELECT count(*) FROM pg_stat_replication` on the one that leads | Fewer than two: the group has nobody to spare |
| The last good backup | The age of its file | |

Nothing writes slow statements into a log. `pg_stat_activity` has those that run, and the extension
[`pg_stat_statements`](SQL_REFERENCE.md#pg_stat_statements) how long all others took.

---

## Making It Faster

### A Statement That Is Slow

`EXPLAIN ANALYZE` runs it and shows the rows and the time of each step:

```text
Seq Scan on users  (cost=0.00..28.50 rows=333 width=40) (actual time=0.012..0.301 rows=480 loops=1)
  Filter: (age > 25)
  Rows Removed by Filter: 520
Planning Time: 0.055 ms
Execution Time: 0.330 ms
```

Many `Rows Removed by Filter` are rows that were read for nothing: an index on the column helps. The
[SQL Reference](SQL_REFERENCE.md#explain) has all of it, and what [indexes](SQL_REFERENCE.md#indexes) there are.

- A PRIMARY KEY and UNIQUE have an index. The columns of a **foreign key** have none by themselves, and without one each
  DELETE in the other table reads the whole table.
- An index over several columns, as `orders (user_id, order_date)`, serves a condition on the first one, or on both.
- `ORDER BY` with `LIMIT` is fast with an index in that order.
- An index makes each INSERT slower. Drop those that [no query needs](#4-what-is-used).

### Many Small Writes

A commit waits for the disk once, so rows in one transaction are much faster than a transaction for each:
[the README](../README.md#what-it-costs) has numbers. `COPY` is the fastest way to bring many rows in. One
transaction at a time can write, so keep those that write short.

### Memory

**Pages of the database**, for all clients together:

```bash
silica server --cache-size 2gb mydb.db
```

The default is 128 MB. The memory is taken as pages are read, and a transaction that changes much takes as much again.
The operating system keeps pages of the file too, so what a smaller cache costs is a copy and not always a read from the
disk. A program that opens the database itself sets `OpenOptions.cache_size`, in pages.

**A new index** sorts its entries in `maintenance_work_mem`, 64 MB, before it writes them. Take more for a large table:

```sql
SET maintenance_work_mem = '512MB';
```

For an [HNSW index](SQL_REFERENCE.md#vector) this matters most, as it is made many times as fast while it fits into that
memory: take about 300 bytes for each row, and one more for each number of its vector.

**Statements** have no limit of their own: `work_mem` can be set, as programs do that, and has no effect. ORDER BY
without an index, DISTINCT, GROUP BY with many groups, and the smaller side of a join are in memory while the
statement runs. Of each row, this is what the query reads, so `SELECT id, title` needs less than `SELECT *`. The
server keeps up to 64 MB of what a statement has given back, for the next one.

### Very Large Tables

[Partitions](SQL_REFERENCE.md#partitions) divide a table, for example by date. A query with a condition on the date
reads only the partitions that it needs, and an old quarter goes at once with `DROP TABLE orders_2026_q1`, where DELETE
would have to look for each row.

```sql
CREATE TABLE orders (
    id BIGSERIAL,
    order_date DATE NOT NULL,
    total NUMERIC(12, 2),
    PRIMARY KEY (id, order_date)  -- The key needs the column that divides the table
) PARTITION BY RANGE (order_date);

CREATE TABLE orders_2026_q1 PARTITION OF orders
    FOR VALUES FROM ('2026-01-01') TO ('2026-04-01');
```

---

## Upkeep

### VACUUM

Silica needs no VACUUM: a change takes the place of the old row, so there are no dead rows, and the pages of
deleted rows are used again. `VACUUM` is there for the scripts of PostgreSQL. `VACUUM ANALYZE` does what ANALYZE does.

The file does not get smaller after a DELETE of many rows. To make it small, write a new one with
[pg_dump](#pg_dump-a-backup-of-a-running-server) or `.dump`.

### ANALYZE

`ANALYZE` says what is in the columns: how many different values there are, which ones are common, and how the others
are spread. It looks at 30,000 rows of a table, chosen by chance, so it takes about as long for a very large table as
for one of 30,000 leaves. Nothing starts it by itself.

```sql
-- All tables, or one of them
ANALYZE;
ANALYZE orders;

-- What it has found out
SELECT attname, null_frac, n_distinct, most_common_vals, most_common_freqs
FROM pg_stats
WHERE tablename = 'orders';

-- How many rows each table has, and how many of them have changed since
SELECT relname, n_live_tup, n_mod_since_analyze, last_analyze FROM pg_stat_user_tables ORDER BY 2 DESC;
```

These are the numbers that PostgreSQL has, except that `most_common_elems` and the columns beside it are NULL.

A query finds out by itself how many rows an index has for a condition, so ANALYZE is not needed for that. It helps a
query with three tables or more, whose [order](SQL_REFERENCE.md#the-order-of-joins) depends on how many rows are left of
each: `status = 'open'` can be one row of a thousand or nearly all, and without an index only ANALYZE knows.

### REINDEX

`REINDEX` builds an index again from the rows of its table. That repairs a damaged index, and makes one smaller
that has lost many rows.

```sql
REINDEX INDEX orders_user_id_idx;
REINDEX TABLE orders;
REINDEX DATABASE;

-- The largest indexes
SELECT relname, indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
ORDER BY pg_relation_size(indexrelid) DESC;
```

`REINDEX TABLE` and `REINDEX DATABASE` go on after an index that they cannot build, and end with its error.

---

## When Something Is Wrong

### The Server Does Not Start

It says why, on stderr or in `journalctl -u silica`:

| It says | What to do |
|---|---|
| `Another process has the database open` | A shell or another server has the file. One process at a time can have it |
| `Another server listens on this port` | Take another `--port`, or stop the other one |
| `Access to the port or to the database is denied` | The user of the server needs the file, its directory, and the directory `-wal`. Ports below 1024 are for root |
| `The file is not a Silica database, or is damaged` | Do not delete the `-wal` directory. Copy both somewhere else first, then load the last [backup](#backup--restore) into a new file |

### Changes Fail with 55P03

`could not obtain lock` after five seconds: another transaction has changed something and is still open. Find it:

```sql
SELECT pid, usename, application_name, now() - xact_start AS age, state, query
FROM pg_stat_activity
WHERE backend_xid IS NOT NULL;
```

`pg_terminate_backend(pid)` ends that session. Against the next time, `idle_in_transaction_session_timeout` ends those
that forget a transaction, and `lock_timeout` says how long a statement waits. Both are [settings](CONFIGURATION.md) of
a session, or of all in `silica.conf`.

### Transactions Fail with 40001

At REPEATABLE READ and SERIALIZABLE, a transaction whose first change comes after a commit of somebody else fails. That
is right: run it again from BEGIN on. READ COMMITTED, the default, does not have that.

### The Server Takes All of a Processor

Look for the statement that runs the longest, stop it with `pg_cancel_backend(pid)`, and see with EXPLAIN what it does:

```sql
SELECT pid, now() - query_start AS runs, query
FROM pg_stat_activity
WHERE state = 'active' AND pid <> pg_backend_pid()
ORDER BY query_start;
```

`statement_timeout` ends statements that take too long by itself.

### The Server Takes Too Much Memory

- Give the server a smaller `--cache-size`, and fewer clients with `--max-connections`.
- Look in `pg_stat_activity` for a statement that keeps many rows, as [Memory](#memory) says. An index for its ORDER BY,
  or a cursor for a large result, helps most.

### An Answer Is Wrong

That is a bug. [Known Issues](KNOWN_ISSUES.md) has those of the released versions. Please
[report](https://github.com/yusa-imit/silica/issues) others with the statements that show it.

---

## Security

The server has no TLS, and asks for passwords only if you want it. **Without passwords, whoever reaches the port
can read and change everything.**

### 1. The Port

The server listens on 127.0.0.1, where only programs on the same machine reach it. `--host` gives it another
address. Do that only in a network that you trust, and let the firewall name the machines that may connect:

```bash
sudo ufw allow from 192.168.1.10 to any port 5433 proto tcp
sudo ufw deny 5433/tcp
```

What goes over the network is not encrypted. Between machines, use a tunnel:

```bash
# On the machine of the client. psql then connects to its own port 5433.
ssh -N -L 5433:127.0.0.1:5433 db.example.com
```

### 2. Passwords

With `--auth scram-sha-256` the server lets only those in who know the password of a role:

```bash
echo "CREATE ROLE app LOGIN PASSWORD '$(cat app.password)';" | silica mydb.db
silica server --auth scram-sha-256 mydb.db
```

- The log of the server says who could not log in. Nothing slows down somebody who tries many passwords, so take
  long ones.
- `ALTER ROLE app PASSWORD NULL` or `NOLOGIN` keeps a role out. Sessions that are there go on: `pg_terminate_backend`
  ends them.
- A client that does not log in within a minute is gone, with and without passwords.

### 3. The Files

The database and its log hold everything as it is. Only the user who runs the server needs them:

```bash
chmod 700 /var/lib/silica
```

A disk that has to be encrypted needs that from the system, such as LUKS.

### 4. Roles and Privileges

A role that has logged in with a password may do what GRANT has given it, and everything with what it has made. Give the
program that serves people a role of its own, which does not own the tables:

```sql
CREATE ROLE web LOGIN PASSWORD 'something long';
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO web;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO web;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO web;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE ON SEQUENCES TO web;
```

The last two are for the tables that the same user makes later. Without `--auth`, and in the shell, every session is
`silica`, who may do everything. So **whoever can read the file has all of it**, whatever GRANT says. See
[Roles and Privileges](SQL_REFERENCE.md#roles-and-privileges) in the SQL reference.

### 5. Row-Level Security

A policy holds for every session, so it can keep the rows of one customer from the queries that an application
runs for another one. The application says for whom it works in a setting:

```sql
ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY own ON orders
    USING (customer_id = nullif(current_setting('app.customer', true), '')::INTEGER);
```

This guards against a forgotten WHERE. It does not guard against somebody who can send statements of their own,
since they can set the setting too. Whoever does that needs a role to log in with, and a policy that asks for it:

```sql
CREATE POLICY of_role ON orders FOR SELECT TO customers USING (role_name = current_user);
```

A superuser sees all rows after `SET row_security = off`.

### 6. Backups

A backup holds everything too. Encrypt it before it leaves the machine:

```bash
echo .dump | silica mydb.db | gzip | gpg -e -r admin@example.com > backup.sql.gz.gpg
```

Try from time to time whether you can restore one.
