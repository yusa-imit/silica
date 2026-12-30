# Silica Operations Guide

> **Much of this page is a plan.** It was written before the features were there, and names programs,
> settings and functions that do not exist. [Getting Started](GETTING_STARTED.md) has what works today,
> and [the README](../README.md#what-is-not-there) what does not.

**Production deployment, monitoring, tuning, and maintenance for Silica database**

> **Version**: v0.12 (Phase 12: Production Readiness)
> **Last Updated**: 2026-03-25

---

## Table of Contents

1. [Installation & Deployment](#installation--deployment)
2. [Backup & Restore](#backup--restore)
3. [Monitoring](#monitoring)
4. [Performance Tuning](#performance-tuning)
5. [Maintenance Operations](#maintenance-operations)
6. [Replication Setup](#replication-setup)
7. [Troubleshooting](#troubleshooting)
8. [Security Best Practices](#security-best-practices)

---

## Installation & Deployment

### System Requirements

**Minimum:**
- OS: Linux, macOS, or Windows
- CPU: 1 core
- RAM: 512 MB
- Disk: 100 MB for binary + database size

**Recommended (Production):**
- OS: Linux (Ubuntu 20.04+, Debian 11+, RHEL 8+)
- CPU: 4+ cores
- RAM: 4+ GB
- Disk: SSD with sufficient IOPS (1000+ IOPS recommended)
- Network: Low latency for replication (< 10ms RTT)

### Installation Methods

#### From Source

```bash
# Clone repository
git clone --branch v2.0.0 https://github.com/yusa-imit/silica
cd silica

# Build release binary
zig build -Doptimize=ReleaseFast

# Install to system path
sudo cp zig-out/bin/silica /usr/local/bin/

# Verify installation
silica --version
```

#### From Package Managers

```bash
# Homebrew (macOS/Linux)
brew install silica

# APT (Debian/Ubuntu)
sudo apt install silica

# DNF (Fedora/RHEL)
sudo dnf install silica
```

### Deployment Modes

#### 1. Embedded Mode

For single-process applications, use Silica as an embedded library:

```zig
const silica = @import("silica");

pub fn main(init: std.process.Init) !void {
    var db = try silica.Database.open(init.io, init.gpa, "myapp.db", .{
        .environ_map = init.environ_map, // Finds ~/.config/silica/silica.conf
    });
    defer db.close();

    // Your application logic
}
```

#### 2. Server Mode (Client-Server)

For multi-client applications, run Silica as a standalone server:

**Configuration file** (`/etc/silica/silica.conf`):

```ini
# Network
listen_addresses = '*'
port = 5433
max_connections = 100

# Memory
shared_buffers = 256MB
work_mem = 4MB
maintenance_work_mem = 64MB

# WAL
wal_level = replica
fsync = on
synchronous_commit = on
wal_buffers = 16MB
```

**Systemd service** (`/etc/systemd/system/silica.service`):

```ini
[Unit]
Description=Silica Database Server
After=network.target

[Service]
Type=simple
User=silica
Group=silica
ExecStart=/usr/local/bin/silica server --port 5433 /var/lib/silica/mydb.db
Restart=on-failure
RestartSec=5s

# Security hardening
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/silica

[Install]
WantedBy=multi-user.target
```

**Start server:**

```bash
# Enable and start service
sudo systemctl enable silica
sudo systemctl start silica

# Check status
sudo systemctl status silica
```

**Stop server:** `systemctl stop`, Ctrl+C or a `SIGTERM`. The clients get the error 57P01, "terminating connection due
to administrator command", what they have not committed is taken back, and the database is closed. This takes a moment,
or up to 10 seconds if a client does not read its answers. A second signal ends the process at once, and so does
`SIGKILL`. No commit is lost then either, but the next start has to read the log.

### Directory Structure

```
/var/lib/silica/           # Data directory
├── silica.db              # Main database file
└── silica.db-wal/         # Write-Ahead Log: belongs to silica.db, never delete it alone

/etc/silica/
└── silica.conf            # Configuration file

/var/log/silica/
└── silica.log             # Server logs
```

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

### What There Is Not

A backup is the database at one moment. The log cannot be kept to go back to any other moment
(point-in-time recovery, `archive_command`), so what was written after the last backup is lost with the
disk. Three servers keep the data on three machines, which helps against a broken disk and not against a
wrong `DELETE`: make backups there too.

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

### System Monitoring Views

#### 1. Connection Monitoring (`pg_stat_activity`)

**View active connections and queries:**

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

`leader_pid`, `client_hostname`, `backend_xid`, `backend_xmin` and `query_id` are always NULL.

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
SELECT pg_cancel_backend(12345);  -- Replace with actual PID
SELECT pg_terminate_backend(12345);
```

#### 2. Lock Monitoring (`pg_locks`)

**View current locks:**

```sql
SELECT locktype, mode, pid, classid, objid, relation::regclass, granted
FROM pg_locks;
```

It has the [advisory locks](SQL_REFERENCE.md#advisory-locks) of all sessions, and the rows that the session itself has
read with `FOR UPDATE` or `FOR SHARE`. What a transaction changes is not there: one session at a time can change the
database.

| Column | Type | Description |
|--------|------|-------------|
| `locktype` | TEXT | `advisory` or `tuple` |
| `mode` | TEXT | `ExclusiveLock` or `ShareLock` for an advisory lock |
| `pid` | INTEGER | The session, as `pg_backend_pid()` gives it there |
| `classid`, `objid` | OID | The upper and the lower half of the number of an advisory lock, or its two numbers |
| `objsubid` | SMALLINT | 1 if the lock is on one number, 2 if it is on two |
| `relation` | OID | The table of a row |
| `granted` | BOOLEAN | FALSE while the session waits for the lock |

**Who waits for whom:**

```sql
SELECT waiting.pid AS waits, holder.pid AS has_it
FROM pg_locks waiting
JOIN pg_locks holder USING (locktype, classid, objid, objsubid)
WHERE holder.granted AND NOT waiting.granted;
```

#### 3. Replication Monitoring

`RAFT STATUS` on the server that leads, see [Three Servers](THREE_SERVERS.md#servers-that-come-and-go).

### System Catalog Queries

**List all tables:**

```sql
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'public';
```

**Table size:**

```sql
SELECT
    table_name,
    pg_size_pretty(pg_total_relation_size(table_name::regclass)) AS total_size,
    pg_size_pretty(pg_relation_size(table_name::regclass)) AS table_size,
    pg_size_pretty(pg_indexes_size(table_name::regclass)) AS indexes_size
FROM information_schema.tables
WHERE table_schema = 'public';
```

**Index usage:**

```sql
SELECT
    indexname,
    idx_scan AS scans,
    idx_tup_read AS tuples_read,
    idx_tup_fetch AS tuples_fetched
FROM pg_stat_user_indexes
ORDER BY idx_scan DESC;
```

### Query Performance Analysis

#### EXPLAIN

**Analyze query execution plan:**

```sql
-- Which indexes the statement would use
EXPLAIN SELECT * FROM users WHERE age > 25;

-- Run it, and show the rows and the time of each step
EXPLAIN ANALYZE SELECT * FROM users WHERE age > 25;
```

**Output:**

```text
Seq Scan on users  (cost=0.00..28.50 rows=333 width=40) (actual time=0.012..0.301 rows=480 loops=1)
  Filter: (age > 25)
  Rows Removed by Filter: 520
Planning Time: 0.055 ms
Execution Time: 0.330 ms
```

**Key metrics:**

- **cost**: Estimated execution cost (startup..total)
- **rows**: Estimated row count
- **actual time**: Real time in milliseconds until the first and the last row (ANALYZE only)
- **actual rows**: Actual row count (ANALYZE only)
- **Rows Removed by Filter**: Rows that were read for nothing. If there are many, an index on the column helps

The [SQL Reference](SQL_REFERENCE.md#explain) has all options, such as `FORMAT json` for tools.

#### Slow Query Log

**Enable slow query logging** (`silica.conf`):

```ini
log_min_duration_statement = 1000  # Log queries > 1 second
log_statement = 'all'              # Log all statements
```

**Analyze slow queries:**

```bash
# Parse slow query log
grep "duration:" /var/log/silica/silica.log | \
  awk '{print $3, $NF}' | \
  sort -rn | \
  head -20
```

### Metrics & Alerting

**Key metrics to monitor:**

| Metric | Warning Threshold | Critical Threshold | Action |
|--------|------------------|-------------------|--------|
| Connection count | > 80% of max | > 95% of max | Investigate connection leaks |
| Active query duration | > 1 minute | > 5 minutes | Analyze slow queries |
| Disk usage | > 80% | > 90% | Run VACUUM, expand disk |
| Lock wait time | > 10 seconds | > 30 seconds | Investigate blocking locks |

**Prometheus exporter (future):**

```bash
# Start metrics exporter
silica-exporter --port 9187 --db-host localhost --db-port 5433
```

**Grafana dashboard:**

Import pre-built Silica dashboard from [grafana.com/dashboards](https://grafana.com/grafana/dashboards).

---

## Performance Tuning

### Memory Configuration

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

**Statements** have no limit of their own: `work_mem` can be set, as programs do that, and has no effect. ORDER BY
without an index, DISTINCT, GROUP BY with many groups, and the smaller side of a join are in memory while the statement
runs.

### Query Optimization

#### 1. Indexing Strategy

**Create indexes on:**

- Primary keys (automatic)
- Foreign keys (manual)
- Columns in WHERE clauses
- Columns in JOIN conditions
- Columns in ORDER BY clauses

**Index types:**

```sql
-- B+Tree index (default, sorted data)
CREATE INDEX idx_users_age ON users(age);

-- GIN index (full-text search, JSONB)
CREATE INDEX idx_articles_content ON articles USING GIN (to_tsvector('english', content));

-- Composite index (multi-column queries)
CREATE INDEX idx_orders_user_date ON orders(user_id, order_date);
```

**Unused index detection:**

```sql
-- Find indexes with zero scans
SELECT schemaname, tablename, indexname, idx_scan
FROM pg_stat_user_indexes
WHERE idx_scan = 0
ORDER BY pg_relation_size(indexrelid) DESC;
```

#### 2. Query Rewriting

**Avoid SELECT *:**

```sql
-- Bad: Fetches all columns (wasted I/O)
SELECT * FROM users WHERE age > 25;

-- Good: Fetch only needed columns
SELECT id, name, email FROM users WHERE age > 25;
```

**Use LIMIT:**

```sql
-- Bad: Fetches all matching rows
SELECT * FROM orders WHERE status = 'pending';

-- Good: Limit result set
SELECT * FROM orders WHERE status = 'pending' LIMIT 100;
```

**Use prepared statements:**

```zig
// Prepare once, execute multiple times (46x faster)
var stmt = try db.prepare("SELECT * FROM users WHERE id = ?");
defer stmt.close();

for (user_ids) |id| {
    try stmt.bind(0, .{ .integer = id });
    var result = try stmt.execute();
    defer result.deinit();
    // Process result
}
```

#### 3. Table Design

**Normalize data:**

- Eliminate redundant data (reduce storage, update anomalies)
- Use foreign keys for referential integrity
- Split large tables into related smaller tables

**Denormalize for read-heavy workloads:**

- Pre-join frequently accessed data
- Use materialized views for complex aggregates
- Trade storage space for query speed

**Divide very large tables into [partitions](SQL_REFERENCE.md#partitions):**

A query with a condition on the date reads only the partitions that it needs, and an old quarter goes at once
with `DROP TABLE orders_2026_q1`, where DELETE would have to look for each row.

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

### I/O Optimization

**WAL configuration:**

```ini
# WAL mode (minimal, replica, logical)
wal_level = replica

# Force fsync after each commit (safety vs speed)
fsync = on
synchronous_commit = on  # Safe, slower
# synchronous_commit = off  # Faster, risk of data loss on crash

# WAL buffer size (reduce disk writes)
wal_buffers = 16MB
```

**Checkpoint tuning:**

```ini
# Checkpoint frequency (balance between recovery time and I/O)
checkpoint_timeout = 5min
max_wal_size = 1GB
min_wal_size = 80MB

# Spread checkpoint I/O over time (reduce spikes)
checkpoint_completion_target = 0.9
```

**SSD optimization:**

```ini
# Increase random_page_cost for SSDs (default: 4.0)
random_page_cost = 1.1

# Enable parallel queries (multi-core CPUs)
max_parallel_workers = 8
max_parallel_workers_per_gather = 4
```

### Benchmarking

**TPC-C (OLTP):**

```bash
# Run TPC-C benchmark
zig build tpcc

# Sample output:
# TPC-C Results:
#   Transactions: 5000
#   Duration: 60s
#   tpmC: 5000
#   Avg Latency: 12ms
```

**TPC-H (OLAP):**

```bash
# Run TPC-H benchmark
zig build tpch

# Sample output:
# TPC-H Results:
#   Q1 (Pricing Summary): 250ms
#   Q3 (Shipping Priority): 180ms
#   Q6 (Forecasting): 45ms
```

**Custom benchmarks:**

```bash
# Simple point lookup benchmark
for i in {1..10000}; do
    psql -h localhost -p 5433 -c "SELECT * FROM users WHERE id = $i" > /dev/null
done
```

---

## Maintenance Operations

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

-- How many rows each table had, and when that was
SELECT relname, n_live_tup, last_analyze FROM pg_stat_user_tables ORDER BY n_live_tup DESC NULLS LAST;
```

These are the numbers that PostgreSQL has, except that `most_common_elems` and the columns beside it are NULL. So are
the columns of `pg_stat_user_tables` and `pg_stat_user_indexes` that count what is read and written, because
nothing counts that. A query for indexes with `idx_scan = 0` gives no rows, whether they are used or not.

A query finds out by itself how many rows an index has for a condition, so ANALYZE is not needed for that.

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

## Replication Setup

This exists: see [Three Servers](THREE_SERVERS.md).

---

## Troubleshooting

### Common Issues

#### 1. Database Won't Start

**Symptoms:**
- `silica server` exits immediately
- Error: "could not open database file"

**Diagnosis:**

```bash
# Check permissions
ls -la /var/lib/silica/

# Check disk space
df -h

# Check error logs
tail -f /var/log/silica/silica.log
```

**Solutions:**

```bash
# Fix permissions
sudo chown -R silica:silica /var/lib/silica

# Free disk space
sudo silica VACUUM;  # If database is accessible

# A damaged file: load the last backup into a new one
```

See [Backup & Restore](#backup--restore).

#### 2. High CPU Usage

**Symptoms:**
- Server process consuming 100% CPU
- Slow query responses

**Diagnosis:**

```sql
-- Find expensive queries
SELECT pid, query, state,
       EXTRACT(EPOCH FROM (NOW() - query_start)) AS duration
FROM pg_stat_activity
WHERE state = 'active'
ORDER BY duration DESC;
```

**Solutions:**

```sql
-- Kill expensive query
SELECT pg_terminate_backend(12345);

-- Add missing index
CREATE INDEX idx_orders_user ON orders(user_id);

-- Increase work_mem for sorts
SET work_mem = '64MB';
```

#### 3. Out of Memory (OOM)

**Symptoms:**
- Database killed by OOM killer
- Error: "out of memory"

**Diagnosis:**

```bash
# Check kernel logs
dmesg | grep -i "out of memory"

# Check memory usage
free -h
ps aux | grep silica
```

**Solutions:**

- Give the server a smaller `--cache-size`, and fewer clients with `--max-connections`.
- Look in `pg_stat_activity` for a statement that keeps many rows, as [Memory Configuration](#memory-configuration)
  says. An index for its ORDER BY, or a cursor for a large result, helps most.

#### 4. Deadlocks

**Symptoms:**
- Error: "deadlock detected"
- Transactions timing out

**Diagnosis:**

```sql
-- Monitor locks
SELECT * FROM pg_locks WHERE NOT granted;

-- Enable deadlock logging
SET log_lock_waits = on;
SET deadlock_timeout = 1s;
```

**Solutions:**

- **Acquire locks in consistent order**: Always lock tables/rows in same order
- **Use shorter transactions**: Reduce lock hold time
- **Retry logic**: Handle deadlock errors gracefully in application

```zig
// Deadlock retry pattern
const max_retries = 3;
var retries: usize = 0;

while (retries < max_retries) : (retries += 1) {
    db.begin(.repeatable_read) catch |err| {
        if (err == error.DeadlockDetected) continue;
        return err;
    };

    // Your transaction logic

    db.commit() catch |err| {
        if (err == error.DeadlockDetected) {
            try db.rollback();
            continue;
        }
        return err;
    };

    break;  // Success
}
```

---

## Security Best Practices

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

---

## Appendix

### Configuration Parameter Reference

See [CONFIGURATION.md](CONFIGURATION.md) for full parameter reference.

### SQL Command Reference

See [SQL_REFERENCE.md](SQL_REFERENCE.md) for complete SQL syntax.

### API Reference

See [API_REFERENCE.md](API_REFERENCE.md) for Zig embedded API and C FFI.

### Further Reading

- **PostgreSQL Documentation**: [postgresql.org/docs](https://www.postgresql.org/docs/)
- **SQLite Internals**: [sqlite.org/arch.html](https://www.sqlite.org/arch.html)
- **Database Reliability Engineering**: O'Reilly Media

---

**Questions or Issues?**

- GitHub: [github.com/yusa-imit/silica/issues](https://github.com/yusa-imit/silica/issues)
- Email: yusa@example.com

**Last Updated**: 2026-03-25
**Version**: v0.12 (Phase 12: Production Readiness)
