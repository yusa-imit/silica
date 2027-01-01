# Settings

A session has settings, with the names and the values of PostgreSQL. SET changes one, SHOW prints it and
RESET takes it back. For the clients of a server, `silica.conf` says what they are at the beginning.

## The Statements

```sql
SET lock_timeout = '2s';
SET application_name TO 'reports';
SHOW lock_timeout;
RESET lock_timeout;
SHOW ALL;
```

- `SET` lasts until the end of the session. In a transaction that is rolled back, or goes back to a savepoint,
  it is taken back too.
- `SET LOCAL` lasts until the end of the transaction.
- `SET name TO DEFAULT` is the same as `RESET name`, and `RESET ALL` takes back all of them. `DISCARD ALL`
  also drops the temporary tables and forgets the prepared statements of a client of the server.
- `current_setting('name')` gives a value in an expression, and `set_config('name', 'value', is_local)` is
  SET as a function.
- A name that does not exist is an error (42704), and so is a value that the setting cannot have (22023).

A session can begin with settings that the database keeps:

```sql
CREATE ROLE reports LOGIN PASSWORD 'secret';
ALTER ROLE reports SET statement_timeout = '1min';
ALTER ROLE reports SET search_path = reporting, public;
ALTER DATABASE shop SET timezone = 'Asia/Seoul';
ALTER ROLE reports RESET statement_timeout;
ALTER ROLE ALL RESET ALL;
SELECT setrole::regrole, setconfig FROM pg_db_role_setting;
```

- They are for the sessions that begin later, and `RESET` goes back to them. The user of a session is the role that has
  logged in. `SET ROLE` changes no settings.
- `ALTER ROLE ALL` is for everybody. `ALTER DATABASE name` wins over it, `ALTER ROLE name` over both, and `ALTER ROLE
  name IN DATABASE name` over all. A file is one database, so any name stands for it.
- The library, the shell and a server without `--auth` have the user `silica`, so they take what is for all, for the
  database and for `silica`. `OpenOptions.has_stored_settings` turns this off.
- `SET role = 'owner'` for a role that belongs to `owner` lets it begin with this one, so that everything it makes
  belongs to `owner`.
- `SET name FROM CURRENT` stores the value that the session has.

An application can have settings of its own, with a dot in their names:

```sql
SET app.user_id = 5;
SELECT current_setting('app.user_id')::INTEGER;
SELECT set_config('app.user_id', '6', true);
```

SET makes such a setting, and its value is a text. `current_setting('app.user_id', true)` is NULL while nobody has set
it, and an empty text once it was set and taken back. `SHOW ALL` leaves these settings out.
[Row level security](SQL_REFERENCE.md#row-level-security) reads them to know for whom a connection works.

An amount of time has a unit: `ms`, `s`, `min`, `h` or `d`. Without one it is in milliseconds. An amount of
memory has `kB`, `MB`, `GB` or `TB`. Without one it is in kilobytes, and in blocks of 8 kB for `shared_buffers`,
`effective_cache_size` and the like, as in PostgreSQL.

## Settings With an Effect

| Setting | Default | What it does |
|---|---|---|
| `bytea_output` | `hex` | How a [BYTEA](SQL_REFERENCE.md#date-and-interval-styles) becomes a text: `hex` as in `\x6162`, or `escape` as in `ab` |
| `check_function_bodies` | `on` | Whether CREATE FUNCTION reads the body and says what is wrong with it. The files of `pg_dump` and `.dump` switch it off, because a body can name tables that come later |
| `client_min_messages` | `notice` | The lowest level of the messages that a client gets, such as those of RAISE |
| `DateStyle` | `ISO, MDY` | How dates and times [are shown](SQL_REFERENCE.md#date-and-interval-styles), and whether `1/8/1999` is in January (`MDY`), in August (`DMY`) or an error (`YMD`) |
| `default_transaction_deferrable` | `off` | Whether a transaction that does not say so is DEFERRABLE, which changes nothing |
| `default_transaction_isolation` | `read committed` | The isolation level of a transaction that names none |
| `default_transaction_read_only` | `off` | Whether a transaction that does not say so can only read |
| `idle_in_transaction_session_timeout` | `0` | How long a client of the server may leave its transaction open without a statement, before the connection ends. `0` is no limit |
| `IntervalStyle` | `postgres` | How an INTERVAL [is shown](SQL_REFERENCE.md#date-and-interval-styles): `postgres`, `postgres_verbose`, `sql_standard` or `iso_8601` |
| `lock_timeout` | `5s` | How long a statement that changes something waits for the transaction of another session. `0` is no limit. For an [advisory lock](SQL_REFERENCE.md#advisory-locks) a session waits as long as it takes, unless this is not the default or the transaction has changed something |
| `maintenance_work_mem` | `64MB` | How much memory the entries of a new index may take. They are sorted and go into the index once it is full, so more memory makes an index on a large table faster. Not more than 2 GB are used |
| `pg_trgm.similarity_threshold` | `0.3` | How similar two texts have to be for `%`, an operator of [`pg_trgm`](SQL_REFERENCE.md#pg_trgm) |
| `pg_trgm.strict_word_similarity_threshold` | `0.5` | The same for `<<%` and `%>>` |
| `pg_trgm.word_similarity_threshold` | `0.6` | The same for `<%` and `%>` |
| `search_path` | `public` | The [schemas](SQL_REFERENCE.md#create-schema) in which a name without one is looked up. The first one takes what is new |
| `statement_timeout` | `0` | How long a statement may take before it [has to stop](SQL_REFERENCE.md#stopping-a-statement). `0` is no limit |
| `TimeZone` | `UTC` | The [time zone](SQL_REFERENCE.md#time-zones) in which a TIMESTAMPTZ is shown, and that a text without one has |
| `transaction_deferrable` | | Whether the open transaction is DEFERRABLE |
| `transaction_isolation` | | The isolation level of the open transaction. Can be set before its first query |
| `transaction_read_only` | | Whether the open transaction can only read |
| `transaction_timeout` | `0` | How long a transaction may take before the server ends the connection. `0` is no limit. In the library, only a statement that goes on for longer stops |

## Settings With One Way

Silica does these one way only, and a value that asks for another one is an error. Drivers read them to know
how values are written.

| Setting | Value |
|---|---|
| `client_encoding`, `server_encoding` | `UTF8` |
| `default_text_search_config` | `pg_catalog.english`. Functions take the name of another one |
| `in_hot_standby` | `on` if another one of [three servers](THREE_SERVERS.md) takes the changes |
| `integer_datetimes` | `on` |
| `password_encryption` | `scram-sha-256` |
| `server_version`, `server_version_num` | `16.0`, `160000`: the PostgreSQL that the server is most like |
| `standard_conforming_strings` | `on` |
| `wal_sync_method` | `fsync`, or `fsync_writethrough` if the database was opened with `--full-fsync` |

## Settings Without an Effect

These are kept and shown, so that programs that set them can go on:

`application_name`, `default_table_access_method`, `default_tablespace`, `extra_float_digits`, `jit`,
`max_connections`, `synchronize_seqscans`, `synchronous_commit`, `work_mem`, `xmloption`

So are those for the planner of PostgreSQL: the ones that begin with `enable_`, `geqo` and `jit_`, all costs such as
`random_page_cost`, all numbers of parallel workers, `constraint_exclusion`, `cursor_tuple_fraction`,
`default_statistics_target`, `effective_cache_size`, `effective_io_concurrency`, `from_collapse_limit`,
`hash_mem_multiplier`, `maintenance_io_concurrency`, `plan_cache_mode`, `recursive_worktable_factor` and `temp_buffers`.
Silica finds its plans without them, so `SET enable_seqscan = off` does not make it use an index.
[EXPLAIN](SQL_REFERENCE.md#explain) shows what it does. The one that it looks at is `join_collapse_limit`: with 1, the
tables of a query are joined [in the order of FROM](SQL_REFERENCE.md#the-order-of-joins). All other values do the same.

Of the settings of the extension [`vector`](SQL_REFERENCE.md#vector), `hnsw.ef_search` and `hnsw.max_scan_tuples` say how
far an index for the nearest vectors looks. The others, and those that begin with `ivfflat.`, change nothing.

A commit waits for the disk whatever `synchronous_commit` says.

## The File `silica.conf`

`silica server` reads the first of these files that exists, each time a client connects:

1. `silica.conf` in the folder in which the server was started
2. `~/.config/silica/silica.conf`
3. `/etc/silica/silica.conf`

A line that is no setting, or has a value that the setting cannot have, is left out with a warning in the log. A name
that silica does not know is left out. `SELECT * FROM pg_file_settings` shows the lines that a session has read, and
what is wrong with them. What [ALTER ROLE and ALTER DATABASE](#the-statements) have stored wins over the file, and the
settings that a client sends when it connects win over both.

The shell and the library do not read it. A program that uses the library says `SET` after `open`, or stores the
settings in the database with ALTER DATABASE.

```ini
lock_timeout = 10s
default_transaction_isolation = repeatable read
```

The syntax:

```ini
# Comment lines start with # or ;
parameter_name = value
parameter_name: value  # Colon separator also supported
```

- Comments: `#` or `;` prefix
- Separators: `=` or `:` between parameter and value
- Whitespace: trimmed automatically
- Quoted strings: preserve internal whitespace using `"..."` or `'...'`
- Multiline values: use backslash `\` at end of line
- Inline comments: `parameter = value # comment`

There is an example in [`silica.conf.example`](../silica.conf.example).
