# Silica Architecture Guide

How Silica works inside, for those who want to change it or to know what happens with their data. What it does for its
users is in [Getting Started](GETTING_STARTED.md) and the [SQL Reference](SQL_REFERENCE.md). Each file in `src` begins
with a few lines that say what it is for.

## Table of Contents

1. [The Parts](#the-parts)
2. [A Statement on Its Way](#a-statement-on-its-way)
3. [The File](#the-file)
4. [Pages](#pages)
5. [Trees and Indexes](#trees-and-indexes)
6. [The Catalog](#the-catalog)
7. [Transactions](#transactions)
8. [Three Servers](#three-servers)
9. [Tests](#tests)

---

## The Parts

```text
   a program            the shell               clients of PostgreSQL
       |              src/cli.zig                        |
       |                   |                      src/server
       +-------------------+-----------------------------+
                           |
           Database, one for each session: src/sql/engine.zig
                           |
     parser -> analyzer -> typing -> planner -> optimizer -> operators
                           |
          trees, indexes, long values: src/storage/btree.zig, ...
                           |
           pages of a session: src/storage/pages.zig
                           |
      one open file for all sessions: src/storage/storage.zig
                           |
            strata: cache, log, checksums, the disk
```

Three packages are outside of this repository: [strata](https://github.com/yusa-imit/strata) keeps pages safe on a
disk, [synod](https://github.com/yusa-imit/synod) lets several servers agree on a log, and sailor reads arguments and
draws the terminal.

**`Database`** is a session: its transaction, its settings, its prepared statements and cursors. The server has one for
each client, all on the same `Storage`. The program, the shell and the server call the same functions, so a statement
gives the same answer and the same error everywhere.

## A Statement on Its Way

`Database.exec` takes a text through these steps. A prepared statement keeps the result of all but the last one.

1. **Parser** (`tokenizer.zig`, `parser.zig`): the text becomes a tree, whose types are in `ast.zig`. Names without a
   schema are looked up in `search_path` here. What the grammar does not know is an error with its place.
2. **Privileges** (`access.zig`, `access_object.zig`): may the user of the session do that?
3. **Analyzer** (`analyzer.zig`): does each table and each column exist, and is each name clear?
4. **Types** (`typing.zig`): what type has each expression, and which operator or function does it mean? Two sides of
   another type get a CAST, as PostgreSQL would do it. One of several functions with a name is chosen here
   (`overload.zig`), and the types of parameters are found.
5. **Planner** (`planner.zig`, `select_plan.zig`): the tree becomes a plan of scans, joins, filters, sorts and
   aggregates. Views and WITH queries take their place in it (`view_plan.zig`, `with_inline.zig`).
6. **Optimizer** (`optimizer.zig`, `push_down.zig`, `push_into.zig`): conditions move as close to the tables as they
   can, also into views and subqueries, and columns that nobody reads are left out (`needed_columns.zig`).
7. **Operators** (`engine.zig`, `executor.zig`): `buildIterator` makes an operator for each node of the plan, and here
   it is decided how a table is read. Each operator gives one row at a time when the one above it asks for it, so a
   result does not have to fit into memory. Sorts, groups and one side of a join do.

**Which index** has the rows of a condition is the work of `index_lookup.zig`. It looks into the index itself to see
how many entries it would read, so it needs no statistics. A join whose one side has few rows looks for the partners
of each through an index (`index_join.zig`), and otherwise it makes a hash table of the smaller side (`join_key.zig`).

**INSERT, UPDATE, DELETE and MERGE** (`change.zig`) read the database as it was before the statement, also if they
write to the same table. `row_writer.zig` checks the constraints and fires the BEFORE triggers of each row, and
`cascade.zig` does what comes after all rows: foreign keys, deferrable keys, AFTER triggers.

**Functions in PL/pgSQL** are read by `plpgsql_parser.zig` and run by `plpgsql.zig`. Their statements take the way
above.

**Errors**: `failure.zig` has the SQLSTATE and the words of PostgreSQL for each error, and a session keeps in `Detail`
what is wrong, where, and what helps. A function that fails deep below says why through `reason.zig`.

**The tables of the system**, `pg_class` and the others, are made when a query reads them (`system_catalog.zig`,
`system_tables.zig`, `system_rows.zig`). Nothing of them is stored. The views over them, such as `pg_stats` and those of
`information_schema`, are queries (`system_views.zig`, `information_schema.zig`).

---

## The File

A database is one file of pages. The pages, their checksums, the list of free ones and the log belong to a
store of [strata](https://github.com/yusa-imit/strata), a library of its own:

| Page | What is in it |
|---|---|
| 0 and 1 | strata's: page size, number of pages, first free page, how far the log has been copied |
| 2 | `SilicaDB`, the version of the format (4), the next transaction ID (`src/storage/file_info.zig`) |
| 3 | The root of the tree with the schema |
| from 4 on | Trees of tables and indexes, long values, free pages |

The version of the format is that of the newest Silica that has changed something in the file. Each Silica opens files
with a lower number, and refuses those with a higher one. The first transaction that changes something writes the
number, so a release that puts anything into files that the one before does not know takes the next one: a new type or
kind of entry in the catalog, or another form of one. `src/sql/testdata` has files of older versions, and
`upgrade_test.zig` opens them.

While a database is open, and after a crash, the directory `mydb.db-wal` with the files of the log is next
to it. The last session that closes the database copies the log to the file and deletes the directory.

Files of v1.0.x start with `SLCA` and have pages and a log of another format. The first `open` builds a new
file beside the old one, `mydb.db-upgrade`, and gives it the name when it is complete and on the disk. The
old file stays as `mydb.db-v1` (`src/sql/upgrade.zig`).

### Page Types

After the bytes of strata, a page from 3 on starts with a header of Silica (`src/storage/page.zig`): the
type of the page (an inner node or a leaf of a tree, or a part of a long value), how many cells it has, and
where its free space begins.

---

## Pages

`src/storage/pages.zig` is how a session reads, changes, adds and frees pages, and commits that or takes it back:

- `Pages.view` holds a page for reading. Its bytes stay the same until `release`.
- `Pages.edit` holds a page for changing it, `create` adds one, and `free` gives one back.
- `begin`, `commit` and `rollback` are a transaction, and `savepoint` and `rollbackTo` a part of one.
- `newestLease` is a snapshot of the last commit that is on the disk. The statements of a session outside its
  transaction read from one each, and so do the rows of a result while they are read.
- `leaseToBuildOn` is the last commit of all, and waits until that is on the disk. `awaitBase` waits for the commit
  that the transaction has begun on.

A transaction never writes over what others read: a changed page is a new version of it, in memory or, if
there are more than `cache_size` of them, in the log. So no reader waits for a writer, and a rollback only
forgets the new versions.

**Storage** (`src/storage/storage.zig`) is one open file. All sessions of the process with `exclusive = false` share
one, and so do those of `openSession`. Two sessions that change something take turns, and one waits `lock_timeout_ms`
for the other at most.

---

## Trees and Indexes

**A table** is a B+Tree (`btree.zig`) whose keys are the numbers of its rows. A row (`stored_row.zig`) has the ID of
the transaction and the number of the statement that have written it, and then its values. A value that is too long
for a leaf lives in pages of its own (`overflow.zig`).

**An index** is a tree too:

| | Keys | Finds |
|---|---|---|
| `btree` | The values of its columns, then the number of the row (`table_index.zig`) | `=`, `<`, BETWEEN, IN, `LIKE 'a%'`, ORDER BY |
| `gin` | Each element, word or trigram with a list of the rows that have it (`gin_index.zig`) | `@>`, `@@`, `LIKE '%a%'` with `pg_trgm` |
| `gist` | The ends of a range (`range_entries.zig`) | `&&`, `@>` of ranges, and EXCLUDE |

`value_key.zig` turns values into bytes whose order is that of the values, whatever their types are. So a tree
compares bytes and knows nothing of SQL, and equal values such as `1.0` and `1.00` are one key.

A row has one place. If it changes, the new one is written over it, and only the indexes whose values change get another
entry. Old versions are kept as pages, not as rows, so nothing has to be cleaned up later.

## The Catalog

`catalog.zig` keeps the schema in a tree of its own: a record for each table, view, index, function, trigger, type and
sequence. A record has a number for its version, so that a file of an older Silica can be read. A new field makes a new
version; the old ones stay readable.

Expressions, views and functions are kept as SQL text and read again when they are needed. What a text means must not
change with the settings of a session, so it is written with full names before it is kept (`stored_text.zig`,
`view_text.zig`).

`dump.zig` writes the database as SQL text for `.dump`. The functions for `pg_dump` are in `system_function.zig` and
`system_text.zig`.

---

## Transactions

1. **BEGIN** changes nothing. Under READ COMMITTED each statement reads the last commit. Under REPEATABLE
   READ and SERIALIZABLE, the first statement takes a snapshot for all of them.
2. **The first change** waits until no other session has a transaction, and gets a transaction ID. If the
   snapshot is not the last commit any more, it fails with `SerializationFailure`. The transaction builds on
   the last commit, even if that is still on its way to the disk. So before a client hears anything of the
   transaction, also an error, it waits for that commit (`Pages.awaitBase`).
3. **Each statement** that changes something has a savepoint of its own, so one that fails is taken back
   alone. A row has the ID of its transaction and the number of its statement, so that a statement does not
   see the rows that it adds.
4. **COMMIT** writes the changed pages to the log as one record, lets the next session begin its transaction,
   and only then waits for the disk. While it waits, others write their commits to the log, and the next sync
   is for all of them. Readers see a commit once it is on the disk. If the sync fails, all that wait for it
   fail with `StorageError`, and the next transaction goes on from the last commit that is on the disk.
5. **A commit that finds `write_back_pages` pages in the log** copies them to the file, as they are at the
   last commit or, if somebody still reads an older one, at that one. It does so after it has let the next
   session begin, so only its own client waits.

A deleted row is gone from the tree at once: whoever still reads it has a snapshot with the old page. That
is why nothing is left for VACUUM to clean up. DROP, TRUNCATE, REINDEX and an ALTER TABLE that writes the rows
anew free all pages of the old trees (`Catalog.replaceTable` and `Catalog.dropTable`).

**After a crash**, `open` reads the log up to the last record that is complete, and goes on from there.

### Isolation

Old versions of pages, and not of rows, are what lets a reader go on while others change the table
(see [Pages](#pages)).

| Level | What a transaction sees | A change of rows that others have changed meanwhile |
|-------|-----------------|---------------------|
| **READ COMMITTED**, the default | Each statement sees the last commit before it | goes on with the new rows |
| **REPEATABLE READ** | One commit from the first statement on | `SerializationFailure` |
| **SERIALIZABLE** | The same | `SerializationFailure` |

READ UNCOMMITTED is READ COMMITTED, as in PostgreSQL.

A transaction that changes something is the only one that does. In REPEATABLE READ and SERIALIZABLE, it also
has to have the last commit as its snapshot. So such transactions are as if they had run one after another,
and write skew cannot happen:

```sql
-- At least one doctor has to be on call. Both transactions see two of them.
-- T1
BEGIN ISOLATION LEVEL SERIALIZABLE;
SELECT count(*) FROM doctors WHERE on_call;
-- T2 does the same with doctor 2, and commits first
UPDATE doctors SET on_call = FALSE WHERE id = 1;  -- SerializationFailure: run T1 again
```

---

## Three Servers

Servers of a group have the same database, see [Three Servers](THREE_SERVERS.md) for how to use them.
`src/server/group.zig` does it, with two packages: [synod](https://github.com/yusa-imit/synod) for the log that the
servers agree on (Raft), and [strata](https://github.com/yusa-imit/strata) for the files of that log and for the
database.

**What goes into the log** is what a transaction has changed in the pages, not its statements. So a function
such as `now()` or `random()` has one value on all servers, and a server that gets a change does not run any
SQL. `Transaction.write_changes` of strata makes such a record, and `apply_changes` does the same to the
pages of another server.

**A commit** on the server that leads:

```
session                    Group.commit              synod                    the others
  │ COMMIT                      │                      │                         │
  ├────────────────────────────>│ write_changes        │                         │
  │                             ├─────────────────────>│ append ────────────────>│ write, sync
  │                             │ propose to the store │ write, sync             │
  │  (another session can       │                      │<────────────────────────┤
  │   write now)                │        apply         │ most of them have it    │
  │                             │<─────────────────────┤ ───────────────────────>│ apply_changes,
  │                             │ settle the store     │                         │ commit the store
  │<────────────────────────────┤                      │                         │
```

A store has one transaction at a time, but a commit does not keep the next one waiting while it is on its way.
`Transaction.propose` ends the transaction of the session, and the next one builds on what it has changed.
Nobody can read that before `apply` tells the store that it counts (`Store.settle`), and no client hears a
word that comes from it. So many commits can be on their way, each built on the one before it. If another
server comes to lead and has something else at that place in the log, all of them are taken back
(`Store.take_back`), and their clients get 40001. If nobody here can know, they get 08007. A
statement that has begun on top of one of them fails too.

**The place in the log** is in the store, in a note of 32 bytes that a commit writes together with its pages.
So a commit of the store need not wait for its disk: after a power cut, the server finds the note of an older
commit, and applies the rest of the log again. The store waits for its disk before the log is cut off. And
what the log of the store has goes to its file in a task of its own (`Group.writeBack`), because the whole
group waits for a commit.

**A snapshot** is a copy of the database at some moment. A server that was away for longer than the log goes
back gets one, and `Transaction.replace_all` makes it the database, while sessions go on reading the old one.

**Reads** on the leader ask the others first whether it still leads (`Quorum.awaitNewest`). One question
stands for all sessions that wait at that moment. Reads on another server ask nobody.

**The list of servers** is on a page of the database (`src/server/servers.zig`), so it is a commit like any
other, and a part of each snapshot.

`tests/group` stops the servers of a group in several ways while clients count, move money and change tables,
and compares what they were told with what is there. One of the tests runs a server on a model of a disk
that forgets what was not synced.

---

## Tests

`zig build test` runs all of them but the long ones. What is special:

- **PostgreSQL gives the answers.** The files in `src/sql/testdata` are SQL with the answers of PostgreSQL 16 behind
  each statement, written by `tests/postgres/answers.py`. `zig build test-postgres` makes random tables and statements
  and compares both databases. `zig build test-clients` runs psql, `pg_dump` and drivers for Python against the
  server.
- **Statements are wrong.** `zig build test-fuzz` changes the statements of these files by chance and runs them, half
  of them through the messages of the server. No statement may end the process or keep memory, and a client gets as
  many columns as it was told. A value that comes in the binary format has to be the same value when it goes back, and
  so has a table that goes through COPY. A seed gives the same statements again:
  `zig build test-fuzz -- --seed 17 --print`.
- **The disk fails.** `src/tx/power_cut_test.zig` opens the files that a power cut can leave at every moment of a
  commit, and `src/tx/disk_fault_test.zig` lets every write and every sync fail. `zig build test-kill` kills processes.
- **Three servers** lose their leader, their network and their disk in `zig build test-group`, while clients count.
- **The code of the documents** runs in `zig build test-examples`.
- **`zig build tidy`** keeps functions below 70 lines and lines below 100 characters. `tidy_baseline.txt` has the old
  places that are longer, and it may only get shorter.
