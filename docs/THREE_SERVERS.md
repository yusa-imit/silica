# Three Servers

Three servers can have the same database, on a machine each. They go on when one of the machines is gone,
and lose nothing that a client was told is committed.

## Start Them

Each server gets its number and the list of all three. The databases have to be new:

```bash
NODES=1=10.0.0.1:5433,2=10.0.0.2:5433,3=10.0.0.3:5433
silica server --host 10.0.0.1 --raft-nodes $NODES --raft-id 1 app.db   # on the first machine
silica server --host 10.0.0.2 --raft-nodes $NODES --raft-id 2 app.db   # on the second
silica server --host 10.0.0.3 --raft-nodes $NODES --raft-id 3 app.db   # on the third
```

One of them leads, and takes all changes. When a transaction commits, what it has changed goes to the
others, and the client gets its answer when two of the three have that on their disks. If the leader
goes, one of the others takes its place after about `--raft-timeout`, which is a second. The third one gets
what it has missed when it is back.

A group of five servers goes on without two of them. With two servers nothing is gained: they stop when one
is gone.

## Connect to Them

Give libpq, psql or your driver all addresses, and it finds the one that takes changes:

```bash
psql "host=10.0.0.1,10.0.0.2,10.0.0.3 port=5433 target_session_attrs=read-write"
```

- **The leader** never gives an old answer: before a statement reads, the leader asks the others whether it
  still leads.
- **The other servers** can be read too, and are a little behind. `target_session_attrs=prefer-standby` goes
  to one of them. `SHOW in_hot_standby` and `pg_is_in_recovery()` say where a session is. A change fails
  there with SQLSTATE 25006.
- **LISTEN and NOTIFY** work on the leader. The other servers refuse them with SQLSTATE 25006.
- **When another server comes to lead**, the old leader ends its connections, and clients have to connect
  again. A client that was waiting for a COMMIT then cannot know whether it was done, as with any server
  that is gone. So look before you repeat what must not happen twice.

## What Is Different in a Group

- **Nothing protects the port between the servers.** It is the one for clients plus 10,000, or the one
  after an `@`, as in `1=10.0.0.1:5433@7000`. Who reaches it can change all data, also with
  `--auth scram-sha-256`, which is about clients. Keep it in a network of your own.
- **Passwords** are in the database, so all servers have the same. Start the group without `--auth`, make the
  roles, and then start one server after the other with `--auth scram-sha-256`.
- **A large transaction needs room on all servers.** What one has changed goes to the others in parts, and
  each server keeps the parts in `app.db-raft` until the last one is there. No other change is committed
  meanwhile, so copy much data in several transactions if others are to write. One that changes gigabytes can
  keep a server busy for longer than `--raft-timeout`, and another one leads then.
- **A commit waits for two disks and the network, and a read for the network**, as the tables show. Many clients
  make more commits than one, because the next one can begin while others are on their way. A single client gets no
  more than one for each round trip, so put what belongs together into one transaction.
- **Settings** are those of each server. Give all of them the same `silica.conf`.
- `--raft-name` has to differ between groups whose servers can reach each other.

Statements per second, with all servers and clients on one cloud machine with 4 cores, so that the network costs
nearly nothing:

| | Three servers | One alone |
|---|---|---|
| INSERT of one row and commit, 1 client | 2,500 | 6,000 |
| The same, 32 clients | 7,200 | 11,500 |
| SELECT of one row by its key, 1 client | 5,600 | 17,500 |
| The same, 32 clients | 38,000 | 98,000 |

With a network that takes a millisecond there and back, 32 clients make about 5,800 commits per second, and one makes
540.

## Servers That Come and Go

`RAFT STATUS` shows the servers, as the one that is asked sees them:

```text
app=> RAFT STATUS;
 id |    address    |   role   | membership | is_this | is_there | log_index
----+---------------+----------+------------+---------+----------+-----------
  1 | 10.0.0.1:5433 | leader   | voter      | t       | t        |      1270
  2 | 10.0.0.2:5433 | follower | voter      | f       | t        |      1270
  3 | 10.0.0.3:5433 | follower | voter      | f       | f        |      1266
```

A new server starts with an empty database, the list of those that are there, and itself with a `+` in front.
Then tell the one that leads:

```bash
silica server --host 10.0.0.4 --raft-id 4 \
    --raft-nodes 1=10.0.0.1:5433,2=10.0.0.2:5433,3=10.0.0.3:5433,+4=10.0.0.4:5433 app.db
```

```sql
RAFT ADD 4=10.0.0.4:5433;
RAFT REMOVE 1;
```

The new one gets all data, and is `joining` until it has caught up and has a vote. Wait until `RAFT STATUS`
calls it a `voter` before you stop another one: up to then the group needs most of the old servers, and one
of two that is stopped too early leaves two that cannot go on. `RAFT REMOVE` takes a server out,
also one that is gone for good, or the leader itself. It is refused if too few of the others are there to
go on.

- **`--raft-nodes` counts only at the first start.** From then on the group knows its servers. If one moves
  to another address, `RAFT ADD` with its old number tells the others.
- **A server that has lost its disk must not come back under its number**: it could agree to something for a
  second time, and the group could lose commits. Remove it, and add it with a number that none has had.
- The log of the group is in `app.db-raft`, or where `--raft-dir` says. It belongs to the database: a server
  does not start with only one of them.

## Watching the Servers

Programs that watch PostgreSQL find the group in the same views. On the server that leads, `pg_stat_replication` has a
row for each of the others that it hears from:

```sql
SELECT application_name, client_addr, state, sync_state,
       pg_wal_lsn_diff(pg_current_wal_lsn(), flush_lsn) AS behind
FROM pg_stat_replication;
```

```text
 application_name | client_addr |   state   | sync_state | behind
------------------+-------------+-----------+------------+--------
 server 2         | 10.0.0.2    | streaming | quorum     |      0
 server 3         | 10.0.0.3    | streaming | quorum     |      4
```

- **Fewer rows than two: a server is gone**, and the group stops when the next one goes. This is the alarm to have.
- `behind` counts records of the log, and not bytes. A number that grows for minutes says that a server or its
  network is too slow.
- `state` is `catchup` for a server that is `joining`.

On each of the others, this is how old its rows can be. It grows too while nobody changes anything:

```sql
SELECT CASE WHEN pg_last_wal_receive_lsn() = pg_last_wal_replay_lsn() THEN INTERVAL '0'
            ELSE now() - pg_last_xact_replay_timestamp() END AS age;
```

## Stopping a Server

A server that ends with `systemctl stop`, Ctrl+C or a `SIGTERM` lets another one lead first, if it leads itself. Its
clients get the error 57P01 and have to connect again, and the group takes changes again within a tenth of a second.
It does not wait for `--raft-timeout`, as it does when a server is gone without a word.

So you can restart the servers one after the other, for work on a machine for example. After each one, wait until
`RAFT STATUS` on the server that leads says that `is_there` is true for it and that its `log_index` is that of the
others. The one that leads comes last. Then the lead moves only once.

## A New Version

Update the servers in the same way: one after the other, and the one that leads last. The group goes on meanwhile.

**Do not create or alter tables until all of them have the new version, and commit no transaction that changes
more than 15 MB.** An older server ends when it gets something from a newer one that it does not know, and v2.0.0
then only has this in its log:

```text
error(group): the log of the group has failed, so the server ends: StateMachineFailed
```

Nothing is lost then, but the group takes no changes if only one server is left. Start the ones that have ended
with the new version, and they go on where they were.

There is no way back with the same databases: once a newer server has led, an older one does not open the file.
Take a `pg_dump` before you begin.

## From One Server to Three, and Back

**A database that you have already** becomes that of a group when its server starts alone in the list. Add the
others as above, one after the other:

```bash
silica server --host 10.0.0.1 --raft-id 1 --raft-nodes 1=10.0.0.1:5433 app.db
```

**To take a database out of its group**, stop its server. The shell, `.backup` and a server without
`--raft-nodes` can open it after this:

```bash
silica --raft-leave app.db
```

That is for good. If the server is to be one of the group again, delete the database and `app.db-raft`, and add
it with a new number.

**For a backup**, take [pg_dump](OPERATIONS_GUIDE.md#pg_dump-a-backup-of-a-running-server) from any of the servers,
while all of them go on. One that does not lead can be a little behind. The file goes into a new database, or with
psql into the group, through the server that leads.

Each server can also have [an archive](OPERATIONS_GUIDE.md#an-archive-back-to-any-moment) of its own, and one of them
is enough. What `silica restore` makes out of it is a database on its own, from which you can take the rows that you
miss. A new group can also begin with it, like with a database that you have already.
