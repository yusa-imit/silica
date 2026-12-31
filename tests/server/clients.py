"""Use the server through libpq, the library of psql and of the drivers for Python, Ruby and PHP.

Usage: clients.py SILICA_EXE [--seconds N]

Needs libpq, which comes with PostgreSQL. First each check runs alone, then many clients move money
between accounts for some seconds, while others look: whoever looks always finds all of it. Some
statements have to stop in the middle, because another client asks for that.
"""

import argparse
import contextlib
import ctypes
import ctypes.util
import os
import random
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent import futures

from backup import check_backup

TEXT, BINARY = 0, 1
IDLE, IN_TRANSACTION, FAILED = 0, 2, 3
ROWS, DONE, ERROR, PIPELINE_SYNC = 2, 1, 7, 10
COPY_OUT, COPY_IN = 3, 4

HERE = os.path.dirname(os.path.abspath(__file__))


class Notification(ctypes.Structure):
    _fields_ = [
        ("channel", ctypes.c_char_p),
        ("sender", ctypes.c_int),
        ("payload", ctypes.c_char_p),
        ("next", ctypes.c_void_p),
    ]


def load_libpq():
    pq = ctypes.CDLL(ctypes.util.find_library("pq") or "libpq.so.5")
    pointer, text, number = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
    signatures = {
        "PQconnectdb": (pointer, [text]),
        "PQstatus": (number, [pointer]),
        "PQerrorMessage": (text, [pointer]),
        "PQfinish": (None, [pointer]),
        "PQsocket": (number, [pointer]),
        "PQtransactionStatus": (number, [pointer]),
        "PQbackendPID": (number, [pointer]),
        "PQgetCancel": (pointer, [pointer]),
        "PQcancel": (number, [pointer, text, number]),
        "PQfreeCancel": (None, [pointer]),
        "PQexec": (pointer, [pointer, text]),
        "PQexecParams": (pointer, [pointer, text, number] + [pointer] * 4 + [number]),
        "PQprepare": (pointer, [pointer, text, text, number, pointer]),
        "PQexecPrepared": (pointer, [pointer, text, number] + [pointer] * 3 + [number]),
        "PQsendQueryParams": (number, [pointer, text, number] + [pointer] * 4 + [number]),
        "PQenterPipelineMode": (number, [pointer]),
        "PQexitPipelineMode": (number, [pointer]),
        "PQpipelineSync": (number, [pointer]),
        "PQgetResult": (pointer, [pointer]),
        "PQputCopyData": (number, [pointer, text, number]),
        "PQputCopyEnd": (number, [pointer, text]),
        "PQgetCopyData": (number, [pointer, ctypes.POINTER(pointer), number]),
        "PQfreemem": (None, [pointer]),
        "PQconsumeInput": (number, [pointer]),
        "PQnotifies": (ctypes.POINTER(Notification), [pointer]),
        "PQresultStatus": (number, [pointer]),
        "PQresultErrorField": (text, [pointer, number]),
        "PQcmdTuples": (text, [pointer]),
        "PQntuples": (number, [pointer]),
        "PQnfields": (number, [pointer]),
        "PQfname": (text, [pointer, number]),
        "PQftype": (ctypes.c_uint, [pointer, number]),
        "PQgetisnull": (number, [pointer, number, number]),
        "PQgetlength": (number, [pointer, number, number]),
        "PQgetvalue": (pointer, [pointer, number, number]),
        "PQclear": (None, [pointer]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(pq, name)
        function.restype, function.argtypes = result, arguments
    return pq


libpq = load_libpq()


class SqlError(Exception):
    """What a driver shows of an error. Drivers and ORMs tell errors apart by the constraint."""

    FIELDS = {
        "detail": "D",
        "hint": "H",
        "context": "W",
        "schema": "s",
        "table": "t",
        "column": "c",
        "constraint": "n",
    }

    def __init__(self, result):
        fields = {name: field_of(result, code) for name, code in self.FIELDS.items()}
        self.sqlstate = field_of(result, "C") or "?????"
        super().__init__(f"{self.sqlstate}: {field_of(result, 'M')}")
        self.fields = {name: value for name, value in fields.items() if value is not None}


def field_of(result, code):
    value = libpq.PQresultErrorField(result, ord(code))
    return None if value is None else value.decode()


class Client:
    def __init__(self, port, user="tester", password=None):
        settings = f"host=127.0.0.1 port={port} user={user} dbname=test connect_timeout=5"
        if password is not None:
            settings += f" password='{password}'"
        self.handle = libpq.PQconnectdb(settings.encode())
        if libpq.PQstatus(self.handle) != 0:
            raise ConnectionError(libpq.PQerrorMessage(self.handle).decode())
        self.key = libpq.PQgetCancel(self.handle)

    def close(self):
        libpq.PQfreeCancel(self.key)
        libpq.PQfinish(self.handle)
        self.handle = self.key = None

    def stop(self):
        """Ask the server to stop the statement that another thread runs with this client."""
        why = ctypes.create_string_buffer(256)
        if libpq.PQcancel(self.key, why, len(why)) != 1:
            raise ConnectionError(why.value.decode())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def status(self):
        return libpq.PQtransactionStatus(self.handle)

    @property
    def number(self):
        return libpq.PQbackendPID(self.handle)

    @property
    def message(self):
        return libpq.PQerrorMessage(self.handle).decode()

    def query(self, sql, *parameters, result_format=TEXT):
        """The rows of a statement. With parameters, they go through the extended protocol."""
        if not parameters and result_format == TEXT:
            return rows_of(libpq.PQexec(self.handle, sql.encode()), TEXT)
        values = pointers_to(parameters)
        result = libpq.PQexecParams(
            self.handle, sql.encode(), len(parameters), None, values, None, None, result_format
        )
        return rows_of(result, result_format)

    def prepare(self, name, sql):
        rows_of(libpq.PQprepare(self.handle, name.encode(), sql.encode(), 0, None), TEXT)

    def execute(self, name, *parameters):
        values = pointers_to(parameters)
        result = libpq.PQexecPrepared(
            self.handle, name.encode(), len(parameters), values, None, None, TEXT
        )
        return rows_of(result, TEXT)

    def begin_copy(self, sql, status, has_parameters):
        """Drivers can run it in either protocol."""
        if has_parameters:
            encoded = sql.encode()
            result = libpq.PQexecParams(self.handle, encoded, 0, *[None] * 4, TEXT)
        else:
            result = libpq.PQexec(self.handle, sql.encode())
        if libpq.PQresultStatus(result) != status:
            rows_of(result, TEXT)
            raise AssertionError(f"{sql} is no COPY")
        libpq.PQclear(result)

    def end_copy(self):
        """How many rows were copied."""
        result = libpq.PQgetResult(self.handle)
        count = libpq.PQcmdTuples(result)
        rows_of(result, TEXT)
        expect(libpq.PQgetResult(self.handle), None)
        return int(count)

    def copy_in(self, sql, parts, has_parameters=False, reason=None):
        self.begin_copy(sql, COPY_IN, has_parameters)
        for part in parts:
            expect(libpq.PQputCopyData(self.handle, part, len(part)), 1)
        expect(libpq.PQputCopyEnd(self.handle, reason), 1)
        return self.end_copy()

    def copy_out(self, sql, has_parameters=False):
        self.begin_copy(sql, COPY_OUT, has_parameters)
        parts = []
        data = ctypes.c_void_p()
        while (length := libpq.PQgetCopyData(self.handle, ctypes.byref(data), 0)) > 0:
            parts.append(ctypes.string_at(data, length))
            libpq.PQfreemem(data)
        expect(length, -1)
        self.end_copy()
        return b"".join(parts)


    def told(self, count, seconds=10):
        """What others tell this client until there is that much. It sends no statement."""
        found = []
        end = time.monotonic() + seconds
        while True:
            while notification := libpq.PQnotifies(self.handle):
                own = notification.contents
                found.append((own.channel.decode(), own.payload.decode(), own.sender))
                libpq.PQfreemem(notification)
            left = end - time.monotonic()
            if len(found) >= count or left <= 0:
                return found
            if select.select([libpq.PQsocket(self.handle)], [], [], left)[0]:
                if libpq.PQconsumeInput(self.handle) != 1:
                    raise ConnectionError(self.message)


def pointers_to(parameters):
    if not parameters:
        return None
    encoded = [None if value is None else str(value).encode() for value in parameters]
    return (ctypes.c_char_p * len(encoded))(*encoded)


def rows_of(result, result_format):
    try:
        status = libpq.PQresultStatus(result)
        if status not in (DONE, ROWS):
            raise SqlError(result)
        return [
            tuple(value_of(result, row, column, result_format) for column in range(width))
            for width in [libpq.PQnfields(result)]
            for row in range(libpq.PQntuples(result))
        ]
    finally:
        libpq.PQclear(result)


def value_of(result, row, column, result_format):
    if libpq.PQgetisnull(result, row, column):
        return None
    length = libpq.PQgetlength(result, row, column)
    value = ctypes.string_at(libpq.PQgetvalue(result, row, column), length)
    return value if result_format == BINARY else value.decode()


def expect(found, expected):
    if found != expected:
        raise AssertionError(f"expected {expected!r}, found {found!r}")


@contextlib.contextmanager
def expect_error(sqlstate, **fields):
    try:
        yield
    except SqlError as error:
        expect(error.sqlstate, sqlstate)
        if fields:
            expect(error.fields, fields)
    else:
        raise AssertionError(f"expected the error {sqlstate}")


# ── Checks ───────────────


def check_values(server):
    with server.connect() as client:
        client.query("CREATE TABLE v (id INTEGER, name TEXT, price NUMERIC, at TIMESTAMP)")
        client.query("INSERT INTO v VALUES (1, 'it''s 하나', 1.50, '2026-12-26 10:00:00')")
        client.query("INSERT INTO v VALUES ($1, $2, $3, $4)", 2, "둘 \\ \"", "-0.05", None)
        expect(
            client.query("SELECT * FROM v ORDER BY id"),
            [("1", "it's 하나", "1.50", "2026-12-26 10:00:00"), ("2", '둘 \\ "', "-0.05", None)],
        )
        rows = client.query("SELECT id, name FROM v WHERE id = $1", 1, result_format=BINARY)
        expect(rows, [((1).to_bytes(4, "big"), "it's 하나".encode())])

        client.prepare("by_id", "SELECT name FROM v WHERE id = $1")
        expect(client.execute("by_id", 1), [("it's 하나",)])
        expect(client.execute("by_id", 3), [])
        with expect_error("42601"):
            client.query("SELEC 1")
        with expect_error("22012"):
            client.query("SELECT 1 / CAST($1 AS INTEGER)", 0)
        expect(client.query("SELECT 1; SELECT 2"), [("2",)])


def check_time_zones(server):
    """A program can say in which zone it is when it connects. The driver for Java always does."""
    with server.connect() as client, connect_from(server, "Asia/Seoul") as other:
        client.query("CREATE TABLE seen (id INTEGER, at TIMESTAMPTZ DEFAULT '2024-01-01')")
        client.query("INSERT INTO seen VALUES (1, '2024-07-01 12:00')")
        other.query("INSERT INTO seen VALUES (2, $1)", "2024-07-01 12:00")
        other.query("INSERT INTO seen (id) VALUES (3)")
        rows = "SELECT id, at FROM seen ORDER BY id"
        expect(
            client.query(rows),
            [
                ("1", "2024-07-01 12:00:00+00"),
                ("2", "2024-07-01 03:00:00+00"),
                ("3", "2024-01-01 00:00:00+00"),
            ],
        )
        expect(
            other.query(rows),
            [
                ("1", "2024-07-01 21:00:00+09"),
                ("2", "2024-07-01 12:00:00+09"),
                ("3", "2024-01-01 09:00:00+09"),
            ],
        )
        other.query("SET TIME ZONE INTERVAL '-03:30' HOUR TO MINUTE")
        expect(other.query("SELECT at FROM seen WHERE id = 1"), [("2024-07-01 08:30:00-03:30",)])
    try:
        connect_from(server, "Asia/Nowhere").close()
        message = ""
    except ConnectionError as error:
        message = str(error)
    wanted = 'FATAL:  invalid value for parameter "TimeZone": "Asia/Nowhere"\n'
    expect(message[message.find("FATAL") :], wanted)


def connect_from(server, time_zone):
    """libpq passes the variable PGTZ on to the server."""
    return connect_with(server, "PGTZ", time_zone)


def connect_with(server, variable, value):
    os.environ[variable] = value
    try:
        return server.connect()
    finally:
        del os.environ[variable]


def check_schemas(server):
    """What Drizzle does for its migrations, and the ways to say where names are."""
    table = '"drizzle"."__drizzle_migrations"'
    with server.connect() as client:
        for _ in range(2):
            client.query('CREATE SCHEMA IF NOT EXISTS "drizzle"')
            client.query(
                f"CREATE TABLE IF NOT EXISTS {table} "
                "(id SERIAL PRIMARY KEY, hash text NOT NULL, created_at bigint)"
            )
        client.query(f"INSERT INTO {table} (hash, created_at) VALUES ($1, $2)", "abc", "17")
        found = {"schema": "drizzle", "table": "__drizzle_migrations"}
        row = "Failing row contains (2, null, 18)."
        with expect_error("23502", **found, column="hash", detail=row):
            client.query(f"INSERT INTO {table} (created_at) VALUES (18)")
        again = {"constraint": "__drizzle_migrations_pkey", "detail": "Key (id)=(1) already exists."}
        with expect_error("23505", **found, **again):
            client.query(f"INSERT INTO {table} (id, hash) VALUES (1, 'def')")
    rows = "SELECT id, hash, created_at FROM __drizzle_migrations ORDER BY created_at DESC LIMIT 1"
    options = "-c search_path=drizzle,public --statement-timeout=1min"
    with connect_with(server, "PGOPTIONS", options) as client, server.connect() as other:
        # They stay, also if the first statement fails.
        with expect_error("42P01"):
            client.query("SELECT * FROM missing")
        expect(client.query(rows), [("1", "abc", "17")])
        expect(client.query("SHOW statement_timeout"), [("1min",)])
        expect(client.copy_out("COPY __drizzle_migrations (hash) TO STDOUT"), b"abc\n")
        client.query("SET search_path = public")
        client.query("RESET ALL")
        expect(client.query(rows), [("1", "abc", "17")])
        with expect_error("42P01"):
            other.query(rows)
        other.query('SET search_path TO "drizzle"')
        expect(other.query(rows), [("1", "abc", "17")])
        # A prepared statement looks its names up again when the path changes.
        client.query("CREATE TABLE public.__drizzle_migrations (LIKE __drizzle_migrations)")
        client.query("INSERT INTO public.__drizzle_migrations VALUES (5, 'public', 50)")
        client.prepare("newest", rows)
        expect(client.execute("newest"), [("1", "abc", "17")])
        client.query("SET search_path = public")
        expect(client.execute("newest"), [("5", "public", "50")])
        client.query("DROP TABLE public.__drizzle_migrations")
        client.query("DROP SCHEMA drizzle CASCADE")
        with expect_error("42P01"):
            other.query(rows)


def check_temporary_tables(server):
    """Each connection has its own, and a pooler that sends DISCARD ALL gets a clean one back."""
    rows = "SELECT id, name FROM wanted ORDER BY id"
    with server.connect() as one, server.connect() as other:
        one.query("CREATE TABLE wanted (id INTEGER, name TEXT)")
        one.query("INSERT INTO wanted VALUES (0, 'for all')")
        for client, name in ((one, "one"), (other, "other")):
            client.query("CREATE TEMP TABLE wanted (id SERIAL PRIMARY KEY, name TEXT NOT NULL)")
            client.query("INSERT INTO wanted (name) VALUES ($1)", name)
            client.copy_in("COPY wanted (name) FROM STDIN", [f"more of {name}\n".encode()])
        expect(one.query(rows), [("1", "one"), ("2", "more of one")])
        expect(other.query(rows), [("1", "other"), ("2", "more of other")])
        schema = one.query("SELECT pg_my_temp_schema()::regnamespace::text")[0][0]
        found = {"schema": schema, "table": "wanted", "column": "name"}
        with expect_error("23502", **found, detail="Failing row contains (3, null)."):
            one.query("INSERT INTO wanted (name) VALUES (NULL)")
        for sql in (f"SELECT * FROM {schema}.wanted", f"DROP TABLE {schema}.wanted"):
            with expect_error("0A000"):
                other.query(sql)
        filled = "SELECT id, $2 AS note {} FROM wanted WHERE id > $1"
        one.query("CREATE TEMP TABLE some AS " + filled.format(""), "1", "found")
        one.query(filled.format("INTO TEMP more"), "0", "found")
        counts = "SELECT (SELECT count(note) FROM some), (SELECT count(note) FROM more)"
        expect(one.query(counts), [("1", "2")])
        # The same statement finds the other table once the temporary one is gone.
        one.prepare("wanted", rows)
        expect(one.execute("wanted"), [("1", "one"), ("2", "more of one")])
        one.query("DISCARD TEMP")
        expect(one.execute("wanted"), [("0", "for all")])
        one.query("BEGIN")
        one.query("CREATE TEMP TABLE batch (id INTEGER) ON COMMIT DROP")
        one.query("INSERT INTO batch SELECT generate_series(1, 100)")
        expect(one.query("SELECT count(*) FROM batch"), [("100",)])
        one.query("COMMIT")
        with expect_error("42P01"):
            one.query("SELECT count(*) FROM batch")
        other.query("DISCARD ALL")
        expect(other.query(rows), [("0", "for all")])
        other.query("CREATE TEMP TABLE rest (id INTEGER)")
        schema = other.query("SELECT pg_my_temp_schema()::regnamespace::text")[0][0]
        with expect_error("0A000"):
            one.query(f"TABLE {schema}.rest")
    # The one of a connection that has ended is there no more.
    with server.connect() as client:
        client.query("DROP TABLE wanted")
        end = time.monotonic() + 10
        found = "0A000"
        while found == "0A000" and time.monotonic() < end:
            try:
                client.query(f"TABLE {schema}.rest")
            except SqlError as error:
                found = error.sqlstate
        expect(found, "42P01")


def check_constraint_names(server):
    with server.connect() as client:
        client.query("CREATE TABLE people (id INTEGER PRIMARY KEY, mail TEXT NOT NULL UNIQUE)")
        client.query("CREATE TABLE pets (owner INTEGER REFERENCES people, CHECK (owner > 0))")
        client.query("INSERT INTO people VALUES (1, 'a@b.c')")
        people = {"schema": "public", "table": "people"}
        with expect_error(
            "23505",
            detail="Key (mail)=(a@b.c) already exists.",
            constraint="people_mail_key",
            **people,
        ):
            client.query("INSERT INTO people VALUES ($1, $2)", 2, "a@b.c")
        row = "Failing row contains (2, null)."
        with expect_error("23502", column="mail", detail=row, **people):
            client.query("INSERT INTO people (id) VALUES (2)")
        with expect_error(
            "23503",
            detail='Key (owner)=(2) is not present in table "people".',
            schema="public",
            table="pets",
            constraint="pets_owner_fkey",
        ):
            client.query("INSERT INTO pets VALUES (2)")
        pets_check = {"schema": "public", "table": "pets", "constraint": "pets_owner_check"}
        with expect_error("23514", detail="Failing row contains (0).", **pets_check):
            client.query("INSERT INTO pets VALUES (0)")
        with expect_error("42804", hint='You might need to specify "USING mail::integer".'):
            client.query("ALTER TABLE people ALTER mail TYPE INTEGER")


def check_deferred_constraints(server):
    with server.connect() as client:
        client.query("CREATE TABLE teams (id INTEGER PRIMARY KEY)")
        client.query("CREATE TABLE members (id INTEGER, team INTEGER, CONSTRAINT members_team "
                     "FOREIGN KEY (team) REFERENCES teams DEFERRABLE INITIALLY DEFERRED)")
        client.query("BEGIN")
        client.query("INSERT INTO members VALUES ($1, $2)", 1, 7)
        client.query("INSERT INTO teams VALUES ($1)", 7)
        client.query("COMMIT")
        client.query("BEGIN")
        client.query("INSERT INTO members VALUES ($1, $2)", 2, 8)
        with expect_error(
            "23503",
            detail='Key (team)=(8) is not present in table "teams".',
            schema="public",
            table="members",
            constraint="members_team",
        ):
            client.query("COMMIT")
        expect(client.status, IDLE)
        expect(client.query("SELECT id FROM members"), [("1",)])


def check_sequences(server):
    with server.connect() as a, server.connect() as b:
        a.query("CREATE TABLE orders (id INTEGER GENERATED ALWAYS AS IDENTITY, item TEXT)")
        insert = "INSERT INTO orders (item) VALUES ($1) RETURNING id"
        expect(a.query(insert, "nails"), [("1",)])
        expect(b.query(insert, "screws"), [("2",)])
        # Each session has its own last number.
        last = "SELECT currval(pg_get_serial_sequence('orders', 'id')), lastval()"
        expect((a.query(last), b.query(last)), ([("1", "1")], [("2", "2")]))
        with expect_error("55000"), server.connect() as c:
            c.query("SELECT lastval()")
        with expect_error(
            "428C9",
            detail='Column "id" is an identity column defined as GENERATED ALWAYS.',
            hint="Use OVERRIDING SYSTEM VALUE to override.",
        ):
            a.query("INSERT INTO orders VALUES ($1, $2)", 7, "glue")
        expect(a.query("SELECT nextval($1)", "orders_id_seq"), [("3",)])
        a.query("BEGIN")
        expect(a.query("SELECT nextval($1)", "orders_id_seq"), [("4",)])
        # Another session can read, and waits for the end of the transaction to take a number.
        expect(b.query("SELECT count(*) FROM orders"), [("2",)])
        a.query("ROLLBACK")
        expect(b.query("SELECT nextval($1)", "orders_id_seq"), [("5",)])


def check_transactions(server):
    with server.connect() as a, server.connect() as b:
        a.query("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)")
        a.query("INSERT INTO t VALUES (1, 10), (2, 20)")
        a.query("BEGIN")
        a.query("UPDATE t SET n = 11 WHERE id = 1")
        expect((a.status, b.status), (IN_TRANSACTION, IDLE))
        # Nobody waits to read, and nobody sees what is not committed.
        begin = time.monotonic()
        expect(b.query("SELECT n FROM t WHERE id = $1", 1), [("10",)])
        b.query("BEGIN ISOLATION LEVEL SERIALIZABLE")
        expect(b.query("SELECT sum(n) FROM t"), [("30",)])
        expect(time.monotonic() - begin < 1, True)
        a.query("COMMIT")
        expect(b.query("SELECT sum(n) FROM t"), [("30",)])
        with expect_error("40001"):
            b.query("UPDATE t SET n = 0 WHERE id = 2")
        b.query("ROLLBACK")
        expect(b.query("SELECT sum(n) FROM t"), [("31",)])

        a.query("BEGIN")
        expect(a.query("SELECT n FROM t WHERE id = 1 FOR UPDATE"), [("11",)])
        b.query("BEGIN")
        with expect_error("55P03"):
            b.query("SELECT n FROM t FOR UPDATE NOWAIT")
        b.query("ROLLBACK")
        a.query("CREATE TABLE gone (n INTEGER)")
        a.query("ROLLBACK")
        a.query("CREATE TABLE gone (n INTEGER)")


def check_waiting(server):
    """A statement that changes something waits for the transaction before it."""
    with server.connect() as a, server.connect() as b:
        a.query("CREATE TABLE w (n INTEGER)")
        a.query("BEGIN")
        a.query("INSERT INTO w VALUES (1)")
        waiting = threading.Thread(target=b.query, args=("UPDATE w SET n = n + 1",))
        waiting.start()
        waiting.join(0.3)
        expect(waiting.is_alive(), True)
        a.query("COMMIT")
        waiting.join(10)
        expect(waiting.is_alive(), False)
        expect(a.query("SELECT n FROM w"), [("2",)])


def check_advisory_locks(server):
    """One client waits for the lock of another, which can end the wait by leaving."""
    take = "SELECT pg_advisory_lock($1)"
    ask = "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
    with server.connect() as first, server.connect() as second, server.connect() as third:
        first.query(take, "72707369")
        with futures.ThreadPoolExecutor(2) as pool:
            waits = [pool.submit(client.query, take, "72707369") for client in (second, third)]
            expect_soon(server, ask, "2")
            expect([wait.done() for wait in waits], [False, False])
            first.close()
            done, _ = futures.wait(waits, timeout=10, return_when=futures.FIRST_COMPLETED)
            expect([wait.result() for wait in done], [[("",)]])
            expect_soon(server, ask, "1")
            holder = second if waits[0].done() else third
            expect(holder.query("SELECT pg_advisory_unlock($1)", "72707369"), [("t",)])
            expect([wait.result() for wait in waits], [[("",)]] * 2)
    # A circle ends at once.
    with server.connect() as first, server.connect() as second:
        first.query(take, "1")
        second.query(take, "2")
        with futures.ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(first.query, take, "2")
            expect_soon(server, ask, "1")
            with expect_error("40P01"):
                second.query(take, "1")
            second.query("SELECT pg_advisory_unlock_all()")
            expect(waiting.result(), [("",)])


def check_notifications(server):
    """Clients hear of what others have committed, also while they send nothing."""
    with server.connect() as listener, server.connect() as sender:
        listener.query("LISTEN jobs")
        listener.query('LISTEN "Other jobs"')
        sender.query("NOTIFY jobs, 'one'")
        sender.query("NOTIFY nobody, 'nothing'")
        sender.query("SELECT pg_notify($1, $2)", "Other jobs", "it's two")
        sent = [("jobs", "one", sender.number), ("Other jobs", "it's two", sender.number)]
        expect(listener.told(2), sent)
        # Nothing comes before the commit, and nothing of what was taken back.
        sender.query("BEGIN")
        sender.query("NOTIFY jobs, 'three'")
        sender.query("SAVEPOINT s")
        sender.query("NOTIFY jobs, 'four'")
        sender.query("ROLLBACK TO s")
        sender.query("NOTIFY jobs, 'five'")
        sender.query("NOTIFY jobs, 'three'")
        expect(listener.told(1, 0.05), [])
        sender.query("COMMIT")
        texts = [payload for _, payload, _ in listener.told(2)]
        expect(texts, ["three", "five"])
        # Nothing comes to a client in a transaction, whatever it does there.
        listener.query("BEGIN")
        sender.query("NOTIFY jobs")
        listener.query("SELECT 1")
        expect(listener.told(1, 0.05), [])
        listener.query("COMMIT")
        expect(listener.told(1, 0), [("jobs", "", sender.number)])
        # A client hears itself, with the answer to its statement.
        listener.query("NOTIFY jobs, 'own'")
        expect(listener.told(1, 0), [("jobs", "own", listener.number)])
        listener.query("UNLISTEN jobs")
        sender.query("NOTIFY jobs, 'too late'")
        sender.query("NOTIFY \"Other jobs\", 'in time'")
        expect(listener.told(1), [("Other jobs", "in time", sender.number)])
        with expect_error("22023"):
            sender.query("SELECT pg_notify('', 'x')")


def check_notification_order(server):
    """Many clients send at the same time. All hear all of it, in the order of the commits."""
    with server.connect() as client:
        client.query("CREATE TABLE sent (id INTEGER PRIMARY KEY, last INTEGER)")
        client.query("INSERT INTO sent VALUES (1, 0)")
        client.query(
            "CREATE FUNCTION tell() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
            "PERFORM pg_notify('sent', NEW.last::text); RETURN NEW; END $$"
        )
        client.query(
            "CREATE TRIGGER told AFTER UPDATE ON sent FOR EACH ROW EXECUTE FUNCTION tell()"
        )
    sender_count, each = 6, 30
    count = sender_count * each

    def send():
        with server.connect() as sender:
            for _ in range(each):
                sender.query("UPDATE sent SET last = last + 1")

    def hear(listener):
        """The table is never behind what the client hears."""
        numbers = []
        while len(numbers) < count:
            told = [int(payload) for _, payload, _ in listener.told(1)]
            if not told:
                break
            numbers += told
            [(last,)] = listener.query("SELECT last FROM sent")
            if int(last) < told[-1]:
                raise AssertionError(f"heard of {told[-1]}, and found {last}")
        return numbers

    with server.connect() as first, server.connect() as second:
        with futures.ThreadPoolExecutor(sender_count + 2) as pool:
            for listener in (first, second):
                listener.query("LISTEN sent")
            heard = [pool.submit(hear, listener) for listener in (first, second)]
            for done in [pool.submit(send) for _ in range(sender_count)]:
                done.result()
            for numbers in heard:
                expect(numbers.result(), list(range(1, count + 1)))


def check_cursors(server):
    """A client reads a large table a few rows at a time, as drivers do with a cursor."""
    with server.connect() as client, server.connect() as other:
        client.query("CREATE TABLE read (id INTEGER PRIMARY KEY, body TEXT)")
        client.query(
            "INSERT INTO read SELECT i, repeat('x', 500) FROM generate_series(1, 20000) i"
        )
        client.query("BEGIN")
        client.query('DECLARE "all" CURSOR FOR SELECT id, body FROM read WHERE id > $1', "100")
        rows = client.query('FETCH FORWARD 1000 FROM "all"')
        # The cursor goes on with what was there.
        other.query("DELETE FROM read WHERE id % 2 = 0")
        ids = []
        while rows:
            ids += [int(row[0]) for row in rows]
            rows = client.query('FETCH FORWARD 1000 FROM "all"')
        expect(ids, list(range(101, 20001)))
        client.query("COMMIT")
        with expect_error("34000"):
            client.query('FETCH FORWARD 1000 FROM "all"')
        client.query("DECLARE held CURSOR WITH HOLD FOR SELECT id FROM read ORDER BY id")
        expect(client.query("FETCH 2 FROM held"), [("1",), ("3",)])
        other.query("DROP TABLE read")
        expect(client.query("FETCH ABSOLUTE 10000 FROM held"), [("19999",)])
        client.query("CLOSE held")
        expect(client.query("SELECT count(*) FROM pg_cursors"), [("0",)])
        # A function gives the names of two cursors, and the client reads both.
        client.query(
            "CREATE FUNCTION numbers(size integer) RETURNS SETOF refcursor LANGUAGE plpgsql AS $$ "
            "DECLARE up refcursor; down refcursor; "
            "BEGIN OPEN up FOR SELECT i FROM generate_series(1, size) i; RETURN NEXT up; "
            "OPEN down FOR SELECT size - i FROM generate_series(1, size) i; RETURN NEXT down; END $$"
        )
        client.query("BEGIN")
        up, down = (name for name, in client.query("SELECT numbers($1)", "1000"))
        for _ in range(100):
            for name in up, down:
                expect(len(client.query(f'FETCH 10 FROM "{name}"')), 10)
        expect(client.query(f'FETCH ALL FROM "{up}"'), [])
        client.query("COMMIT")


def expect_soon(server, sql, expected):
    """Somebody else gets this value within some seconds."""
    with server.connect() as client:
        end = time.monotonic() + 10
        while (found := client.query(sql)) != [(expected,)] and time.monotonic() < end:
            time.sleep(0.01)
        expect(found, [(expected,)])


def expect_stop(client, sql, stop, sqlstate="57014"):
    """`stop` ends the statement. There is nothing to stop before the server has read it."""
    with futures.ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(client.query, sql)
        end = time.monotonic() + 10
        while not waiting.done() and time.monotonic() < end:
            stop()
            time.sleep(0.01)
        with expect_error(sqlstate):
            waiting.result(1)


def check_stopping(server):
    """A statement stops when its client or another one asks for that, or when its time is over."""
    endless = "SELECT count(*) FROM generate_series(1, 1000000000000)"
    with server.connect() as client, server.connect() as other:
        expect(client.query("SELECT pg_backend_pid()"), [(str(client.number),)])

        def stop_from_other():
            other.query("SELECT pg_cancel_backend($1)", client.number)

        for stop in (client.stop, stop_from_other):
            expect_stop(client, endless, stop)
            expect_stop(client, "SELECT pg_sleep(1000)", stop)
            expect(client.query("SELECT 1"), [("1",)])
            client.query("BEGIN")
            expect_stop(client, endless, stop)
            expect(client.status, FAILED)
            client.query("ROLLBACK")
        # Whoever does not know the secret can stop nothing.
        forged = struct.pack("!iiii", 16, 80877102, client.number, 12345)
        with futures.ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(client.query, "SELECT pg_sleep(0.3)")
            for _ in range(5):
                with socket.create_connection(("127.0.0.1", server.port), 5) as connection:
                    connection.sendall(forged)
                    expect(connection.recv(1), b"")
            expect(waiting.result(), [("",)])
        client.query("SET statement_timeout = 50")
        for sql in (endless, "SELECT pg_sleep(1000)"):
            with expect_error("57014"):
                client.query(sql)

        # One that waits for another one.
        client.query("SET statement_timeout = 0")
        client.query("SET lock_timeout = 0")
        client.query("CREATE TABLE turn (n INTEGER)")
        other.query("BEGIN")
        other.query("INSERT INTO turn VALUES (1)")
        expect_stop(client, "INSERT INTO turn VALUES (2)", client.stop)
        other.query("COMMIT")
        other.query("SELECT pg_advisory_lock(99)")
        expect_stop(client, "SELECT pg_advisory_lock(99)", client.stop)
        other.query("SELECT pg_advisory_unlock(99)")
        expect(client.query("SELECT n FROM turn"), [("1",)])
        client.query("RESET lock_timeout")
        check_stopping_anywhere(client)


def check_stopping_anywhere(client):
    """A statement that stops while it changes many rows has changed none of them."""
    choose = random.Random(1)
    # Many rows, because it takes some milliseconds until the wish to stop is there.
    size = 7000
    client.query("CREATE TABLE stopped (id INTEGER PRIMARY KEY, n INTEGER, part INTEGER)")
    client.query("CREATE INDEX ON stopped (part, n)")
    client.query(f"INSERT INTO stopped SELECT g, 0, g % 7 FROM generate_series(1, {size}) g")
    statements = [
        ("UPDATE stopped SET n = n + 1", 0, size),
        (f"INSERT INTO stopped SELECT id + {size}, n, part FROM stopped", size, 0),
        (f"DELETE FROM stopped WHERE id > {size}", -size, 0),
    ]

    def timed(sql):
        begin = time.monotonic()
        client.query(sql)
        return time.monotonic() - begin

    # How long each of them takes, as far as is known.
    lengths = [0.05] * len(statements)
    count, total, stops = size, 0, 0
    for number in range(150):
        kind = 0 if number % 2 == 0 else 1 if count == size else 2
        sql, new, change = statements[kind]
        with futures.ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(timed, sql)
            time.sleep(choose.random() * lengths[kind])
            client.stop()
            try:
                lengths[kind] = 0.5 * lengths[kind] + 0.5 * waiting.result()
                count += new
                total += change * (count // size)
                if new:
                    total = int(client.query("SELECT sum(n) FROM stopped")[0][0])
            except SqlError as error:
                expect(error.sqlstate, "57014")
                stops += 1
        found = client.query("SELECT count(*), sum(n) FROM stopped")
        expect(found, [(str(count), str(total))])
    expect(client.query("SELECT count(*) FROM stopped WHERE part = 3"), [(str(count // 7),)])
    if stops < 10:
        raise AssertionError(f"only {stops} statements had to stop")


def expect_end(client, ask, reason):
    """libpq has no SQLSTATE for the last words of a server."""
    with expect_error("?????"):
        ask()
    wanted = f"FATAL:  terminating connection due to {reason}\nserver closed the connection"
    expect(client.message[: len(wanted)], wanted)


def check_ended_sessions(server):
    """A session ends when another one asks for that, or when it leaves a transaction open."""
    with server.connect() as other:
        for sql in (None, "SELECT pg_sleep(1000)"):
            with server.connect() as client:
                client.query("CREATE TABLE IF NOT EXISTS ended (n INTEGER)")
                client.query("BEGIN")
                client.query("INSERT INTO ended VALUES (1)")
                with futures.ThreadPoolExecutor(1) as pool:
                    waiting = pool.submit(client.query, sql) if sql else None
                    end = "SELECT pg_terminate_backend($1, 10000)"
                    expect(other.query(end, client.number), [("t",)])
                    ask = waiting.result if sql else lambda: client.query("SELECT 1")
                    expect_end(client, ask, "administrator command")
                # Nobody has to wait for its transaction.
                other.query("INSERT INTO ended VALUES (2)")
        expect(other.query("SELECT DISTINCT n FROM ended"), [("2",)])
        other.query("SET client_min_messages = error")
        expect(other.query("SELECT pg_terminate_backend(123456789)"), [("f",)])
    with server.connect() as client:
        client.query("SET idle_in_transaction_session_timeout = 100")
        time.sleep(0.2)
        client.query("BEGIN")
        client.query("SELECT pg_sleep(0.2)")
        time.sleep(0.3)
        reason = "idle-in-transaction timeout"
        expect_end(client, lambda: client.query("SELECT 1"), reason)
    for sql in ["", "SELECT pg_sleep(1000)", "SELECT count(*) FROM generate_series(1, 1000000000)"]:
        with server.connect() as client:
            client.query("SET transaction_timeout = 200")
            client.query("SELECT pg_sleep(0.1)")
            client.query("BEGIN")
            client.query("SELECT pg_sleep(0.01)")
            if not sql:
                time.sleep(0.3)
            ask = lambda: client.query(sql or "SELECT 1")
            expect_end(client, ask, "transaction timeout")


def check_statistics(server):
    """What all clients have run, in pg_stat_statements."""
    with server.connect() as admin, server.connect() as client:
        admin.query("CREATE EXTENSION pg_stat_statements")
        admin.query("CREATE TABLE counted (id INTEGER)")
        admin.query("SELECT pg_stat_statements_reset()")
        client.query("INSERT INTO counted VALUES (1), (2), (3)")
        for wanted in (1, 5):
            client.query("SELECT id FROM counted WHERE id = $1", wanted)
        client.prepare("above", "SELECT id FROM counted WHERE id > $1::INTEGER AND id < 9")
        client.execute("above", 1)
        client.execute("above", 0)
        with expect_error("22012"):
            client.query("SELECT id / 0 FROM counted")
        expect(
            admin.query(
                "SELECT calls, rows, query, total_exec_time > 0 FROM pg_stat_statements "
                "WHERE query LIKE '%counted%' AND query NOT LIKE '%calls%' "
                'ORDER BY query COLLATE "C"'
            ),
            [
                ("1", "3", "INSERT INTO counted VALUES ($1), ($2), ($3)", "t"),
                ("2", "1", "SELECT id FROM counted WHERE id = $1", "t"),
                ("2", "5", "SELECT id FROM counted WHERE id > $1::INTEGER AND id < $2", "t"),
            ],
        )
        admin.query("DROP EXTENSION pg_stat_statements")
        admin.query("DROP TABLE counted")


def check_activity(server):
    """What a client does, as another one sees it."""
    with server.connect() as client, server.connect() as other:
        about = f"FROM pg_stat_activity WHERE pid = {client.number}"

        def expect_facts(*facts):
            sql = f"SELECT state, wait_event, query, xact_start IS NULL {about}"
            expect(other.query(sql), [facts])

        def expect_wait(sql, wait):
            with futures.ThreadPoolExecutor(1) as pool:
                waiting = pool.submit(client.query, sql)
                kind = f"SELECT wait_event_type || '/' || wait_event {about} AND query = '{sql}'"
                expect_soon(server, kind, wait)
                client.stop()
                with expect_error("57014"):
                    waiting.result(10)
            expect_facts("idle", "ClientRead", sql, "t")

        expect_facts("idle", "ClientRead", "", "t")
        expect(
            client.query(f"SELECT state, wait_event, usename, client_addr, client_port > 0 {about}"),
            [("active", None, "tester", "127.0.0.1", "t")],
        )
        client.query("BEGIN")
        expect_facts("idle in transaction", "ClientRead", "BEGIN", "f")
        with expect_error("22012"):
            client.query("SELECT 1 / $1", 0)
        expect_facts("idle in transaction (aborted)", "ClientRead", "SELECT 1 / $1", "f")
        client.query("ROLLBACK")
        client.prepare("addition", "SELECT 1 + $1::INTEGER")
        client.query("SELECT 2")
        client.execute("addition", 4)
        expect_facts("idle", "ClientRead", "SELECT 1 + $1::INTEGER", "t")
        client.query("SET application_name = 'import'")
        expect(other.query(f"SELECT application_name {about}"), [("import",)])

        expect_wait("SELECT pg_sleep(1000)", "Timeout/PgSleep")
        other.query("SELECT pg_advisory_lock(98)")
        expect_wait("SELECT pg_advisory_lock(98)", "Lock/advisory")
        client.query("SET lock_timeout = 0")
        other.query("CREATE TABLE busy (n INTEGER)")
        other.query("BEGIN")
        other.query("INSERT INTO busy VALUES (1)")
        expect_wait("INSERT INTO busy VALUES (2)", "Lock/transactionid")
        other.query("COMMIT")

        clients = "SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'client backend'"
        expect_soon(server, clients, "3")


def check_lost_client(server):
    """The transaction of a client that is gone does not stop the others."""
    with server.connect() as a:
        a.query("CREATE TABLE lost (n INTEGER)")
        gone = server.connect()
        gone.query("BEGIN")
        gone.query("INSERT INTO lost VALUES (1)")
        gone.close()
        a.query("INSERT INTO lost VALUES (2)")
        expect(a.query("SELECT n FROM lost"), [("2",)])


def check_pipeline(server):
    """The statements up to a sync are one transaction."""
    with server.connect() as client:
        client.query("CREATE TABLE p (n INTEGER PRIMARY KEY)")
        expect(libpq.PQenterPipelineMode(client.handle), 1)
        for values in [(1, 2), (3, 1)]:
            for value in values:
                sql, parameters = b"INSERT INTO p VALUES ($1)", pointers_to([value])
                sent = libpq.PQsendQueryParams(
                    client.handle, sql, 1, None, parameters, None, None, TEXT
                )
                expect(sent, 1)
            expect(libpq.PQpipelineSync(client.handle), 1)
        statuses = []
        while statuses.count(PIPELINE_SYNC) < 2:
            result = libpq.PQgetResult(client.handle)
            if result:
                statuses.append(libpq.PQresultStatus(result))
                libpq.PQclear(result)
        expect(statuses, [DONE, DONE, PIPELINE_SYNC, DONE, ERROR, PIPELINE_SYNC])
        expect(libpq.PQgetResult(client.handle), None)
        expect(libpq.PQexitPipelineMode(client.handle), 1)
        expect(client.query("SELECT n FROM p ORDER BY n"), [("1",), ("2",)])


def check_copy(server):
    """In both protocols and all formats, the data comes back as it was."""
    with server.connect() as client:
        client.query("CREATE TABLE c (n INTEGER PRIMARY KEY, t TEXT, d DATE, a NUMERIC[])")
        lines = [b"1\ta\\tb\t2024-02-29\t{1.50,NULL}\n", b"2\t\\N\t\\N\t\\N\n"]
        for has_parameters in (False, True):
            for form, text in [
                ("text", b"".join(lines)),
                ("csv", b'1,a\tb,2024-02-29,"{1.50,NULL}"\n2,,,\n'),
                ("binary", None),
            ]:
                client.query("DELETE FROM c")
                parts = [lines[0][:3], lines[0][3:] + lines[1]]
                expect(client.copy_in("COPY c FROM STDIN", parts, has_parameters), 2)
                data = client.copy_out(f"COPY c TO STDOUT (FORMAT {form})", has_parameters)
                expect(text or data, data)
                client.query("DELETE FROM c")
                back = [data[start : start + 7] for start in range(0, len(data), 7)]
                sql = f"COPY c FROM STDIN (FORMAT {form})"
                expect(client.copy_in(sql, back, has_parameters), 2)
                expect(client.copy_out("COPY c TO STDOUT"), b"".join(lines))
            where = "COPY c, line 2, column n: \"x\""
            with expect_error("22P02", context=where):
                client.copy_in("COPY c (n) FROM STDIN", [b"3\nx\n", b"4\n"], has_parameters)
            with expect_error("57014"):
                client.copy_in("COPY c (n) FROM STDIN", [b"3\n"], has_parameters, b"no more")
            with expect_error("42P01"):
                client.copy_in("COPY nowhere FROM STDIN", [], has_parameters)
            expect(client.status, IDLE)
            expect(client.query("SELECT count(*) FROM c"), [("2",)])


def run_psql(server, script, options=("-A", "-t"), messages=""):
    answer = subprocess.run(
        ["psql", "-X", *options, "-v", "ON_ERROR_STOP=1", "-h", "127.0.0.1"]
        + ["-p", str(server.port), "-U", "tester", "test"],
        input=script,
        capture_output=True,
        text=True,
        timeout=60,
    )
    expect((answer.returncode, answer.stderr), (0, messages))
    return answer.stdout


def check_psql(server):
    script = "CREATE TABLE q (n INTEGER);\nINSERT INTO q VALUES (1), (2);\nSELECT sum(n) FROM q;\n"
    expect(run_psql(server, script), "CREATE TABLE\nINSERT 0 2\n3\n")


def check_functions(server):
    """A function that gives rows gives its messages too, and takes parameters."""
    create = """
        CREATE FUNCTION count_to(last INTEGER) RETURNS TABLE (n INTEGER, name TEXT)
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE NOTICE 'up to %', last;
            RETURN QUERY SELECT i, 'number ' || i FROM generate_series(1, last) i;
        END $$;
    """
    run_psql(server, create)
    calls = "SELECT * FROM count_to(2);\nSELECT (count_to(1)).name;\n"
    messages = "NOTICE:  up to 2\nNOTICE:  up to 1\n"
    expect(run_psql(server, calls, messages=messages), "1|number 1\n2|number 2\nnumber 1\n")
    with server.connect() as client:
        client.query("SET client_min_messages = warning")
        rows = client.query("SELECT * FROM count_to($1) WHERE n > $2", 3, 2)
        expect(rows, [("3", "number 3")])
        client.prepare("counted", "SELECT count(*) FROM count_to($1)")
        expect(client.execute("counted", 5), [("5",)])


def check_procedures(server):
    """COMMIT in a procedure ends the transaction of a CALL, but none of the client."""
    create = """
        CREATE TABLE batch (id INTEGER PRIMARY KEY, by_whom TEXT);
        CREATE PROCEDURE fill(first INTEGER, INOUT count INTEGER) LANGUAGE plpgsql AS $$
        BEGIN
            FOR i IN first..first + count - 1 LOOP
                INSERT INTO batch VALUES (i, 'procedure');
                COMMIT;
            END LOOP;
            count := count * 10;
        END $$;
        CREATE PROCEDURE take_turns(last INTEGER) LANGUAGE plpgsql AS $$
        DECLARE found_count INTEGER := 0;
        BEGIN
            WHILE found_count < last LOOP
                COMMIT;
                SELECT count(*) INTO found_count FROM batch WHERE by_whom = 'other';
            END LOOP;
        END $$;
    """
    run_psql(server, create)
    expect(run_psql(server, "CALL fill(1, 2);\nSELECT count(*) FROM batch;\n"), "20\n2\n")
    with server.connect() as client, server.connect() as other:
        expect(client.query("CALL fill($1, $2)", 10, 3), [("30",)])
        client.prepare("filled", "CALL fill($1, $2)")
        expect(client.execute("filled", 20, 1), [("10",)])
        client.query("BEGIN")
        with expect_error("2D000"):
            client.query("CALL fill($1, $2)", 30, 1)
        client.query("ROLLBACK")
        # The first row of a CALL that fails stays.
        with expect_error("23505"):
            client.query("CALL fill($1, $2)", 9, 2)
        expect(other.query("SELECT count(*) FROM batch"), [("7",)])
        # Behind another statement of the message, COMMIT would end that one too.
        with expect_error("2D000"):
            client.query("INSERT INTO batch VALUES (50, 'client'); CALL fill(51, 1)")
        expect(other.query("SELECT count(*) FROM batch"), [("7",)])

        # Others can write between two transactions of a CALL.
        caller = threading.Thread(target=client.query, args=("CALL take_turns(5)",))
        caller.start()
        for number in range(100, 105):
            other.query("INSERT INTO batch VALUES ($1, 'other')", number)
        caller.join(timeout=30)
        expect(caller.is_alive(), False)


def check_describe(server):
    """psql asks the system tables what a table is."""
    run_psql(
        server,
        """
        CREATE TYPE size AS ENUM ('s', 'l');
        CREATE TABLE shop (id SERIAL PRIMARY KEY, name VARCHAR(20) NOT NULL UNIQUE);
        CREATE TABLE item (shop_id INTEGER REFERENCES shop (id), size size, price NUMERIC(8, 2));
        CREATE INDEX item_price ON item (price);
        """,
    )
    shop = run_psql(server, "\\d shop\n", ["-A"]).splitlines()
    expect([line.strip() for line in shop if line], [
        'Table "public.shop"',
        "Column|Type|Collation|Nullable|Default",
        "id|integer||not null|nextval('shop_id_seq'::regclass)",
        "name|character varying(20)||not null|",
        "Indexes:",
        '"shop_pkey" PRIMARY KEY, btree (id)',
        '"shop_name_key" UNIQUE CONSTRAINT, btree (name)',
        "Referenced by:",
        'TABLE "item" CONSTRAINT "item_shop_id_fkey" FOREIGN KEY (shop_id) REFERENCES shop(id)',
    ])
    expect(run_psql(server, "\\dt shop\n").split("|")[:3], ["public", "shop", "table"])
    expect(run_psql(server, "\\d item_price\n").splitlines()[0], "price|numeric(8,2)|yes|price")
    listed = run_psql(server, "\\d\n\\di\n\\dT\n\\df\n\\du\n\\l\n\\dn\n")
    for name in ("shop_id_seq", "item_price", "size", "silica"):
        expect(name in listed, True)


def check_dump(server):
    """psql and the shell read what pg_dump has written, and psql copies files."""
    with open(os.path.join(HERE, "pg_dump.sql"), encoding="utf-8") as file:
        dump = file.read()
    run_psql(server, dump)
    questions = """
        SELECT * FROM authors ORDER BY id;
        SELECT name, count(*) FROM authors_posts GROUP BY name ORDER BY name;
        SELECT id FROM posts WHERE search @@ to_tsquery('english', 'title & 7');
        INSERT INTO posts (person, title) VALUES (1, 'new') RETURNING id;
        SELECT a.id, p.* FROM authors a, posts_of(a.id, 1) p ORDER BY a.id;
        SELECT id, email FROM last_author();
        SELECT * FROM count_authors('a@x', 'b@x', 'c@x');
    """
    answer = [
        "1|a@x|na\tme\\1|sad|1|2026-12-28 12:00:00+00|{a,\"b \\\"c\\\"\"}|{\"i\": 1}",
        "2|b@x||ok|2|2026-12-28 12:00:00+00||",
        "na\tme\\1|2",
        "|1",
        "7",
        "13",
        "INSERT 0 1",
        "1|1|title 1",
        "2|3|title 3",
        "2|b@x",
        "2|2",
    ]
    expect(run_psql(server, questions).splitlines(), answer)
    with tempfile.TemporaryDirectory() as directory:
        shell = subprocess.run(
            [server.silica_exe, "--mode", "plain", os.path.join(directory, "dump.db")],
            input="\\restrict x\n" + dump + "\\unrestrict x\nSELECT count(*) FROM public.posts;\n",
            capture_output=True,
            text=True,
            timeout=60,
        )
        expect((shell.returncode, shell.stderr), (0, ""))
        path = os.path.join(directory, "posts.csv")
        for options in ("csv header", "", "(format binary)"):
            run_psql(
                server,
                f"\\copy posts to '{path}' {options}\n"
                "CREATE TABLE posts_again (LIKE posts INCLUDING ALL);\n"
                f"\\copy posts_again from '{path}' {options}\n",
            )
            different = "SELECT * FROM posts EXCEPT SELECT * FROM posts_again;"
            expect(run_psql(server, different), "")
            expect(run_psql(server, "SELECT count(*) FROM posts_again;"), "13\n")
            run_psql(server, "DROP TABLE posts_again;")


# ── Many clients ───────────────

ACCOUNTS = 100
MONEY = 1000
WRITERS, READERS, STOPPERS = 6, 6, 2


class Traffic:
    def __init__(self, server, seconds):
        self.server = server
        self.end = time.monotonic() + seconds
        self.lock = threading.Lock()
        names = ["transfers", "taken back", "looks", "tried again", "stopped", "stops"]
        self.counts = dict.fromkeys(names, 0)
        self.errors = []
        self.movers = []

    def run(self):
        with self.server.connect() as client:
            client.query("CREATE TABLE account (id INTEGER PRIMARY KEY, money INTEGER)")
            for first in range(0, ACCOUNTS, 50):
                rows = ", ".join(f"({i}, {MONEY})" for i in range(first, first + 50))
                client.query(f"INSERT INTO account VALUES {rows}")
        roles = [self.transfer] * WRITERS + [self.look] * READERS + [self.stop] * STOPPERS
        clients = [self.server.connect() for _ in roles]
        self.movers = clients[: WRITERS + READERS]
        threads = [
            threading.Thread(target=self.work, args=(role, client, number))
            for number, (role, client) in enumerate(zip(roles, clients))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for client in clients:
            client.close()
        with self.server.connect() as client:
            total = client.query("SELECT sum(money), count(*) FROM account")
            expect(total, [(str(ACCOUNTS * MONEY), str(ACCOUNTS))])
        if self.errors:
            raise self.errors[0]
        for name, count in self.counts.items():
            if count == 0 and name != "tried again":
                raise AssertionError(f"no {name} at all")

    def work(self, role, client, number):
        try:
            choose = random.Random(number)
            while time.monotonic() < self.end and not self.errors:
                self.count(role(client, choose))
        except Exception as error:  # Any one fails the whole run.
            self.errors.append(error)

    def count(self, name):
        with self.lock:
            self.counts[name] += 1

    @staticmethod
    def transfer(client, choose):
        source, target = choose.sample(range(ACCOUNTS), 2)
        amount = choose.randint(1, 50)
        level = choose.choice(["READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"])
        client.query(f"BEGIN ISOLATION LEVEL {level}")
        try:
            if level == "READ COMMITTED":
                change = "UPDATE account SET money = money + $1 WHERE id = $2"
                client.query(change, -amount, source)
                client.query(change, amount, target)
            else:
                # The new number comes from the client, so no commit may be between the two.
                read = "SELECT money FROM account WHERE id = $1"
                before = [int(client.query(read, i)[0][0]) for i in (source, target)]
                write = "UPDATE account SET money = $1 WHERE id = $2"
                client.query(write, before[0] - amount, source)
                client.query(write, before[1] + amount, target)
        except SqlError as error:
            client.query("ROLLBACK")
            if error.sqlstate == "40001":
                return "tried again"
            if error.sqlstate == "57014":
                return "stopped"
            raise
        if choose.random() < 0.2:
            client.query("ROLLBACK")
            return "taken back"
        client.query("COMMIT")
        return "transfers"

    @staticmethod
    def look(client, choose):
        try:
            if choose.random() < 0.5:
                rows = client.query("SELECT sum(money) FROM account")
                expect(rows, [(str(ACCOUNTS * MONEY),)])
            else:
                rows = client.query("SELECT money FROM account WHERE id >= $1", 0)
                expect((len(rows), sum(int(row[0]) for row in rows)), (ACCOUNTS, ACCOUNTS * MONEY))
        except SqlError as error:
            expect(error.sqlstate, "57014")
            return "stopped"
        return "looks"

    def stop(self, client, choose):
        """Mostly with an own connection for that, as Ctrl-C in psql does it."""
        time.sleep(choose.random() * 0.01)
        other = choose.choice(self.movers)
        if choose.random() < 0.3:
            client.query("SELECT pg_cancel_backend($1)", other.number)
        else:
            other.stop()
        return "stops"


# ── The server ───────────────


def expect_no_login(server, user, password, message):
    try:
        server.connect(user, password).close()
    except ConnectionError as error:
        expect(str(error).strip().rpartition("FATAL:  ")[2], message)
    else:
        raise AssertionError(f"{user} is logged in, although {message}")


def check_passwords(silica_exe, directory):
    """Another server, first without passwords, and then with them."""
    path = os.path.join(directory, "passwords.db")
    server = Server(silica_exe, path)
    try:
        with server.connect() as client:
            for sql in [
                "CREATE ROLE app LOGIN PASSWORD 'secret'",
                "CREATE ROLE one LOGIN PASSWORD '비밀번호' CONNECTION LIMIT 1",
                "CREATE ROLE closed PASSWORD 'secret'",
                "CREATE ROLE blank LOGIN",
                "ALTER ROLE silica PASSWORD 'own'",
                "GRANT CREATE ON SCHEMA public TO app",
                "CREATE ROLE owner",
                "GRANT owner TO one",
                "ALTER ROLE one SET role = 'owner'",
                "ALTER ROLE one SET timezone = 'Asia/Seoul'",
                "ALTER ROLE silica SET app.name = 'own'",
                "ALTER DATABASE shop SET app.name = 'shop'",
            ]:
                client.query(sql)
    finally:
        server.stop()

    server = Server(silica_exe, path, "--auth", "scram-sha-256")
    try:
        with server.connect("app", "secret") as client:
            # A first statement that fails makes nobody else of the client.
            with expect_error("42P01"):
                client.query("SELECT * FROM missing")
            expect(client.query("SELECT current_user"), [("app",)])
            client.query("ALTER ROLE app PASSWORD 'new'")
            with expect_error("42501"):
                client.query("ALTER ROLE silica PASSWORD 'mine'")
            seen = "SELECT usename FROM pg_stat_activity WHERE pid = pg_backend_pid()"
            expect(client.query(seen), [("app",)])
            client.query("CREATE TABLE own_table (id INTEGER)")
            who = "SELECT current_user, session_user, tableowner FROM pg_tables"
            expect(client.query(who + " WHERE tablename = 'own_table'"), [("app",) * 3])
        wrong = 'password authentication failed for user "{}"'
        for user in ["app", "blank", "nobody", "tester"]:
            expect_no_login(server, user, "secret", wrong.format(user))
        expect_no_login(server, "closed", "x", wrong.format("closed"))
        expect_no_login(server, "closed", "secret", 'role "closed" is not permitted to log in')
        server.connect("app", "new").close()
        server.connect("silica", "own").close()
        with server.connect("one", "비밀번호") as client:
            settings = "current_setting('app.name'), current_setting('timezone')"
            expect(
                client.query(f"SELECT session_user, current_user, {settings}"),
                [("one", "owner", "shop", "Asia/Seoul")],
            )
            expect_no_login(server, "one", "비밀번호", 'too many connections for role "one"')
        deadline = time.monotonic() + 5  # The server notices a little later that the client is gone.
        while True:
            try:
                server.connect("one", "비밀번호").close()
                break
            except ConnectionError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.01)
        check_privileges(server)
    finally:
        server.stop()


def check_settings_file(silica_exe, directory):
    """The server reads silica.conf, also if a line of it is wrong. The shell does not."""
    home = os.path.join(directory, "home")
    os.makedirs(home)
    with open(os.path.join(home, "silica.conf"), "w", encoding="utf-8") as file:
        file.write("lock_timeout = 2s\nnothing\nwork_mem = much\n")
        file.write("statement_timeout = 1min\napplication_name = 'of the file'\n")
    silica_exe = os.path.abspath(silica_exe)
    path = os.path.join(home, "settings.db")
    server = Server(silica_exe, path, folder=home)
    try:
        with server.connect() as client:
            client.query("ALTER ROLE silica SET statement_timeout = '2min'")
        with server.connect() as client:
            names = ["lock_timeout", "work_mem", "statement_timeout", "application_name"]
            shown = "SELECT " + ", ".join(f"current_setting('{name}')" for name in names)
            expect(client.query(shown), [("2s", "4MB", "2min", "of the file")])
            client.query("SET lock_timeout = '3s'")
            client.query("RESET lock_timeout")
            expect(client.query("SHOW lock_timeout"), [("2s",)])
    finally:
        server.stop()
    warnings = [line for line in server.output if "silica.conf" in line]
    expect(any("silica.conf:2: this is not 'name = value'" in line for line in warnings), True)
    expect(any("silica.conf:3: work_mem cannot be 'much'" in line for line in warnings), True)
    shell = subprocess.run(
        [silica_exe, path],
        cwd=home,
        input="SHOW lock_timeout;",
        capture_output=True,
        text=True,
        check=True,
    )
    expect("5s" in shell.stdout, True)


def check_backups(silica_exe, directory):
    check_backup(lambda path: Server(silica_exe, path), directory)


def check_privileges(server):
    """What a role may do that has logged in, in both protocols and with COPY."""
    with server.connect("silica", "own") as owner, server.connect("app", "new") as client:
        owner.query("CREATE TABLE secrets (id INTEGER PRIMARY KEY, name TEXT, amount INTEGER)")
        owner.query("INSERT INTO secrets VALUES (1, 'a', 10), (2, 'b', 20)")
        body = "'SELECT sum(amount) FROM secrets'"
        owner.query(f"CREATE FUNCTION total() RETURNS bigint LANGUAGE sql AS {body}")
        owner.query("CREATE VIEW names AS SELECT id, name FROM secrets")
        denied = [
            "SELECT * FROM secrets",
            "SELECT count(*) FROM secrets",
            "UPDATE secrets SET amount = 0",
            "DELETE FROM secrets",
            "DROP TABLE secrets",
            "ALTER TABLE secrets ADD COLUMN x INTEGER",
            "GRANT ALL ON secrets TO app",
            "SELECT total()",
            "SELECT * FROM names",
            "SET ROLE silica",
            "SET SESSION AUTHORIZATION silica",
            "COPY secrets TO '/tmp/secrets'",
            "CREATE ROLE another SUPERUSER",
        ]
        for sql in denied:
            with expect_error("42501"):
                client.query(sql)
        for sql in denied[:4]:
            with expect_error("42501"):
                client.prepare("", sql)
                client.execute("")
        with expect_error("42501"):
            client.copy_out("COPY secrets TO STDOUT")
        with expect_error("42501"):
            client.copy_in("COPY secrets FROM STDIN", [b"3\tc\t30\n"])
        with expect_error("42501"):
            client.query("SELECT pg_terminate_backend($1)", owner.number)
        with expect_error("42501"):
            client.query("SELECT pg_cancel_backend($1)", owner.number)
        seen = "SELECT query, state, client_port FROM pg_stat_activity WHERE pid = $1"
        hidden = [("<insufficient privilege>", None, None)]
        expect(client.query(seen, owner.number), hidden)
        expect(owner.query(seen, client.number)[0][1], "idle")

        # What was prepared before looks again when it runs.
        owner.query("GRANT SELECT (id, name), INSERT ON secrets TO app")
        client.prepare("some", "SELECT name FROM secrets WHERE id = $1")
        expect(client.execute("some", 2), [("b",)])
        client.copy_in("COPY secrets FROM STDIN", [b"3\tc\t30\n"])
        expect(client.copy_out("COPY secrets (name) TO STDOUT"), b"a\nb\nc\n")
        with expect_error("42501"):
            client.copy_out("COPY secrets TO STDOUT")
        owner.query("GRANT SELECT ON names TO app")
        expect(client.query("SELECT count(*) FROM names"), [("3",)])
        with expect_error("42501"):
            client.query("SELECT total()")
        owner.query("REVOKE SELECT (id, name) ON secrets FROM app")
        with expect_error("42501"):
            client.execute("some", 2)

        # Another role, until the transaction ends.
        owner.query("SET ROLE app")
        with expect_error("42501"):
            owner.query("SELECT * FROM secrets")
        owner.query("RESET ROLE")
        expect(owner.query("SELECT count(*) FROM secrets"), [("3",)])

        owner.query("REVOKE CONNECT ON DATABASE test FROM PUBLIC")
        expect_no_login(server, "app", "new", 'permission denied for database "silica"')
        owner.query("GRANT CONNECT ON DATABASE test TO app")
        server.connect("app", "new").close()

        # The roles that every database has.
        owner.query("CREATE ROLE other LOGIN PASSWORD 'third'")
        owner.query("GRANT CONNECT ON DATABASE test TO other")
        stop = "SELECT pg_cancel_backend($1)"
        with server.connect("other", "third") as other:
            with expect_error("42501"):
                client.query(stop, other.number)
            expect(client.query(seen, other.number), hidden)
            owner.query("GRANT pg_monitor, pg_signal_backend, pg_read_all_data TO app")
            expect(client.query(stop, other.number), [("t",)])
            expect(client.query(seen, other.number)[0][1], "idle")
            expect(client.query("SELECT count(*) FROM secrets"), [("3",)])
            with expect_error("42501"):
                client.query("DELETE FROM secrets")
            # Nobody but a superuser stops one.
            with expect_error("42501"):
                client.query(stop, owner.number)
        path = server.path + ".secrets"
        with expect_error("42501"):
            client.query(f"COPY secrets (id) TO '{path}'")
        owner.query("GRANT pg_write_server_files, pg_read_server_files, pg_write_all_data TO app")
        client.query(f"COPY secrets (id) TO '{path}' WITH (FORMAT text)")
        client.query("DELETE FROM secrets")
        client.query(f"COPY secrets (id) FROM '{path}' WITH (FORMAT text)")
        expect(client.query("SELECT count(*) FROM secrets"), [("3",)])


def check_end(silica_exe, directory):
    """What SIGTERM and SIGINT do: the clients hear of it, and the database is closed."""
    path = os.path.join(directory, "end.db")
    for number, sent in enumerate([signal.SIGTERM, signal.SIGINT]):
        server = Server(silica_exe, path)
        reason = "administrator command"
        deaf = contextlib.nullcontext() if number else deaf_client(server)
        with server.connect() as client, server.connect() as busy, deaf:
            client.query("CREATE TABLE IF NOT EXISTS kept (n INTEGER)")
            client.query("INSERT INTO kept VALUES ($1)", number)
            client.query("BEGIN")
            client.query("INSERT INTO kept VALUES (10)")
            with futures.ThreadPoolExecutor(1) as pool:
                waiting = pool.submit(busy.query, "SELECT pg_sleep(1000)")
                sleeping = "SELECT count(*) FROM pg_stat_activity WHERE wait_event = 'PgSleep'"
                expect_soon(server, sleeping, "1")
                server.process.send_signal(sent)
                expect_end(busy, waiting.result, reason)
            expect_end(client, lambda: client.query("SELECT 1"), reason)
            expect(server.process.wait(30), 0)
        expect(os.path.exists(path + "-wal"), False)
    server = Server(silica_exe, path)
    try:
        with server.connect() as client:
            expect(client.query("SELECT n FROM kept ORDER BY n"), [("0",), ("1",)])
    finally:
        server.stop()


@contextlib.contextmanager
def deaf_client(server):
    """One that asks for more than fits into the buffers of the network, and does not read it."""
    with socket.create_connection(("127.0.0.1", server.port)) as connection:
        startup = struct.pack("!I", 3 << 16) + b"user\0tester\0\0"
        connection.sendall(struct.pack("!I", len(startup) + 4) + startup)
        sql = b"SELECT repeat('x', 30000) FROM generate_series(1, 1000)\0"
        connection.sendall(b"Q" + struct.pack("!I", len(sql) + 4) + sql)
        writes = "SELECT state FROM pg_stat_activity WHERE query LIKE 'SELECT repeat%'"
        expect_soon(server, writes, "idle")
        yield


class Server:
    def __init__(self, silica_exe, path, *options, folder=None):
        self.silica_exe = silica_exe
        self.path = path
        self.process = subprocess.Popen(
            [silica_exe, "server", "--port", "0", *options, path],
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.output = []
        self.port = None
        while self.port is None:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("the server did not start:\n" + "".join(self.output))
            self.output.append(line)
            found = re.search(r"server listening on 127\.0\.0\.1:(\d+)", line)
            self.port = int(found.group(1)) if found else None
        self.reader = threading.Thread(target=self.read_output, daemon=True)
        self.reader.start()

    def read_output(self):
        for line in self.process.stdout:
            self.output.append(line)

    def connect(self, *login):
        return Client(self.port, *login)

    def stop(self):
        self.process.send_signal(signal.SIGTERM)
        self.process.wait(30)


CHECKS = [
    check_values,
    check_time_zones,
    check_schemas,
    check_temporary_tables,
    check_constraint_names,
    check_deferred_constraints,
    check_sequences,
    check_transactions,
    check_waiting,
    check_advisory_locks,
    check_notifications,
    check_notification_order,
    check_cursors,
    check_stopping,
    check_ended_sessions,
    check_activity,
    check_statistics,
    check_lost_client,
    check_pipeline,
    check_copy,
    check_psql,
    check_functions,
    check_procedures,
    check_describe,
    check_dump,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("silica_exe")
    parser.add_argument("--seconds", type=float, default=10)
    arguments = parser.parse_args()
    # A shell that starts this in the background has it ignored, and a server would inherit that.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        for check in [check_passwords, check_settings_file, check_backups, check_end]:
            try:
                check(arguments.silica_exe, directory)
            except (AssertionError, SqlError, OSError) as error:
                failures += 1
                print(f"{check.__name__}: {error}")
        server = Server(arguments.silica_exe, os.path.join(directory, "test.db"))
        try:
            for check in CHECKS:
                try:
                    check(server)
                except (AssertionError, SqlError, OSError) as error:
                    failures += 1
                    print(f"{check.__name__}: {error}")
            traffic = Traffic(server, arguments.seconds)
            try:
                traffic.run()
            except (AssertionError, SqlError, OSError) as error:
                failures += 1
                print(f"many clients: {error}")
            print(", ".join(f"{count} {name}" for name, count in traffic.counts.items()))
        finally:
            server.stop()
        if failures:
            print("".join(server.output[-20:]))
    print(f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
