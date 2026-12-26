"""Run random sessions against Silica and SQLite and compare every answer.

Usage: compare_sqlite.py SESSION_EXE [--seeds FIRST-LAST] [--sessions N] [--statements N]

Each session runs in a new process of SESSION_EXE (see session.zig). After it, the database is
closed or the process is killed, and the next session opens the file again.
A seed gives the same statements every time, so a failure can be repeated with `--seeds N-N`.
"""

import argparse
import concurrent.futures
import os
import random
import sqlite3
import subprocess
import sys
import tempfile

# Options of a session. The small page cache makes Silica write pages in the middle of a
# transaction, and the small pages make its trees deep. With a small log, commits copy it to the
# file.
CONFIGURATIONS = [
    [],
    ["nowal"],
    ["kill"],
    ["cache=30", "page=512"],
    ["nowal", "kill", "cache=30", "page=512", "log=20"],
    ["kill", "cache=30", "page=512"],
]
TABLES = [
    "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, k INTEGER, v TEXT)",
    "CREATE TABLE t (id INTEGER, u INTEGER, k INTEGER, v TEXT)",
]
ALL_ROWS = "SELECT id, u, k, v FROM t"


class Generator:
    """Random statements for one table. Some of them break its UNIQUE constraints."""

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.last_id = 0
        self.last_u = 0
        self.index_is_missing = True

    def session(self, is_first, count):
        statements = [self.random.choice(TABLES)] if is_first else [ALL_ROWS]
        # In half of the cases, the index comes when the table has rows already.
        if self.index_is_missing and self.random.random() < 0.5:
            statements.append("CREATE INDEX by_k ON t (k)")
            self.index_is_missing = False

        in_transaction = False
        has_savepoint = False
        for _ in range(count):
            choice = self.random.random()
            if choice < 0.08:
                if in_transaction:
                    statements.append(self.random.choice(["COMMIT", "ROLLBACK", "ROLLBACK"]))
                else:
                    statements.append("BEGIN")
                in_transaction = not in_transaction
                has_savepoint = False
            elif choice < 0.12 and in_transaction:
                if has_savepoint and self.random.random() < 0.5:
                    statements.append("ROLLBACK TO SAVEPOINT s")
                else:
                    statements.append("SAVEPOINT s")
                    has_savepoint = True
            elif choice < 0.14 and not in_transaction:
                statements.append("VACUUM")
            elif choice < 0.55:
                statements.append(self.insert())
            elif choice < 0.70:
                statements.append("DELETE FROM t WHERE " + self.condition())
            elif choice < 0.90:
                statements.append(self.update())
            else:
                statements.append(ALL_ROWS + " WHERE " + self.condition())
        # A transaction that is still open here ends with the session.
        if in_transaction and self.random.random() < 0.5:
            statements.append("COMMIT")
        return statements

    def insert(self):
        count = self.random.choice([1, 1, 1, 3, 20, 60])
        rows = ", ".join(
            f"({self.new_id()}, {self.new_u()}, {self.random.randint(0, 12)}, {self.text()})"
            for _ in range(count)
        )
        return "INSERT INTO t VALUES " + rows

    def update(self):
        assignment = self.random.choice(
            [
                lambda: f"v = {self.text()}",
                lambda: f"k = {self.random.randint(0, 12)}",
                lambda: f"u = {self.new_u()}",
                lambda: "u = NULL",
                lambda: f"id = {self.new_id()}",
            ]
        )()
        return f"UPDATE t SET {assignment} WHERE {self.condition()}"

    def condition(self):
        choice = self.random.random()
        if choice < 0.4:
            return f"id = {self.random.randint(1, self.last_id + 1)}"
        if choice < 0.5:
            return f"u = {self.random.randint(1, self.last_u + 1)}"
        if choice < 0.65:
            return f"k = {self.random.randint(0, 12)}"
        first = self.random.randint(1, self.last_id + 1)
        return f"id >= {first} AND id <= {first + self.random.choice([2, 10, 60, 400])}"

    def new_id(self):
        if self.last_id > 0 and self.random.random() < 0.05:
            return self.random.randint(1, self.last_id)
        self.last_id += 1
        return self.last_id

    def new_u(self):
        if self.last_u > 0 and self.random.random() < 0.05:
            return self.random.randint(1, self.last_u)
        self.last_u += 1
        return self.last_u

    def text(self):
        # A few texts are longer than a page.
        is_long = self.random.random() < 0.04
        length = self.random.choice([600, 5000, 9000]) if is_long else self.random.randint(1, 60)
        return "'" + self.random.choice("abcdef") * length + "'"


def answer_of_sqlite(connection, sql):
    if sql == "VACUUM":
        return "ok 0"
    try:
        cursor = connection.execute(sql)
        if sql.startswith("SELECT"):
            return sorted(
                "|".join("NULL" if value is None else str(value) for value in row)
                for row in cursor
            )
        return f"ok {max(cursor.rowcount, 0)}"
    except sqlite3.IntegrityError:
        return "err UniqueConstraintViolation"


def answer_of_silica(line, sql):
    if not sql.startswith("SELECT") or not line.startswith("rows "):
        return line
    rows = line[len("rows ") :]
    return sorted(rows.split(";")) if rows else []


def describe(answer):
    if isinstance(answer, str):
        return answer[:2000]
    rows = [row if len(row) < 60 else f"{row[:60]}... ({len(row)})" for row in answer]
    return f"{len(rows)} rows: " + "; ".join(rows[:20])


def run_seed(session_exe, seed, session_count, statement_count):
    """Return a description of the first difference, or None."""
    generator = Generator(seed)
    options = CONFIGURATIONS[seed % len(CONFIGURATIONS)]
    with tempfile.TemporaryDirectory() as directory:
        database = os.path.join(directory, "test.db")
        script = os.path.join(directory, "script.sql")
        sqlite = sqlite3.connect(":memory:", isolation_level=None)
        for session in range(session_count):
            statements = generator.session(session == 0, statement_count)
            with open(script, "w", encoding="utf-8") as file:
                file.write("\n".join(statements) + "\n")
            where = f"seed {seed} {options}, session {session}"
            try:
                result = subprocess.run(
                    [session_exe, database, script, *options],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except subprocess.TimeoutExpired:
                return f"{where}: no answer"
            if result.returncode != 0:
                return f"{where}: exit code {result.returncode}\n{result.stderr[-3000:]}"

            for number, (sql, line) in enumerate(zip(statements, result.stdout.split("\n"))):
                expected = answer_of_sqlite(sqlite, sql)
                found = answer_of_silica(line, sql)
                if found != expected:
                    return (
                        f"{where}, statement {number}: {sql[:300]}\n"
                        f"  SQLite: {describe(expected)}\n"
                        f"  Silica: {describe(found)}"
                    )
            if sqlite.in_transaction:
                sqlite.execute("ROLLBACK")
        sqlite.close()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("session_exe")
    parser.add_argument("--seeds", default="1-100")
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--statements", type=int, default=40)
    args = parser.parse_args()
    first, last = (int(number) for number in args.seeds.split("-"))
    session_exe = os.path.abspath(args.session_exe)

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as executor:
        differences = [
            difference
            for difference in executor.map(
                lambda seed: run_seed(session_exe, seed, args.sessions, args.statements),
                range(first, last + 1),
            )
            if difference is not None
        ]
    for difference in differences[:5]:
        print(difference, file=sys.stderr)
    print(f"{last - first + 1 - len(differences)} of {last - first + 1} seeds are the same")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
