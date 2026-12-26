"""Kill sessions at random moments and compare what is left with SQLite.

Usage: kill_at_random.py SESSION_EXE [--kills N] [--seed N]

A session runs the random statements of compare_sqlite.py with the default durability of Silica,
until it gets SIGKILL. Then another process opens the file. Every statement that was answered has to
be there, the one that was running as a whole or not at all, and an open transaction not.

The statements depend on the seed. The moment does not, so a failure may not repeat: the files that
the killed process has left are kept and named in the message.
"""

import argparse
import concurrent.futures
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from compare_sqlite import ALL_ROWS, Generator, answer_of_silica, answer_of_sqlite, describe

KILLS_PER_DATABASE = 10
CONFIGURATIONS = [
    [],
    ["cache=30", "page=512", "log=20"],
    ["nowal", "cache=30", "page=512"],
]


class Difference(Exception):
    pass


class Database:
    def __init__(self, session_exe, directory, seed):
        self.session_exe = session_exe
        self.path = os.path.join(directory, "test.db")
        self.script = os.path.join(directory, "script.sql")
        self.generator = Generator(seed)
        self.random = random.Random(seed)
        self.options = CONFIGURATIONS[seed % len(CONFIGURATIONS)]
        self.sqlite = sqlite3.connect(":memory:", isolation_level=None)

    def rows(self):
        try:
            return answer_of_sqlite(self.sqlite, ALL_ROWS)
        except sqlite3.OperationalError:
            return "err AnalysisError"

    def start(self, statements, options):
        with open(self.script, "w", encoding="utf-8") as file:
            file.write("\n".join(statements) + "\n")
        return subprocess.Popen(
            [self.session_exe, self.path, self.script, *options],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def expect_same(self, statements, answers):
        for sql, line in zip(statements, answers):
            expected = answer_of_sqlite(self.sqlite, sql)
            found = answer_of_silica(line, sql)
            if found != expected:
                raise Difference(
                    f"{sql[:300]}\n  SQLite: {describe(expected)}\n  Silica: {describe(found)}"
                )

    def run_and_kill(self):
        """Run a session, kill it, and return the statement that was running, if any."""
        statements = self.generator.session(isinstance(self.rows(), str), 40)
        process = self.start(statements, self.options)
        answers = []
        for _ in range(self.random.randint(0, len(statements))):
            answers.append(process.stdout.readline())
        time.sleep(random.uniform(0, 0.004))
        process.kill()
        # `communicate` would miss the lines that `readline` has read ahead.
        answers += process.stdout.read().splitlines(keepends=True)
        errors = process.stderr.read()
        process.wait()
        if process.returncode not in (0, -9):
            raise Difference(f"exit code {process.returncode}\n{errors[-3000:]}")

        answers = [line[:-1] for line in answers if line.endswith("\n")]
        self.expect_same(statements, answers)
        return statements[len(answers)] if len(answers) < len(statements) else None

    def check(self, running):
        """Read everything in a new process, and find out whether `running` has taken effect."""
        # Through the indexes too.
        statements = [ALL_ROWS] + [f"{ALL_ROWS} WHERE k = {k}" for k in range(4)]
        statements += [f"{ALL_ROWS} WHERE id = {id}" for id in range(1, 40, 5)]
        options = self.random.choice([[], ["kill"], ["nowal"]])
        output, errors = self.start(statements, self.options + options).communicate(timeout=120)
        answers = output.splitlines()
        if len(answers) != len(statements):
            raise Difference(f"the file cannot be opened:\n{errors[-3000:]}")

        found = answer_of_silica(answers[0], ALL_ROWS)
        if self.sqlite.in_transaction:
            is_committed = running == "COMMIT" and found == self.rows()
            self.sqlite.execute("COMMIT" if is_committed else "ROLLBACK")
        elif found != self.rows() and running is not None:
            answer_of_sqlite(self.sqlite, running)
        if found != self.rows():
            raise Difference(
                f"after a kill, while running: {running and running[:300]}\n"
                f"  SQLite: {describe(self.rows())}\n  Silica: {describe(found)}"
            )
        if isinstance(found, list):
            self.expect_same(statements, answers)


def run_seed(session_exe, seed):
    """Return a description of the first difference, or None."""
    directory = tempfile.mkdtemp(prefix="silica-kill-")
    copy = os.path.join(directory, "killed")
    try:
        database = Database(session_exe, directory, seed)
        for number in range(KILLS_PER_DATABASE):
            running = database.run_and_kill()
            shutil.rmtree(copy, ignore_errors=True)
            os.mkdir(copy)
            if os.path.exists(os.path.join(directory, "test.db")):
                shutil.copy(os.path.join(directory, "test.db"), copy)
            log = os.path.join(directory, "test.db-wal")
            if os.path.exists(log):
                shutil.copytree(log, os.path.join(copy, "test.db-wal"))
            database.check(running)
    except Difference as difference:
        return f"seed {seed} {database.options}, kill {number}, files in {copy}: {difference}"
    shutil.rmtree(directory)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("session_exe")
    parser.add_argument("--kills", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    session_exe = os.path.abspath(args.session_exe)
    count = -(-args.kills // KILLS_PER_DATABASE)

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as executor:
        seeds = range(args.seed, args.seed + count)
        results = executor.map(lambda seed: run_seed(session_exe, seed), seeds)
        differences = [difference for difference in results if difference is not None]
    for difference in differences[:5]:
        print(difference, file=sys.stderr)
    print(
        f"{count * KILLS_PER_DATABASE} kills in {count} databases, "
        f"{len(differences)} databases with a difference"
    )
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
