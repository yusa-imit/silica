"""Run random SQL in Silica and in PostgreSQL, and compare every answer.

Usage: compare.py SESSION [--seeds FIRST-LAST] [--statements N] [--show N] [--shrink]
                          [--kinds KIND,...] [--psql OPTIONS]

SESSION is the program of tests/reopen/session.zig. Each seed has two tables of its own and some
statements for them, which are the same on every machine. Without `--psql`, a PostgreSQL starts in
a new directory, and ends with this program. With it, the databases t1 to t4 lose what they have.

Each answer is one of these:
  same         both have the same rows
  both refuse  both have an error
  refused      Silica has an error, and PostgreSQL rows
  taken        Silica has rows, and PostgreSQL an error
  wrong        both have rows, and not the same
  ended        the process of Silica ended

Only `wrong` and `ended` fail. PostgreSQL knows all types before a statement runs, so that it
refuses some statements that Silica takes as long as no row has a value of the wrong type.
"""

import argparse
import collections
import concurrent.futures
import contextlib
import decimal
import glob
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import generator

DATABASES = ["t1", "t2", "t3", "t4"]
KINDS = ["wrong", "ended", "refused", "taken"]
MARK = "@@@"
ERROR = re.compile(r"ERROR:  (?:([0-9A-Z]{5}): )?(.*)")
INTERVAL = re.compile(
    r"(?:(-?\d+) years? ?)?(?:(-?\d+) mons? ?)?(?:(-?\d+) days? ?)?"
    r"(?:([-+])?(\d+):(\d\d):(\d\d(?:\.\d+)?))?"
)
NUMBER = re.compile(r"-?\d+(\.\d+)?(e[+-]\d+)?")


# ── The two databases ──


def ask_silica(session, statements):
    """An answer for each statement: a pair of `rows` or `error`, and the text."""
    with tempfile.TemporaryDirectory() as directory:
        script = os.path.join(directory, "session.sql")
        with open(script, "w", encoding="utf-8") as file:
            file.writelines(statement + "\n" for statement in statements)
        command = [session, os.path.join(directory, "session.db"), script]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    answers = []
    for line in result.stdout.removesuffix("\n").split("\n")[: len(statements)]:
        if error := re.search(r"err ([A-Z][A-Za-z]+)$", line):
            answers.append(("error", error[1]))
        else:
            answers.append(("rows", line[5:] if line.startswith("rows") else ""))
    if len(answers) < len(statements):
        answers.append(("ended", result.stderr[-3000:]))
    return answers + [("none", "")] * (len(statements) - len(answers))


def ask_postgres(psql, statements):
    """As `ask_silica`, in an empty schema."""
    lines = [
        "\\set VERBOSITY verbose",
        "SET client_min_messages = error;",
        "SET timezone = 'UTC';",
        "SET statement_timeout = '10s';",
        "DROP SCHEMA public CASCADE;",
        "CREATE SCHEMA public;",
    ]
    for statement in statements:
        lines += [f"\\echo {MARK}", statement + ";"]
    result = subprocess.run(
        [*psql, "-XqAt", "-F", "|", "-P", "null=NULL"],
        input="\n".join(lines),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
    )
    answers = []
    for part in result.stdout.split(MARK + "\n")[1:]:
        if error := ERROR.search(part):
            answers.append(("error", f"{error[1]} {error[2]}"))
        else:
            answers.append(("rows", part.removesuffix("\n").replace("\n", ";")))
    if len(answers) != len(statements):
        raise RuntimeError(f"PostgreSQL stopped: {result.stdout[-1000:]}")
    return answers


def program(name):
    """A program of PostgreSQL. Debian keeps those for the server out of the PATH."""
    found = shutil.which(name)
    if found is None:
        found = max(glob.glob(f"/usr/lib/postgresql/*/bin/{name}"), default=None)
    if found is None:
        sys.exit(f"{name} is not here. Install PostgreSQL, or name a server with --psql.")
    return found


@contextlib.contextmanager
def new_postgres():
    """The command that reaches a PostgreSQL with nothing in it."""
    with tempfile.TemporaryDirectory() as directory:
        data = os.path.join(directory, "data")
        # As in Silica, texts have the order of their bytes, and all letters have their other case.
        create = ["--auth=trust", "--username=silica", "--encoding=UTF8", "--no-sync"]
        create += ["--locale=C", "--lc-ctype=C.UTF-8"]
        run = lambda *command: subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        run(program("initdb"), "-D", data, *create)
        options = f"-k {directory} -c listen_addresses='' -c fsync=off"
        control = [program("pg_ctl"), "-D", data, "-w", "-l", os.path.join(directory, "log")]
        run(*control, "-o", options, "start")
        try:
            yield [program("psql"), "-h", directory, "-U", "silica"]
        finally:
            run(*control, "-m", "immediate", "stop")


# ── Answers ──


def field(text):
    """A number without the zeros at its end: which 1.0 or 1.00 stands for a group is free."""
    if not NUMBER.fullmatch(text):
        # In an array or in JSON.
        return re.sub(r"\.0+(?!\d)|(\.\d*[1-9])0+(?!\d)", lambda found: found[1] or "", text)
    number = decimal.Decimal(text)
    if number == 0:
        return "0"
    number = number.normalize()
    return format(number, "f") if abs(number.adjusted()) < 40 else str(number)


def without_padding(value):
    """A CHAR(4) of PostgreSQL has spaces at its end. Silica only gives them to a client."""
    return value.rstrip(" ") if len(value) == 4 else value


def is_close(a, b):
    """Whether two rows are the same but for the last digits of a REAL, and the end of a CHAR."""
    if a == b:
        return True
    fields_a, fields_b = a.split("|"), b.split("|")
    if len(fields_a) != len(fields_b):
        return False
    for x, y in zip(fields_a, fields_b):
        if field(x) == field(y) or x == without_padding(y):
            continue
        if not (NUMBER.fullmatch(x) and NUMBER.fullmatch(y)):
            return False
        if not re.search("[.e]", x + y):  # Two whole numbers.
            return False
        if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def seconds(text):
    """The length of an INTERVAL. '1 mon' and '30 days' are equal, so ORDER BY can give any first."""
    match = INTERVAL.fullmatch(text)
    if not match or not text:
        return text
    years, months, days, sign, hours, minutes, rest = match.groups(default="0")
    whole_days = (int(years) * 12 + int(months)) * 30 + int(days)
    time = int(hours) * 3600 + int(minutes) * 60 + float(rest)
    return str(whole_days * 86400 + (-time if sign == "-" else time))


def is_same(a, b, is_ordered):
    rows_a, rows_b = a.split(";"), b.split(";")
    if len(rows_a) != len(rows_b):
        return False
    if all(map(is_close, rows_a, rows_b)):
        return True
    if is_ordered:
        lengths = lambda row: "|".join(map(seconds, row.split("|")))
        if not all(map(is_close, map(lengths, rows_a), map(lengths, rows_b))):
            return False
    key = lambda row: "|".join(map(field, row.split("|")))
    rows_a.sort(key=key)
    rows_b.sort(key=key)
    return all(map(is_close, rows_a, rows_b))


def judge(statement, silica, postgres):
    if silica[0] in ("ended", "none"):
        return silica[0]
    if silica[0] == "error":
        return "both refuse" if postgres[0] == "error" else "refused"
    if postgres[0] == "error":
        return "taken"
    if statement.type == "run":
        return "same"
    return "same" if is_same(silica[1], postgres[1], statement.type == "ordered") else "wrong"


Finding = collections.namedtuple("Finding", "seed index kind statement silica postgres")


class Comparison:
    def __init__(self, session, psql):
        self.session = session
        self.psql = psql

    def run(self, statements):
        ours = ask_silica(self.session, [statement.sql(0) for statement in statements])
        theirs = ask_postgres(self.psql, [statement.sql(1) for statement in statements])
        judged = map(judge, statements, ours, theirs)
        return list(zip(judged, ours, theirs))

    def run_seed(self, seed, count):
        """How many answers of each kind there are, and those that differ."""
        statements = generator.Generator(seed).session(count)
        counts = collections.Counter()
        findings = []
        in_transaction = False
        for index, answer in enumerate(self.run(statements)):
            kind, ours, theirs = answer
            if kind == "none":
                break
            statement = statements[index]
            if statement.text in ("BEGIN", "COMMIT", "ROLLBACK"):
                in_transaction = statement.text == "BEGIN"
            if in_transaction and kind == "both refuse":
                break  # PostgreSQL ends the transaction here, and Silica only the statement.
            counts[kind] += 1
            if kind in KINDS:
                findings.append(Finding(seed, index, kind, statement, ours, theirs))
                if statement.type in ("run", "returning"):
                    break  # From here on, the tables do not have the same rows.
        return counts, findings, statements

    def shrink(self, finding, statements):
        """The same difference with a statement that is as short as possible."""
        if finding.kind == "ended":
            return finding
        changes = [s for s in statements[: finding.index] if s.type in ("run", "returning")]
        while True:
            length = len(finding.statement.sql(0))
            shorter = {node.sql(0): node for node in generator.smaller(finding.statement)}
            nodes = [shorter[text] for text in sorted(shorter, key=len) if len(text) < length]
            answers = self.run(changes + nodes[:400])[len(changes) :]
            for node, (kind, ours, theirs) in zip(nodes, answers):
                is_same_error = kind != "refused" or ours == finding.silica
                if kind == finding.kind and is_same_error:
                    finding = finding._replace(statement=node, silica=ours, postgres=theirs)
                    break
            else:
                return finding


# ── The program ──


def compare(arguments, psql):
    """Compares all seeds, in as many processes at once as there are databases."""
    first, last = map(int, arguments.seeds.split("-"))
    counts = collections.Counter()
    findings = []

    def work(place):
        comparison = Comparison(arguments.session, [*psql, "-d", DATABASES[place]])
        results = []
        for seed in range(first + place, last + 1, len(DATABASES)):
            counted, found, statements = comparison.run_seed(seed, arguments.statements)
            found = [finding for finding in found if finding.kind in arguments.kinds]
            if arguments.shrink:
                found = [comparison.shrink(finding, statements) for finding in found]
            results.append((counted, found))
        return results

    with concurrent.futures.ThreadPoolExecutor(len(DATABASES)) as pool:
        for results in pool.map(work, range(len(DATABASES))):
            for counted, found in results:
                counts += counted
                findings += found
    return counts, findings


def report(counts, findings, show, version):
    for kind in KINDS:
        chosen = [finding for finding in findings if finding.kind == kind]
        for finding in chosen[:show]:
            print(f"{kind}: seed {finding.seed}, statement {finding.index}")
            print(f"  {finding.statement.sql(0)}")
            print(f"  Silica:     {finding.silica[1][:400]}")
            print(f"  PostgreSQL: {finding.postgres[1][:400]}")
        sides = {"refused": "silica", "taken": "postgres"}
        if kind in sides:
            texts = (getattr(finding, sides[kind])[1] for finding in chosen)
            errors = collections.Counter(re.sub(r'"[^"]*"|[\d-]+$', "", text) for text in texts)
            for text, number in errors.most_common(20):
                print(f"{kind} {number} times: {text}")
    total = sum(counts.values())
    summary = ", ".join(f"{number} {kind}" for kind, number in counts.most_common())
    print(f"{total} statements in Silica and PostgreSQL {version}: {summary}")
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"Random statements in Silica and PostgreSQL {version}: {total}\n\n")
            file.write("| Answers | Number |\n| -- | -- |\n")
            file.writelines(f"| {kind} | {number} |\n" for kind, number in counts.most_common())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--seeds", default="1-200")
    parser.add_argument("--statements", type=int, default=100)
    parser.add_argument("--show", type=int, default=5)
    parser.add_argument("--shrink", action="store_true")
    parser.add_argument("--kinds", type=lambda text: text.split(","), default=KINDS)
    parser.add_argument("--psql", help="options of psql for a server that runs")
    arguments = parser.parse_args()

    if arguments.psql is not None:
        server = contextlib.nullcontext([program("psql"), *shlex.split(arguments.psql)])
    else:
        server = new_postgres()
    with server as psql:
        for name in DATABASES if arguments.psql is None else []:
            subprocess.run([*psql, "-d", "postgres", "-Xqc", f"CREATE DATABASE {name}"], check=True)
        counts, findings = compare(arguments, psql)
        command = [*psql, "-d", DATABASES[0], "-XAtc", "SHOW server_version"]
        version = subprocess.run(command, capture_output=True, encoding="utf-8").stdout.strip()
    report(counts, findings, arguments.show, version)
    return 1 if counts["wrong"] + counts["ended"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
