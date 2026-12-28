"""Run files of sqllogictest in Silica, and count the answers that are right.

Usage: sqllogictest.py SESSION [FILE...] [--show N]

SESSION is the program of tests/reopen/session.zig. sqllogictest is a collection of statements
from SQLite, with answers on which several databases agree: https://sqlite.org/sqllogictest.
Without files, those in `FILES` come from a copy of the collection on GitHub, and stay in
`.zig-cache` for the next time.

Each query is one of these:
  right    Silica has the rows of the file
  refused  Silica has an error, or had one for a statement before it that changes the tables
  wrong    Silica has other rows

Only `wrong` fails. The files have the answers of PostgreSQL where the databases do not agree. Those
that PostgreSQL 16 answers in another way are in `NEWER`.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

COMMIT = "c93ac416f05635ff5cc490009add936d9753d01d"
COPY = f"https://raw.githubusercontent.com/gregrahn/sqllogictest/{COMMIT}/test"
KEPT = pathlib.Path(__file__).resolve().parents[2] / ".zig-cache" / "sqllogictest" / COMMIT
FILES = [
    *["select1", "select2", "select3", "select4", "select5"],
    *["evidence/in1", "evidence/in2", "evidence/slt_lang_aggfunc", "evidence/slt_lang_update"],
    *["evidence/slt_lang_createview", "evidence/slt_lang_dropview"],
    *["evidence/slt_lang_dropindex", "evidence/slt_lang_droptable"],
    *["random/aggregates/slt_good_0", "random/expr/slt_good_0"],
    *["random/groupby/slt_good_0", "random/select/slt_good_0"],
    *["index/between/10/slt_good_0", "index/commute/10/slt_good_0", "index/delete/10/slt_good_0"],
    *["index/in/10/slt_good_0", "index/orderby/10/slt_good_0", "index/random/10/slt_good_0"],
    *["index/orderby_nosort/10/slt_good_0"],
    # With 1000 rows, a query that reads a whole table too often takes minutes.
    *["index/between/1000/slt_good_0", "index/commute/1000/slt_good_0"],
    *["index/delete/1000/slt_good_0", "index/in/1000/slt_good_0"],
    *["index/orderby/1000/slt_good_0", "index/orderby_nosort/1000/slt_good_0"],
    *["index/random/1000/slt_good_0", "index/view/1000/slt_good_0"],
]
# The rows that PostgreSQL 16 gives where the files have others, by the line of the query.
NEWER = {
    # NULLIF of an INTEGER and a NUMERIC is a NUMERIC. In the file it is the INTEGER.
    ("random/expr/slt_good_0", 46601): ["58"],
}

Record = collections.namedtuple("Record", "line kind sql types sort rows")
Finding = collections.namedtuple("Finding", "kind name record answer")


# ── Files ──


def records(lines):
    """The statements of a file that are for PostgreSQL, whose dialect Silica has."""
    is_skipped = False
    at = 0
    while at < len(lines):
        first = at + 1
        words = lines[at].split()
        at += 1
        if not words or words[0].startswith("#") or words[0] == "hash-threshold":
            continue
        if words[0] in ("skipif", "onlyif"):
            is_skipped |= (words[1] == "postgresql") == (words[0] == "skipif")
            continue
        if words[0] == "halt":
            if not is_skipped:
                return
            is_skipped = False
            continue
        sql, rows = [], []
        while at < len(lines) and lines[at].strip() not in ("", "----"):
            sql.append(lines[at].strip())
            at += 1
        if at < len(lines) and lines[at].strip() == "----":
            at += 1
            while at < len(lines) and lines[at].strip():
                rows.append(lines[at])
                at += 1
        if not is_skipped:
            text = " ".join(sql).rstrip(";")
            if words[0] == "statement":
                yield Record(first, words[1], text, "", "", [])
            else:
                sort = words[2] if len(words) > 2 else "nosort"
                yield Record(first, "query", text, words[1], sort, rows)
        is_skipped = False


def download(name):
    """The site is too busy at times, so ask again for about a minute."""
    for wait in (1, 2, 4, 8, 16, 32, None):
        try:
            with urllib.request.urlopen(f"{COPY}/{name}.test", timeout=60) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if wait is None or getattr(error, "code", 500) == 404:
                raise
            print(f"{name}: {error}, trying again in {wait} s", file=sys.stderr)
            time.sleep(wait)


def read(name):
    path = pathlib.Path(name)
    if name in FILES:
        path = KEPT / f"{name}.test"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(download(name))
            part.rename(path)
    return path.read_text(encoding="utf-8")


# ── Answers ──


def shown(value, kind):
    """A value as the files have it: `kind` is I for a whole number, R for a REAL, or T."""
    if value == "NULL":
        return value
    if kind == "I":
        if value in ("t", "f"):
            return "1" if value == "t" else "0"
        return str(int(float(value))) if re.fullmatch(r"-?[\d.]+(e[+-]?\d+)?", value) else "0"
    if kind == "R":
        return f"{float(value):.3f}"
    return re.sub(r"[^ -~]", "@", value) or "(empty)"


def is_right(record, answer):
    rows = [row.split("|") for row in answer.split(";")] if answer else []
    if any(len(row) != len(record.types) for row in rows):
        return False
    rows = [[shown(value, kind) for value, kind in zip(row, record.types)] for row in rows]
    if record.sort == "rowsort":
        rows.sort()
    values = [value for row in rows for value in row]
    if record.sort == "valuesort":
        values.sort()
    if len(record.rows) == 1 and (summary := re.search(r"values hashing to (\w+)", record.rows[0])):
        text = "".join(value + "\n" for value in values)
        return hashlib.md5(text.encode()).hexdigest() == summary[1]
    return values == record.rows


def judge(record, answer, is_changed):
    """`is_changed` says that an earlier statement was refused, so that the tables differ."""
    is_error = re.search(r"err \w+$", answer) is not None
    if record.kind != "query":
        return "statement right" if is_error == (record.kind == "error") else "statement refused"
    if is_error:
        return "refused"
    if is_right(record, answer.removeprefix("rows").removeprefix(" ")):
        return "right"
    return "refused" if is_changed else "wrong"


def run_file(session, name):
    """How many answers of each kind there are, and those that are not right."""
    wanted = list(records(read(name).replace("\r", "").split("\n")))
    for i, record in enumerate(wanted):
        if rows := NEWER.get((name, record.line)):
            wanted[i] = record._replace(rows=rows)
    with tempfile.TemporaryDirectory() as directory:
        script = os.path.join(directory, "session.sql")
        with open(script, "w", encoding="utf-8") as file:
            file.writelines(record.sql + "\n" for record in wanted)
        command = [session, os.path.join(directory, "session.db"), script]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    answers = result.stdout.removesuffix("\n").split("\n")
    counts = collections.Counter()
    findings = []
    is_changed = False
    for record, answer in zip(wanted, answers):
        kind = judge(record, answer, is_changed)
        is_changed |= kind == "statement refused"
        counts[kind] += 1
        if "right" not in kind:
            findings.append(Finding(kind, name, record, answer))
    if len(answers) < len(wanted):
        counts["ended"] += 1
        findings.append(Finding("ended", name, wanted[len(answers)], result.stderr[-3000:]))
    return counts, findings


# ── The program ──


def report(names, counts, findings, show):
    for kind in ["ended", "wrong", "refused", "statement refused"]:
        for finding in [finding for finding in findings if finding.kind == kind][:show]:
            print(f"{kind}: {finding.name}, line {finding.record.line}")
            print(f"  {finding.record.sql[:1000]}")
            print(f"  Silica: {finding.answer[:400]}")
            if finding.record.kind == "query":
                print(f"  wanted: {', '.join(finding.record.rows)[:400]}")
    lines = ["| File | Right | Refused | Wrong |", "| -- | --: | --: | --: |"]
    total = sum(counts, collections.Counter())
    for name, count in [*zip(names, counts), ("All", total)]:
        lines.append(f"| {name} | {count['right']} | {count['refused']} | {count['wrong']} |")
    print("\n".join(lines))
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as file:
            file.write("Queries of sqllogictest in Silica\n\n" + "\n".join(lines) + "\n\n")
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("files", nargs="*")
    parser.add_argument("--show", type=int, default=5)
    arguments = parser.parse_args()

    names = arguments.files or FILES
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(lambda name: run_file(arguments.session, name), names))
    counts = [count for count, _ in results]
    findings = [finding for _, found in results for finding in found]
    total = report(names, counts, findings, arguments.show)
    return 1 if total["wrong"] + total["ended"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
