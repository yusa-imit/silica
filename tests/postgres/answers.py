"""Write the answers of PostgreSQL into files of statements.

Usage: answers.py FILE...

A file has statements, and behind each one what comes of it, in comments:

  SELECT 1 / x FROM (VALUES (1), (0)) v (x);
  --> ERROR 22012: division by zero

Rows are `--> 1|text|NULL`, and `--> NOTICE: text` is what RAISE NOTICE gives. The answers that are
there are replaced. src/sql/answer_file_test.zig runs the files in Silica and compares.

psql finds the server by its environment, such as PGHOST. Each file runs in a new database, which
is dropped again.
"""

import pathlib
import re
import subprocess
import sys

DATABASE = "silica_answers"
MARK = "@@@ next @@@"
ANSWER = "-->"
PART = re.compile(
    r"(DETAIL|HINT|LINE \d+|LOCATION|QUERY|CONTEXT|(SCHEMA|TABLE|COLUMN|DATATYPE|CONSTRAINT) NAME):"
)
MESSAGE = re.compile(r"(ERROR|WARNING|NOTICE|INFO|LOG|DEBUG):  ([0-9A-Z]{5}): (.*)")


def statement_end(text, start):
    """The place behind the `;` that ends the statement, or the end of the text.

    It ends its line. Others can stand in the body of a function.
    """
    i = start
    while i < len(text):
        if text.startswith(";\n", i):
            return i + 1
        if text.startswith("--", i):
            i = text.find("\n", i)
        elif text[i] in "'\"":
            i = text.find(text[i], i + 1)
        elif tag := re.compile(r"\$(\w*)\$").match(text, i):
            i = text.find(tag[0], tag.end()) + len(tag[0]) - 1
        if i < 0:
            break
        i += 1
    return len(text)


def pieces_of(text):
    """The statements, each with the comments and empty lines before it, and the end of the file."""
    text = "".join(line for line in text.splitlines(True) if not line.startswith(ANSWER))
    pieces, start = [], 0
    while (end := statement_end(text, start)) < len(text):
        pieces.append(text[start : end + 1])
        start = end + 1
    return pieces, text[start:]


def psql(database, script):
    command = ["psql", "-XqAt", "-F", "|", "-P", "null=NULL", "-d", database]
    done = subprocess.run(command, input=script, text=True, check=False,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.stdout


def answer_of(output):
    """The lines for what psql has written."""
    answer, is_message, is_part = [], False, False
    for line in output.splitlines():
        if found := MESSAGE.match(line):
            is_message, is_part = True, False
            level, state, text = found.groups()
            answer.append(f"ERROR {state}: {text}" if level == "ERROR" else f"{level}: {text}")
        elif is_message and PART.match(line):
            is_part = True
            # The last part of a message.
            if line.startswith("LOCATION:"):
                is_message, is_part = False, False
        elif not is_part:
            answer.append(line)
    return "".join(f"{ANSWER} {line}\n" if line else f"{ANSWER}\n" for line in answer)


def fill(path):
    pieces, rest = pieces_of(path.read_text())
    # As in Silica, texts have the order of their bytes, and all letters have their other case.
    locale = "TEMPLATE template0 LC_COLLATE 'C' LC_CTYPE 'C.UTF-8'"
    psql("postgres", f"DROP DATABASE IF EXISTS {DATABASE}; CREATE DATABASE {DATABASE} {locale};")
    script = "\\set VERBOSITY verbose\n\\set SHOW_CONTEXT never\nSET lc_messages = 'C';\n"
    script += "".join(f"\\echo {MARK}\n{piece}" for piece in pieces)
    outputs = psql(DATABASE, script).split(MARK + "\n")[1:]
    psql("postgres", f"DROP DATABASE {DATABASE};")
    assert len(outputs) == len(pieces), f"{len(pieces)} statements and {len(outputs)} answers"
    filled = [piece + answer_of(output) for piece, output in zip(pieces, outputs)]
    path.write_text("".join(filled) + rest)
    print(f"{path}: {len(pieces)} statements")


for name in sys.argv[1:]:
    fill(pathlib.Path(name))
