"""Backups of a server that runs: pg_dump, pg_restore, pg_dumpall and psql of PostgreSQL."""

import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

# What a new server has already, and what pg_dumpall writes for one of PostgreSQL.
THERE_ALREADY = [
    'ERROR:  role "silica" already exists',
    'ERROR:  database "silica" already exists',
]


def expect(found, expected):
    if found != expected:
        raise AssertionError(f"expected {expected!r}, got {found!r}")


def run(server, program, *options, script=None):
    """What the program writes to its output, and the errors and warnings that it shows."""
    environment = dict(
        os.environ,
        PGHOST="127.0.0.1",
        PGPORT=str(server.port),
        PGUSER="silica",
        PGDATABASE="silica",
        PGCLIENTENCODING="UTF8",
    )
    answer = subprocess.run(
        [program, *options],
        input=script,
        env=environment,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    expect((program, *options, answer.returncode), (program, *options, 0))
    lines = answer.stderr.splitlines()
    return answer.stdout, [line[line.find("ERROR:") :] for line in lines if "ERROR:" in line]


def load(server, script):
    return run(server, "psql", "-Xq", script=script)[1]


def dump(server, program="pg_dump", *options):
    """Without the lines that have a new random word each time."""
    text, errors = run(server, program, *options)
    expect(errors, [])
    lines = text.splitlines(keepends=True)
    return "".join(line for line in lines if not line.startswith(("\\restrict", "\\unrestrict")))


def expect_same(text, wanted):
    for number, (line, own) in enumerate(zip(text.splitlines(), wanted.splitlines()), 1):
        if line != own:
            raise AssertionError(f"line {number} of the second dump is {line!r}, not {own!r}")
    expect(len(text), len(wanted))


def check_backup(start_server, directory):
    """What is loaded from a backup gives the same backup again."""
    if shutil.which("pg_dump") is None:
        print("check_backup: there is no pg_dump here")
        return
    with open(os.path.join(HERE, "backup.sql"), encoding="utf-8") as file:
        script = file.read()
    servers = []

    def new_server():
        servers.append(start_server(os.path.join(directory, f"backup{len(servers)}.db")))
        return servers[-1]

    try:
        first = new_server()
        expect(load(first, script), [])
        wanted = dump(first)
        roles = dump(first, "pg_dumpall", "--roles-only")

        second = new_server()
        expect(load(second, roles), THERE_ALREADY[:1])
        expect(load(second, wanted), [])
        expect_same(dump(second), wanted)
        expect_same(dump(second, "pg_dumpall", "--roles-only"), roles)

        archive = os.path.join(directory, "backup.dump")
        run(first, "pg_dump", "-Fc", "-f", archive)
        third = new_server()
        load(third, roles)
        run(third, "pg_restore", "--exit-on-error", "-d", "silica", archive)
        expect_same(dump(third), wanted)
        # Once more, over what is there. ALTER DEFAULT PRIVILEGES holds for the new functions now.
        run(third, "pg_restore", "--clean", "--if-exists", "-d", "silica", archive)
        only_rows = ["pg_dump", "--data-only"]
        expect_same(dump(third, *only_rows), dump(first, *only_rows))

        everything = dump(first, "pg_dumpall")
        fourth = new_server()
        expect(load(fourth, everything), THERE_ALREADY)
        expect_same(dump(fourth, "pg_dumpall"), everything)

        # The rows apart from the rest, and as statements.
        fifth = new_server()
        load(fifth, roles)
        for part in ["--section=pre-data", "--section=data", "--section=post-data"]:
            expect(load(fifth, dump(first, "pg_dump", "--inserts", part)), [])
        expect_same(dump(fifth), wanted)
        users = dump(first, "pg_dump", "-t", "users", "--data-only")
        expect(users.count("\nCOPY "), 1)
    finally:
        for server in servers:
            server.stop()
