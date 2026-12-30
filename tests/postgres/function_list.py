"""Write the list of the functions that PostgreSQL has.

Usage: function_list.py > src/sql/function_list.txt

psql finds the server by its environment, such as PGHOST. src/sql/function_list.zig reads the list
and says what stands in a line.
"""

import json
import subprocess

# What only the server itself can call, or what gives a value that no column can have.
INSIDE = "internal, index_am_handler, table_am_handler, tsm_handler, fdw_handler, language_handler"

QUERY = f"""
SELECT json_agg(f ORDER BY f.name COLLATE "C", f.oid) FROM (
  SELECT p.oid::int8, p.proname AS name, p.prokind::text AS kind, p.provolatile::text AS volatility,
    p.proparallel::text AS parallel, p.proisstrict AS is_strict, p.proretset AS is_set,
    r.typname AS result,
    coalesce(p.proargmodes::text[], array_fill('i'::text, ARRAY[p.pronargs])) AS modes,
    coalesce(p.proargnames, '{{}}') AS names, p.pronargs AS inputs, p.pronargdefaults AS defaults,
    (SELECT coalesce(json_agg(t.typname ORDER BY a.place), '[]')
      FROM unnest(coalesce(p.proallargtypes, p.proargtypes::oid[]))
        WITH ORDINALITY AS a (type, place)
      JOIN pg_type t ON t.oid = a.type) AS types,
    (SELECT json_agg(pg_get_function_arg_default(p.oid, i)) FROM generate_series(1, p.pronargs) i)
      AS texts,
    CASE a.aggkind WHEN 'n' THEN NULL ELSE a.aggnumdirectargs END AS direct
  FROM pg_proc p
  JOIN pg_type r ON r.oid = p.prorettype
  LEFT JOIN pg_aggregate a ON a.aggfnoid = p.oid
  WHERE p.pronamespace = 'pg_catalog'::regnamespace AND p.oid < 16384
    AND r.typname <> ALL (string_to_array('{INSIDE}', ', '))
    AND 'internal'::regtype::oid <> ALL (p.proargtypes::oid[])
) f
"""


def argument(function, place, inputs_before):
    """`mode name:type=default`, without what there is not."""
    names, mode = function["names"], function["modes"][place]
    text = "" if mode == "i" else mode + " "
    if place < len(names) and names[place]:
        text += names[place] + ":"
    text += function["types"][place]
    default = function["texts"][inputs_before] if mode in "ibv" else None
    if default is not None:
        assert not set(",;") & set(default), function
        text += "=" + default
    return text


def line_of(function):
    flags = function["kind"] + function["volatility"] + function["parallel"]
    flags += "s" if function["is_strict"] else "-"
    flags += "r" if function["is_set"] else "-"
    arguments, inputs = [], 0
    for place, mode in enumerate(function["modes"]):
        arguments.append(argument(function, place, inputs))
        inputs += mode in "ibv"
    text = ",".join(arguments)
    if function["direct"] is not None:
        # Behind the semicolon stands what ORDER BY has in WITHIN GROUP.
        direct = function["direct"]
        text = ",".join(arguments[:direct]) + ";" + ",".join(arguments[direct:])
    return f"{function['oid']} {function['name']} {flags} {function['result']} {text}".rstrip()


def main():
    command = ["psql", "-X", "-q", "-A", "-t", "-c", QUERY]
    text = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    for function in json.loads(text):
        print(line_of(function))


main()
