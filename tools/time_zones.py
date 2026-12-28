"""Writes src/sql/time_zones.bin, the rules of all time zones, from the source of the tz database.

    python3 tools/time_zones.py /usr/share/zoneinfo/tzdata.zi

`tzdata.zi` is in the package `tzdata` of most systems, and in each release of
https://www.iana.org/time-zones. It is in the public domain. `zic`, which comes with the C library,
compiles it. Do this again when there is a new release: governments change their time zones a few
times a year.

The file has these parts, with all numbers in big endian:
  the version, such as `2026f`: a byte with its length, and the text
  u16  how many names there are
  for each name, in the order of the names in lower case:
    u32  where the name begins, in bytes from the start of the file
    u32  where its zone begins
  the names: a byte with the length, and the text
  the zones: the part of a TZif file (RFC 9636) with times of 64 bits, from its header to its footer
"""

import pathlib
import struct
import subprocess
import sys
import tempfile

TARGET = pathlib.Path(__file__).resolve().parents[1] / "src" / "sql" / "time_zones.bin"
# These say nothing about a place: a zone that has not been set, and one for old programs.
LEFT_OUT = {"Factory", "localtime", "posixrules"}


def after_old_block(data):
    """The second header of a TZif file and all behind it. The first block has times of 32 bits."""
    if data[:4] != b"TZif" or data[4:5] < b"2":
        sys.exit("zic has written a file of an old version")
    ut, std, leap, time, kind, char = struct.unpack(">6I", data[20:44])
    end = 44 + time * 5 + kind * 6 + char + leap * 8 + std + ut
    if leap or data[end : end + 4] != b"TZif" or not data.endswith(b"\n"):
        sys.exit("zic has written a file that this does not know")
    return data[end:]


def main():
    source = pathlib.Path(sys.argv[1])
    version = source.read_text().split("\n", 1)[0].removeprefix("# version ").encode()
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["zic", "-b", "slim", "-d", folder, source], check=True)
        root = pathlib.Path(folder)
        zones = {
            str(path.relative_to(root)): after_old_block(path.read_bytes())
            for path in root.rglob("*")
            if path.is_file() and str(path.relative_to(root)) not in LEFT_OUT
        }
    names = sorted(zones, key=str.lower)
    start = 1 + len(version) + 2 + 8 * len(names)
    texts, name_starts = b"", {}
    for name in names:
        name_starts[name] = start + len(texts)
        texts += bytes([len(name)]) + name.encode()
    start += len(texts)
    blocks, block_starts = b"", {}
    for name in names:
        if zones[name] not in block_starts:
            block_starts[zones[name]] = start + len(blocks)
            blocks += zones[name]
    index = b"".join(struct.pack(">II", name_starts[n], block_starts[zones[n]]) for n in names)
    head = bytes([len(version)]) + version + struct.pack(">H", len(names))
    TARGET.write_bytes(head + index + texts + blocks)
    size = TARGET.stat().st_size
    print(f"{version.decode()}: {len(names)} names, {len(block_starts)} zones, {size} bytes")


if __name__ == "__main__":
    main()
