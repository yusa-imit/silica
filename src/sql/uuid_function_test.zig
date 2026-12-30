//! UUIDs that hold a time.

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

test "a UUID says its version and when it was made" {
    try answer_test.expectCases(&.{
        // The examples of RFC 9562.
        .{ "uuid_extract_version('C232AB00-9414-11EC-B3C8-9F6BDECED846')", "1" },
        .{ "uuid_extract_version('017F22E2-79B0-7CC3-98C4-DC0C0C07398F')", "7" },
        .{ "uuid_extract_version('919108f7-52d1-4320-9bac-f847db4148a8')", "4" },
        .{ "uuid_extract_version('00000000-0000-0000-0000-000000000000')", "NULL" },
        .{
            "uuid_extract_timestamp('C232AB00-9414-11EC-B3C8-9F6BDECED846')",
            "2022-02-22 19:22:22+00",
        },
        .{
            "uuid_extract_timestamp('017F22E2-79B0-7CC3-98C4-DC0C0C07398F')",
            "2022-02-22 19:22:22+00",
        },
        .{ "uuid_extract_timestamp('919108f7-52d1-4320-9bac-f847db4148a8')", "NULL" },
        .{ "uuid_extract_version(uuidv4())", "4" },
        .{ "uuidv4() = uuidv4()", "f" },
        .{ "uuid_extract_version(uuidv7())", "7" },
        .{ "uuid_extract_version(uuidv7(INTERVAL '-1 day'))", "7" },
        .{ "now() - uuid_extract_timestamp(uuidv7()) < INTERVAL '1 minute'", "t" },
        .{ "uuid_extract_timestamp(uuidv7('1 year')) > now() + INTERVAL '364 days'", "t" },
        .{ "uuidv7('-60 years')::text LIKE 'f%'", "t" }, // Before 1970, as in PostgreSQL.
    });
}

test "the UUIDs of a session that hold a time come in their order" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id UUID PRIMARY KEY DEFAULT uuidv7(), n INTEGER)",
        "INSERT INTO t (n) SELECT * FROM generate_series(1, 500)",
        "INSERT INTO t (n) VALUES (501)",
    });
    defer session.deinit();
    try session.expect("SELECT count(DISTINCT id) FROM t", "501");
    try session.expect(
        "SELECT count(*) FROM (SELECT n, row_number() OVER (ORDER BY id) AS place FROM t) q " ++
            "WHERE n <> place",
        "0",
    );
}
