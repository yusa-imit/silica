//! For the tests of programs that use silica. See `docs/CRASH_TESTS.md`.

pub const Machine = @import("testing/machine.zig").Machine;

test {
    _ = @import("testing/machine.zig");
}
