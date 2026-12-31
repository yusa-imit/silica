const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // How much memory it takes to compile the engine once. `zig build` does not begin more of these
    // programs at a time than there is memory for. Four at once end a machine with 16 GB.
    const engine_rss: usize = if (optimize == .debug) 0 else 7 << 30;

    // Sailor dependency
    const sailor_dep = b.dependency("sailor", .{
        .target = target,
        .optimize = optimize,
    });

    // zuda dependency
    const zuda_dep = b.dependency("zuda", .{
        .target = target,
        .optimize = optimize,
    });

    // strata dependency: the pages of a database and their log
    const strata_dep = b.dependency("strata", .{
        .target = target,
        .optimize = optimize,
    });

    // synod dependency: the log that the servers of a group agree on
    const synod_dep = b.dependency("synod", .{
        .target = target,
        .optimize = optimize,
    });
    // The part that keeps its log on a disk, with the same strata as ours
    const synod_strata_mod = synod_dep.module("synod_strata");
    synod_strata_mod.addImport("strata", strata_dep.module("strata"));

    // Library module — Silica as an embeddable library
    const mod = b.addModule("silica", .{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("strata", strata_dep.module("strata"));
    mod.addImport("zuda", zuda_dep.module("zuda"));
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", @import("build.zig.zon").version);
    mod.addOptions("build_options", build_options);

    // Static library artifact for consumers
    const lib = b.addLibrary(.{
        .max_rss = engine_rss,
        .name = "silica",
        .root_module = mod,
        .linkage = .static,
    });
    b.installArtifact(lib);

    // CLI executable — `silica` command-line tool
    const cli_mod = b.addModule("silica-cli", .{
        .root_source_file = b.path("src/cli.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_mod.addImport("sailor", sailor_dep.module("sailor"));
    cli_mod.addImport("silica", mod);
    cli_mod.addImport("strata", strata_dep.module("strata"));
    cli_mod.addImport("synod", synod_dep.module("synod"));
    cli_mod.addImport("synod_strata", synod_strata_mod);

    const cli_exe = b.addExecutable(.{
        .max_rss = engine_rss,
        .name = "silica",
        .root_module = cli_mod,
    });
    b.installArtifact(cli_exe);

    // Run CLI
    const run_cmd = b.addRunArtifact(cli_exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run the Silica CLI");
    run_step.dependOn(&run_cmd.step);

    // `zig build tidy` — mechanical Tiger Style checks (line/function length,
    // missing module headers) against a checked-in, shrink-only baseline.
    const tidy_mod = b.addModule("tidy", .{
        .root_source_file = b.path("src/tidy.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tidy_exe = b.addExecutable(.{
        .name = "tidy",
        .root_module = tidy_mod,
    });
    b.installArtifact(tidy_exe);

    const run_tidy = b.addRunArtifact(tidy_exe);
    run_tidy.setCwd(b.path("."));
    run_tidy.addArgs(&.{ "--src", "src", "--baseline", "tidy_baseline.txt" });

    const tidy_step = b.step("tidy", "Run mechanical Tiger Style checks against src/");
    tidy_step.dependOn(&run_tidy.step);

    // Optional test name filter: zig build test -Dtest-filter="some substring"
    const test_filter = b.option([]const u8, "test-filter", "Only run tests whose name contains this substring");
    const test_filters: []const []const u8 = if (test_filter) |f| &.{f} else &.{};

    // Unit tests for library
    const lib_unit_tests = b.addTest(.{
        .root_module = mod,
        .filters = test_filters,
    });
    const run_lib_unit_tests = b.addRunArtifact(lib_unit_tests);

    // Unit tests for CLI
    const cli_test_mod = b.addModule("silica-cli-test", .{
        .root_source_file = b.path("src/cli.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_test_mod.addImport("sailor", sailor_dep.module("sailor"));
    cli_test_mod.addImport("silica", mod);
    cli_test_mod.addImport("strata", strata_dep.module("strata"));
    cli_test_mod.addImport("synod", synod_dep.module("synod"));
    cli_test_mod.addImport("synod_strata", synod_strata_mod);
    const cli_unit_tests = b.addTest(.{
        .root_module = cli_test_mod,
    });
    const run_cli_unit_tests = b.addRunArtifact(cli_unit_tests);

    // CLI tests must run AFTER library tests (not in parallel) because both
    // include library test blocks that create test DB files in the working directory.
    run_cli_unit_tests.step.dependOn(&run_lib_unit_tests.step);

    // Queries through the server's protocol handlers.
    const server_test_mod = b.createModule(.{
        .root_source_file = b.path("src/server/query_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    server_test_mod.addImport("silica", mod);
    server_test_mod.addImport("strata", strata_dep.module("strata"));
    server_test_mod.addImport("synod", synod_dep.module("synod"));
    server_test_mod.addImport("synod_strata", synod_strata_mod);
    const server_tests = b.addTest(.{
        .root_module = server_test_mod,
        .filters = test_filters,
    });
    const run_server_tests = b.addRunArtifact(server_tests);

    // What a database contains after a reopen, with every session in a process of its own.
    const session_exe = b.addExecutable(.{
        .max_rss = engine_rss,
        .name = "silica-test-session",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/reopen/session.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "silica", .module = mod }},
        }),
    });
    const reopen_options = b.addOptions();
    reopen_options.addOptionPath("session_exe", session_exe.getEmittedBin());
    const reopen_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/reopen/reopen_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "options", .module = reopen_options.createModule() }},
        }),
        .filters = test_filters,
    });
    const run_reopen_tests = b.addRunArtifact(reopen_tests);

    // Tidy is a hard dependency of `zig build test`: every class, including
    // line length, ratchets against `tidy_baseline.txt`, which may only shrink.
    const shell_test = b.addRunArtifact(cli_exe);
    shell_test.setName("shell test");
    shell_test.addArgs(&.{ ":memory:", "--csv" });
    shell_test.setStdIn(.{ .lazy_path = b.path("tests/shell/statements.sql") });
    // four rows, 'one' + 'first;\n  -- not a comment\n\n  last  ' + 'three' + 'four'
    shell_test.addCheck(.{ .expect_stdout_match = "rows_left,characters\n4,47\n" });
    shell_test.addCheck(.{ .expect_stderr_match = "it has no ';'" });
    shell_test.expectExitCode(1);
    // A program that reads the answers gets nothing else
    const pipe_test = b.addRunArtifact(cli_exe);
    pipe_test.setName("shell test without a terminal");
    pipe_test.addArgs(&.{ ":memory:", "--csv" });
    pipe_test.setStdIn(.{ .bytes = "SELECT 1 AS a, 'x' AS b;\nSELECT 2 AS c;\n.quit\nSELECT 3;\n" });
    pipe_test.expectStdOutEqual("a,b\n1,x\nc\n2\n");
    pipe_test.expectStdErrEqual("");

    const output_options = b.addOptions();
    output_options.addOptionPath("shell_exe", cli_exe.getEmittedBin());
    const output_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/shell/output_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "options", .module = output_options.createModule() }},
        }),
        .filters = test_filters,
    });
    const run_output_tests = b.addRunArtifact(output_tests);

    const examples_step = b.step("test-examples", "Run the examples, which must not fail");
    addExamples(b, mod, cli_exe, examples_step);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(examples_step);
    test_step.dependOn(&shell_test.step);
    test_step.dependOn(&pipe_test.step);
    test_step.dependOn(&run_output_tests.step);
    test_step.dependOn(&run_cli_unit_tests.step);
    test_step.dependOn(&run_server_tests.step);
    test_step.dependOn(&run_reopen_tests.step);
    test_step.dependOn(&run_tidy.step);

    const server_test_step = b.step("test-server", "Run the server query tests only");
    server_test_step.dependOn(&run_server_tests.step);

    const shell_test_step = b.step("test-shell", "Run the tests of the shell only");
    for ([_]*std.Build.Step{ &shell_test.step, &pipe_test.step, &run_output_tests.step }) |step| {
        shell_test_step.dependOn(step);
    }

    const reopen_test_step = b.step("test-reopen", "Run the tests of reopened databases only");
    reopen_test_step.dependOn(&run_reopen_tests.step);

    // The same with random statements, compared with SQLite. Needs Python 3.
    const compare_sqlite = b.addSystemCommand(&.{"python3"});
    compare_sqlite.addFileArg(b.path("tests/reopen/compare_sqlite.py"));
    compare_sqlite.addArtifactArg(session_exe);
    compare_sqlite.addPassthruArgs();
    const sqlite_test_step = b.step("test-sqlite", "Compare random sessions with SQLite");
    sqlite_test_step.dependOn(&compare_sqlite.step);

    // The same, killed at random moments. Needs Python 3.
    const kill_at_random = b.addSystemCommand(&.{"python3"});
    kill_at_random.addFileArg(b.path("tests/reopen/kill_at_random.py"));
    kill_at_random.addArtifactArg(session_exe);
    kill_at_random.addPassthruArgs();
    const kill_test_step = b.step("test-kill", "Kill sessions at random moments, compare with SQLite");
    kill_test_step.dependOn(&kill_at_random.step);

    // Random statements, compared with PostgreSQL. Needs Python 3 and PostgreSQL.
    const compare_postgres = b.addSystemCommand(&.{"python3"});
    compare_postgres.addFileArg(b.path("tests/postgres/compare.py"));
    compare_postgres.addArtifactArg(session_exe);
    compare_postgres.addPassthruArgs();
    const postgres_test_step = b.step("test-postgres", "Compare random statements with PostgreSQL");
    postgres_test_step.dependOn(&compare_postgres.step);

    // The server as psql and the drivers use it. Needs Python 3, and psql and libpq of PostgreSQL.
    const run_clients = b.addSystemCommand(&.{"python3"});
    run_clients.addFileArg(b.path("tests/server/clients.py"));
    run_clients.addArtifactArg(cli_exe);
    run_clients.addPassthruArgs();
    const clients_test_step = b.step("test-clients", "Use the server through libpq and psql");
    clients_test_step.dependOn(&run_clients.step);

    const server_mod = b.createModule(.{
        .root_source_file = b.path("src/server/connection.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "silica", .module = mod },
            .{ .name = "strata", .module = strata_dep.module("strata") },
            .{ .name = "synod", .module = synod_dep.module("synod") },
            .{ .name = "synod_strata", .module = synod_strata_mod },
        },
    });
    addFuzz(b, mod, server_mod, engine_rss);

    // Three servers of a group, which are killed, frozen, cut off and without power.
    const synod_failures_mod = synod_dep.module("synod_failures");
    synod_failures_mod.addImport("strata", strata_dep.module("strata"));
    const group_failures = b.addExecutable(.{
        .name = "group-failures",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/group/failures.zig"),
            .target = target,
            .optimize = .safe,
            .imports = &.{.{ .name = "synod_failures", .module = synod_failures_mod }},
        }),
    });
    // And one on a disk whose power can go off
    const power_server = b.addExecutable(.{
        .max_rss = engine_rss,
        .name = "power-server",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/group/power_server.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "silica-cli", .module = cli_mod },
                .{ .name = "synod_failures", .module = synod_failures_mod },
            },
        }),
    });
    const group_turns = b.option(u32, "turns", "How often test-group stops it") orelse 100;
    const group_step = b.step("test-group", "Stop three servers 100 times in each way");
    const group_members = b.addExecutable(.{
        .name = "group-members",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/group/members.zig"),
            .target = target,
            .optimize = .safe,
            .imports = &.{.{ .name = "synod_failures", .module = synod_failures_mod }},
        }),
    });
    const run_members = b.addRunArtifact(group_members);
    run_members.addArtifactArg(cli_exe);
    group_step.dependOn(&run_members.step);
    var before: ?*std.Build.Step = &run_members.step;
    for ([_][]const u8{ "kill", "freeze", "cut", "power", "slow" }) |failure| {
        const run_failures = b.addRunArtifact(group_failures);
        const is_power = std.mem.eql(u8, failure, "power");
        run_failures.addArtifactArg(if (is_power) power_server else cli_exe);
        // A turn takes much longer in a slow network
        const is_slow = std.mem.eql(u8, failure, "slow");
        const turns = if (is_slow) @max(1, group_turns / 10) else group_turns;
        run_failures.addArgs(&.{ failure, b.fmt("{d}", .{turns}) });
        // They take all of the machine
        if (before) |step| run_failures.step.dependOn(step);
        before = &run_failures.step;
        group_step.dependOn(&run_failures.step);
    }
    const group_exes_step = b.step("group-tools", "Build the programs of test-group");
    group_exes_step.dependOn(&b.addInstallArtifact(group_failures, .{}).step);
    group_exes_step.dependOn(&b.addInstallArtifact(group_members, .{}).step);
    group_exes_step.dependOn(&b.addInstallArtifact(power_server, .{}).step);

    // Statements of SQLite's collection, with their answers. Needs Python 3 and the network.
    const run_sqllogictest = b.addSystemCommand(&.{"python3"});
    run_sqllogictest.addFileArg(b.path("tests/postgres/sqllogictest.py"));
    run_sqllogictest.addArtifactArg(session_exe);
    run_sqllogictest.addPassthruArgs();
    const sqllogictest_step = b.step("test-sqllogictest", "Run files of sqllogictest");
    sqllogictest_step.dependOn(&run_sqllogictest.step);

    // Add lib-only test step for debugging
    const lib_test_step = b.step("test-lib", "Run library tests only");
    lib_test_step.dependOn(&run_lib_unit_tests.step);

    // Simple benchmark executable
    const bench_mod = b.addModule("bench", .{
        .root_source_file = b.path("bench/simple.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_mod.addImport("silica", mod);

    const bench_exe = b.addExecutable(.{
        .max_rss = engine_rss,
        .name = "silica-bench",
        .root_module = bench_mod,
    });
    b.installArtifact(bench_exe);

    const run_bench = b.addRunArtifact(bench_exe);
    run_bench.step.dependOn(b.getInstallStep());

    const bench_step = b.step("bench", "Run performance benchmarks");
    bench_step.dependOn(&run_bench.step);

    // TPC-C benchmark executable
    const tpcc_mod = b.addModule("tpcc", .{
        .root_source_file = b.path("bench/tpcc.zig"),
        .target = target,
        .optimize = optimize,
    });
    tpcc_mod.addImport("silica", mod);
    tpcc_mod.addImport("harness", b.addModule("harness", .{
        .root_source_file = b.path("bench/harness.zig"),
        .target = target,
        .optimize = optimize,
    }));

    const tpcc_exe = b.addExecutable(.{
        .max_rss = engine_rss,
        .name = "tpcc-bench",
        .root_module = tpcc_mod,
    });
    b.installArtifact(tpcc_exe);

    const run_tpcc = b.addRunArtifact(tpcc_exe);
    run_tpcc.step.dependOn(b.getInstallStep());

    const tpcc_step = b.step("tpcc", "Run TPC-C benchmark");
    tpcc_step.dependOn(&run_tpcc.step);

    // TPC-H benchmark executable
    const tpch_mod = b.addModule("tpch", .{
        .root_source_file = b.path("bench/tpch.zig"),
        .target = target,
        .optimize = optimize,
    });
    tpch_mod.addImport("silica", mod);
    tpch_mod.addImport("harness", b.addModule("harness-tpch", .{
        .root_source_file = b.path("bench/harness.zig"),
        .target = target,
        .optimize = optimize,
    }));

    const tpch_exe = b.addExecutable(.{
        .max_rss = engine_rss,
        .name = "tpch-bench",
        .root_module = tpch_mod,
    });
    b.installArtifact(tpch_exe);

    const run_tpch = b.addRunArtifact(tpch_exe);
    run_tpch.step.dependOn(b.getInstallStep());

    const tpch_step = b.step("tpch", "Run TPC-H benchmark");
    tpch_step.dependOn(&run_tpch.step);
}

/// Runs the code of the documents and the SQL files. A statement that fails writes to stderr.
fn addExamples(
    b: *std.Build,
    silica: *std.Build.Module,
    cli_exe: *std.Build.Step.Compile,
    step: *std.Build.Step,
) void {
    const docs_test = b.addTest(.{
        .name = "docs",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/docs_test.zig"),
            .target = silica.resolved_target,
            .optimize = silica.optimize,
            .imports = &.{.{ .name = "silica", .module = silica }},
        }),
    });
    for ([_][]const u8{
        "README.md",
        "docs/API_REFERENCE.md",
        "docs/CRASH_TESTS.md",
        "docs/GETTING_STARTED.md",
        "docs/SQL_REFERENCE.md",
    }) |path| {
        docs_test.root_module.addAnonymousImport(std.fs.path.basename(path), .{
            .root_source_file = b.path(path),
        });
    }
    step.dependOn(&b.addRunArtifact(docs_test).step);
    addSimulation(b, silica, step);

    for ([_][]const u8{ "quickstart", "tutorial_simple", "tutorial", "advanced_features" }) |name| {
        const run = b.addRunArtifact(cli_exe);
        run.setName(b.fmt("example {s}.sql", .{name}));
        run.addArgs(&.{ ":memory:", "--csv" });
        run.setStdIn(.{ .lazy_path = b.path(b.fmt("examples/{s}.sql", .{name})) });
        run.expectStdErrEqual("");
        step.dependOn(&run.step);
    }
}

/// The shop of `examples/shop` on a computer that loses its power.
fn addSimulation(b: *std.Build, silica: *std.Build.Module, examples_step: *std.Build.Step) void {
    const module = b.createModule(.{
        .root_source_file = b.path("examples/shop/simulation.zig"),
        .target = silica.resolved_target,
        .optimize = silica.optimize,
        .imports = &.{.{ .name = "silica", .module = silica }},
    });
    const simulation_test = b.addTest(.{ .name = "simulation", .root_module = module });
    examples_step.dependOn(&b.addRunArtifact(simulation_test).step);

    const run = b.addRunArtifact(b.addExecutable(.{ .name = "simulation", .root_module = module }));
    run.addPassthruArgs();
    run.stdio = .inherit;
    const step = b.step("simulate", "Cut the power of the shop in examples/shop, again and again");
    step.dependOn(&run.step);
}

/// Statements that are made by chance of those of the answer files.
fn addFuzz(
    b: *std.Build,
    silica: *std.Build.Module,
    server: *std.Build.Module,
    max_rss: usize,
) void {
    const run = b.addRunArtifact(b.addExecutable(.{
        .max_rss = max_rss,
        .name = "fuzz",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/fuzz/main.zig"),
            .target = silica.resolved_target,
            .optimize = silica.optimize,
            .imports = &.{
                .{ .name = "silica", .module = silica },
                .{ .name = "server", .module = server },
            },
        }),
    }));
    run.addDirectoryArg(b.path("src/sql/testdata"));
    run.addPassthruArgs();
    run.stdio = .inherit;
    const step = b.step("test-fuzz", "Run statements that are made by chance");
    step.dependOn(&run.step);
}
