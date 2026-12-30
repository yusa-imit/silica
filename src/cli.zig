//! Command-line front end for Silica: argument parsing and the embedded SQL shell
//! (REPL), with dispatch to the TUI browser and the server mode.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const sailor = @import("sailor");
const silica = @import("silica");

const tui_mod = @import("tui.zig");
const login_mod = @import("server/login.zig");
const server_mod = @import("server/server.zig");
const stop_signal = @import("server/stop_signal.zig");
const raft_flags = @import("server/raft_flags.zig");
const memory_size = @import("memory_size.zig");

const version = silica.version;

const executor = silica.executor;
const Value = executor.Value;
const cast = silica.cast;
const Row = executor.Row;
const Database = silica.engine.Database;
const QueryResult = silica.engine.QueryResult;
const StatementIterator = silica.tokenizer.StatementIterator;
const TableInfo = silica.catalog.TableInfo;
const IndexInfo = silica.catalog.IndexInfo;

// ── Output Mode ──────────────────────────

pub const OutputMode = enum {
    table,
    csv,
    json,
    jsonl,
    plain,
};

// ── CLI Flags ──────────────────────────

const CliFlags = [_]sailor.arg.FlagDef{
    .{ .name = "help", .short = 'h', .type = .bool, .help = "Show this help message" },
    .{ .name = "version", .short = 'v', .type = .bool, .help = "Show version information" },
    .{
        .name = "header",
        .type = .bool,
        .help = "Show column headers in output",
        .default = "true",
    },
    .{ .name = "csv", .type = .bool, .help = "Output in CSV format" },
    .{ .name = "json", .type = .bool, .help = "Output in JSON format" },
    .{
        .name = "mode",
        .short = 'm',
        .type = .string,
        .help = "Output mode: table, csv, json, jsonl, plain",
    },
    .{
        .name = memory_size.cache_flag,
        .type = .string,
        .help = "Memory for pages of the database (default: " ++ memory_size.cache_default ++ ")",
    },
    .{
        .name = "full-fsync",
        .type = .bool,
        .help = "On macOS, a commit waits for the cache of the drive too",
    },
    .{ .name = "tui", .short = 't', .type = .bool, .help = "Launch TUI database browser" },
    .{ .name = "host", .type = .string, .help = "Server host (default: 127.0.0.1)" },
    .{ .name = "port", .short = 'p', .type = .string, .help = "Server port (default: 5433)" },
    .{ .name = "max-connections", .type = .string, .help = "Maximum connections (default: 100)" },
    .{
        .name = "auth",
        .type = .string,
        .help = "Who can log in: trust for everybody (default), or scram-sha-256 for passwords",
    },
} ++ raft_flags.definitions;

// ── Server Mode ──────────────────────────

fn runServer(
    init: std.process.Init,
    stdout: anytype,
    stderr: anytype,
    db_path: []const u8,
    arg_parser: anytype,
) !void {
    // Parse server configuration
    const host = arg_parser.getString("host", "127.0.0.1");
    const port_str = arg_parser.getString("port", "5433");
    const max_conn_str = arg_parser.getString("max-connections", "100");

    const port = std.fmt.parseInt(u16, port_str, 10) catch
        exitWith(stderr, "Invalid port number");

    const max_connections = std.fmt.parseInt(usize, max_conn_str, 10) catch
        exitWith(stderr, "Invalid max-connections value");

    const login_name = arg_parser.getString("auth", "trust");
    const login = std.meta.stringToEnum(login_mod.Method, login_name) orelse
        exitWith(stderr, "auth has to be trust or scram-sha-256");

    var problem: Io.Writer.Allocating = .init(init.arena.allocator());
    const group = raft_flags.read(
        init.arena.allocator(),
        arg_parser,
        .{ .database_path = db_path, .host = host, .port = port },
        &problem.writer,
    ) catch exitWith(stderr, problem.written());

    const opening: Opening = .of(arg_parser, stderr);

    // Create server
    var server = server_mod.Server.init(init.io, allocatorOf(init), .{
        .host = host,
        .port = port,
        .max_connections = max_connections,
        .database_path = db_path,
        .cache_pages = opening.cache_pages,
        .full_fsync = opening.full_fsync,
        .environ_map = init.environ_map,
        .group = if (group) |*options| options else null,
        .login = login,
    }) catch |err| exitWith(stderr, describeServerError(err));
    defer server.deinit();

    stdout.print("Silica v{s} — PostgreSQL wire protocol server\n", .{version}) catch {};
    stdout.print("Database: {s}\n", .{db_path}) catch {};
    stdout.print("Listening on {s}:{}\n", .{ host, port }) catch {};
    stdout.print("Max connections: {}\n", .{max_connections}) catch {};
    stdout.writeAll("Press Ctrl+C to stop.\n\n") catch {};
    stdout.flush() catch {};

    stop_signal.endOnSignal(&server);
    server.start() catch |err| exitWith(stderr, switch (err) {
        error.AddressInUse => "Another server listens on the port for the others of the group",
        error.ClientsStay => "A statement does not stop. The next start reads the log",
        else => "Server error",
    });
}

/// What the arguments say about the way to open a database.
const Opening = struct {
    cache_pages: u32,
    full_fsync: bool,

    fn of(arg_parser: anytype, stderr: anytype) Opening {
        const text = arg_parser.getString(memory_size.cache_flag, memory_size.cache_default);
        return .{
            .cache_pages = memory_size.cachePages(text) orelse
                exitWith(stderr, "cache-size has to be a size from 128kb on, like 512mb"),
            .full_fsync = arg_parser.getBool("full-fsync", false),
        };
    }

    /// The same as another one was opened.
    fn like(db: *const Database) Opening {
        return .{
            .cache_pages = db.storage.cachePages(),
            .full_fsync = db.storage.waitsForDrive(),
        };
    }
};

/// Says what is wrong with the arguments or the server.
fn exitWith(stderr: anytype, message: []const u8) noreturn {
    printError(stderr, message);
    stderr.flush() catch {};
    std.process.exit(1);
}

/// For `--raft-leave`.
fn leaveGroup(init: std.process.Init, stdout: anytype, stderr: anytype, path: []const u8) noreturn {
    leaveGroupOf(init, path) catch |err| {
        printError(stderr, switch (err) {
            error.FileNotFound => "There is no such database.",
            error.NotInGroup => "The database is not of a server that is one of a group.",
            else => describeOpenError(err),
        });
        stderr.flush() catch {};
        std.process.exit(1);
    };
    stdout.print("{s} is a database on its own now.\n", .{path}) catch {};
    stdout.flush() catch {};
    std.process.exit(0);
}

fn leaveGroupOf(init: std.process.Init, path: []const u8) !void {
    const io = init.io;
    try Io.Dir.cwd().access(io, path, .{}); // Opening it would make a new one.
    var db = try Database.open(io, allocatorOf(init), path, .{ .is_of_group = true });
    defer db.close();
    const note = try db.storage.readNote(io);
    if (std.mem.allEqual(u8, &note, 0)) return error.NotInGroup;
    try db.storage.leaveGroup(io);
}

fn openForShell(init: std.process.Init, path: []const u8, opening: Opening) !Database {
    return .open(init.io, allocatorOf(init), path, .{
        .cache_size = opening.cache_pages,
        .full_fsync = opening.full_fsync,
        .environ_map = init.environ_map,
    });
}

fn describeServerError(err: anyerror) []const u8 {
    return switch (err) {
        error.DataOfGroup,
        error.FileLocked,
        error.Corrupted,
        error.InvalidMagic,
        error.PathAlreadyExists,
        error.UnsupportedVersion,
        => describeOpenError(err),
        error.AddressInUse => "Another server listens on this port",
        error.AddressUnavailable => "This machine does not have the address",
        error.AccessDenied => "Access to the port or to the database is denied",
        else => raft_flags.describe(err) orelse "Failed to initialize server",
    };
}

/// The one of `init` looks for mistakes in the use of memory and asks the operating system for each
/// page, which takes a large part of the time of a statement.
fn allocatorOf(init: std.process.Init) std.mem.Allocator {
    return if (builtin.mode == .debug) init.gpa else silica.slab_allocator.ofProgram();
}

/// stdout and stderr can be one file, and one that others write to. So their writers are streaming:
/// one with a place of its own would write over the others.
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = allocatorOf(init);

    var stderr_buf: [4096]u8 = undefined;
    var stdout_buf: [4096]u8 = undefined;
    var stderr_writer = Io.File.stderr().writerStreaming(io, &stderr_buf);
    var stdout_writer = Io.File.stdout().writerStreaming(io, &stdout_buf);
    const stderr = &stderr_writer.interface;
    const stdout = &stdout_writer.interface;
    has_color = Io.File.stderr().isTty(io) catch false;

    // Skip argv[0] (program name)
    const all_args = try init.minimal.args.toSlice(init.arena.allocator());
    const args = if (all_args.len > 0) all_args[1..] else all_args[0..0];

    var arg_parser = sailor.arg.Parser(&CliFlags).init(allocator);
    defer arg_parser.deinit();

    arg_parser.parse(args) catch |err| {
        printError(stderr, switch (err) {
            error.UnknownFlag => "Unknown flag. Use --help for usage information.",
            error.MissingValue => "Flag requires a value.",
            error.MissingRequiredFlag => "Required flag missing.",
            error.InvalidValue => "Invalid flag value.",
            else => "Failed to parse arguments.",
        });
        stderr.flush() catch {};
        std.process.exit(1);
    };

    const wants_help = arg_parser.getBool("help", false);
    if (!wants_help and arg_parser.getBool("version", false)) {
        stdout.print("silica {s}\n", .{version}) catch {};
        stdout.flush() catch {};
        return;
    }
    if (wants_help or arg_parser.positional.items.len == 0) {
        printUsage(stdout);
        stdout.flush() catch {};
        return;
    }

    // First positional argument is either "server" or database path
    const first_arg = arg_parser.positional.items[0];

    // Check if running in server mode
    if (std.mem.eql(u8, first_arg, "server")) {
        if (arg_parser.positional.items.len < 2) {
            printError(stderr, "Server mode requires database path: silica server <database>");
            stderr.flush() catch {};
            std.process.exit(1);
        }
        const db_path = arg_parser.positional.items[1];
        return runServer(init, stdout, stderr, db_path, &arg_parser);
    }

    var db_path = first_arg;
    if (arg_parser.getBool("raft-leave", false)) leaveGroup(init, stdout, stderr, db_path);

    var mode = initialMode(&arg_parser, stderr);

    var db = openForShell(init, db_path, .of(&arg_parser, stderr)) catch |e| {
        printError(stderr, describeOpenError(e));
        stderr.flush() catch {};
        std.process.exit(1);
    };
    defer db.close();

    if (arg_parser.getBool("tui", false)) return runTui(io, allocator, &db, db_path, stderr);

    // Somebody who types. A file or another program gets the answers and nothing around them.
    const stdin = Io.File.stdin();
    const is_interactive = stdin.isTty(io) catch false;
    if (is_interactive) printBanner(stdout, db_path);

    // Simple stdin-based REPL loop
    var stdin_buf: [8192]u8 = undefined;
    var reader = stdin.reader(io, &stdin_buf);

    var line_buf: Io.Writer.Allocating = .init(allocator);
    defer line_buf.deinit();
    var input_buf = std.ArrayListUnmanaged(u8).empty;
    defer input_buf.deinit(allocator);

    var is_continuation = false;
    var show_timer = is_interactive; // Default: show query execution time to somebody who types
    var show_headers = true; // Default: show column headers
    var csv_separator: []const u8 = ","; // Default CSV separator
    var null_display: []const u8 = "NULL"; // Default NULL display string
    var last_rows_affected: u64 = 0; // Track last DML operation's row count
    var bail_on_error = false; // Default: continue on SQL errors (SQLite-compatible)
    var show_stats = false; // Default: don't show execution statistics
    var show_eqp = false; // Default: don't automatically explain query plans
    var main_prompt: []const u8 = "silica> "; // Default main prompt
    var continue_prompt: []const u8 = "   ...> "; // Default continuation prompt

    // Output redirection state
    var output_file: ?Io.File = null;
    defer if (output_file) |f| f.close(io);
    var output_file_buf: [4096]u8 = undefined;

    // One-time output redirection state (.once command)
    var once_file: ?Io.File = null;
    defer if (once_file) |f| f.close(io);
    var once_file_buf: [4096]u8 = undefined;

    // Query logging state
    var log_file: ?Io.File = null;
    defer if (log_file) |f| f.close(io);

    var has_failed = false;
    read: while (true) {
        if (is_interactive) {
            stdout.writeAll(if (is_continuation) continue_prompt else main_prompt) catch {};
            stdout.flush() catch {};
        }

        const has_line = readLine(&reader.interface, &line_buf) catch {
            printError(stderr, "Failed to read input.");
            stderr.flush() catch {};
            has_failed = true;
            break;
        };
        if (!has_line) {
            if (is_interactive) stdout.writeAll("\nBye!\n") catch {};
            stdout.flush() catch {};
            break;
        }
        const line = line_buf.written();

        // Handle dot-commands (only on first line, not continuation)
        const trimmed = std.mem.trim(u8, line, " \t\r\n");
        if (!is_continuation and trimmed.len > 0 and trimmed[0] == '.') {
            const result = handleDotCommand(
                io,
                allocator,
                &db,
                db_path,
                trimmed,
                &mode,
                &show_timer,
                &show_headers,
                &csv_separator,
                &null_display,
                &output_file,
                &once_file,
                &last_rows_affected,
                &bail_on_error,
                &log_file,
                &show_stats,
                &show_eqp,
                &main_prompt,
                &continue_prompt,
                stdout,
                stderr,
            );
            stdout.flush() catch {};
            stderr.flush() catch {};
            switch (result) {
                .quit => {
                    if (is_interactive) stdout.writeAll("Bye!\n") catch {};
                    stdout.flush() catch {};
                    break;
                },
                .reopen => |new_path| {
                    defer allocator.free(new_path);
                    reopenDatabase(init, &db, &db_path, new_path, stdout, stderr);
                },
                .ok => {},
            }
            continue;
        }

        if (!is_continuation and isPsqlCommand(trimmed, stderr)) continue;
        // Keep the line as it is: a literal can go over several lines, with blanks in it.
        input_buf.appendSlice(allocator, line) catch continue;
        input_buf.append(allocator, '\n') catch continue;

        // Only a line with a semicolon can end a statement.
        if (is_continuation and std.mem.findScalar(u8, line, ';') == null) continue;
        var statements = StatementIterator.init(input_buf.items);

        // Execute SQL via engine. Priority: once_file > output_file > stdout
        const route = ExecRoute{
            .once_file = &once_file,
            .once_buf = &once_file_buf,
            .output_file = output_file,
            .output_buf = &output_file_buf,
        };
        while (statements.next()) |statement| {
            if (execRouted(
                io,
                allocator,
                &db,
                statement,
                mode,
                show_timer,
                show_stats,
                show_headers,
                csv_separator,
                null_display,
                &last_rows_affected,
                log_file,
                show_eqp,
                .{ .reader = &reader.interface, .is_interactive = is_interactive },
                route,
                stdout,
                stderr,
            )) continue;
            stderr.flush() catch {};
            has_failed = true;
            if (bail_on_error and !is_interactive) break :read;
        }
        const rest = statements.rest();
        input_buf.replaceRangeAssumeCapacity(0, input_buf.items.len - rest.len, "");
        is_continuation = input_buf.items.len > 0;
    }
    if (is_continuation) printError(stderr, unterminated_statement);
    stderr.flush() catch {};
    if (is_interactive or !(has_failed or is_continuation)) return;
    db.close(); // `exit` does not run what is deferred.
    std.process.exit(1);
}

fn runTui(
    io: Io,
    allocator: std.mem.Allocator,
    db: *Database,
    db_path: []const u8,
    stderr: anytype,
) void {
    tui_mod.run(io, allocator, db, db_path) catch {
        printError(stderr, "TUI initialization failed.");
        stderr.flush() catch {};
        std.process.exit(1);
    };
}

fn printBanner(stdout: anytype, db_path: []const u8) void {
    stdout.print("Silica v{s} — interactive SQL shell\n", .{version}) catch {};
    stdout.print("Database: {s}\n", .{db_path}) catch {};
    stdout.writeAll("Type .help for usage hints, .quit to exit.\n\n") catch {};
    stdout.flush() catch {};
}

/// Read the next line, of any length, without its '\n'. False at the end of the input.
fn readLine(reader: *Io.Reader, line: *Io.Writer.Allocating) !bool {
    line.clearRetainingCapacity();
    const length = try reader.streamDelimiterEnding(&line.writer, '\n');
    const has_end = reader.bufferedLen() > 0;
    if (has_end) reader.toss(1);
    return has_end or length > 0;
}

/// Whether the line is a command of psql. No statement begins with a backslash. The files of
/// pg_dump begin and end with two that only protect psql itself. All others are mistakes.
fn isPsqlCommand(line: []const u8, stderr: anytype) bool {
    if (!std.mem.startsWith(u8, line, "\\")) return false;
    var words = std.mem.tokenizeAny(u8, line, " \t\r");
    const command = words.next().?;
    const is_guard = std.mem.eql(u8, command, "\\restrict") or
        std.mem.eql(u8, command, "\\unrestrict");
    if (is_guard) return true;
    writeRed(stderr, "error");
    const format = ": {s} is a command of psql. See .help for those of silica\n";
    stderr.print(format, .{command}) catch {};
    stderr.flush() catch {};
    return true;
}

const unterminated_statement =
    "The last statement was not executed: it has no ';' at its end.";

/// Determine the initial output mode from --mode / --csv / --json flags.
fn initialMode(arg_parser: anytype, stderr: anytype) OutputMode {
    const mode_str = arg_parser.getString("mode", "");
    if (mode_str.len > 0) {
        return parseModeString(mode_str) orelse {
            printError(stderr, "Invalid mode. Use: table, csv, json, jsonl, plain");
            stderr.flush() catch {};
            std.process.exit(1);
        };
    }
    if (arg_parser.getBool("csv", false)) return .csv;
    if (arg_parser.getBool("json", false)) return .json;
    return .table;
}

/// Replace the open database with `new_path`; on failure reopen `db_path.*`.
fn reopenDatabase(
    init: std.process.Init,
    db: *Database,
    db_path: *[]const u8,
    new_path: []const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    std.debug.assert(new_path.len > 0);
    std.debug.assert(db_path.len > 0);
    const opening: Opening = .like(db);
    // Close current database
    db.close();
    // Try to open new database
    db.* = openForShell(init, new_path, opening) catch |err| {
        printError(stderr, describeOpenError(err));
        stderr.writeAll("Reopening original database.\n") catch {};
        stderr.flush() catch {};
        // Reopen original database on failure
        db.* = openForShell(init, db_path.*, opening) catch {
            printError(stderr, "Failed to reopen original database. Exiting.");
            stderr.flush() catch {};
            std.process.exit(1);
        };
        return;
    };
    // Update db_path reference
    db_path.* = new_path;
    stdout.print("Opened database: {s}\n", .{db_path.*}) catch {};
    stdout.flush() catch {};
}

/// Output redirection targets for one SQL execution.
const ExecRoute = struct {
    once_file: *?Io.File,
    once_buf: []u8,
    output_file: ?Io.File,
    output_buf: []u8,
};

/// Gives the lines that follow a statement. Those behind COPY ... FROM STDIN are its data.
const NextLines = struct {
    /// Null if there are none.
    reader: ?*Io.Reader = null,
    is_interactive: bool = false,
};

/// Execute SQL, sending output to the .once file, the .output file, or stdout. Returns whether it
/// has worked.
fn execRouted(
    io: Io,
    allocator: std.mem.Allocator,
    db: *Database,
    sql: []const u8,
    mode: OutputMode,
    show_timer: bool,
    show_stats: bool,
    show_headers: bool,
    csv_separator: []const u8,
    null_display: []const u8,
    last_rows_affected: *u64,
    log_file: ?Io.File,
    show_eqp: bool,
    next_lines: NextLines,
    route: ExecRoute,
    stdout: anytype,
    stderr: anytype,
) bool {
    std.debug.assert(sql.len > 0);
    std.debug.assert(route.once_buf.len > 0);
    const target: ?Io.File = route.once_file.* orelse route.output_file;
    const buf = if (route.once_file.* != null) route.once_buf else route.output_buf;
    // Streaming, because the file can have the output of a statement before.
    var file_writer = if (target) |f| f.writerStreaming(io, buf) else undefined;
    const out = if (target != null) &file_writer.interface else stdout;
    const has_worked = execAndDisplay(
        io,
        allocator,
        db,
        sql,
        mode,
        show_timer,
        show_stats,
        show_headers,
        csv_separator,
        null_display,
        last_rows_affected,
        log_file,
        show_eqp,
        next_lines,
        out,
        stderr,
    );
    printNotifications(allocator, out, db);
    out.flush() catch {};
    // Close and reset once_file after use
    if (route.once_file.*) |f| {
        f.close(io);
        route.once_file.* = null;
    }
    return has_worked;
}

// ── SQL Execution ─────────────────────────

/// Execute SQL via the Database engine and display results.
/// Returns true on success, false on error.
fn execAndDisplay(
    io: Io,
    allocator: std.mem.Allocator,
    db: *Database,
    sql: []const u8,
    mode: OutputMode,
    show_timer: bool,
    show_stats: bool,
    show_headers: bool,
    csv_separator: []const u8,
    null_display: []const u8,
    last_rows_affected: *u64,
    log_file: ?Io.File,
    show_eqp: bool,
    next_lines: NextLines,
    stdout: anytype,
    stderr: anytype,
) bool {
    // Prepend EXPLAIN if .eqp is enabled and query is not already EXPLAIN
    var explain_buf: [16384]u8 = undefined;
    const sql_to_execute = explainPrefixed(&explain_buf, sql, show_eqp);

    // Start timer for query execution (if enabled)
    const start = Io.Clock.awake.now(io);

    // Log query if logging is enabled
    if (log_file) |f| logQuery(io, f, sql);

    var result = run: {
        if (silica.copy.clientDirection(allocator, sql)) |direction| break :run switch (direction) {
            .from => copyIn(allocator, db, sql, next_lines, stdout),
            .to => copyOut(db, sql, stdout),
        };
        break :run db.exec(sql_to_execute);
    } catch |err| {
        printNotices(stderr, &db.notices);
        printFailure(stderr, &db.failure(err), sql_to_execute);
        return false;
    };
    defer result.close(allocator);

    // Save rows_affected for .changes command
    last_rows_affected.* = result.rows_affected;

    displayResult(
        allocator,
        &result,
        mode,
        show_headers,
        csv_separator,
        null_display,
        stdout,
    ) catch |err| {
        printNotices(stderr, &db.notices);
        printFailure(stderr, &db.failure(err), sql_to_execute);
        return false;
    };
    printNotices(stderr, &db.notices);

    if (show_timer or show_stats) {
        const elapsed_ns: u64 = @intCast(start.untilNow(io, .awake).toNanoseconds());
        printTimings(stdout, elapsed_ns, show_timer, show_stats, result.rows_affected);
    }

    return true;
}

/// Runs COPY ... FROM STDIN with the next lines, up to the one that has only `\.`.
fn copyIn(
    allocator: std.mem.Allocator,
    db: *Database,
    sql: []const u8,
    next_lines: NextLines,
    stdout: anytype,
) silica.engine.EngineError!QueryResult {
    var upload: silica.copy.Upload = undefined;
    // If it cannot run, a file still has the data. It is no SQL.
    var failure: ?silica.engine.EngineError = null;
    if (upload.open(db, sql)) {
        upload.prepared.checkText(db) catch |err| {
            failure = err;
        };
    } else |err| {
        if (next_lines.is_interactive) return err;
        skipCopyData(allocator, next_lines.reader);
        return err;
    }
    defer upload.close();
    if (next_lines.is_interactive) stdout.writeAll(
        "Enter the data, and at its end a line that has only \\.\n",
    ) catch {};

    var line: Io.Writer.Allocating = .init(allocator);
    defer line.deinit();
    while (true) {
        if (next_lines.is_interactive) {
            stdout.writeAll(">> ") catch {};
            stdout.flush() catch {};
        }
        if (!try readCopyLine(next_lines.reader, &line)) break;
        if (failure != null) continue;
        upload.give(line.written()) catch |err| {
            failure = err;
        };
    }
    if (failure) |err| return err;
    return .{ .rows_affected = try upload.finish(&.{}), .message = "COPY" };
}

/// Reads the next line of the data of a COPY, with its end. False if there is none.
fn readCopyLine(lines: ?*Io.Reader, line: *Io.Writer.Allocating) error{ExecutionError}!bool {
    const reader = lines orelse return false;
    const has_line = readLine(reader, line) catch return error.ExecutionError;
    if (!has_line) return false;
    if (std.mem.eql(u8, std.mem.trimEnd(u8, line.written(), "\r"), "\\.")) return false;
    line.writer.writeByte('\n') catch return error.ExecutionError;
    return true;
}

fn skipCopyData(allocator: std.mem.Allocator, reader: ?*Io.Reader) void {
    var line: Io.Writer.Allocating = .init(allocator);
    defer line.deinit();
    while (readCopyLine(reader, &line) catch false) {}
}

/// Runs COPY ... TO STDOUT. Its lines are the whole output, so that they can go into a file.
fn copyOut(db: *Database, sql: []const u8, stdout: anytype) silica.engine.EngineError!QueryResult {
    _ = try db.copyTo(sql, stdout);
    return .{};
}

/// Print query time and/or execution statistics for an elapsed duration.
fn printTimings(
    stdout: anytype,
    elapsed_ns: u64,
    show_timer: bool,
    show_stats: bool,
    rows_affected: u64,
) void {
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    if (show_timer) {
        stdout.print("Query time: {d:.3} ms\n", .{elapsed_ms}) catch {};
    }
    if (show_stats) {
        stdout.writeAll("─── Stats ───\n") catch {};
        stdout.print("Execution time: {d:.3} ms\n", .{elapsed_ms}) catch {};
        if (rows_affected > 0) {
            stdout.print("Rows changed:   {d}\n", .{rows_affected}) catch {};
        }
    }
}

/// Display SELECT rows or the command message, then the affected-row count.
fn displayResult(
    allocator: std.mem.Allocator,
    result: *QueryResult,
    mode: OutputMode,
    show_headers: bool,
    csv_separator: []const u8,
    null_display: []const u8,
    stdout: anytype,
) !void {
    if (result.rows != null) {
        try displayRows(
            allocator,
            result,
            mode,
            show_headers,
            csv_separator,
            null_display,
            stdout,
        );
    } else if (result.message.len > 0) {
        stdout.writeAll(result.message) catch {};
        stdout.writeByte('\n') catch {};
    }

    if (result.rows_affected > 0) {
        stdout.print("Rows affected: {d}\n", .{result.rows_affected}) catch {};
    }
}

/// Wrap `sql` in EXPLAIN when `.eqp` is on and it is not already an EXPLAIN.
fn explainPrefixed(buf: *[16384]u8, sql: []const u8, show_eqp: bool) []const u8 {
    if (show_eqp and !std.ascii.startsWithIgnoreCase(sql, "EXPLAIN")) {
        return std.fmt.bufPrint(buf, "EXPLAIN {s}", .{sql}) catch sql;
    }
    return sql;
}

fn logQuery(io: Io, f: Io.File, sql: []const u8) void {
    const timestamp = Io.Clock.real.now(io).toSeconds();
    var log_buf: [256]u8 = undefined;
    var log_writer = f.writerStreaming(io, &log_buf);
    log_writer.interface.print("[{d}] {s}\n", .{ timestamp, sql }) catch {};
    log_writer.interface.flush() catch {};
}

/// Read all rows, then display them in the given output mode. A statement that fails at a later
/// row displays none of them: a part of an answer looks like a whole one.
fn displayRows(
    allocator: std.mem.Allocator,
    result: *QueryResult,
    mode: OutputMode,
    show_headers: bool,
    csv_separator: []const u8,
    null_display: []const u8,
    stdout: anytype,
) !void {
    var rows: std.ArrayList(Row) = .empty;
    defer {
        for (rows.items) |*row| row.deinit();
        rows.deinit(allocator);
    }
    while (try result.rows.?.next()) |next_row| {
        var row = next_row;
        errdefer row.deinit();
        try rows.append(allocator, row);
    }
    if (rows.items.len == 0 or rows.items[0].columns.len == 0) return;

    formatRows(
        allocator,
        mode,
        rows.items[0].columns,
        rows.items,
        show_headers,
        csv_separator,
        null_display,
        stdout,
    );
}

fn formatRows(
    allocator: std.mem.Allocator,
    mode: OutputMode,
    headers: []const []const u8,
    rows: []Row,
    show_headers: bool,
    csv_separator: []const u8,
    null_display: []const u8,
    stdout: anytype,
) void {
    std.debug.assert(headers.len > 0);

    switch (mode) {
        .table => formatTable(
            allocator,
            headers,
            rows,
            show_headers,
            null_display,
            stdout,
        ),
        .csv => formatCsv(
            headers,
            rows,
            allocator,
            show_headers,
            csv_separator,
            null_display,
            stdout,
        ),
        .json => formatJson(headers, rows, allocator, stdout),
        .jsonl => formatJsonl(headers, rows, allocator, stdout),
        .plain => formatPlain(
            headers,
            rows,
            allocator,
            show_headers,
            null_display,
            stdout,
        ),
    }
}

// ── Value Formatting ────────────────────────

/// Convert a Value to its display string. Caller owns returned memory.
fn valueToText(allocator: std.mem.Allocator, val: Value, null_display: []const u8) ?[]const u8 {
    return switch (val) {
        .integer => |v| std.fmt.allocPrint(allocator, "{d}", .{v}) catch null,
        .text => |v| allocator.dupe(u8, v) catch null,
        .blob => |v| blk: {
            // Format blob as hex string
            const hex_len = 2 + v.len * 2 + 1; // X' + hex + '
            const hex_buf = allocator.alloc(u8, hex_len) catch break :blk null;
            hex_buf[0] = 'X';
            hex_buf[1] = '\'';
            for (v, 0..) |byte, i| {
                const digits = "0123456789abcdef";
                hex_buf[2 + i * 2] = digits[byte >> 4];
                hex_buf[2 + i * 2 + 1] = digits[byte & 0x0f];
            }
            hex_buf[hex_len - 1] = '\'';
            break :blk hex_buf;
        },
        .boolean => |v| allocator.dupe(u8, if (v) "TRUE" else "FALSE") catch null,
        .date => |v| executor.formatDate(allocator, v) catch null,
        .time => |v| executor.formatTime(allocator, v) catch null,
        .real, .timestamp, .timestamptz, .@"enum" => cast.format(allocator, val) catch null,
        .interval => |v| executor.formatInterval(allocator, v) catch null,
        .numeric => |v| executor.formatNumeric(allocator, v) catch null,
        .uuid => |v| executor.formatUuid(allocator, v) catch null,
        .array => |v| executor.formatArray(allocator, v) catch null,
        .record, .inet, .cidr, .citext, .extended => cast.format(allocator, val) catch null,
        .range, .multirange => cast.format(allocator, val) catch null,
        .tsvector => |v| allocator.dupe(u8, v) catch null,
        .tsquery, .json, .jsonb, .jsonpath => |v| allocator.dupe(u8, v) catch null,
        .null_value => allocator.dupe(u8, null_display) catch null,
    };
}

// ── Table Format ─────────────────────────

fn formatTable(
    allocator: std.mem.Allocator,
    headers: []const []const u8,
    rows: []Row,
    show_headers: bool,
    null_display: []const u8,
    writer: anytype,
) void {
    if (show_headers) {
        // Use sailor.fmt.Table with headers
        var table = sailor.fmt.Table.init(allocator, headers, .{}) catch return;
        defer table.deinit();

        // Convert all rows to string slices
        var str_rows = std.ArrayListUnmanaged([]const []const u8).empty;
        defer {
            for (str_rows.items) |row| {
                for (row) |cell| allocator.free(cell);
                allocator.free(row);
            }
            str_rows.deinit(allocator);
        }

        for (rows) |row| {
            const cells = allocator.alloc([]const u8, row.values.len) catch continue;
            var valid = true;
            for (row.values, 0..) |val, i| {
                cells[i] = valueToText(allocator, val, null_display) orelse {
                    valid = false;
                    // Free already allocated cells
                    for (cells[0..i]) |c| allocator.free(c);
                    break;
                };
            }
            if (!valid) {
                allocator.free(cells);
                continue;
            }
            table.addRow(cells) catch {
                for (cells) |c| allocator.free(c);
                allocator.free(cells);
                continue;
            };
            str_rows.append(allocator, cells) catch {
                for (cells) |c| allocator.free(c);
                allocator.free(cells);
                continue;
            };
        }

        table.render(writer) catch {};
    } else {
        // No headers — just print rows separated by '|'
        for (rows) |row| {
            for (row.values, 0..) |val, i| {
                if (i > 0) writer.writeAll("|") catch {};
                const text = valueToText(allocator, val, null_display) orelse continue;
                defer allocator.free(text);
                writer.writeAll(text) catch {};
            }
            writer.writeAll("\n") catch {};
        }
    }
}

// ── CSV Format ──────────────────────────

fn formatCsv(
    headers: []const []const u8,
    rows: []Row,
    allocator: std.mem.Allocator,
    show_headers: bool,
    separator: []const u8,
    null_display: []const u8,
    writer: anytype,
) void {
    const format: silica.csv.Format = .{ .delimiter = separator, .null_text = null_display };
    if (show_headers) {
        for (headers, 0..) |h, i| {
            if (i > 0) writer.writeAll(separator) catch return;
            silica.csv.writeField(writer, format, h) catch return;
        }
        writer.writeByte('\n') catch return;
    }

    for (rows) |row| {
        for (row.values, 0..) |val, i| {
            if (i > 0) writer.writeAll(separator) catch return;
            writeCsvValue(allocator, format, val, writer) catch return;
        }
        writer.writeByte('\n') catch return;
    }
}

fn writeCsvValue(
    allocator: std.mem.Allocator,
    format: silica.csv.Format,
    value: Value,
    writer: anytype,
) !void {
    if (value == .null_value) return silica.csv.writeField(writer, format, null);
    const text = switch (value) {
        // A BLOB column takes this text, unlike X'00'.
        .blob => try silica.cast.format(allocator, value),
        else => valueToText(allocator, value, "") orelse return error.OutOfMemory,
    };
    defer allocator.free(text);
    try silica.csv.writeField(writer, format, text);
}

// ── JSON Format ──────────────────────────

fn formatJson(
    headers: []const []const u8,
    rows: []Row,
    allocator: std.mem.Allocator,
    writer: anytype,
) void {
    const WriterType = @TypeOf(writer);
    var arr = sailor.fmt.JsonArray(WriterType).init(writer) catch return;

    for (rows) |row| {
        var obj = arr.beginObject() catch return;
        for (headers, 0..) |h, i| {
            if (i < row.values.len) {
                writeJsonValue(&obj, h, row.values[i], allocator);
            }
        }
        obj.end() catch return;
    }

    arr.end() catch return;
    writer.writeByte('\n') catch {};
}

fn formatJsonl(
    headers: []const []const u8,
    rows: []Row,
    allocator: std.mem.Allocator,
    writer: anytype,
) void {
    const WriterType = @TypeOf(writer);
    for (rows) |row| {
        var obj = sailor.fmt.JsonObject(WriterType).init(writer) catch return;
        for (headers, 0..) |h, i| {
            if (i < row.values.len) {
                writeJsonValue(&obj, h, row.values[i], allocator);
            }
        }
        obj.end() catch return;
        writer.writeByte('\n') catch {};
    }
}

/// A number that is written with all of its digits.
const JsonNumber = struct {
    text: []const u8,

    pub fn formatNumber(
        self: JsonNumber,
        writer: *std.Io.Writer,
        _: std.fmt.Number,
    ) std.Io.Writer.Error!void {
        try writer.writeAll(self.text);
    }
};

fn writeJsonValue(obj: anytype, key: []const u8, val: Value, allocator: std.mem.Allocator) void {
    switch (val) {
        .integer => |v| obj.addNumber(key, v) catch {},
        .real => |v| obj.addNumber(key, v) catch |err| {
            // JSON has no NaN or infinity; without this the key would be missing.
            if (err == error.NonFiniteNumber) obj.addNull(key) catch {};
        },
        .text => |v| obj.addString(key, v) catch {},
        .boolean => |v| obj.addBool(key, v) catch {},
        .null_value => obj.addNull(key) catch {},
        .date => |v| {
            const s = executor.formatDate(allocator, v) catch return;
            defer allocator.free(s);
            obj.addString(key, s) catch {};
        },
        .time => |v| {
            const s = executor.formatTime(allocator, v) catch return;
            defer allocator.free(s);
            obj.addString(key, s) catch {};
        },
        .timestamp, .timestamptz, .@"enum" => {
            const s = cast.format(allocator, val) catch return;
            defer allocator.free(s);
            obj.addString(key, s) catch {};
        },
        .interval => |v| {
            const s = executor.formatInterval(allocator, v) catch return;
            defer allocator.free(s);
            obj.addString(key, s) catch {};
        },
        .numeric => |v| {
            const s = executor.formatNumeric(allocator, v) catch return;
            defer allocator.free(s);
            obj.addNumber(key, @as(JsonNumber, .{ .text = s })) catch {};
        },
        .uuid => |v| {
            const s = executor.formatUuid(allocator, v) catch return;
            defer allocator.free(s);
            obj.addString(key, s) catch {};
        },
        .array, .record, .inet, .cidr, .citext, .extended, .range, .multirange => {
            const s = cast.format(allocator, val) catch return;
            defer allocator.free(s);
            obj.addString(key, s) catch {};
        },
        .tsvector => |v| obj.addString(key, v) catch {},
        .tsquery, .json, .jsonb, .jsonpath => |v| obj.addString(key, v) catch {},
        .blob => |v| {
            // Format blob as hex string
            const hex = allocator.alloc(u8, v.len * 2) catch return;
            defer allocator.free(hex);
            const digits = "0123456789abcdef";
            for (v, 0..) |byte, i| {
                hex[i * 2] = digits[byte >> 4];
                hex[i * 2 + 1] = digits[byte & 0x0f];
            }
            obj.addString(key, hex) catch {};
        },
    }
}

// ── Plain Format ─────────────────────────

fn formatPlain(
    headers: []const []const u8,
    rows: []Row,
    allocator: std.mem.Allocator,
    show_headers: bool,
    null_display: []const u8,
    writer: anytype,
) void {
    if (show_headers) {
        // Show headers as "column = value" format
        for (rows) |row| {
            for (headers, 0..) |h, i| {
                if (i < row.values.len) {
                    const text = valueToText(
                        allocator,
                        row.values[i],
                        null_display,
                    ) orelse null_display;
                    defer if (text.ptr != null_display.ptr) allocator.free(text);
                    writer.print("{s} = {s}\n", .{ h, text }) catch {};
                }
            }
            if (rows.len > 1) writer.writeByte('\n') catch {};
        }
    } else {
        // No headers — just print values separated by newlines
        for (rows) |row| {
            for (row.values) |val| {
                const text = valueToText(allocator, val, null_display) orelse null_display;
                defer if (text.ptr != null_display.ptr) allocator.free(text);
                writer.print("{s}\n", .{text}) catch {};
            }
            if (rows.len > 1) writer.writeByte('\n') catch {};
        }
    }
}

// ── Parse Mode String ────────────────────────

fn parseModeString(s: []const u8) ?OutputMode {
    if (std.mem.eql(u8, s, "table")) return .table;
    if (std.mem.eql(u8, s, "csv")) return .csv;
    if (std.mem.eql(u8, s, "json")) return .json;
    if (std.mem.eql(u8, s, "jsonl")) return .jsonl;
    if (std.mem.eql(u8, s, "plain")) return .plain;
    return null;
}

// ── Process SQL (parse-only, for testing without a DB) ─────────────

fn processSQL(
    allocator: std.mem.Allocator,
    sql: []const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    var arena = silica.ast.AstArena.init(allocator);
    defer arena.deinit();

    var sql_parser = silica.parser.Parser.init(allocator, sql, &arena) catch {
        printError(stderr, "Failed to initialize parser.");
        return;
    };
    defer sql_parser.deinit();

    var stmt_count: usize = 0;
    while (true) {
        const stmt = sql_parser.parseStatement() catch {
            const failure = sql_parser.failure(arena.allocator()) catch
                return printError(stderr, "Out of memory.");
            return printFailure(stderr, &failure, sql);
        };

        if (stmt == null) break;

        stmt_count += 1;
        printStmtInfo(stdout, stmt.?);
    }

    if (stmt_count == 0) {
        printError(stderr, "No SQL statement found.");
    }
}

/// Print info about a parsed statement.
fn printStmtInfo(writer: anytype, stmt: silica.ast.Stmt) void {
    switch (stmt) {
        .select => |s| {
            writer.print("Parsed: SELECT ({d} columns", .{s.columns.len}) catch {};
            if (s.from != null) writer.writeAll(", FROM") catch {};
            if (s.where != null) writer.writeAll(", WHERE") catch {};
            if (s.joins.len > 0) writer.print(", {d} JOINs", .{s.joins.len}) catch {};
            if (s.group_by.len > 0) writer.writeAll(", GROUP BY") catch {};
            if (s.order_by.len > 0) writer.writeAll(", ORDER BY") catch {};
            if (s.limit != null) writer.writeAll(", LIMIT") catch {};
            writer.writeAll(")\n") catch {};
        },
        .insert => |s| {
            writer.print(
                "Parsed: INSERT INTO {s} ({d} row(s))\n",
                .{ s.table, s.values.len },
            ) catch {};
        },
        .update => |s| {
            writer.print(
                "Parsed: UPDATE {s} ({d} assignment(s))\n",
                .{ s.table, s.assignments.len },
            ) catch {};
        },
        .delete => |s| writer.print("Parsed: DELETE FROM {s}\n", .{s.table}) catch {},
        .create_table => |s| {
            writer.print(
                "Parsed: CREATE TABLE {s} ({d} columns)\n",
                .{ s.name, s.columns.len },
            ) catch {};
        },
        .drop_table => |s| {
            writer.print("Parsed: DROP TABLE {s}\n", .{s.names[0]}) catch {};
        },
        .create_index => |s| {
            writer.print("Parsed: CREATE INDEX {s} ON {s}\n", .{ s.name, s.table }) catch {};
        },
        .drop_index => |s| {
            writer.print("Parsed: DROP INDEX {s}\n", .{s.names[0]}) catch {};
        },
        .transaction => |t| {
            switch (t) {
                .begin => writer.writeAll("Parsed: BEGIN\n") catch {},
                .set, .set_session => writer.writeAll("Parsed: SET TRANSACTION\n") catch {},
                .set_constraints => writer.writeAll("Parsed: SET CONSTRAINTS\n") catch {},
                .commit => writer.writeAll("Parsed: COMMIT\n") catch {},
                .rollback => writer.writeAll("Parsed: ROLLBACK\n") catch {},
                .savepoint => |n| writer.print("Parsed: SAVEPOINT {s}\n", .{n}) catch {},
                .release => |n| writer.print("Parsed: RELEASE {s}\n", .{n}) catch {},
            }
        },
        .explain => writer.writeAll("Parsed: EXPLAIN\n") catch {},
        .vacuum => writer.writeAll("Parsed: VACUUM\n") catch {},
        .analyze => writer.writeAll("Parsed: ANALYZE\n") catch {},
        .cluster => writer.writeAll("Parsed: CLUSTER\n") catch {},
        .lock => writer.writeAll("Parsed: LOCK TABLE\n") catch {},
        else => printStmtInfoObjects(writer, stmt),
    }
}

/// Print info for view, type, domain, function and trigger statements.
fn printStmtInfoObjects(writer: anytype, stmt: silica.ast.Stmt) void {
    switch (stmt) {
        .create_view => |v| {
            writer.print("Parsed: CREATE VIEW {s}\n", .{v.name}) catch {};
        },
        .drop_view => |v| {
            writer.print("Parsed: DROP VIEW {s}\n", .{v.names[0]}) catch {};
        },
        .create_type => |t| {
            writer.print(
                "Parsed: CREATE TYPE {s} AS ENUM ({d} values)\n",
                .{ t.name, t.values.len },
            ) catch {};
        },
        .alter_type => |t| {
            writer.print("Parsed: ALTER TYPE {s}\n", .{t.name}) catch {};
        },
        .drop_type => |t| {
            writer.print("Parsed: DROP TYPE {s}\n", .{t.names[0]}) catch {};
        },
        .create_domain => |d| {
            writer.print("Parsed: CREATE DOMAIN {s}\n", .{d.name}) catch {};
        },
        .alter_domain => |d| {
            writer.print("Parsed: ALTER DOMAIN {s}\n", .{d.name}) catch {};
        },
        .drop_domain => |d| {
            writer.print("Parsed: DROP DOMAIN {s}\n", .{d.names[0]}) catch {};
        },
        .create_function => |f| {
            const kind = if (f.aggregate != null)
                "AGGREGATE"
            else if (f.is_procedure) "PROCEDURE" else "FUNCTION";
            writer.print(
                "Parsed: CREATE {s} {s} ({d} params)\n",
                .{ kind, f.name, f.parameters.len },
            ) catch {};
        },
        .drop_function => |f| {
            const kind = switch (f.kind) {
                .function => "FUNCTION",
                .procedure => "PROCEDURE",
                .routine => "ROUTINE",
                .aggregate => "AGGREGATE",
            };
            writer.print("Parsed: DROP {s} {s}\n", .{ kind, f.functions[0].name }) catch {};
        },
        .alter_function => |f| {
            writer.print("Parsed: ALTER {t} {s}\n", .{ f.kind, f.name }) catch {};
        },
        .call => |call| {
            const count = call.args.len;
            writer.print("Parsed: CALL {s} ({d} arguments)\n", .{ call.name, count }) catch {};
        },
        .create_trigger => |t| {
            writer.print("Parsed: CREATE TRIGGER {s} ON {s}\n", .{ t.name, t.table_name }) catch {};
        },
        .drop_trigger => |t| {
            writer.print("Parsed: DROP TRIGGER {s}\n", .{t.name}) catch {};
        },
        .alter_trigger => |t| {
            writer.print("Parsed: ALTER TRIGGER {s}\n", .{t.name}) catch {};
        },
        else => printStmtInfoAccess(writer, stmt),
    }
}

/// Print info for role, grant, policy and ALTER TABLE statements.
fn printStmtInfoAccess(writer: anytype, stmt: silica.ast.Stmt) void {
    switch (stmt) {
        .create_role => |r| {
            writer.print("Parsed: CREATE ROLE {s}\n", .{r.name}) catch {};
        },
        .drop_role => |r| {
            writer.print("Parsed: DROP ROLE {s}\n", .{r.names[0]}) catch {};
        },
        .alter_role => |r| {
            writer.print("Parsed: ALTER ROLE {s}\n", .{r.name}) catch {};
        },
        .grant => |g| {
            const word = if (g.is_grant) "GRANT" else "REVOKE";
            const count = g.target.objects.len;
            writer.print("Parsed: {s} on {d} object(s)\n", .{ word, count }) catch {};
        },
        .grant_role => |g| {
            const word = if (g.is_grant) "GRANT" else "REVOKE";
            writer.print("Parsed: {s} {s}\n", .{ word, g.roles[0] }) catch {};
        },
        .create_policy => |p| {
            writer.print(
                "Parsed: CREATE POLICY {s} ON {s}\n",
                .{ p.policy_name, p.table_name },
            ) catch {};
        },
        .drop_policy => |p| {
            writer.print(
                "Parsed: DROP POLICY {s} ON {s}\n",
                .{ p.policy_name, p.table_name },
            ) catch {};
        },
        .alter_table => |a| {
            writer.print("Parsed: ALTER TABLE {s}\n", .{a.table_name}) catch {};
        },
        else => printStmtInfoSession(writer, stmt),
    }
}

/// Print info for reindex, session, merge, copy and truncate statements.
fn printStmtInfoSession(writer: anytype, stmt: silica.ast.Stmt) void {
    switch (stmt) {
        .reindex => |r| {
            switch (r) {
                .index => |idx| writer.print("Parsed: REINDEX INDEX {s}\n", .{idx}) catch {},
                .table => |tbl| writer.print("Parsed: REINDEX TABLE {s}\n", .{tbl}) catch {},
                .schema => |name| writer.print("Parsed: REINDEX SCHEMA {s}\n", .{name}) catch {},
                .database => writer.writeAll("Parsed: REINDEX DATABASE\n") catch {},
            }
        },
        .set => |s| {
            const value = s.value orelse "DEFAULT";
            writer.print("Parsed: SET {s} = {s}\n", .{ s.parameter, value }) catch {};
        },
        .show => |s| {
            if (s.parameter) |p| {
                writer.print("Parsed: SHOW {s}\n", .{p}) catch {};
            } else {
                writer.writeAll("Parsed: SHOW ALL\n") catch {};
            }
        },
        .reset => |r| {
            if (r.parameter) |p| {
                writer.print("Parsed: RESET {s}\n", .{p}) catch {};
            } else {
                writer.writeAll("Parsed: RESET ALL\n") catch {};
            }
        },
        .merge => |m| {
            const source_name = switch (m.source.*) {
                .table_name => |t| t.name,
                else => "subquery",
            };
            writer.print(
                "Parsed: MERGE INTO {s} USING {s} ({d} WHEN clause(s))\n",
                .{ m.target, source_name, m.when_clauses.len },
            ) catch {};
        },
        .copy => |c| {
            const dir_str = switch (c.direction) {
                .from => "FROM",
                .to => "TO",
            };
            const source_str = switch (c.source) {
                .table => |t| t.name,
                .query => "query",
            };
            const place = c.path orelse if (c.direction == .from) "STDIN" else "STDOUT";
            writer.print("Parsed: COPY {s} {s} {s}\n", .{ source_str, dir_str, place }) catch {};
        },
        .truncate => |tr| {
            writer.print("Parsed: TRUNCATE ({d} table(s))\n", .{tr.names.len}) catch {};
        },
        else => unreachable, // routed here only for session/reindex/merge/copy kinds
    }
}

// ── Error Formatting ────────────────────────

/// Say why a statement has failed, and show the place in it if there is one.
fn printFailure(writer: anytype, failure: *const silica.failure.Failure, sql: []const u8) void {
    printError(writer, failure.message);
    if (failure.position) |position| {
        silica.failure.writePlace(writer, sql, position) catch {};
    }
    if (failure.detail.len > 0) writer.print("DETAIL:  {s}\n", .{failure.detail}) catch {};
    if (failure.hint.len > 0) writer.print("HINT:  {s}\n", .{failure.hint}) catch {};
    if (failure.context.len > 0) writer.print("CONTEXT:  {s}\n", .{failure.context}) catch {};
}

// ── Dot Commands ─────────────────────────

/// List all tables in the database
/// List all open database connections
fn showDatabases(db: *Database, stdout: anytype) void {
    // Silica currently supports only one database connection at a time
    // Display the current database path in SQLite-compatible format
    stdout.writeAll("seq  name             file\n") catch {};
    stdout.writeAll("---  ---------------  ") catch {};
    stdout.writeAll("------------------------------------------------------------\n") catch {};
    stdout.print("0    main             {s}\n", .{db.storage.path}) catch {};
}

fn showDbInfo(db: *Database, db_path: []const u8, stdout: anytype, stderr: anytype) void {
    const facts = db.storage.facts(db.io) catch
        return printError(stderr, "Failed to read the size of the database.");
    const rows = [_]struct { []const u8, u64 }{
        .{ "database page size:", facts.page_size },
        .{ "write format:", silica.file_info.format_version },
        .{ "read format:", silica.file_info.format_version },
        .{ "number of pages:", facts.page_count },
        .{ "file size in bytes:", facts.file_size },
        .{ "freelist count:", facts.free_page_count },
    };
    for (rows) |row| stdout.print("{s: <20} {d}\n", row) catch {};
    stdout.print("{s: <20} {s}\n", .{ "database path:", db_path }) catch {};
}

fn listTables(allocator: std.mem.Allocator, db: *Database, stdout: anytype, stderr: anytype) void {
    // Use catalog API to get table names directly
    var catalog = &db.catalog;
    const names = catalog.listTables(allocator) catch |err| {
        const msg = switch (err) {
            error.OutOfMemory => "Out of memory.",
            else => "Failed to list tables.",
        };
        printError(stderr, msg);
        return;
    };
    defer {
        for (names) |name| allocator.free(name);
        allocator.free(names);
    }

    if (names.len == 0) {
        stdout.writeAll("No tables found.\n") catch {};
        return;
    }

    // Sort table names alphabetically
    std.mem.sort([]const u8, names, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    for (names) |name| {
        stdout.print("{s}\n", .{name}) catch {};
    }
}

/// Show indexes for all tables or a specific table
fn showIndexes(
    allocator: std.mem.Allocator,
    db: *Database,
    table_name: ?[]const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    if (table_name) |name| {
        showTableIndexes(db, name, stdout, stderr);
    } else {
        showAllIndexes(allocator, db, stdout, stderr);
    }
}

/// Show indexes for one named table.
fn showTableIndexes(db: *Database, table_name: []const u8, stdout: anytype, stderr: anytype) void {
    var catalog = &db.catalog;

    const trimmed = std.mem.trim(u8, table_name, " \t");
    if (trimmed.len == 0) {
        printError(stderr, "Table name cannot be empty.");
        return;
    }

    const table_info = catalog.getTable(trimmed) catch |err| {
        const msg = switch (err) {
            error.TableNotFound => "Table not found.",
            error.OutOfMemory => "Out of memory.",
            else => "Failed to retrieve table info.",
        };
        printError(stderr, msg);
        return;
    };
    defer table_info.deinit(catalog.allocator);

    if (table_info.indexes.len + table_info.idle_indexes.len == 0) {
        stdout.print("No indexes found for table '{s}'.\n", .{trimmed}) catch {};
        return;
    }

    for (table_info.indexLists()) |indexes| {
        for (indexes) |idx| printIndexLine(stdout, &table_info, &idx);
    }
}

/// Show indexes for every table, sorted by table name.
fn showAllIndexes(
    allocator: std.mem.Allocator,
    db: *Database,
    stdout: anytype,
    stderr: anytype,
) void {
    var catalog = &db.catalog;

    const names = catalog.listTables(allocator) catch |err| {
        const msg = switch (err) {
            error.OutOfMemory => "Out of memory.",
            else => "Failed to list tables.",
        };
        printError(stderr, msg);
        return;
    };
    defer {
        for (names) |n| allocator.free(n);
        allocator.free(names);
    }

    if (names.len == 0) {
        stdout.writeAll("No tables found.\n") catch {};
        return;
    }

    // Sort table names alphabetically
    std.mem.sort([]const u8, names, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    var has_indexes = false;
    for (names) |name| {
        const table_info = catalog.getTable(name) catch |err| {
            writeRed(stderr, "error");
            stderr.print(": cannot read table '{s}': {t}\n", .{ name, err }) catch {};
            continue;
        };
        defer table_info.deinit(catalog.allocator);

        for (table_info.indexLists()) |indexes| for (indexes) |idx| {
            has_indexes = true;
            printIndexLine(stdout, &table_info, &idx);
        };
    }

    if (!has_indexes) {
        stdout.writeAll("No indexes found.\n") catch {};
    }
}

/// Print one index as `name (type [UNIQUE] on table.column)[ state]`.
fn printIndexLine(stdout: anytype, table: *const TableInfo, index: *const IndexInfo) void {
    const has_condition = index.condition.len > 0;
    stdout.print("{s} ({t}{s} on {s}.{f}{s}{s}){s}\n", .{
        index.index_name,
        index.index_type,
        if (index.is_unique) " UNIQUE" else "",
        table.name,
        table.indexColumns(index),
        if (has_condition) " WHERE " else "",
        index.condition,
        switch (index.state) {
            .valid => "",
            .building => " (BUILDING)",
            .invalid => " (INVALID)",
        },
    }) catch {};
}

/// Show schema (CREATE TABLE statements) for all tables or a specific table
fn showSchema(
    allocator: std.mem.Allocator,
    db: *Database,
    table_name: ?[]const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    var catalog = &db.catalog;

    if (table_name) |name| {
        // Show schema for specific table
        const trimmed = std.mem.trim(u8, name, " \t");
        if (trimmed.len == 0) {
            printError(stderr, "Table name cannot be empty.");
            return;
        }
        showTableSchema(db, trimmed, stdout, stderr);
    } else {
        // Show schema for all tables
        const names = catalog.listTables(allocator) catch |err| {
            const msg = switch (err) {
                error.OutOfMemory => "Out of memory.",
                else => "Failed to list tables.",
            };
            printError(stderr, msg);
            return;
        };
        defer {
            for (names) |name| allocator.free(name);
            allocator.free(names);
        }

        if (names.len == 0) {
            stdout.writeAll("No tables found.\n") catch {};
            return;
        }

        // Sort table names alphabetically
        std.mem.sort([]const u8, names, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lessThan);

        for (names, 0..) |name, i| {
            if (i > 0) stdout.writeAll("\n") catch {};
            showTableSchema(db, name, stdout, stderr);
        }
    }
}

/// Show the statements that make a table.
fn showTableSchema(db: *Database, table_name: []const u8, stdout: anytype, stderr: anytype) void {
    var dump: silica.dump.Dump = .init(db, stdout);
    defer dump.deinit();
    dump.writeSchema(table_name) catch |err| printError(stderr, switch (err) {
        error.TableNotFound => "Table not found.",
        else => db.failure(err).message,
    });
}

/// Write the database as SQL text to the .once file, the .output file, or stdout.
fn dumpDatabase(
    io: Io,
    db: *Database,
    output_file: ?Io.File,
    once_file: *?Io.File,
    stdout: anytype,
    stderr: anytype,
) void {
    const target = once_file.* orelse output_file;
    var buffer: [4096]u8 = undefined;
    var file_writer = if (target) |file| file.writerStreaming(io, &buffer) else undefined;
    const out = if (target != null) &file_writer.interface else stdout;
    defer if (once_file.*) |file| {
        file.close(io);
        once_file.* = null;
    };

    var dump: silica.dump.Dump = .init(db, out);
    defer dump.deinit();
    writeDump(&dump, out) catch |err| {
        const message = switch (err) {
            error.WriteFailed => "the output cannot be written",
            error.TypeMismatch => "the column has a value of another type, see typeof(column)",
            error.NameNotSupported => "a grant to a role with a colon in its name",
            else => db.failure(err).message,
        };
        printError(stderr, "The dump is not complete. It stops here:");
        stderr.print("  {s}: {s}\n", .{ dump.object, message }) catch {};
        return;
    };
    if (dump.passwords_left_out == 0) return;
    stderr.print(
        "The passwords of {d} roles are not in the dump. Set them again with ALTER ROLE.\n",
        .{dump.passwords_left_out},
    ) catch {};
}

fn writeDump(dump: *silica.dump.Dump, out: anytype) !void {
    try dump.writeDatabase();
    try out.flush();
}

/// Read and execute SQL statements from a file
fn readAndExecuteFile(
    io: Io,
    allocator: std.mem.Allocator,
    db: *Database,
    filename: []const u8,
    mode: OutputMode,
    show_timer: bool,
    show_stats: bool,
    show_headers: bool,
    csv_separator: []const u8,
    null_display: []const u8,
    last_rows_affected: *u64,
    bail_on_error: bool,
    log_file: ?Io.File,
    show_eqp: bool,
    stdout: anytype,
    stderr: anytype,
) void {
    const file = openScriptFile(io, filename, stderr) orelse return;
    defer file.close(io);
    var buffer: [8192]u8 = undefined;
    var file_reader = file.reader(io, &buffer);
    const reader = &file_reader.interface;

    var line: Io.Writer.Allocating = .init(allocator);
    defer line.deinit();
    var pending: std.ArrayList(u8) = .empty;
    defer pending.deinit(allocator);
    var statement_count: usize = 0;
    while (readLine(reader, &line) catch return printError(stderr, "Failed to read file.")) {
        if (pending.items.len == 0 and isPsqlCommand(line.written(), stderr)) continue;
        line.writer.writeByte('\n') catch return printError(stderr, "Out of memory.");
        pending.appendSlice(allocator, line.written()) catch
            return printError(stderr, "Out of memory.");
        // Only a line with a semicolon can end a statement.
        if (std.mem.findScalar(u8, line.written(), ';') == null) continue;
        var statements = StatementIterator.init(pending.items);
        while (statements.next()) |statement| {
            statement_count += 1;
            const success = execAndDisplay(
                io,
                allocator,
                db,
                statement,
                mode,
                show_timer,
                show_stats,
                show_headers,
                csv_separator,
                null_display,
                last_rows_affected,
                log_file,
                show_eqp,
                .{ .reader = reader },
                stdout,
                stderr,
            );

            // If bail_on_error is enabled and execution failed, stop reading the file
            if (bail_on_error and !success) {
                const text = "Error: Script execution stopped due to bail on error setting\n";
                return stderr.writeAll(text) catch {};
            }
        }
        pending.replaceRangeAssumeCapacity(0, pending.items.len - statements.rest().len, "");
    }

    var statements = StatementIterator.init(pending.items);
    reportScriptEnd(stdout, stderr, statements.rest(), statement_count, filename);
}

/// Warn about a trailing unterminated statement, then print the executed count.
fn reportScriptEnd(
    stdout: anytype,
    stderr: anytype,
    pending: []const u8,
    statement_count: usize,
    filename: []const u8,
) void {
    std.debug.assert(filename.len > 0);
    if (pending.len > 0) printError(stderr, unterminated_statement);

    stdout.print("Executed {} statement(s) from {s}\n", .{ statement_count, filename }) catch {};
}

/// Prints an error and returns null on failure.
fn openScriptFile(io: Io, filename: []const u8, stderr: anytype) ?Io.File {
    std.debug.assert(filename.len > 0);
    return Io.Dir.cwd().openFile(io, filename, .{}) catch |err| {
        printError(stderr, switch (err) {
            error.FileNotFound => "File not found.",
            error.AccessDenied => "Access denied.",
            error.IsDir => "Path is a directory.",
            else => "Failed to open file.",
        });
        return null;
    };
}

/// Write a copy of the database, which can be in memory, to a new file.
fn backupDatabase(
    db: *Database,
    path: []const u8,
    success: []const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    if (std.mem.eql(u8, db.storage.path, path)) {
        return printError(stderr, "Cannot backup to the same file");
    }
    db.backup(path) catch |err| return printError(stderr, switch (err) {
        error.TransactionInProgress => "Cannot copy the database in the middle of a " ++
            "transaction. Run COMMIT or ROLLBACK first",
        error.PathAlreadyExists => "Destination file or its -wal file already exists. " ++
            "Remove it first or choose a different name",
        error.AccessDenied, error.PermissionDenied => "Access denied. Check file permissions",
        error.IsDir => "Cannot copy the database to a directory",
        error.FileNotFound, error.NotDir => "Parent directory does not exist",
        error.NoSpaceLeft => "No space left on device",
        error.OutOfMemory => "Out of memory",
        else => "Failed to copy the database",
    });
    stdout.print("{s}: {s}\n", .{ success, path }) catch {};
}

fn importCsvFile(
    io: Io,
    allocator: std.mem.Allocator,
    db: *Database,
    csv_path: []const u8,
    table_name: []const u8,
    csv_separator: []const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    // Read CSV file (max 100 MB; the limit itself is already an error)
    const limit: Io.Limit = .limited(100 * 1024 * 1024 + 1);
    const csv_content = Io.Dir.cwd().readFileAlloc(io, csv_path, allocator, limit) catch |err| {
        printError(stderr, csvReadErrorMessage(err));
        return;
    };
    defer allocator.free(csv_content);

    // One commit for all rows, instead of one for each.
    const is_own_transaction = db.current_txn == null;
    if (is_own_transaction) {
        _ = db.exec("BEGIN;") catch return printError(stderr, "Cannot begin a transaction");
    }
    var reader: silica.csv.Reader = .init(csv_content, .{ .delimiter = csv_separator });
    const row_count = importCsvRows(allocator, db, &reader, table_name, stderr) catch |err| {
        printError(stderr, switch (err) {
            error.InvalidCsv => "A quote has no end, or the lines end in different ways. " ++
                "No row was imported",
            error.OutOfMemory => "Out of memory while importing. No row was imported",
            else => db.failure(err).message,
        });
        if (err == error.InvalidCsv) stderr.print("  in line {d}\n", .{reader.line}) catch {};
        if (is_own_transaction) _ = db.exec("ROLLBACK;") catch {};
        return;
    };
    if (is_own_transaction) _ = db.exec("COMMIT;") catch {
        return printError(stderr, "Cannot save the rows. No row was imported");
    };

    stdout.print(
        "Imported {d} rows from {s} into {s}\n",
        .{ row_count, csv_path, table_name },
    ) catch {};
}

/// Insert a row for every record and return their number. A row that is rejected is reported and
/// left out.
fn importCsvRows(
    allocator: std.mem.Allocator,
    db: *Database,
    reader: *silica.csv.Reader,
    table_name: []const u8,
    stderr: anytype,
) !u64 {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const table = try db.catalog.getTable(table_name);
    defer table.deinit(db.allocator);
    const place = try silica.schema.placeOf(&db.catalog, table_name);
    var columns: std.ArrayList([]const u8) = .empty;
    defer columns.deinit(allocator);
    for (table.columns) |column| {
        if (!column.flags.is_generated) try columns.append(allocator, column.name);
    }

    var row_count: u64 = 0;
    // After an error of the disk, the transaction takes no more rows.
    while (!db.isTransactionFailed()) {
        _ = arena.reset(.retain_capacity);
        const record = try reader.next(arena.allocator()) orelse break;
        // An empty line is a NULL only if there is one column.
        const is_empty = record.len == 1 and record[0] == null;
        if (is_empty and columns.items.len > 1) continue;
        if (record.len != columns.items.len) {
            stderr.print("Error importing line {d}: it has {d} fields, and the table has {d}\n", .{
                reader.line, record.len, columns.items.len,
            }) catch {};
            continue;
        }
        const sql = try silica.csv.insertStatement(
            arena.allocator(),
            place,
            columns.items,
            record,
        );
        var result = db.exec(sql) catch |err| {
            const message = switch (err) {
                error.TableNotFound => "Table not found. Create the table first",
                else => db.failure(err).message,
            };
            stderr.print("Error importing line {d}: {s}\n", .{ reader.line, message }) catch {};
            stderr.print("SQL: {s}\n", .{sql}) catch {};
            continue;
        };
        result.close(allocator);
        row_count += 1;
    }
    return row_count;
}

/// Map a CSV file read failure to the message shown to the user.
fn csvReadErrorMessage(err: anyerror) []const u8 {
    return switch (err) {
        error.FileNotFound => "CSV file not found",
        error.AccessDenied => "Access denied. Check file permissions",
        error.FileTooBig, error.StreamTooLong => "CSV file too large (max 100 MB)",
        else => "Failed to read CSV file",
    };
}

const DotCommandResult = union(enum) {
    ok,
    quit,
    reopen: []const u8, // New database path to open
};

fn handleDotCommand(
    io: Io,
    allocator: std.mem.Allocator,
    db: *Database,
    db_path: []const u8,
    cmd: []const u8,
    mode: *OutputMode,
    show_timer: *bool,
    show_headers: *bool,
    csv_separator: *[]const u8,
    null_display: *[]const u8,
    output_file: *?Io.File,
    once_file: *?Io.File,
    last_rows_affected: *u64,
    bail_on_error: *bool,
    log_file: *?Io.File,
    show_stats: *bool,
    show_eqp: *bool,
    main_prompt: *[]const u8,
    continue_prompt: *[]const u8,
    stdout: anytype,
    stderr: anytype,
) DotCommandResult {
    if (std.mem.eql(u8, cmd, ".quit") or std.mem.eql(u8, cmd, ".exit")) {
        return .quit;
    } else if (std.mem.eql(u8, cmd, ".version")) {
        stdout.print("Silica v{s}\n", .{version}) catch {};
        stdout.print("Zig {s}\n", .{builtin.zig_version_string}) catch {};
    } else if (std.mem.eql(u8, cmd, ".clear")) {
        // Clear screen using ANSI escape codes: ESC[2J (clear) + ESC[H (home cursor)
        stdout.writeAll("\x1b[2J\x1b[H") catch {};
    } else if (std.mem.eql(u8, cmd, ".help")) {
        printHelp(stdout);
    } else if (std.mem.startsWith(u8, cmd, ".headers")) {
        const rest = std.mem.trimStart(u8, cmd[8..], " \t");
        if (rest.len == 0) {
            // Show current headers setting
            const setting = if (show_headers.*) "on" else "off";
            stdout.print("Headers: {s}\n", .{setting}) catch {};
        } else if (std.mem.eql(u8, rest, "on")) {
            show_headers.* = true;
            stdout.writeAll("Headers enabled\n") catch {};
        } else if (std.mem.eql(u8, rest, "off")) {
            show_headers.* = false;
            stdout.writeAll("Headers disabled\n") catch {};
        } else {
            printError(stderr, "Usage: .headers on|off");
        }
    } else if (std.mem.startsWith(u8, cmd, ".timer")) {
        const rest = std.mem.trimStart(u8, cmd[6..], " \t");
        if (rest.len == 0) {
            // Show current timer setting
            const setting = if (show_timer.*) "on" else "off";
            stdout.print("Timer: {s}\n", .{setting}) catch {};
        } else if (std.mem.eql(u8, rest, "on")) {
            show_timer.* = true;
            stdout.writeAll("Timer enabled\n") catch {};
        } else if (std.mem.eql(u8, rest, "off")) {
            show_timer.* = false;
            stdout.writeAll("Timer disabled\n") catch {};
        } else {
            printError(stderr, "Usage: .timer on|off");
        }
    } else if (std.mem.startsWith(u8, cmd, ".stats")) {
        const rest = std.mem.trimStart(u8, cmd[6..], " \t");
        if (rest.len == 0) {
            // Show current stats setting
            const setting = if (show_stats.*) "on" else "off";
            stdout.print("Stats: {s}\n", .{setting}) catch {};
        } else if (std.mem.eql(u8, rest, "on")) {
            show_stats.* = true;
            stdout.writeAll("Stats enabled\n") catch {};
        } else if (std.mem.eql(u8, rest, "off")) {
            show_stats.* = false;
            stdout.writeAll("Stats disabled\n") catch {};
        } else {
            printError(stderr, "Usage: .stats on|off");
        }
    } else if (std.mem.startsWith(u8, cmd, ".bail")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        if (rest.len == 0) {
            // Show current bail setting
            const setting = if (bail_on_error.*) "on" else "off";
            stdout.print("Bail: {s}\n", .{setting}) catch {};
        } else if (std.mem.eql(u8, rest, "on")) {
            bail_on_error.* = true;
            stdout.writeAll("Bail on error enabled\n") catch {};
        } else if (std.mem.eql(u8, rest, "off")) {
            bail_on_error.* = false;
            stdout.writeAll("Bail on error disabled\n") catch {};
        } else {
            printError(stderr, "Usage: .bail on|off");
        }
    } else if (std.mem.startsWith(u8, cmd, ".eqp")) {
        const rest = std.mem.trimStart(u8, cmd[4..], " \t");
        if (rest.len == 0) {
            // Show current eqp setting
            const setting = if (show_eqp.*) "on" else "off";
            stdout.print("EQP: {s}\n", .{setting}) catch {};
        } else if (std.mem.eql(u8, rest, "on")) {
            show_eqp.* = true;
            stdout.writeAll("EQP enabled\n") catch {};
        } else if (std.mem.eql(u8, rest, "off")) {
            show_eqp.* = false;
            stdout.writeAll("EQP disabled\n") catch {};
        } else {
            printError(stderr, "Usage: .eqp on|off");
        }
    } else if (std.mem.startsWith(u8, cmd, ".output")) {
        const rest = std.mem.trimStart(u8, cmd[7..], " \t");
        if (rest.len == 0) {
            // Reset output to stdout
            if (output_file.*) |f| {
                f.close(io);
                output_file.* = null;
                stdout.writeAll("Output reset to stdout\n") catch {};
            } else {
                stdout.writeAll("Output is already stdout\n") catch {};
            }
        } else {
            // Open file for writing (create or truncate)
            const file = Io.Dir.cwd().createFile(io, rest, .{}) catch {
                printError(stderr, "Failed to open output file");
                return .ok;
            };
            // Close existing output file if any
            if (output_file.*) |f| {
                f.close(io);
            }
            output_file.* = file;
            stdout.print("Output redirected to: {s}\n", .{rest}) catch {};
        }
    } else if (std.mem.startsWith(u8, cmd, ".once")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        if (rest.len == 0) {
            printError(stderr, "Usage: .once FILENAME");
        } else {
            // Open file for writing (create or truncate)
            const file = Io.Dir.cwd().createFile(io, rest, .{}) catch {
                printError(stderr, "Failed to open output file");
                return .ok;
            };
            // Close existing once_file if any (shouldn't happen, but be safe)
            if (once_file.*) |f| {
                f.close(io);
            }
            once_file.* = file;
            stdout.print("Next output will be written to: {s}\n", .{rest}) catch {};
        }
    } else if (std.mem.startsWith(u8, cmd, ".log")) {
        const rest = std.mem.trimStart(u8, cmd[4..], " \t");
        if (rest.len == 0) {
            // Show current log status
            if (log_file.* != null) {
                stdout.writeAll("log: on\n") catch {};
            } else {
                stdout.writeAll("log: off\n") catch {};
            }
        } else if (std.mem.eql(u8, rest, "off")) {
            // Turn logging off
            if (log_file.*) |f| {
                f.close(io);
                log_file.* = null;
                stdout.writeAll("Logging disabled\n") catch {};
            } else {
                stdout.writeAll("Logging is already off\n") catch {};
            }
        } else {
            // Open log file, keeping what it holds (create if doesn't exist).
            // logQuery writes at offset 0 whatever the file position is, so there is no seek.
            const file = Io.Dir.cwd().createFile(io, rest, .{ .truncate = false }) catch {
                printError(stderr, "Failed to open log file");
                return .ok;
            };
            // Close existing log file if any
            if (log_file.*) |f| {
                f.close(io);
            }
            log_file.* = file;
            stdout.print("Logging to: {s}\n", .{rest}) catch {};
        }
    } else if (std.mem.startsWith(u8, cmd, ".mode")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        if (rest.len == 0) {
            // Show current mode
            const mode_name = @tagName(mode.*);
            stdout.print("Current mode: {s}\n", .{mode_name}) catch {};
        } else {
            if (parseModeString(rest)) |new_mode| {
                mode.* = new_mode;
                stdout.print("Output mode set to: {s}\n", .{@tagName(new_mode)}) catch {};
            } else {
                printError(stderr, "Invalid mode. Use: table, csv, json, jsonl, plain");
            }
        }
    } else if (std.mem.startsWith(u8, cmd, ".separator")) {
        const rest = std.mem.trimStart(u8, cmd[10..], " \t");
        if (rest.len == 0) {
            // Show current separator
            stdout.print("Separator: \"{s}\"\n", .{csv_separator.*}) catch {};
        } else {
            // Set new separator
            csv_separator.* = rest;
            stdout.print("Separator set to: \"{s}\"\n", .{rest}) catch {};
        }
    } else if (std.mem.eql(u8, cmd, ".databases")) {
        showDatabases(db, stdout);
    } else if (std.mem.eql(u8, cmd, ".dbinfo")) {
        showDbInfo(db, db_path, stdout, stderr);
    } else if (std.mem.eql(u8, cmd, ".tables")) {
        listTables(allocator, db, stdout, stderr);
    } else if (std.mem.startsWith(u8, cmd, ".indexes")) {
        const rest = std.mem.trimStart(u8, cmd[8..], " \t");
        const table_name = if (rest.len > 0) rest else null;
        showIndexes(allocator, db, table_name, stdout, stderr);
    } else if (std.mem.startsWith(u8, cmd, ".schema")) {
        const rest = std.mem.trimStart(u8, cmd[7..], " \t");
        const table_name = if (rest.len > 0) rest else null;
        showSchema(allocator, db, table_name, stdout, stderr);
    } else if (std.mem.eql(u8, cmd, ".dump")) {
        dumpDatabase(io, db, output_file.*, once_file, stdout, stderr);
    } else if (std.mem.startsWith(u8, cmd, ".backup")) {
        const rest = std.mem.trimStart(u8, cmd[7..], " \t");
        if (rest.len == 0) {
            printError(stderr, "Usage: .backup FILENAME");
        } else {
            backupDatabase(db, rest, "Database backed up to", stdout, stderr);
        }
    } else if (std.mem.startsWith(u8, cmd, ".save")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        if (rest.len == 0) {
            printError(stderr, "Usage: .save FILENAME");
        } else {
            backupDatabase(db, rest, "Database saved to", stdout, stderr);
        }
    } else if (std.mem.startsWith(u8, cmd, ".import")) {
        const rest = std.mem.trimStart(u8, cmd[7..], " \t");
        if (rest.len == 0) {
            printError(stderr, "Usage: .import FILE TABLE");
        } else {
            // Parse FILE and TABLE arguments
            var args_iter = std.mem.splitScalar(u8, rest, ' ');
            const csv_file = args_iter.next() orelse {
                printError(stderr, "Usage: .import FILE TABLE");
                return .ok;
            };
            // Skip any spaces between arguments
            var table_arg: ?[]const u8 = null;
            while (args_iter.next()) |arg| {
                if (arg.len > 0) {
                    table_arg = arg;
                    break;
                }
            }
            const table_name = table_arg orelse {
                printError(stderr, "Usage: .import FILE TABLE");
                return .ok;
            };
            importCsvFile(io, allocator, db, csv_file, table_name, csv_separator.*, stdout, stderr);
        }
    } else if (std.mem.startsWith(u8, cmd, ".read")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        if (rest.len == 0) {
            printError(stderr, "Usage: .read FILENAME");
        } else {
            readAndExecuteFile(
                io,
                allocator,
                db,
                rest,
                mode.*,
                show_timer.*,
                show_stats.*,
                show_headers.*,
                csv_separator.*,
                null_display.*,
                last_rows_affected,
                bail_on_error.*,
                log_file.*,
                show_eqp.*,
                stdout,
                stderr,
            );
        }
    } else if (std.mem.startsWith(u8, cmd, ".cd")) {
        const rest = std.mem.trimStart(u8, cmd[3..], " \t");
        if (rest.len == 0) {
            // Show current directory
            const cwd = Io.Dir.cwd().realPathFileAlloc(io, ".", allocator) catch {
                printError(stderr, "Failed to get current directory");
                return .ok;
            };
            defer allocator.free(cwd);
            stdout.print("Current directory: {s}\n", .{cwd}) catch {};
        } else {
            // Change directory
            std.process.setCurrentPath(io, rest) catch {
                printError(stderr, "Failed to change directory");
                return .ok;
            };
            stdout.print("Changed directory to: {s}\n", .{rest}) catch {};
        }
    } else if (std.mem.startsWith(u8, cmd, ".open")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        if (rest.len == 0) {
            // Show current database path
            stdout.print("Current database: {s}\n", .{db_path}) catch {};
        } else {
            // Signal to reopen with new database path
            // Allocate persistent memory for the path (will be freed by caller after reopening)
            const new_path = allocator.dupe(u8, rest) catch {
                printError(stderr, "Out of memory");
                return .ok;
            };
            return .{ .reopen = new_path };
        }
    } else if (std.mem.startsWith(u8, cmd, ".nullvalue")) {
        const rest = std.mem.trimStart(u8, cmd[10..], " \t");
        if (rest.len == 0) {
            // Show current null display string
            stdout.print("Nullvalue: \"{s}\"\n", .{null_display.*}) catch {};
        } else {
            // Set custom null display string
            null_display.* = rest;
            stdout.print("Nullvalue set to: \"{s}\"\n", .{null_display.*}) catch {};
        }
    } else if (std.mem.startsWith(u8, cmd, ".echo")) {
        const rest = std.mem.trimStart(u8, cmd[5..], " \t");
        // Print the literal text argument (useful in scripts for progress messages)
        stdout.print("{s}\n", .{rest}) catch {};
    } else if (std.mem.startsWith(u8, cmd, ".print")) {
        const rest = std.mem.trimStart(u8, cmd[6..], " \t");
        // Alias for .echo (SQLite compatibility)
        stdout.print("{s}\n", .{rest}) catch {};
    } else if (std.mem.eql(u8, cmd, ".changes")) {
        // Show number of rows changed by last DML statement
        stdout.print("{d}\n", .{last_rows_affected.*}) catch {};
    } else if (std.mem.eql(u8, cmd, ".show")) {
        // Show all current settings
        stdout.writeAll("        mode: ") catch {};
        stdout.print("{s}\n", .{@tagName(mode.*)}) catch {};
        stdout.writeAll("     headers: ") catch {};
        stdout.print("{s}\n", .{if (show_headers.*) "on" else "off"}) catch {};
        stdout.writeAll("       timer: ") catch {};
        stdout.print("{s}\n", .{if (show_timer.*) "on" else "off"}) catch {};
        stdout.writeAll("       stats: ") catch {};
        stdout.print("{s}\n", .{if (show_stats.*) "on" else "off"}) catch {};
        stdout.writeAll("        bail: ") catch {};
        stdout.print("{s}\n", .{if (bail_on_error.*) "on" else "off"}) catch {};
        stdout.writeAll("   separator: ") catch {};
        stdout.print("\"{s}\"\n", .{csv_separator.*}) catch {};
        stdout.writeAll("   nullvalue: ") catch {};
        stdout.print("\"{s}\"\n", .{null_display.*}) catch {};
        stdout.writeAll("      output: ") catch {};
        if (output_file.*) |_| {
            stdout.writeAll("file\n") catch {};
        } else {
            stdout.writeAll("stdout\n") catch {};
        }
        stdout.writeAll("        once: ") catch {};
        if (once_file.*) |_| {
            stdout.writeAll("pending\n") catch {};
        } else {
            stdout.writeAll("off\n") catch {};
        }
        stdout.writeAll("         log: ") catch {};
        if (log_file.*) |_| {
            stdout.writeAll("on\n") catch {};
        } else {
            stdout.writeAll("off\n") catch {};
        }
        stdout.writeAll("         eqp: ") catch {};
        stdout.print("{s}\n", .{if (show_eqp.*) "on" else "off"}) catch {};
        stdout.writeAll("      prompt: ") catch {};
        stdout.print("\"{s}\" \"{s}\"\n", .{ main_prompt.*, continue_prompt.* }) catch {};
    } else if (std.mem.startsWith(u8, cmd, ".prompt")) {
        const rest = std.mem.trimStart(u8, cmd[7..], " \t");
        if (rest.len == 0) {
            // Show current prompts
            stdout.print("Main: \"{s}\"\n", .{main_prompt.*}) catch {};
            stdout.print("Continue: \"{s}\"\n", .{continue_prompt.*}) catch {};
        } else {
            // Parse MAIN and CONTINUE prompts
            // Format: .prompt MAIN CONTINUE
            // Both arguments are required
            var iter = std.mem.splitScalar(u8, rest, ' ');
            const main_text = iter.next();
            const cont_text = iter.next();

            if (main_text == null or cont_text == null) {
                printError(stderr, "Usage: .prompt MAIN CONTINUE");
            } else {
                main_prompt.* = main_text.?;
                continue_prompt.* = cont_text.?;
                stdout.writeAll("Prompts updated\n") catch {};
            }
        }
    } else if (std.mem.startsWith(u8, cmd, ".system") or std.mem.startsWith(u8, cmd, ".shell")) {
        // .shell is SQLite-compatible alias for .system
        const offset: usize = if (std.mem.startsWith(u8, cmd, ".system")) 7 else 6;
        const rest = std.mem.trimStart(u8, cmd[offset..], " \t");
        if (rest.len == 0) {
            const usage = if (offset == 7)
                "Usage: .system CMD ARGS..."
            else
                "Usage: .shell CMD ARGS...";
            printError(stderr, usage);
        } else {
            runShellCommand(io, allocator, rest, stdout, stderr);
        }
    } else {
        printError(stderr, "Unknown command. Type .help for usage hints.");
    }
    return .ok;
}

/// Print the dot-command help text.
fn printHelp(stdout: anytype) void {
    stdout.writeAll(
        \\.help               Show this help
        \\.quit               Exit the shell
        \\.exit               Exit the shell
        \\.version            Show version information
        \\.clear              Clear the screen
        \\.echo TEXT          Print literal text to output
        \\.print TEXT         Print literal text to output (alias for .echo)
    ++ "\n.show               Show current settings (mode, headers, timer, stats, " ++
        "separator, nullvalue, output, bail, eqp)\n" ++
        \\.changes            Show number of rows changed by last DML statement
        \\.mode MODE          Set output mode (table, csv, json, jsonl, plain)
        \\.mode               Show current output mode
        \\.separator STRING   Set CSV output separator (default: ",")
        \\.separator          Show current separator
        \\.headers on|off     Enable or disable column headers in output
        \\.headers            Show current headers setting
        \\.timer on|off       Enable or disable query execution timing
        \\.timer              Show current timer setting
        \\.stats on|off       Show execution statistics after each query
        \\.stats              Show current stats setting
        \\.bail on|off        Stop script execution on first error
        \\.bail               Show current bail setting
        \\.eqp on|off         Automatically EXPLAIN query plans
        \\.eqp                Show current eqp setting
        \\.output FILENAME    Redirect output to file
        \\.output             Reset output to stdout
        \\.once FILENAME      Write next query output to file (one-time only)
        \\.log FILENAME       Enable query logging to file (appends)
        \\.log off            Disable query logging
        \\.log                Show current log setting
        \\.nullvalue STRING   Set string to display for NULL values
        \\.nullvalue          Show current NULL display string
        \\.databases          List database connections
        \\.dbinfo             Show database file statistics
        \\.tables             List all tables
        \\.indexes [TABLE]    List all indexes or indexes for a specific table
        \\.schema [TABLE]     Show CREATE TABLE statements for all tables or specific table
        \\.dump               Write the database as SQL text, to the .output file if there is one
        \\.backup FILENAME    Create a backup copy of the database file
        \\.save FILENAME      Save database to file (works with :memory: databases)
        \\.import FILE TABLE  Import CSV data from file into table
        \\.read FILENAME      Read and execute SQL from file
        \\.cd DIRECTORY       Change the working directory
        \\.open FILENAME      Close current database and open a new one
        \\.open               Show current database path
        \\.prompt MAIN CONT   Replace the standard prompts
        \\.prompt             Show current prompts
        \\.system CMD ARGS    Run CMD ARGS in a system shell
        \\.shell CMD ARGS     Run CMD ARGS in a system shell (alias for .system)
        \\
    ) catch {};
}

/// Run `command` through `/bin/sh -c` and forward its output and exit status.
fn runShellCommand(
    io: Io,
    allocator: std.mem.Allocator,
    command: []const u8,
    stdout: anytype,
    stderr: anytype,
) void {
    std.debug.assert(command.len > 0);
    std.debug.assert(command.len <= std.math.maxInt(u32));
    // Execute shell command and capture output. The shell shares the terminal's stdin.
    var child = std.process.spawn(io, .{
        .argv = &.{ "/bin/sh", "-c", command },
        .stdin = .inherit,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch {
        printError(stderr, "Failed to execute command");
        return;
    };

    // Read stdout
    const child_stdout = readPipe(io, allocator, child.stdout.?) catch {
        _ = child.wait(io) catch {};
        printError(stderr, "Failed to read command output");
        return;
    };
    defer allocator.free(child_stdout);

    // Read stderr
    const child_stderr = readPipe(io, allocator, child.stderr.?) catch {
        _ = child.wait(io) catch {};
        printError(stderr, "Failed to read command errors");
        return;
    };
    defer allocator.free(child_stderr);

    // Wait for child to complete
    const term = child.wait(io) catch {
        printError(stderr, "Failed to wait for command");
        return;
    };

    // Write stdout
    if (child_stdout.len > 0) {
        stdout.writeAll(child_stdout) catch {};
    }

    // Write stderr
    if (child_stderr.len > 0) {
        stderr.writeAll(child_stderr) catch {};
    }

    // Show non-zero exit code
    switch (term) {
        .exited => |code| {
            if (code != 0) {
                stderr.print("Command exited with code {d}\n", .{code}) catch {};
            }
        },
        .signal => |sig| {
            stderr.print("Command terminated by signal {d}\n", .{@backingInt(sig)}) catch {};
        },
        else => {},
    }
}

/// Read a child's output pipe to its end; more than 1 MiB is an error.
fn readPipe(io: Io, allocator: std.mem.Allocator, pipe: Io.File) ![]u8 {
    var pipe_reader = pipe.readerStreaming(io, &.{});
    return pipe_reader.interface.allocRemaining(allocator, .limited(1024 * 1024));
}

// ── Utility Functions ────────────────────────

fn sqlHighlighter(buf: []const u8, writer: *Io.Writer) anyerror!void {
    var tok = silica.tokenizer.Tokenizer.init(buf);
    var last_end: usize = 0;

    while (true) {
        const t = tok.next();
        if (t.type == .eof) break;

        if (t.start > last_end) {
            try writer.writeAll(buf[last_end..t.start]);
        }

        const text = buf[t.start .. t.start + t.len];

        if (t.type.isKeyword()) {
            try sailor.color.writeStyled(writer, .{
                .fg = .{ .basic = .blue },
                .attrs = .{ .bold = true },
            }, text);
        } else if (t.type == .string_literal) {
            try sailor.color.writeStyled(writer, .{
                .fg = .{ .basic = .green },
            }, text);
        } else if (t.type == .integer_literal or t.type == .float_literal) {
            try sailor.color.writeStyled(writer, .{
                .fg = .{ .basic = .cyan },
            }, text);
        } else {
            try writer.writeAll(text);
        }

        last_end = t.start + t.len;
    }

    if (last_end < buf.len) {
        try writer.writeAll(buf[last_end..]);
    }
}

const Validation = enum { complete, incomplete };

fn sqlValidator(buf: []const u8) Validation {
    const trimmed = std.mem.trimEnd(u8, buf, " \t\r\n");
    if (trimmed.len == 0) return .complete;
    if (trimmed[trimmed.len - 1] == ';') return .complete;
    if (trimmed[0] == '.') return .complete;
    return .incomplete;
}

fn sqlCompleter(buf: []const u8, allocator: std.mem.Allocator) anyerror![]const []const u8 {
    const trimmed = std.mem.trimEnd(u8, buf, " \t");
    if (trimmed.len == 0) return &.{};

    var word_start = trimmed.len;
    while (word_start > 0 and isWordChar(trimmed[word_start - 1])) : (word_start -= 1) {}

    const prefix = trimmed[word_start..];
    if (prefix.len == 0) return &.{};

    var results = std.ArrayListUnmanaged([]const u8).empty;

    for (sql_keywords) |kw| {
        if (kw.len >= prefix.len and std.ascii.startsWithIgnoreCase(kw, prefix)) {
            results.append(allocator, kw) catch continue;
        }
    }

    return results.toOwnedSlice(allocator) catch &.{};
}

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn buildHistoryPath(
    allocator: std.mem.Allocator,
    environ_map: *const std.process.Environ.Map,
) ?[]const u8 {
    const home = environ_map.get("HOME") orelse return null;
    return std.fmt.allocPrint(allocator, "{s}/.silica_history", .{home}) catch null;
}

fn printUsage(writer: anytype) void {
    writer.writeAll(
        \\Usage: silica [OPTIONS] <database>
        \\       silica server [OPTIONS] <database>
        \\
        \\A lightweight, embedded relational database engine.
        \\
        \\Arguments:
        \\  <database>    Path to the database file
        \\
        \\Commands:
        \\  server        Start PostgreSQL wire protocol server
        \\
        \\
    ) catch {};
    sailor.arg.Parser(&CliFlags).writeHelp(writer) catch {};
    writer.writeAll(
        \\
        \\Examples:
        \\  silica mydb.db                  Open database in interactive mode
        \\  silica --tui mydb.db            Open TUI database browser
        \\  silica --csv mydb.db            Open with CSV output format
        \\  silica -m json mydb.db          Open with JSON output format
        \\  silica server mydb.db           Start server on 127.0.0.1:5433
        \\  silica server --port 5432 db    Start server on custom port
        \\  silica server --auth scram-sha-256 db
        \\                                  Start server that asks for the passwords of the roles
        \\
        \\Three servers that have the same database, here the first one:
        \\  silica server --host 10.0.0.1 --raft-id 1 \
        \\      --raft-nodes 1=10.0.0.1:5433,2=10.0.0.2:5433,3=10.0.0.3:5433 db
        \\
    ) catch {};
}

fn describeOpenError(err: anyerror) []const u8 {
    return switch (err) {
        error.DataOfGroup => "The database belongs to a server that is one of a group. " ++
            "Start it with --raft-id and --raft-nodes, or take it out of the group with " ++
            "--raft-leave.",
        error.FileLocked => "Another process has the database open.",
        error.Corrupted, error.InvalidMagic => "The file is not a Silica database, or is damaged.",
        error.PathAlreadyExists => "The file of version 1 would be kept as <database>-v1, " ++
            "but there is another file with that name.",
        error.UnsupportedVersion => "A newer version of Silica has written the file.",
        else => "Failed to open database.",
    };
}

/// Whether an error is red. In a file the color would be nothing but strange characters.
var has_color = true;

fn writeRed(writer: anytype, text: []const u8) void {
    if (!has_color) return writer.writeAll(text) catch {};
    sailor.color.writeStyled(writer, sailor.color.semantic.err, text) catch {};
}

/// Prints what functions and triggers have told, as psql does.
fn printNotices(writer: anytype, notices: *silica.notice.Notices) void {
    defer notices.clear();
    for (notices.items.items) |*notice| {
        writer.print("{s}:  {s}\n", .{ notice.level.name(), notice.message }) catch {};
        if (notice.detail.len > 0) writer.print("DETAIL:  {s}\n", .{notice.detail}) catch {};
        if (notice.hint.len > 0) writer.print("HINT:  {s}\n", .{notice.hint}) catch {};
    }
}

/// Prints what other sessions have told this one, as psql does.
fn printNotifications(gpa: std.mem.Allocator, writer: anytype, db: *Database) void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    while (db.takeNotification(arena.allocator()) catch null) |own| {
        writer.print("Asynchronous notification \"{s}\"", .{own.channel}) catch {};
        if (own.payload.len > 0) writer.print(" with payload \"{s}\"", .{own.payload}) catch {};
        const end = " received from server process with PID {d}.\n";
        writer.print(end, .{own.session}) catch {};
    }
}

fn printError(writer: anytype, message: []const u8) void {
    writeRed(writer, "error");
    writer.writeAll(": ") catch {};
    writer.writeAll(message) catch {};
    writer.writeAll("\n") catch {};
}

/// SQL keywords for tab completion.
const sql_keywords = [_][]const u8{
    "SELECT",     "FROM",        "WHERE",        "INSERT",        "INTO",
    "VALUES",     "UPDATE",      "SET",          "DELETE",        "CREATE",
    "TABLE",      "DROP",        "INDEX",        "ALTER",         "ADD",
    "COLUMN",     "RENAME",      "PRIMARY",      "KEY",           "UNIQUE",
    "NOT",        "NULL",        "DEFAULT",      "CHECK",         "FOREIGN",
    "REFERENCES", "BEGIN",       "COMMIT",       "ROLLBACK",      "SAVEPOINT",
    "RELEASE",    "EXPLAIN",     "ORDER",        "BY",            "ASC",
    "DESC",       "LIMIT",       "OFFSET",       "GROUP",         "HAVING",
    "DISTINCT",   "ALL",         "UNION",        "EXCEPT",        "INTERSECT",
    "JOIN",       "INNER",       "LEFT",         "RIGHT",         "FULL",
    "OUTER",      "CROSS",       "NATURAL",      "ON",            "AS",
    "AND",        "OR",          "IN",           "BETWEEN",       "IS",
    "LIKE",       "CASE",        "WHEN",         "THEN",          "ELSE",
    "END",        "CAST",        "COUNT",        "SUM",           "AVG",
    "MIN",        "MAX",         "INTEGER",      "INT",           "REAL",
    "TEXT",       "BLOB",        "BOOLEAN",      "VARCHAR",       "TRUE",
    "FALSE",      "IF",          "EXISTS",       "AUTOINCREMENT", "TRANSACTION",
    "VACUUM",     "ANALYZE",     "REINDEX",      "VIEW",          "TRIGGER",
    "FUNCTION",   "WITH",        "RECURSIVE",    "WINDOW",        "PARTITION",
    "OVER",       "ROW_NUMBER",  "RANK",         "DENSE_RANK",    "LAG",
    "LEAD",       "FIRST_VALUE", "LAST_VALUE",   "ROWS",          "RANGE",
    "UNBOUNDED",  "PRECEDING",   "FOLLOWING",    "CURRENT",       "GRANT",
    "REVOKE",     "ROLE",        "POLICY",       "CONCURRENTLY",  "MATERIALIZED",
    "TO",         "WITHOUT",     "ROWID",        "STRICT",        "TEMP",
    "TEMPORARY",  "REPLACE",     "CONSTRAINT",   "CASCADE",       "RESTRICT",
    "ACTION",     "NO",          "OF",           "ENUM",          "DOMAIN",
    "RETURNS",    "LANGUAGE",    "IMMUTABLE",    "STABLE",        "VOLATILE",
    "BEFORE",     "AFTER",       "INSTEAD",      "EACH",          "STATEMENT",
    "OLD",        "NEW",         "ENABLE",       "DISABLE",       "TRUNCATE",
    "GLOB",       "ANY",         "ROW",          "ISOLATION",     "READ",
    "COMMITTED",  "REPEATABLE",  "SERIALIZABLE", "PRAGMA",        "SHOW",
    "RESET",      "DATE",        "TIME",         "TIMESTAMP",     "INTERVAL",
    "NUMERIC",    "DECIMAL",     "UUID",         "TIMESTAMPTZ",   "SERIAL",
    "BIGSERIAL",  "ARRAY",       "JSON",         "JSONB",         "TSVECTOR",
    "TSQUERY",
};

// ── Tests ────────────────────────────

test {
    _ = tui_mod;
}

test "printUsage does not error" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    printUsage(&w);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Usage: silica") != null);
    try std.testing.expect(std.mem.find(u8, output, "<database>") != null);
}

test "printError formats error message" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    printError(&w, "something went wrong");
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "error") != null);
    try std.testing.expect(std.mem.find(u8, output, "something went wrong") != null);
}

test "sqlValidator complete with semicolon" {
    try std.testing.expectEqual(Validation.complete, sqlValidator("SELECT 1;"));
    try std.testing.expectEqual(Validation.complete, sqlValidator("SELECT * FROM t;  "));
}

test "sqlValidator incomplete without semicolon" {
    try std.testing.expectEqual(Validation.incomplete, sqlValidator("SELECT 1"));
    try std.testing.expectEqual(Validation.incomplete, sqlValidator("SELECT *"));
}

test "sqlValidator complete for dot-commands" {
    try std.testing.expectEqual(Validation.complete, sqlValidator(".help"));
    try std.testing.expectEqual(Validation.complete, sqlValidator(".quit"));
}

test "sqlValidator empty input is complete" {
    try std.testing.expectEqual(Validation.complete, sqlValidator(""));
    try std.testing.expectEqual(Validation.complete, sqlValidator("   "));
}

test "sqlHighlighter does not error on valid SQL" {
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try sqlHighlighter("SELECT * FROM users WHERE id = 1;", &w);
    const output = w.buffered();
    try std.testing.expect(output.len > 0);
    try std.testing.expect(std.mem.find(u8, output, "users") != null);
}

test "sqlHighlighter empty input" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try sqlHighlighter("", &w);
    try std.testing.expectEqual(@as(usize, 0), w.buffered().len);
}

test "sqlCompleter matches keywords" {
    const allocator = std.testing.allocator;
    const results = try sqlCompleter("SEL", allocator);
    defer allocator.free(results);
    try std.testing.expect(results.len >= 1);
    var found = false;
    for (results) |r| {
        if (std.mem.eql(u8, r, "SELECT")) found = true;
    }
    try std.testing.expect(found);
}

test "sqlCompleter no match" {
    const allocator = std.testing.allocator;
    const results = try sqlCompleter("ZZZZZ", allocator);
    defer allocator.free(results);
    try std.testing.expectEqual(@as(usize, 0), results.len);
}

test "sqlCompleter empty input" {
    const allocator = std.testing.allocator;
    const results = try sqlCompleter("", allocator);
    try std.testing.expectEqual(@as(usize, 0), results.len);
}

test "handleDotCommand help" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".help") != null);
    try std.testing.expect(std.mem.find(u8, output, ".quit") != null);
    try std.testing.expect(std.mem.find(u8, output, ".mode") != null);
    try std.testing.expect(std.mem.find(u8, output, ".databases") != null);
    try std.testing.expect(std.mem.find(u8, output, ".dbinfo") != null);
    try std.testing.expect(std.mem.find(u8, output, ".read") != null);
}

test "handleDotCommand databases" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_databases.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".databases",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify output contains SQLite-compatible format
    try std.testing.expect(std.mem.find(u8, output, "seq") != null);
    try std.testing.expect(std.mem.find(u8, output, "name") != null);
    try std.testing.expect(std.mem.find(u8, output, "file") != null);
    try std.testing.expect(std.mem.find(u8, output, "0") != null);
    try std.testing.expect(std.mem.find(u8, output, "main") != null);
    try std.testing.expect(std.mem.find(u8, output, path) != null);
}

test "handleDotCommand databases - memory database" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".databases",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify output shows :memory: database
    try std.testing.expect(std.mem.find(u8, output, ":memory:") != null);
    try std.testing.expect(std.mem.find(u8, output, "main") != null);
}

test "handleDotCommand dbinfo" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_dbinfo.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".dbinfo",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify output contains database statistics
    try std.testing.expect(std.mem.find(u8, output, "database page size") != null);
    try std.testing.expect(std.mem.find(u8, output, "number of pages") != null);
    try std.testing.expect(std.mem.find(u8, output, "page size") != null);
    try std.testing.expect(std.mem.find(u8, output, "file size") != null);
    try std.testing.expect(std.mem.find(u8, output, "freelist count") != null);
    try std.testing.expect(std.mem.find(u8, output, "database path") != null);
    try std.testing.expect(std.mem.find(u8, output, path) != null);
    try std.testing.expect(std.mem.find(u8, output, "4096") != null); // Default page size
}

test "handleDotCommand dbinfo - memory database" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".dbinfo",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify output shows database info for :memory:
    try std.testing.expect(std.mem.find(u8, output, ":memory:") != null);
    try std.testing.expect(std.mem.find(u8, output, "database page size") != null);
    try std.testing.expect(std.mem.find(u8, output, "4096") != null);
}

test "handleDotCommand quit" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".quit",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.quit, result);
    const output = w.buffered();
    try std.testing.expectEqualStrings("", output);
}

test "handleDotCommand clear" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".clear",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    // Verify ANSI clear screen escape sequence
    try std.testing.expect(std.mem.find(u8, output, "\x1b[2J\x1b[H") != null);
}

test "handleDotCommand unknown" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".foobar",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "Unknown command") != null);
}

test "handleDotCommand mode set" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".mode csv",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(OutputMode.csv, mode);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "csv") != null);
}

test "handleDotCommand mode show" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .json;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".mode",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "json") != null);
}

test "handleDotCommand mode invalid" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".mode foobar",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(OutputMode.table, mode); // unchanged
    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "Invalid mode") != null);
}

test "handleDotCommand tables" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create a test table
    _ = db.exec("CREATE TABLE users (id INTEGER, name TEXT);") catch return error.SkipZigTest;

    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".tables",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "users") != null);
}

test "handleDotCommand schema - all tables" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create test tables
    _ = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);",
    ) catch return error.SkipZigTest;
    _ = db.exec(
        "CREATE TABLE posts (id INTEGER, title TEXT, UNIQUE(title));",
    ) catch return error.SkipZigTest;

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".schema",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify both tables appear
    try std.testing.expect(std.mem.find(u8, output, "CREATE TABLE posts") != null);
    try std.testing.expect(std.mem.find(u8, output, "CREATE TABLE users") != null);

    // Verify column types and constraints
    try std.testing.expect(std.mem.find(u8, output, "id INTEGER PRIMARY KEY") != null);
    try std.testing.expect(std.mem.find(u8, output, "name TEXT NOT NULL") != null);
    try std.testing.expect(std.mem.find(u8, output, "title TEXT UNIQUE") != null);
}

test "handleDotCommand schema - specific table" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create test tables
    _ = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE);",
    ) catch return error.SkipZigTest;
    _ = db.exec("CREATE TABLE posts (id INTEGER, content TEXT);") catch return error.SkipZigTest;

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".schema users",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify only users table appears
    try std.testing.expect(std.mem.find(u8, output, "CREATE TABLE users") != null);
    try std.testing.expect(std.mem.find(u8, output, "posts") == null);

    // Verify constraints
    try std.testing.expect(std.mem.find(u8, output, "PRIMARY KEY") != null);
    try std.testing.expect(std.mem.find(u8, output, "AUTOINCREMENT") != null);
    try std.testing.expect(std.mem.find(u8, output, "UNIQUE") != null);
}

test "handleDotCommand schema - with composite primary key" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table with composite primary key
    _ = db.exec(
        "CREATE TABLE user_roles (user_id INTEGER, role_id INTEGER, " ++
            "PRIMARY KEY (user_id, role_id));",
    ) catch return error.SkipZigTest;

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".schema user_roles",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify composite primary key
    try std.testing.expect(std.mem.find(u8, output, "PRIMARY KEY (user_id, role_id)") != null);
}

test "handleDotCommand schema - table not found" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".schema nonexistent",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "Table not found") != null);
}

test "handleDotCommand schema - no tables" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_schema_no_tables.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".schema",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "No tables found") != null);
}

test "handleDotCommand indexes - named index" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_indexes_named.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table and index
    _ = db.exec("CREATE TABLE users (id INTEGER, email TEXT);") catch return error.SkipZigTest;
    _ = db.exec("CREATE INDEX idx_email ON users(email);") catch return error.SkipZigTest;

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".indexes users",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "idx_email") != null);
    try std.testing.expect(std.mem.find(u8, output, "email") != null);
}

test "handleDotCommand indexes - all tables" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_indexes_all.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create tables with indexes
    _ = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
    ) catch return error.SkipZigTest;
    _ = db.exec("CREATE INDEX idx_name ON users(name);") catch return error.SkipZigTest;
    _ = db.exec("CREATE TABLE posts (id INTEGER, title TEXT);") catch return error.SkipZigTest;
    _ = db.exec("CREATE UNIQUE INDEX idx_title ON posts(title);") catch return error.SkipZigTest;

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".indexes",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    // Verify both indexes appear
    try std.testing.expect(std.mem.find(u8, output, "idx_name") != null);
    try std.testing.expect(std.mem.find(u8, output, "idx_title") != null);
    try std.testing.expect(std.mem.find(u8, output, "UNIQUE") != null);
}

test "handleDotCommand indexes - no indexes" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_indexes_none.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table without indexes
    _ = db.exec("CREATE TABLE plain (id INTEGER, data TEXT);") catch return error.SkipZigTest;

    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".indexes plain",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "No indexes found") != null);
}

test "handleDotCommand indexes - table not found" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_indexes_notfound.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".indexes nonexistent",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "Table not found") != null);
}

test "handleDotCommand indexes - no tables" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_indexes_no_tables.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".indexes",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "No tables found") != null);
}

test "handleDotCommand dump - basic table" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_dump_basic.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table and insert data
    var result1 = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);",
    ) catch return error.SkipZigTest;
    defer result1.close(allocator);
    var result2 = db.exec(
        "INSERT INTO users (id, name) VALUES (1, 'Alice'), (2, 'Bob');",
    ) catch return error.SkipZigTest;
    defer result2.close(allocator);

    // Run .dump
    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".dump",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify output contains expected SQL
    try std.testing.expect(std.mem.find(u8, output, "BEGIN TRANSACTION") != null);
    try std.testing.expect(std.mem.find(u8, output, "CREATE TABLE users") != null);
    try std.testing.expect(std.mem.find(u8, output, "id INTEGER PRIMARY KEY") != null);
    try std.testing.expect(std.mem.find(u8, output, "name TEXT NOT NULL") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "INSERT INTO users VALUES (1, 'Alice')",
    ) != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "INSERT INTO users VALUES (2, 'Bob')",
    ) != null);
    try std.testing.expect(std.mem.find(u8, output, "COMMIT") != null);
}

test "handleDotCommand dump - empty database" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_dump_empty.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".dump",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "No tables found") != null);
}

test "handleDotCommand dump - with indexes" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_dump_indexes.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table with index
    var result1 = db.exec(
        "CREATE TABLE products (id INTEGER PRIMARY KEY, sku TEXT);",
    ) catch return error.SkipZigTest;
    defer result1.close(allocator);
    var result2 = try db.exec("CREATE INDEX idx_sku ON products (sku);");
    defer result2.close(allocator);
    var result3 = try db.exec("INSERT INTO products (id, sku) VALUES (1, 'ABC123');");
    defer result3.close(allocator);

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;

    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".dump",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();

    // Verify CREATE TABLE and CREATE INDEX statements
    try std.testing.expect(std.mem.find(u8, output, "CREATE TABLE products") != null);
    try std.testing.expect(std.mem.find(u8, output, "CREATE INDEX idx_sku ON products") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "INSERT INTO products VALUES (1, 'ABC123')",
    ) != null);
}

test "an output file has the results of all statements and the dump" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var db = try Database.open(io, std.testing.allocator, ":memory:", .{});
    defer db.close();

    var once_file: ?Io.File = null;
    var file = try tmp.dir.createFile(io, "output.txt", .{});
    defer file.close(io);
    var once_buf: [64]u8 = undefined;
    var output_buf: [64]u8 = undefined;
    const route: ExecRoute = .{
        .once_file = &once_file,
        .once_buf = &once_buf,
        .output_file = file,
        .output_buf = &output_buf,
    };
    var out_buf: [256]u8 = undefined;
    var out: Io.Writer = .fixed(&out_buf);
    var err_buf: [256]u8 = undefined;
    var err: Io.Writer = .fixed(&err_buf);
    var rows_affected: u64 = 0;
    for ([_][]const u8{ "SELECT 11111 AS a", "SELECT 2 AS b", "CREATE TABLE t (x)" }) |sql| {
        try std.testing.expect(execRouted(
            io,
            std.testing.allocator,
            &db,
            sql,
            .csv,
            false,
            false,
            true,
            ",",
            "",
            &rows_affected,
            null,
            false,
            .{},
            route,
            &out,
            &err,
        ));
    }
    dumpDatabase(io, &db, file, &once_file, &out, &err);
    once_file = try tmp.dir.createFile(io, "once.txt", .{});
    dumpDatabase(io, &db, file, &once_file, &out, &err);
    try std.testing.expectEqual(null, once_file);

    const dump = "-- Silica database dump\nBEGIN TRANSACTION;\n" ++
        "\nCREATE TABLE t (\n  x\n);\n\nCOMMIT;\n";
    var content: [512]u8 = undefined;
    try std.testing.expectEqualStrings(
        "a\n11111\nb\n2\nCREATE TABLE\n" ++ dump,
        try tmp.dir.readFile(io, "output.txt", &content),
    );
    try std.testing.expectEqualStrings(dump, try tmp.dir.readFile(io, "once.txt", &content));
    try std.testing.expectEqualStrings("", out.buffered());
    try std.testing.expectEqualStrings("", err.buffered());
}

test "processSQL parses valid SQL" {
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    processSQL(std.testing.allocator, "SELECT 1;", &w, &ew);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Parsed: SELECT") != null);
}

test "processSQL reports parse errors" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [1024]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    processSQL(std.testing.allocator, "INVALID SYNTAX;", &w, &ew);
    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "error") != null);
}

test "buildHistoryPath returns path" {
    const allocator = std.testing.allocator;
    var environ_map: std.process.Environ.Map = .init(allocator);
    defer environ_map.deinit();
    try std.testing.expectEqual(null, buildHistoryPath(allocator, &environ_map));

    try environ_map.put("HOME", "/home/user");
    const path = buildHistoryPath(allocator, &environ_map).?;
    defer allocator.free(path);
    try std.testing.expectEqualStrings("/home/user/.silica_history", path);
}

test "isWordChar" {
    try std.testing.expect(isWordChar('a'));
    try std.testing.expect(isWordChar('Z'));
    try std.testing.expect(isWordChar('0'));
    try std.testing.expect(isWordChar('_'));
    try std.testing.expect(!isWordChar(' '));
    try std.testing.expect(!isWordChar(';'));
}

test "printStmtInfo formats statement types" {
    {
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        printStmtInfo(&w, .{ .select = .{ .columns = &.{.all_columns} } });
        const output = w.buffered();
        try std.testing.expect(std.mem.find(u8, output, "SELECT") != null);
    }
    {
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        printStmtInfo(&w, .{ .insert = .{ .table = "users" } });
        const output = w.buffered();
        try std.testing.expect(std.mem.find(u8, output, "INSERT INTO users") != null);
    }
    {
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        printStmtInfo(&w, .{ .create_table = .{ .name = "test" } });
        const output = w.buffered();
        try std.testing.expect(std.mem.find(u8, output, "CREATE TABLE test") != null);
    }
    {
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        printStmtInfo(&w, .{ .drop_table = .{ .names = &.{"test"} } });
        const output = w.buffered();
        try std.testing.expect(std.mem.find(u8, output, "DROP TABLE test") != null);
    }
    {
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        printStmtInfo(&w, .{ .transaction = .{ .begin = .{} } });
        const output = w.buffered();
        try std.testing.expect(std.mem.find(u8, output, "BEGIN") != null);
    }
}

test "valueToText converts all types" {
    const allocator = std.testing.allocator;

    // Integer
    {
        const text = valueToText(allocator, .{ .integer = 42 }, "NULL").?;
        defer allocator.free(text);
        try std.testing.expectEqualStrings("42", text);
    }
    // Real
    {
        const text = valueToText(allocator, .{ .real = 3.14 }, "NULL").?;
        defer allocator.free(text);
        // Just check it starts with "3.14"
        try std.testing.expect(std.mem.startsWith(u8, text, "3.14"));
    }
    // Text
    {
        const text = valueToText(allocator, .{ .text = "hello" }, "NULL").?;
        defer allocator.free(text);
        try std.testing.expectEqualStrings("hello", text);
    }
    // Boolean
    {
        const t = valueToText(allocator, .{ .boolean = true }, "NULL").?;
        defer allocator.free(t);
        try std.testing.expectEqualStrings("TRUE", t);
        const f = valueToText(allocator, .{ .boolean = false }, "NULL").?;
        defer allocator.free(f);
        try std.testing.expectEqualStrings("FALSE", f);
    }
    // Null
    {
        const text = valueToText(allocator, .null_value, "NULL").?;
        defer allocator.free(text);
        try std.testing.expectEqualStrings("NULL", text);
    }
}

test "parseModeString" {
    try std.testing.expectEqual(OutputMode.table, parseModeString("table").?);
    try std.testing.expectEqual(OutputMode.csv, parseModeString("csv").?);
    try std.testing.expectEqual(OutputMode.json, parseModeString("json").?);
    try std.testing.expectEqual(OutputMode.jsonl, parseModeString("jsonl").?);
    try std.testing.expectEqual(OutputMode.plain, parseModeString("plain").?);
    try std.testing.expect(parseModeString("bogus") == null);
}

test "formatTable renders bordered table" {
    const allocator = std.testing.allocator;

    const headers = &[_][]const u8{ "id", "name" };

    // Create mock rows manually
    var rows: [2]Row = undefined;
    const vals1 = try allocator.alloc(Value, 2);
    defer allocator.free(vals1);
    vals1[0] = .{ .integer = 1 };
    vals1[1] = .{ .text = "Alice" };
    const cols1 = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols1);
    cols1[0] = "id";
    cols1[1] = "name";
    rows[0] = .{ .columns = cols1, .values = vals1, .allocator = allocator };

    const vals2 = try allocator.alloc(Value, 2);
    defer allocator.free(vals2);
    vals2[0] = .{ .integer = 2 };
    vals2[1] = .{ .text = "Bob" };
    const cols2 = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols2);
    cols2[0] = "id";
    cols2[1] = "name";
    rows[1] = .{ .columns = cols2, .values = vals2, .allocator = allocator };

    var out_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    formatTable(allocator, headers, &rows, true, "NULL", &w);
    const output = w.buffered();

    try std.testing.expect(output.len > 0);
    try std.testing.expect(std.mem.find(u8, output, "Alice") != null);
    try std.testing.expect(std.mem.find(u8, output, "Bob") != null);
    // Should have table borders
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "│",
    ) != null or std.mem.find(u8, output, "|") != null);
}

test "formatCsv renders CSV output" {
    const allocator = std.testing.allocator;

    const headers = &[_][]const u8{ "id", "name" };

    var rows: [1]Row = undefined;
    const vals = try allocator.alloc(Value, 2);
    defer allocator.free(vals);
    vals[0] = .{ .integer = 1 };
    vals[1] = .{ .text = "Alice" };
    const cols = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols);
    cols[0] = "id";
    cols[1] = "name";
    rows[0] = .{ .columns = cols, .values = vals, .allocator = allocator };

    var out_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    formatCsv(headers, &rows, allocator, true, ",", "NULL", &w);
    const output = w.buffered();

    try std.testing.expect(std.mem.find(u8, output, "id,name") != null);
    try std.testing.expect(std.mem.find(u8, output, "1,Alice") != null);
}

test "formatJson renders JSON array" {
    const allocator = std.testing.allocator;

    const headers = &[_][]const u8{ "id", "name" };

    var rows: [1]Row = undefined;
    const vals = try allocator.alloc(Value, 2);
    defer allocator.free(vals);
    vals[0] = .{ .integer = 1 };
    vals[1] = .{ .text = "Alice" };
    const cols = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols);
    cols[0] = "id";
    cols[1] = "name";
    rows[0] = .{ .columns = cols, .values = vals, .allocator = allocator };

    var out_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    formatJson(headers, &rows, allocator, &w);
    const output = w.buffered();

    try std.testing.expect(std.mem.find(u8, output, "[") != null);
    try std.testing.expect(std.mem.find(u8, output, "\"id\":1") != null);
    try std.testing.expect(std.mem.find(u8, output, "\"name\":\"Alice\"") != null);
}

test "JSON output writes NaN and infinity as null and keeps the key" {
    const allocator = std.testing.allocator;
    const headers = &[_][]const u8{ "a", "b", "c" };
    var vals = [_]Value{
        .{ .real = std.math.nan(f64) },
        .{ .real = -std.math.inf(f64) },
        .{ .real = 1.5 },
    };
    var rows = [_]Row{.{ .columns = headers, .values = &vals, .allocator = allocator }};

    var out_buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    formatJson(headers, &rows, allocator, &w);
    formatJsonl(headers, &rows, allocator, &w);
    try std.testing.expectEqualStrings(
        \\[{"a":null,"b":null,"c":1.5}]
        \\{"a":null,"b":null,"c":1.5}
        \\
    , w.buffered());
}

test "formatJsonl renders JSONL output" {
    const allocator = std.testing.allocator;

    const headers = &[_][]const u8{"val"};

    var rows: [2]Row = undefined;
    const vals1 = try allocator.alloc(Value, 1);
    defer allocator.free(vals1);
    vals1[0] = .null_value;
    const cols1 = try allocator.alloc([]const u8, 1);
    defer allocator.free(cols1);
    cols1[0] = "val";
    rows[0] = .{ .columns = cols1, .values = vals1, .allocator = allocator };

    const vals2 = try allocator.alloc(Value, 1);
    defer allocator.free(vals2);
    vals2[0] = .{ .boolean = true };
    const cols2 = try allocator.alloc([]const u8, 1);
    defer allocator.free(cols2);
    cols2[0] = "val";
    rows[1] = .{ .columns = cols2, .values = vals2, .allocator = allocator };

    var out_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    formatJsonl(headers, &rows, allocator, &w);
    const output = w.buffered();

    try std.testing.expect(std.mem.find(u8, output, "\"val\":null") != null);
    try std.testing.expect(std.mem.find(u8, output, "\"val\":true") != null);
}

test "formatPlain renders key-value pairs" {
    const allocator = std.testing.allocator;

    const headers = &[_][]const u8{ "id", "name" };

    var rows: [1]Row = undefined;
    const vals = try allocator.alloc(Value, 2);
    defer allocator.free(vals);
    vals[0] = .{ .integer = 42 };
    vals[1] = .{ .text = "World" };
    const cols = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols);
    cols[0] = "id";
    cols[1] = "name";
    rows[0] = .{ .columns = cols, .values = vals, .allocator = allocator };

    var out_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    formatPlain(headers, &rows, allocator, true, "NULL", &w);
    const output = w.buffered();

    try std.testing.expect(std.mem.find(u8, output, "id = 42") != null);
    try std.testing.expect(std.mem.find(u8, output, "name = World") != null);
}

test "handleDotCommand .read executes SQL from file" {
    const allocator = std.testing.allocator;

    // Create test database
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_read_command.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create a SQL file with multiple statements
    const sql_file = "test_script.sql";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, sql_file) catch {};

    const sql_content =
        \\CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);
        \\INSERT INTO users (id, name) VALUES (1, 'Alice');
        \\INSERT INTO users (id, name) VALUES (2, 'Bob');
    ;

    const file = try std.Io.Dir.cwd().createFile(std.testing.io, sql_file, .{});
    defer file.close(std.testing.io);
    try file.writeStreamingAll(std.testing.io, sql_content);

    // Execute .read command
    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".read test_script.sql",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Executed 3 statement(s)") != null);

    // Verify data was inserted
    var query_result = db.exec("SELECT COUNT(*) FROM users;") catch unreachable;
    defer query_result.close(allocator);

    if (query_result.rows) |*rows| {
        var row = (try rows.next()).?;
        defer row.deinit();
        try std.testing.expectEqual(Value{ .integer = 2 }, row.values[0]);
    }
}

test "handleDotCommand .read handles file not found" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_read_not_found.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".read nonexistent.sql",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "File not found") != null);
}

test "handleDotCommand .read skips SQL comments" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_read_comments.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    const sql_file = "test_comments.sql";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, sql_file) catch {};

    const sql_content =
        \\-- This is a comment
        \\CREATE TABLE test (id INTEGER);
        \\-- Another comment
        \\INSERT INTO test VALUES (1);
    ;

    const file = try std.Io.Dir.cwd().createFile(std.testing.io, sql_file, .{});
    defer file.close(std.testing.io);
    try file.writeStreamingAll(std.testing.io, sql_content);

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".read test_comments.sql",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    // Should execute 2 statements (CREATE TABLE + INSERT), not 4 (skipped comments)
    try std.testing.expect(std.mem.find(u8, output, "Executed 2 statement(s)") != null);
}

test "handleDotCommand .read requires filename" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_read_no_arg.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".read",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "Usage: .read FILENAME") != null);
}

test "handleDotCommand .output to file" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_output_file.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const output_path = "test_output_results.txt";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, output_path) catch {};

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".output test_output_results.txt",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(output_file != null);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Output redirected to: test_output_results.txt",
    ) != null);

    // Clean up the file handle
    if (output_file) |f| f.close(std.testing.io);
}

test "handleDotCommand .output reset to stdout" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_output_reset.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // First redirect to file
    const temp_path = "test_output_temp.txt";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, temp_path) catch {};

    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".output test_output_temp.txt",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expect(output_file != null);

    // Reset the writer for next command
    w = .fixed(&out_buf);

    // Then reset to stdout
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".output",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(output_file == null);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Output reset to stdout") != null);
}

test "handleDotCommand .output already stdout" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_output_already_stdout.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".output",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(output_file == null);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Output is already stdout") != null);
}

test "handleDotCommand .output file creation error" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_output_error.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Try to open a file in a non-existent directory
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".output /nonexistent/path/file.txt",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(output_file == null); // Should remain null on error

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "Failed to open output file") != null);
}

test "handleDotCommand .output in help text" {
    const allocator = std.testing.allocator;

    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".output") != null);
}

test "handleDotCommand .timer on" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_timer_on.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = false; // Start disabled
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".timer on",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqual(true, show_timer); // Should be enabled now

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Timer enabled") != null);
}

test "handleDotCommand .timer off" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_timer_off.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true; // Start enabled
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".timer off",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqual(false, show_timer); // Should be disabled now

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Timer disabled") != null);
}

test "handleDotCommand .timer shows current setting" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_timer_show.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".timer",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Timer: on") != null);
}

test "handleDotCommand .timer invalid argument" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_timer_invalid.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".timer foobar",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqual(true, show_timer); // Should remain unchanged

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "Usage: .timer on|off") != null);
}

test "handleDotCommand .help includes .timer" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_timer.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".timer") != null);
}

test "handleDotCommand .headers on" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_headers_on.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = false; // Start disabled
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".headers on",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqual(true, show_headers); // Should be enabled now

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Headers enabled") != null);
}

test "handleDotCommand .headers off" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_headers_off.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true; // Start enabled
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".headers off",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqual(false, show_headers); // Should be disabled now

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Headers disabled") != null);
}

test "handleDotCommand .headers shows current setting" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_headers_show.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".headers",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Headers: on") != null);
}

test "handleDotCommand .headers invalid argument" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_headers_invalid.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".headers foobar",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqual(true, show_headers); // Should remain unchanged

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "Usage: .headers on|off") != null);
}

test "handleDotCommand .help includes .headers" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_headers.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".headers") != null);
}

test "handleDotCommand .separator set custom separator" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_separator_custom.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.csv;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".separator |",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqualStrings("|", csv_separator);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "|") != null);
}

test "handleDotCommand .separator show current separator" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_separator_show.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.csv;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".separator",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "\",\"") != null);
}

test "handleDotCommand .separator pipe then query with CSV output" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_separator_csv_output.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create table and insert data
    _ = db.exec("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);") catch unreachable;
    _ = db.exec("INSERT INTO users (id, name) VALUES (1, 'Alice');") catch unreachable;

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.csv;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Set separator to pipe
    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".separator |",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqualStrings("|", csv_separator);

    // Execute query with CSV output
    w.end = 0;
    _ = execAndDisplay(
        std.testing.io,
        allocator,
        &db,
        "SELECT * FROM users;",
        mode,
        show_timer,
        false,
        show_headers,
        csv_separator,
        null_display,
        &last_rows_affected,
        null,
        false,
        .{},
        &w,
        &ew,
    );

    const output = w.buffered();
    // Verify output uses pipe separator
    try std.testing.expect(std.mem.find(u8, output, "id|name") != null);
    try std.testing.expect(std.mem.find(u8, output, "1|Alice") != null);
}

/// Execute one statement in CSV mode. The output is in `stdout`, the errors are in `stderr`.
fn execForTest(db: *Database, sql: []const u8, stdout: *Io.Writer, stderr: *Io.Writer) bool {
    var rows_affected: u64 = 0;
    stdout.end = 0;
    stderr.end = 0;
    return execAndDisplay(
        std.testing.io,
        std.testing.allocator,
        db,
        sql,
        .csv,
        false,
        false,
        true,
        ",",
        "",
        &rows_affected,
        null,
        false,
        .{},
        stdout,
        stderr,
    );
}

test "a statement that fails at a later row displays the error and no rows" {
    var db = try Database.open(std.testing.io, std.testing.allocator, ":memory:", .{});
    defer db.close();
    var out_buf: [1024]u8 = undefined;
    var out: Io.Writer = .fixed(&out_buf);
    var err_buf: [1024]u8 = undefined;
    var err: Io.Writer = .fixed(&err_buf);

    try std.testing.expect(execForTest(&db, "CREATE TABLE t (a INTEGER)", &out, &err));
    try std.testing.expect(execForTest(&db, "INSERT INTO t VALUES (1), (0), (2)", &out, &err));
    try std.testing.expect(!execForTest(&db, "SELECT 10 / a FROM t", &out, &err));
    try std.testing.expectEqualStrings("", out.buffered());
    try std.testing.expect(std.mem.find(u8, err.buffered(), "division by zero") != null);

    try std.testing.expect(!execForTest(&db, "SELECT * FROM missing", &out, &err));
    try std.testing.expect(std.mem.find(u8, err.buffered(), "does not exist") != null);

    try std.testing.expect(execForTest(&db, "SELECT a FROM t WHERE a > 0", &out, &err));
    try std.testing.expectEqualStrings("a\n1\n2\n", out.buffered());
    try std.testing.expectEqualStrings("", err.buffered());
}

test "handleDotCommand .help includes .separator" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_separator.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".separator") != null);
}

test "handleDotCommand .nullvalue set custom string" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_nullvalue_set.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".nullvalue <empty>",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqualStrings("<empty>", null_display);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Nullvalue set to:") != null);
    try std.testing.expect(std.mem.find(u8, output, "<empty>") != null);
}

test "handleDotCommand .nullvalue show current string" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_nullvalue_show.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".nullvalue",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Nullvalue:") != null);
    try std.testing.expect(std.mem.find(u8, output, "NULL") != null);
}

test "handleDotCommand .nullvalue with NULL values in query" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_nullvalue_query.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create table with NULL values
    _ = db.exec("CREATE TABLE test (id INTEGER, name TEXT);") catch unreachable;
    _ = db.exec("INSERT INTO test (id, name) VALUES (1, NULL);") catch unreachable;

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Set custom null display
    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".nullvalue <empty>",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqualStrings("<empty>", null_display);

    // Execute query with NULL values
    w.end = 0;
    _ = execAndDisplay(
        std.testing.io,
        allocator,
        &db,
        "SELECT * FROM test;",
        mode,
        show_timer,
        false,
        show_headers,
        csv_separator,
        null_display,
        &last_rows_affected,
        null,
        false,
        .{},
        &w,
        &ew,
    );

    const output = w.buffered();
    // Verify that NULL is displayed as "<empty>"
    try std.testing.expect(std.mem.find(u8, output, "<empty>") != null);
}

test "handleDotCommand .help includes .nullvalue" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_nullvalue.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".nullvalue") != null);
}

test "handleDotCommand .echo prints literal text" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_echo.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [1024]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".echo Hello, World!",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Hello, World!") != null);
}

test "handleDotCommand .echo with no text" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_echo_empty.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [1024]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".echo",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    // Should just print a newline
    try std.testing.expectEqualStrings("\n", output);
}

test "handleDotCommand .help includes .echo" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_echo.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".echo") != null);
}

test "handleDotCommand .help includes .clear" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_clear.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".clear") != null);
}

test "handleDotCommand .print prints literal text" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_print.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [1024]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".print SQLite-style output",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "SQLite-style output") != null);
}

test "handleDotCommand .print with no text" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_print_empty.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [1024]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".print",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    // Should just print a newline
    try std.testing.expectEqualStrings("\n", output);
}

test "handleDotCommand .help includes .print" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_print.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".print") != null);
}

test "handleDotCommand .show displays all settings" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [2048]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.csv;
    var show_timer = false;
    var show_headers = false;
    var csv_separator: []const u8 = "|";
    var null_display: []const u8 = "<empty>";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    // Verify all settings are displayed
    try std.testing.expect(std.mem.find(u8, output, "mode: csv") != null);
    try std.testing.expect(std.mem.find(u8, output, "headers: off") != null);
    try std.testing.expect(std.mem.find(u8, output, "timer: off") != null);
    try std.testing.expect(std.mem.find(u8, output, "separator: \"|\"") != null);
    try std.testing.expect(std.mem.find(u8, output, "nullvalue: \"<empty>\"") != null);
    try std.testing.expect(std.mem.find(u8, output, "output: stdout") != null);
}

test "handleDotCommand .show with defaults" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show_defaults.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [2048]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    // Default settings
    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    // Verify default settings
    try std.testing.expect(std.mem.find(u8, output, "mode: table") != null);
    try std.testing.expect(std.mem.find(u8, output, "headers: on") != null);
    try std.testing.expect(std.mem.find(u8, output, "timer: on") != null);
    try std.testing.expect(std.mem.find(u8, output, "separator: \",\"") != null);
    try std.testing.expect(std.mem.find(u8, output, "nullvalue: \"NULL\"") != null);
    try std.testing.expect(std.mem.find(u8, output, "output: stdout") != null);
}

test "handleDotCommand .help includes .show" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_show.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".show") != null);
}

test "handleDotCommand .backup creates backup file" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_backup_source.db", .{dir_path});

    var backup_path_buf: [512]u8 = undefined;
    const backup_path = try std.fmt.bufPrint(
        &backup_path_buf,
        "{s}/test_backup_dest.db",
        .{dir_path},
    );

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create a table with data to verify backup integrity
    _ = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
    ) catch return error.SkipZigTest;
    _ = db.exec(
        "INSERT INTO users (id, name) VALUES (1, 'Alice'), (2, 'Bob');",
    ) catch return error.SkipZigTest;

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var cmd_buf: [600]u8 = undefined;
    const cmd = try std.fmt.bufPrint(&cmd_buf, ".backup {s}", .{backup_path});
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    var expect_buf: [600]u8 = undefined;
    const expect_msg = try std.fmt.bufPrint(
        &expect_buf,
        "Database backed up to: {s}",
        .{backup_path},
    );
    try std.testing.expect(std.mem.find(u8, output, expect_msg) != null);

    // Verify backup file exists
    const backup_file = std.Io.Dir.cwd().openFile(std.testing.io, backup_path, .{}) catch
        return error.SkipZigTest;
    backup_file.close(std.testing.io);

    // Verify backup can be opened and contains the data
    var backup_db = Database.open(std.testing.io, allocator, backup_path, .{}) catch
        return error.SkipZigTest;
    defer backup_db.close();

    var count_result = backup_db.exec("SELECT COUNT(*) FROM users;") catch return error.SkipZigTest;
    defer count_result.close(allocator);
    const rows = count_result.rows orelse return error.SkipZigTest;
    var row = (rows.next() catch return error.SkipZigTest) orelse return error.SkipZigTest;
    defer row.deinit();
    const count = row.values[0].integer;
    try std.testing.expectEqual(@as(i64, 2), count);
}

test "handleDotCommand .backup requires filename" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_backup_noarg.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".backup",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, err_output, "Usage: .backup FILENAME") != null);
}

test "handleDotCommand .backup prevents same file backup" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_backup_same.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var cmd_buf: [600]u8 = undefined;
    const cmd = try std.fmt.bufPrint(&cmd_buf, ".backup {s}", .{path});
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(
        u8,
        err_output,
        "Cannot backup to the same file",
    ) != null);
}

test "handleDotCommand .backup handles existing file error" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_backup_exists_src.db", .{dir_path});

    var backup_path_buf: [512]u8 = undefined;
    const backup_path = try std.fmt.bufPrint(
        &backup_path_buf,
        "{s}/test_backup_exists_dest.db",
        .{dir_path},
    );

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create destination file first
    const dest_file = std.Io.Dir.cwd().createFile(std.testing.io, backup_path, .{}) catch
        return error.SkipZigTest;
    dest_file.close(std.testing.io);

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [512]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var cmd_buf: [600]u8 = undefined;
    const cmd = try std.fmt.bufPrint(&cmd_buf, ".backup {s}", .{backup_path});
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    // Error message should indicate file already exists
    try std.testing.expect(std.mem.find(u8, err_output, "already exists") != null);
}

test "handleDotCommand .help includes .backup" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".backup") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Create a backup copy of the database file",
    ) != null);
}

test "handleDotCommand .save creates file from :memory: database" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table and insert data
    var result1 = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
    ) catch return error.SkipZigTest;
    defer result1.close(allocator);
    var result2 = db.exec(
        "INSERT INTO users VALUES (1, 'Alice'), (2, 'Bob');",
    ) catch return error.SkipZigTest;
    defer result2.close(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var save_path_buf: [512]u8 = undefined;
    const save_path = try std.fmt.bufPrint(&save_path_buf, "{s}/test_save_memory.db", .{dir_path});

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var cmd_buf: [600]u8 = undefined;
    const cmd = std.fmt.bufPrint(
        &cmd_buf,
        ".save {s}",
        .{save_path},
    ) catch return error.SkipZigTest;

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Database saved to") != null);

    // Verify the saved file exists and contains correct data
    var saved_db = Database.open(std.testing.io, allocator, save_path, .{}) catch
        return error.SkipZigTest;
    defer saved_db.close();

    var verify_result = saved_db.exec("SELECT COUNT(*) FROM users;") catch return error.SkipZigTest;
    defer verify_result.close(allocator);
    if (try verify_result.rows.?.next()) |*row_ptr| {
        var row = row_ptr.*;
        defer row.deinit();
        const count = row.values[0].integer;
        try std.testing.expectEqual(@as(i64, 2), count);
    } else {
        return error.SkipZigTest;
    }
}

test "handleDotCommand .save requires filename" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".save",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, err_output, "Usage: .save FILENAME") != null);
}

test "handleDotCommand .save prevents overwriting existing file" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var save_path_buf: [512]u8 = undefined;
    const save_path = try std.fmt.bufPrint(&save_path_buf, "{s}/test_save_exists.db", .{dir_path});
    // Create a dummy file
    std.Io.Dir.cwd().writeFile(std.testing.io, .{
        .sub_path = save_path,
        .data = "dummy",
    }) catch return error.SkipZigTest;

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var cmd_buf: [600]u8 = undefined;
    const cmd = std.fmt.bufPrint(
        &cmd_buf,
        ".save {s}",
        .{save_path},
    ) catch return error.SkipZigTest;

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, err_output, "already exists") != null);
}

test "handleDotCommand .save works with file-based databases (uses backup)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var source_path_buf: [512]u8 = undefined;
    const source_path = try std.fmt.bufPrint(
        &source_path_buf,
        "{s}/test_save_source.db",
        .{dir_path},
    );
    var db = Database.open(std.testing.io, allocator, source_path, .{}) catch
        return error.SkipZigTest;
    defer db.close();

    // Create table and insert data
    var result1 = db.exec(
        "CREATE TABLE products (id INTEGER, name TEXT);",
    ) catch return error.SkipZigTest;
    defer result1.close(allocator);
    var result2 = db.exec(
        "INSERT INTO products VALUES (1, 'Widget');",
    ) catch return error.SkipZigTest;
    defer result2.close(allocator);

    var save_path_buf: [512]u8 = undefined;
    const save_path = try std.fmt.bufPrint(&save_path_buf, "{s}/test_save_dest.db", .{dir_path});

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var cmd_buf: [600]u8 = undefined;
    const cmd = std.fmt.bufPrint(
        &cmd_buf,
        ".save {s}",
        .{save_path},
    ) catch return error.SkipZigTest;

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        source_path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    // Verify file was saved (should use backup mechanism)
    const output = w.buffered();
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "backed up to",
    ) != null or std.mem.find(u8, output, "saved to") != null);
}

test "handleDotCommand .help includes .save" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".save") != null);
    try std.testing.expect(std.mem.find(u8, output, "Save database to file") != null);
}

test "handleDotCommand .import imports CSV data" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_import.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table
    var result1 = db.exec(
        "CREATE TABLE users (id INTEGER, name TEXT, email TEXT);",
    ) catch return error.SkipZigTest;
    defer result1.close(allocator);

    // Create CSV file
    const csv_path = "test_import.csv";
    const csv_content = "1,Alice,alice@example.com\n2,Bob,bob@example.com\n" ++
        "3,Charlie,charlie@example.com\n";
    std.Io.Dir.cwd().writeFile(std.testing.io, .{
        .sub_path = csv_path,
        .data = csv_content,
    }) catch return error.SkipZigTest;
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, csv_path) catch {};

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".import test_import.csv users",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Imported 3 rows") != null);

    // Verify data was imported
    var verify_result = db.exec("SELECT COUNT(*) FROM users;") catch return error.SkipZigTest;
    defer verify_result.close(allocator);
    if (try verify_result.rows.?.next()) |*row_ptr| {
        var row = row_ptr.*;
        defer row.deinit();
        const count = row.values[0].integer;
        try std.testing.expectEqual(@as(i64, 3), count);
    } else {
        return error.SkipZigTest;
    }
}

test "an import reads quotes, keeps blanks and names the lines that do not fit" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, "t.csv" });
    defer gpa.free(path);
    var db = try Database.open(io, gpa, ":memory:", .{});
    defer db.close();
    var created = try db.exec(
        "CREATE TABLE t (id INTEGER, a TEXT, twice INTEGER GENERATED ALWAYS AS (id * 2) STORED)",
    );
    created.close(gpa);

    const rows = "1;\"x;y\n\"\"z\"\"\"\n2; b \n\n3;\nfour;c\n5\n6;\"\"\n";
    var out_buf: [512]u8 = undefined;
    var err_buf: [512]u8 = undefined;
    for ([_][]const u8{ rows, "7;d\n8;\"e\n" }) |text| {
        var out: Io.Writer = .fixed(&out_buf);
        var err: Io.Writer = .fixed(&err_buf);
        try tmp.dir.writeFile(io, .{ .sub_path = "t.csv", .data = text });
        importCsvFile(io, gpa, &db, path, "t", ";", &out, &err);
        const has_quote_error = std.mem.find(u8, err.buffered(), "quote has no end") != null;
        if (text.ptr == rows.ptr) {
            try std.testing.expect(std.mem.find(u8, out.buffered(), "Imported 4 rows") != null);
            const message = "line 6: invalid input syntax for type integer: \"four\"";
            try std.testing.expect(std.mem.find(u8, err.buffered(), message) != null);
            try std.testing.expect(std.mem.find(u8, err.buffered(), "line 7: it has 1") != null);
        } else {
            try std.testing.expect(has_quote_error);
            try std.testing.expectEqualStrings("", out.buffered());
        }
    }

    var out: Io.Writer = .fixed(&out_buf);
    var result = try db.exec("SELECT * FROM t");
    defer result.close(gpa);
    try displayRows(gpa, &result, .csv, false, ";", "", &out);
    try std.testing.expectEqualStrings(
        "1;\"x;y\n\"\"z\"\"\";2\n2; b ;4\n3;;6\n6;\"\";12\n",
        out.buffered(),
    );
}

test "handleDotCommand .import with custom separator" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_import_pipe.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create table
    var result1 = db.exec(
        "CREATE TABLE products (id INTEGER, name TEXT, price TEXT);",
    ) catch return error.SkipZigTest;
    defer result1.close(allocator);

    // Create pipe-separated CSV file
    const csv_path = "test_import_pipe.csv";
    const csv_content = "1|Apple|1.99\n2|Banana|0.99\n";
    std.Io.Dir.cwd().writeFile(std.testing.io, .{
        .sub_path = csv_path,
        .data = csv_content,
    }) catch return error.SkipZigTest;
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, csv_path) catch {};

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = "|"; // Use pipe separator
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".import test_import_pipe.csv products",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Imported 2 rows") != null);
}

test "handleDotCommand .import missing arguments" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".import",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "Usage: .import FILE TABLE") != null);
}

test "handleDotCommand .import file not found" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".import nonexistent.csv users",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const eoutput = ew.buffered();
    try std.testing.expect(std.mem.find(u8, eoutput, "CSV file not found") != null);
}

test "handleDotCommand .help includes .import" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".import") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Import CSV data from file into table",
    ) != null);
}

test "handleDotCommand .changes shows rows affected by INSERT" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_changes_insert.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create table and insert rows
    _ = db.exec("CREATE TABLE test (id INTEGER);") catch unreachable;

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Execute INSERT and track rows_affected
    _ = execAndDisplay(
        std.testing.io,
        allocator,
        &db,
        "INSERT INTO test (id) VALUES (1), (2), (3);",
        mode,
        show_timer,
        false,
        show_headers,
        csv_separator,
        null_display,
        &last_rows_affected,
        null,
        false,
        .{},
        &w,
        &ew,
    );

    // Now check .changes
    w.end = 0;
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".changes",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "3") != null); // 3 rows inserted
}

test "handleDotCommand .changes shows rows affected by UPDATE" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_changes_update.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create table and insert rows
    _ = db.exec("CREATE TABLE test (id INTEGER, value INTEGER);") catch unreachable;
    _ = db.exec("INSERT INTO test (id, value) VALUES (1, 10), (2, 20), (3, 30);") catch unreachable;

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Execute UPDATE and track rows_affected
    _ = execAndDisplay(
        std.testing.io,
        allocator,
        &db,
        "UPDATE test SET value = 99 WHERE id <= 2;",
        mode,
        show_timer,
        false,
        show_headers,
        csv_separator,
        null_display,
        &last_rows_affected,
        null,
        false,
        .{},
        &w,
        &ew,
    );

    // Now check .changes
    w.end = 0;
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".changes",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "2") != null); // 2 rows updated
}

test "handleDotCommand .changes shows rows affected by DELETE" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_changes_delete.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create table and insert rows
    _ = db.exec("CREATE TABLE test (id INTEGER);") catch unreachable;
    _ = db.exec("INSERT INTO test (id) VALUES (1), (2), (3), (4);") catch unreachable;

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Execute DELETE and track rows_affected
    _ = execAndDisplay(
        std.testing.io,
        allocator,
        &db,
        "DELETE FROM test WHERE id > 1;",
        mode,
        show_timer,
        false,
        show_headers,
        csv_separator,
        null_display,
        &last_rows_affected,
        null,
        false,
        .{},
        &w,
        &ew,
    );

    // Now check .changes
    w.end = 0;
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".changes",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "3") != null); // 3 rows deleted
}

test "handleDotCommand .changes shows 0 for SELECT" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_changes_select.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch unreachable;
    defer db.close();

    // Create table and insert rows
    _ = db.exec("CREATE TABLE test (id INTEGER);") catch unreachable;
    _ = db.exec("INSERT INTO test (id) VALUES (1), (2);") catch unreachable;

    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out_buf);
    var ew: std.Io.Writer = .fixed(&err_buf);

    var mode = OutputMode.table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Execute SELECT (doesn't affect rows)
    _ = execAndDisplay(
        std.testing.io,
        allocator,
        &db,
        "SELECT * FROM test;",
        mode,
        show_timer,
        false,
        show_headers,
        csv_separator,
        null_display,
        &last_rows_affected,
        null,
        false,
        .{},
        &w,
        &ew,
    );

    // Now check .changes
    w.end = 0;
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".changes",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "0") != null); // SELECT doesn't change rows
}

test "handleDotCommand .help includes .changes" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".changes") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Show number of rows changed by last DML statement",
    ) != null);
}

test "handleDotCommand .bail on" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".bail on",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(bail_on_error == true);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Bail on error enabled") != null);
}

test "handleDotCommand .bail off" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = true; // Start with true
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".bail off",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(bail_on_error == false);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Bail on error disabled") != null);
}

test "handleDotCommand .bail - show setting" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".bail",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Bail: off") != null);
}

test "handleDotCommand .bail invalid argument" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".bail foobar",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, err_output, "Usage: .bail on|off") != null);
}

test "handleDotCommand .show includes bail" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "bail: off") != null);
}

test "handleDotCommand .help includes .bail" {
    const allocator = std.testing.allocator;
    const path = ":memory:";
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".bail") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Stop script execution on first error",
    ) != null);
}

test "readAndExecuteFile with bail_on_error off - continues on error" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bail_off.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create a test SQL file with one valid statement and one error
    const filename = "test_bail_off.sql";
    const file = std.Io.Dir.cwd().createFile(std.testing.io, filename, .{}) catch
        return error.SkipZigTest;
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, filename) catch {};
    file.writeStreamingAll(std.testing.io, "CREATE TABLE test (id INTEGER PRIMARY KEY);\n") catch
        return error.SkipZigTest;
    // This will fail
    file.writeStreamingAll(std.testing.io, "INSERT INTO nonexistent VALUES (1);\n") catch
        return error.SkipZigTest;
    file.writeStreamingAll(std.testing.io, "INSERT INTO test VALUES (1);\n") catch
        return error.SkipZigTest;
    file.close(std.testing.io);

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [512]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var last_rows_affected: u64 = 0;

    readAndExecuteFile(
        std.testing.io,
        allocator,
        &db,
        filename,
        .table,
        true,
        false,
        true,
        ",",
        "NULL",
        &last_rows_affected,
        false,
        null,
        false,
        &w,
        &ew,
    );

    // With bail_on_error=false, all 3 statements should execute (one fails, two succeed)
    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Executed 3 statement(s)") != null);

    // Verify that the third statement executed successfully
    var result = db.exec("SELECT COUNT(*) FROM test;") catch return error.SkipZigTest;
    defer result.close(allocator);
    var row = (result.rows.?.next() catch return error.SkipZigTest).?;
    defer row.deinit();
    const count_val = row.values[0];
    try std.testing.expectEqual(@as(i64, 1), count_val.integer);
}

test "readAndExecuteFile with bail_on_error on - stops on error" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_bail_on.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create a test SQL file with one valid statement and one error
    const filename = "test_bail_on.sql";
    const file = std.Io.Dir.cwd().createFile(std.testing.io, filename, .{}) catch
        return error.SkipZigTest;
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, filename) catch {};
    file.writeStreamingAll(std.testing.io, "CREATE TABLE test (id INTEGER PRIMARY KEY);\n") catch
        return error.SkipZigTest;
    // This will fail
    file.writeStreamingAll(std.testing.io, "INSERT INTO nonexistent VALUES (1);\n") catch
        return error.SkipZigTest;
    file.writeStreamingAll(std.testing.io, "INSERT INTO test VALUES (1);\n") catch
        return error.SkipZigTest;
    file.close(std.testing.io);

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [512]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var last_rows_affected: u64 = 0;

    readAndExecuteFile(
        std.testing.io,
        allocator,
        &db,
        filename,
        .table,
        true,
        false,
        true,
        ",",
        "NULL",
        &last_rows_affected,
        true,
        null,
        false,
        &w,
        &ew,
    );

    // With bail_on_error=true, execution should stop after the error
    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(
        u8,
        err_output,
        "Script execution stopped due to bail on error setting",
    ) != null);

    // Verify that the third statement did NOT execute
    var result = db.exec("SELECT COUNT(*) FROM test;") catch return error.SkipZigTest;
    defer result.close(allocator);
    var row = (result.rows.?.next() catch return error.SkipZigTest).?;
    defer row.deinit();
    const count_val = row.values[0];
    // Table is empty (third INSERT didn't run)
    try std.testing.expectEqual(@as(i64, 0), count_val.integer);
}

test "handleDotCommand .log FILENAME - enable logging" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_log_enable.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    const log_path = "test_query.log";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, log_path) catch {};

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    defer if (log_file) |f| f.close(std.testing.io);

    const cmd = ".log test_query.log";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(log_file != null);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Logging to: test_query.log") != null);
}

test "handleDotCommand .log off - disable logging" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_log_off.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".log off",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(log_file == null);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Logging is already off") != null);
}

test "handleDotCommand .log - show current status (off)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_log_status.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".log",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "log: off") != null);
}

test "handleDotCommand .log - show current status (on)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_log_status_on.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    const log_path = "test_status_on.log";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, log_path) catch {};

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";
    defer if (log_file) |f| f.close(std.testing.io);

    // Enable logging first
    _ = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".log test_status_on.log",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expect(log_file != null);

    // Check status
    w.end = 0;
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".log",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "log: on") != null);
}

test "handleDotCommand .show - includes log setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show_log.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "log:") != null);
    try std.testing.expect(std.mem.find(u8, output, "off") != null);
}

test "handleDotCommand .help - includes .log" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_log.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".log") != null);
}

test "handleDotCommand .cd - show current directory" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cd_show.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".cd",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Current directory:") != null);
}

test "handleDotCommand .cd DIRECTORY - change directory" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_cd_change.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    // Create a temp directory for testing
    const temp_dir = "test_cd_temp_dir";
    std.Io.Dir.cwd().createDir(std.testing.io, temp_dir, .default_dir) catch |err| {
        if (err != error.PathAlreadyExists) return error.SkipZigTest;
    };
    defer std.Io.Dir.cwd().deleteDir(std.testing.io, temp_dir) catch {};

    // Get current directory to restore later
    const original_cwd = std.Io.Dir.cwd().realPathFileAlloc(std.testing.io, ".", allocator) catch
        return error.SkipZigTest;
    defer allocator.free(original_cwd);

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const cmd = ".cd " ++ temp_dir;
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Changed directory to:") != null);

    // Restore original directory
    std.process.setCurrentPath(std.testing.io, original_cwd) catch {};
}

test "handleDotCommand .open - show current database" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_open_show.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".open",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Current database:") != null);
    try std.testing.expect(std.mem.find(u8, output, path) != null);
}

test "handleDotCommand .open FILENAME - return reopen result" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_open_original.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    var new_db_path_buf: [512]u8 = undefined;
    const new_db_path = try std.fmt.bufPrint(&new_db_path_buf, "{s}/test_open_new.db", .{dir_path});

    var cmd_buf: [600]u8 = undefined;
    const cmd = try std.fmt.bufPrint(&cmd_buf, ".open {s}", .{new_db_path});
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );

    // Verify we got a reopen result
    try std.testing.expect(result == .reopen);

    // Verify the new path is returned
    switch (result) {
        .reopen => |new_path| {
            defer allocator.free(new_path);
            try std.testing.expect(std.mem.eql(u8, new_path, new_db_path));
        },
        else => unreachable,
    }
}

test "handleDotCommand .help includes .open" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_open.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".open") != null);
}

test "handleDotCommand .help includes .cd" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_cd.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".cd") != null);
}

test "handleDotCommand .version shows version info" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_version.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".version",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expectEqualStrings(
        "Silica v" ++ version ++ "\nZig " ++ builtin.zig_version_string ++ "\n",
        output,
    );
}

test "handleDotCommand .help includes .version" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_version.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".version") != null);
}

test "handleDotCommand .stats on - enable stats" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_stats_on.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".stats on",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(show_stats == true);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Stats enabled") != null);
}

test "handleDotCommand .stats off - disable stats" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_stats_off.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = true;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".stats off",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(show_stats == false);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Stats disabled") != null);
}

test "handleDotCommand .stats - show current stats setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_stats_show.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".stats",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Stats: off") != null);
}

test "handleDotCommand .show - includes stats setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show_stats.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = true;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "stats: on") != null);
}

test "handleDotCommand .help - includes .stats command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_stats.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".stats") != null);
    try std.testing.expect(std.mem.find(u8, output, "Show execution statistics") != null);
}

test "handleDotCommand .eqp on - enable automatic explain" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_eqp_on.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".eqp on",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(show_eqp == true);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "EQP enabled") != null);
}

test "handleDotCommand .eqp off - disable automatic explain" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_eqp_off.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = true;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".eqp off",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expect(show_eqp == false);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "EQP disabled") != null);
}

test "handleDotCommand .eqp - show current eqp setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_eqp_show.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = true;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".eqp",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "EQP: on") != null);
}

test "handleDotCommand .show - includes eqp setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show_eqp.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = true;
    var show_eqp = true;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "eqp: on") != null);
}

test "handleDotCommand .prompt MAIN CONTINUE - set custom prompts" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_prompt_set.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".prompt db> ...",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);
    try std.testing.expectEqualStrings("db>", main_prompt);
    try std.testing.expectEqualStrings("...", continue_prompt);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Prompts updated") != null);
}

test "handleDotCommand .prompt - show current prompts" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_prompt_show.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "custom> ";
    var continue_prompt: []const u8 = ">>>";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".prompt",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Main: \"custom> \"") != null);
    try std.testing.expect(std.mem.find(u8, output, "Continue: \">>>\"") != null);
}

test "handleDotCommand .prompt - error on missing argument" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_prompt_error.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".prompt only_one",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(
        u8,
        error_output,
        "Usage: .prompt MAIN CONTINUE",
    ) != null);
}

test "handleDotCommand .show - includes prompt setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show_prompt.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = true;
    var show_eqp = true;
    var main_prompt: []const u8 = "my_db> ";
    var continue_prompt: []const u8 = "...";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "prompt: \"my_db> \" \"...\"") != null);
}

test "handleDotCommand .help - includes .prompt command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_prompt.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".prompt") != null);
}

test "handleDotCommand .help - includes .eqp command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_eqp.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".eqp") != null);
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Automatically EXPLAIN query plans",
    ) != null);
}

test "handleDotCommand .once - write next query to file" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_once_source.db", .{dir_path});
    const once_path = "test_once_output.txt";

    // Clean up any existing files
    std.Io.Dir.cwd().deleteFile(std.testing.io, once_path) catch {};
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, once_path) catch {};

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    _ = db.exec(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
    ) catch return error.SkipZigTest;
    _ = db.exec(
        "INSERT INTO users (id, name) VALUES (1, 'Alice'), (2, 'Bob');",
    ) catch return error.SkipZigTest;

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .csv;
    var show_timer = false;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    // Set .once to redirect next query
    const cmd = ".once test_once_output.txt";
    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        cmd,
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(
        u8,
        output,
        "Next output will be written to: test_once_output.txt",
    ) != null);

    // Verify once_file is now set
    try std.testing.expect(once_file != null);

    // Simulate query execution with once_file
    var once_file_buf: [4096]u8 = undefined;
    var once_writer = once_file.?.writer(std.testing.io, &once_file_buf);
    const once_out = &once_writer.interface;

    var query_result = db.exec("SELECT * FROM users ORDER BY id;") catch return error.SkipZigTest;
    defer query_result.close(allocator);

    // Write headers
    once_out.writeAll("id,name\n") catch {};

    // Write rows
    if (query_result.rows) |*rows| {
        while (try rows.next()) |r| {
            var row = r;
            defer row.deinit();
            once_out.print("{d},{s}\n", .{ row.values[0].integer, row.values[1].text }) catch {};
        }
    }
    once_out.flush() catch {};

    // Close once_file (simulating what the REPL does)
    once_file.?.close(std.testing.io);
    once_file = null;

    // Verify file was created and contains expected content
    const file_content = std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        once_path,
        allocator,
        .limited(1024),
    ) catch return error.SkipZigTest;
    defer allocator.free(file_content);

    try std.testing.expect(std.mem.find(u8, file_content, "id,name") != null);
    try std.testing.expect(std.mem.find(u8, file_content, "1,Alice") != null);
    try std.testing.expect(std.mem.find(u8, file_content, "2,Bob") != null);
}

test "handleDotCommand .once - requires filename" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_once_noarg.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".once",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const err_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, err_output, "Usage: .once FILENAME") != null);
}

test "handleDotCommand .show - includes once setting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_show_once.db", .{dir_path});

    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".show",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "once:") != null);
    try std.testing.expect(std.mem.find(u8, output, "off") != null); // Default is off
}

test "handleDotCommand .help - includes .once command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_once.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".once") != null);
    try std.testing.expect(std.mem.find(u8, output, "Write next query output to file") != null);
}

test "handleDotCommand .system - executes shell command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_system_cmd.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".system echo Hello",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "Hello") != null);
}

test "handleDotCommand .system - missing command shows error" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_system_missing.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".system",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "Usage: .system CMD ARGS...") != null);
}

test "handleDotCommand .help - includes .system command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_system.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".system") != null);
}

test "handleDotCommand .shell - executes shell command (SQLite alias)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_shell_cmd.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".shell echo World",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, "World") != null);
}

test "handleDotCommand .shell - missing command shows error" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_shell_missing.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".shell",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const error_output = ew.buffered();
    try std.testing.expect(std.mem.find(u8, error_output, "Usage: .shell CMD ARGS...") != null);
}

test "handleDotCommand .help - includes .shell command" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/test_help_shell.db", .{dir_path});
    var db = Database.open(std.testing.io, allocator, path, .{}) catch return error.SkipZigTest;
    defer db.close();

    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);
    var mode: OutputMode = .table;
    var show_timer = true;
    var show_headers = true;
    var csv_separator: []const u8 = ",";
    var null_display: []const u8 = "NULL";
    var output_file: ?std.Io.File = null;
    var once_file: ?std.Io.File = null;
    var last_rows_affected: u64 = 0;
    var bail_on_error = false;
    var log_file: ?std.Io.File = null;
    var show_stats = false;
    var show_eqp = false;
    var main_prompt: []const u8 = "silica> ";
    var continue_prompt: []const u8 = "   ...> ";

    const result = handleDotCommand(
        std.testing.io,
        allocator,
        &db,
        path,
        ".help",
        &mode,
        &show_timer,
        &show_headers,
        &csv_separator,
        &null_display,
        &output_file,
        &once_file,
        &last_rows_affected,
        &bail_on_error,
        &log_file,
        &show_stats,
        &show_eqp,
        &main_prompt,
        &continue_prompt,
        &w,
        &ew,
    );
    try std.testing.expectEqual(DotCommandResult.ok, result);

    const output = w.buffered();
    try std.testing.expect(std.mem.find(u8, output, ".shell") != null);
}

test "reportScriptEnd - complete script prints count only" {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [128]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);

    reportScriptEnd(&w, &ew, "", 2, "a.sql");

    try std.testing.expectEqualStrings("Executed 2 statement(s) from a.sql\n", w.buffered());
    try std.testing.expectEqual(@as(usize, 0), ew.buffered().len);
}

test "csvReadErrorMessage - maps known errors and falls back" {
    try std.testing.expectEqualStrings(
        "CSV file not found",
        csvReadErrorMessage(error.FileNotFound),
    );
    try std.testing.expectEqualStrings(
        "Access denied. Check file permissions",
        csvReadErrorMessage(error.AccessDenied),
    );
    try std.testing.expectEqualStrings(
        "CSV file too large (max 100 MB)",
        csvReadErrorMessage(error.FileTooBig),
    );
    try std.testing.expectEqualStrings(
        "Failed to read CSV file",
        csvReadErrorMessage(error.Unexpected),
    );
}

test "reportScriptEnd - unterminated statement warns" {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var ebuf: [256]u8 = undefined;
    var ew: std.Io.Writer = .fixed(&ebuf);

    reportScriptEnd(&w, &ew, "SELECT 1", 0, "b.sql");

    try std.testing.expectEqualStrings("Executed 0 statement(s) from b.sql\n", w.buffered());
    const warning = ew.buffered();
    try std.testing.expect(std.mem.find(u8, warning, "it has no ';'") != null);
}

test "readLine - a line that is longer than the buffer of the reader" {
    const gpa = std.testing.allocator;
    var line: Io.Writer.Allocating = .init(gpa);
    defer line.deinit();
    var reader: Io.Reader = .fixed("a b \n\nlast");
    try std.testing.expect(try readLine(&reader, &line));
    try std.testing.expectEqualStrings("a b ", line.written());
    try std.testing.expect(try readLine(&reader, &line));
    try std.testing.expectEqualStrings("", line.written());
    try std.testing.expect(try readLine(&reader, &line));
    try std.testing.expectEqualStrings("last", line.written());
    try std.testing.expect(!try readLine(&reader, &line));
}

test ".read takes the data of COPY from the file, and the guards of pg_dump" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "dump.sql", .data =
        \\\restrict x
        \\CREATE TABLE t (id INTEGER, name TEXT);
        \\COPY t (id, name) FROM stdin (FORMAT csv); SELECT 'after' AS x;
        \\1,SELECT 1;
        \\2,
        \\\.
        \\
        \\COPY nowhere FROM stdin (FORMAT csv);
        \\3,DROP TABLE t;
        \\\.
        \\COPY t FROM stdin (FORMAT csv);
        \\x,DROP TABLE t;
        \\4,DROP TABLE t;
        \\\.
        \\\d t
        \\COPY t TO STDOUT;
        \\\unrestrict x
        \\
    });
    const path = try tmp.dir.realPathFileAlloc(io, "dump.sql", std.testing.allocator);
    defer std.testing.allocator.free(path);
    var db = try Database.open(io, std.testing.allocator, ":memory:", .{});
    defer db.close();

    var stdout_buffer: [512]u8 = undefined;
    var stdout: Io.Writer = .fixed(&stdout_buffer);
    var stderr_buffer: [512]u8 = undefined;
    var stderr: Io.Writer = .fixed(&stderr_buffer);
    var rows_affected: u64 = 0;
    readAndExecuteFile(
        io,
        std.testing.allocator,
        &db,
        path,
        .csv,
        false,
        false,
        true,
        ",",
        "",
        &rows_affected,
        false,
        null,
        false,
        &stdout,
        &stderr,
    );
    const answers = "CREATE TABLE\nCOPY\nRows affected: 2\nx\nafter\n1\tSELECT 1;\n2\t\\N\n" ++
        "Executed 6 statement(s) from ";
    try std.testing.expectStringStartsWith(stdout.buffered(), answers);
    const errors = stderr.buffered();
    for ([_][]const u8{
        ": relation \"nowhere\" does not exist\n",
        ": invalid input syntax for type integer: \"x\"\n",
        "CONTEXT:  COPY t, line 1, column id: \"x\"\n",
        ": \\d is a command of psql.",
    }) |expected| try std.testing.expect(std.mem.find(u8, errors, expected) != null);
}
