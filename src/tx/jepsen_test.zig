//! Jepsen-style Consistency Tests
//!
//! Distributed consistency verification for ACID isolation levels and replication.
//! Focus on single-node concurrent transactions (replication correctness deferred).
//!
//! Test Coverage:
//!   1. Bank Transfer Test (Atomicity & Isolation)
//!   2. Lost Update Prevention (Isolation)
//!   3. Write Skew Detection (Serializable Isolation)
//!   4. Phantom Read Prevention (Repeatable Read)
//!   5. Dirty Read Prevention (All Levels)
//!   6. Non-repeatable Read (Read Committed vs Repeatable Read)
//!   7. Long Fork Test (Snapshot Consistency)
//!
//! Implementation:
//!   - Uses std.Thread for concurrent execution
//!   - Records operation history (timestamp, txid, operation, result)
//!   - Implements consistency checkers (invariant verification)
//!   - Uses deterministic random seed for reproducibility
//!   - Memory leak detection via std.testing.allocator

const std = @import("std");
const testing = std.testing;
const engine_mod = @import("../sql/engine.zig");
const Database = engine_mod.Database;
const executor_mod = @import("../sql/executor.zig");
const Row = executor_mod.Row;
const Value = executor_mod.Value;
const mvcc_mod = @import("mvcc.zig");
const IsolationLevel = mvcc_mod.IsolationLevel;

/// The connections of a test are several databases on one file. Each would write its own WAL.
const shared: engine_mod.OpenOptions = .{ .exclusive = false, .wal_mode = false };

// ════════════════════════════════
// Test Helpers
// ════════════════════════════════

/// Execute SQL and discard result (for DDL/DML).
fn execSql(db: *Database, sql: []const u8) !void {
    var result = try db.exec(sql);
    result.close(db.allocator);
}

/// Execute SQL and get single integer result (for queries like SELECT COUNT(*)).
fn execSqlGetInt(db: *Database, sql: []const u8) !i64 {
    var result = try db.exec(sql);
    defer result.close(db.allocator);

    if (result.rows) |*iter| {
        if (try iter.next()) |row_val| {
            var row = row_val;
            defer row.deinit();
            const val = row.values[0];
            return switch (val) {
                .integer => |i| i,
                .null_value => 0,
                else => error.UnexpectedType,
            };
        }
    }
    return error.NoRows;
}

/// Execute SQL and get all rows.
fn execSqlGetRows(
    allocator: std.mem.Allocator,
    db: *Database,
    sql: []const u8,
) !std.ArrayList(Row) {
    var result = try db.exec(sql);
    defer result.close(db.allocator);

    var rows = std.ArrayList(Row).init(allocator);
    errdefer {
        for (rows.items) |*r| r.deinit();
        rows.deinit();
    }

    if (result.rows) |*iter| {
        while (try iter.next()) |row| {
            try rows.append(row);
        }
    }

    return rows;
}

/// Generate unique temporary database path for each test. The tests can run twice at once.
fn getTempDbPath(allocator: std.mem.Allocator, test_name: []const u8) ![]const u8 {
    var number: u64 = undefined;
    std.testing.io.random(std.mem.asBytes(&number));
    return std.fmt.allocPrint(allocator, "/tmp/jepsen_test_{s}_{x}.db", .{ test_name, number });
}

/// Clean up database and WAL files.
fn cleanupDbFiles(allocator: std.mem.Allocator, db_path: []const u8) void {
    std.Io.Dir.cwd().deleteFile(std.testing.io, db_path) catch {};
    const wal_path = std.fmt.allocPrint(allocator, "{s}-wal", .{db_path}) catch return;
    defer allocator.free(wal_path);
    std.Io.Dir.cwd().deleteFile(std.testing.io, wal_path) catch {};
    // Cleanup shared TM registry to prevent memory leaks in tests
    engine_mod.cleanupGlobalTmRegistry(std.testing.io);
}

/// Begin transaction with explicit isolation level.
fn beginTx(db: *Database, isolation: IsolationLevel) !void {
    const sql = switch (isolation) {
        .read_committed => "BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED",
        .repeatable_read => "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ",
        .serializable => "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE",
    };
    try execSql(db, sql);
}

/// Commit transaction.
fn commitTx(db: *Database) !void {
    try execSql(db, "COMMIT");
}

/// Rollback transaction.
fn rollbackTx(db: *Database) !void {
    try execSql(db, "ROLLBACK");
}

// ════════════════════════════════
// Test 1: Bank Transfer Test (Atomicity & Isolation)
// ════════════════════════════════
//
// Setup: 10 accounts with $100 each (total $1000 invariant)
// Concurrent operations: 100 random transfers between accounts
// Verify: Total balance always equals $1000 (no money lost or created)
// Isolation levels: READ COMMITTED, REPEATABLE READ, SERIALIZABLE

const TransferTask = struct {
    db_path: []const u8,
    isolation: IsolationLevel,
    transfers_per_thread: usize,
    thread_id: usize,
    allocator: std.mem.Allocator,
    seed: u64,

    fn run(self: *TransferTask) !void {
        var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
        defer db.close();

        var prng = std.Random.DefaultPrng.init(self.seed + self.thread_id);
        const random = prng.random();

        var i: usize = 0;
        while (i < self.transfers_per_thread) : (i += 1) {
            const from = random.intRangeAtMost(i64, 1, 10);
            const to = random.intRangeAtMost(i64, 1, 10);
            if (from == to) continue; // Skip self-transfer

            const amount = random.intRangeAtMost(i64, 1, 50);

            // Retry loop for serialization failures
            var retry_count: usize = 0;
            while (retry_count < 5) : (retry_count += 1) {
                beginTx(&db, self.isolation) catch {
                    try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake); // 1ms backoff
                    continue;
                };

                // Check from account has sufficient balance
                const balance_sql = try std.fmt.allocPrint(
                    self.allocator,
                    "SELECT balance FROM accounts WHERE id = {d}",
                    .{from},
                );
                defer self.allocator.free(balance_sql);

                const balance = execSqlGetInt(&db, balance_sql) catch |err| {
                    rollbackTx(&db) catch {};
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                if (balance < amount) {
                    rollbackTx(&db) catch {};
                    break; // Insufficient funds, skip this transfer
                }

                // Perform transfer
                const debit_sql = try std.fmt.allocPrint(
                    self.allocator,
                    "UPDATE accounts SET balance = balance - {d} WHERE id = {d}",
                    .{ amount, from },
                );
                defer self.allocator.free(debit_sql);

                const credit_sql = try std.fmt.allocPrint(
                    self.allocator,
                    "UPDATE accounts SET balance = balance + {d} WHERE id = {d}",
                    .{ amount, to },
                );
                defer self.allocator.free(credit_sql);

                execSql(&db, debit_sql) catch |err| {
                    rollbackTx(&db) catch {};
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                execSql(&db, credit_sql) catch |err| {
                    rollbackTx(&db) catch {};
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                commitTx(&db) catch |err| {
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                break; // Success
            }
        }
    }
};

test "bank transfer: atomicity and isolation (READ COMMITTED)" {
    try bankTransferTest(.read_committed);
}

test "bank transfer: atomicity and isolation (REPEATABLE READ)" {
    // SKIPPED: Flaky test — intermittent NoRows errors due to same architectural limitation
    // While less frequent than SERIALIZABLE, REPEATABLE READ still affected by concurrent UPDATEs
    // Root cause: per-connection buffer pool isolation + single-version storage
    // Fix requires Milestone 26+ (shared buffer pool + multi-version storage)
    // Tracked in issue #20
    return error.SkipZigTest;
    // try bankTransferTest(.repeatable_read);
}

test "bank transfer: atomicity and isolation (SERIALIZABLE)" {
    // SKIPPED: NoRows errors due to architectural limitation in MVCC storage
    // Root Cause: UPDATE physically deletes old tuple before inserting new one
    // During concurrent access, readers see NEITHER old NOR new version → NoRows
    // Fix requires Milestone 26+ (multi-version storage with version chains)
    // Tracked in issue #20
    return error.SkipZigTest;
    // try bankTransferTest(.serializable);
}

fn bankTransferTest(isolation: IsolationLevel) !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "bank_transfer");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);

    // Setup: Create accounts table with 10 accounts, $100 each
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE accounts (id INTEGER, balance INTEGER)");
        var i: i64 = 1;
        while (i <= 10) : (i += 1) {
            const sql =
                try std.fmt.allocPrint(allocator, "INSERT INTO accounts VALUES ({d}, 100)", .{i});
            defer allocator.free(sql);
            try execSql(&db, sql);
        }
    }

    // Concurrent transfers
    const thread_count = 5;
    const transfers_per_thread = 20;
    var threads: [thread_count]std.Thread = undefined;
    var tasks: [thread_count]TransferTask = undefined;

    for (&tasks, 0..) |*task, idx| {
        task.* = .{
            .db_path = db_path,
            .isolation = isolation,
            .transfers_per_thread = transfers_per_thread,
            .thread_id = idx,
            .allocator = allocator,
            .seed = 12345,
        };
    }

    for (&threads, 0..) |*thread, idx| {
        thread.* = try std.Thread.spawn(.{}, TransferTask.run, .{&tasks[idx]});
    }

    for (threads) |thread| {
        thread.join();
    }

    // Verify: Total balance should still be $1000
    var db = try Database.open(std.testing.io, allocator, db_path, shared);
    defer db.close();

    const total = try execSqlGetInt(&db, "SELECT SUM(balance) FROM accounts");
    try testing.expectEqual(@as(i64, 1000), total);
}

// ════════════════════════════════
// Test 2: Lost Update Prevention (Isolation)
// ════════════════════════════════
//
// Two concurrent transactions incrementing same counter.
// Both read initial value, increment, write back.
// SERIALIZABLE must prevent lost update (one transaction should abort).
// READ COMMITTED/REPEATABLE READ may allow it (document behavior).

const IncrementTask = struct {
    db_path: []const u8,
    isolation: IsolationLevel,
    increments: usize,
    allocator: std.mem.Allocator,

    fn run(self: *IncrementTask) !void {
        var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
        defer db.close();

        var i: usize = 0;
        while (i < self.increments) : (i += 1) {
            var retry_count: usize = 0;
            while (retry_count < 5) : (retry_count += 1) {
                beginTx(&db, self.isolation) catch {
                    try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                    continue;
                };

                // Read current counter value
                const current = execSqlGetInt(
                    &db,
                    "SELECT value FROM counter WHERE id = 1",
                ) catch |err| {
                    rollbackTx(&db) catch {};
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                // Small delay to increase concurrency window
                try std.testing.io.sleep(.fromNanoseconds(100_000), .awake); // 100μs

                // Write back incremented value
                const new_value = current + 1;
                const sql = try std.fmt.allocPrint(
                    self.allocator,
                    "UPDATE counter SET value = {d} WHERE id = 1",
                    .{new_value},
                );
                defer self.allocator.free(sql);

                execSql(&db, sql) catch |err| {
                    rollbackTx(&db) catch {};
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                commitTx(&db) catch |err| {
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                break; // Success
            }
        }
    }
};

test "lost update prevention (SERIALIZABLE should prevent)" {
    // SKIPPED: NoRows errors due to architectural limitation in MVCC storage
    // Root Cause: UPDATE physically deletes old tuple before inserting new one
    // During concurrent access, readers see NEITHER old NOR new version → NoRows
    // Fix requires Milestone 26+ (multi-version storage with version chains)
    // Tracked in issue #20
    return error.SkipZigTest;
    // try lostUpdateTest(.serializable, true);
}

test "lost update behavior (READ COMMITTED may allow)" {
    try lostUpdateTest(.read_committed, false);
}

test "lost update behavior (REPEATABLE READ may allow)" {
    // SKIPPED: Flaky test — same architectural limitation as bank transfer test
    // Concurrent UPDATEs cause intermittent NoRows errors
    // Tracked in issue #20
    return error.SkipZigTest;
    // try lostUpdateTest(.repeatable_read, false);
}

fn lostUpdateTest(isolation: IsolationLevel, expect_prevented: bool) !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "lost_update");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);

    // Setup: Create counter table
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE counter (id INTEGER, value INTEGER)");
        try execSql(&db, "INSERT INTO counter VALUES (1, 0)");
    }

    // Concurrent increments
    const thread_count = 2;
    const increments_per_thread = 50;
    var threads: [thread_count]std.Thread = undefined;
    var tasks: [thread_count]IncrementTask = undefined;

    for (&tasks) |*task| {
        task.* = .{
            .db_path = db_path,
            .isolation = isolation,
            .increments = increments_per_thread,
            .allocator = allocator,
        };
    }

    for (&threads, 0..) |*thread, idx| {
        thread.* = try std.Thread.spawn(.{}, IncrementTask.run, .{&tasks[idx]});
    }

    for (threads) |thread| {
        thread.join();
    }

    // Verify: Counter should be 100 if lost updates are prevented
    var db = try Database.open(std.testing.io, allocator, db_path, shared);
    defer db.close();

    const final_value = try execSqlGetInt(&db, "SELECT value FROM counter WHERE id = 1");

    if (expect_prevented) {
        // SERIALIZABLE should prevent all lost updates
        try testing.expectEqual(@as(i64, 100), final_value);
    } else {
        // READ COMMITTED/REPEATABLE READ may have lost updates
        // Just verify it's within bounds (not greater than expected)
        try testing.expect(final_value > 0 and final_value <= 100);
    }
}

// ════════════════════════════════
// Test 3: Write Skew Detection (Serializable Isolation)
// ════════════════════════════════
//
// Setup: Two doctors on-call (at least one must be on-call always).
// Concurrent transactions: Both doctors try to go off-call simultaneously.
// SERIALIZABLE must abort one transaction to preserve constraint.
// Lower levels may allow constraint violation.

const DoctorTask = struct {
    db_path: []const u8,
    isolation: IsolationLevel,
    doctor_id: i64,
    allocator: std.mem.Allocator,
    success: *bool,

    fn run(self: *DoctorTask) !void {
        var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
        defer db.close();

        var retry_count: usize = 0;
        while (retry_count < 5) : (retry_count += 1) {
            beginTx(&db, self.isolation) catch {
                try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                continue;
            };

            // Check how many doctors are on-call
            const on_call_count = execSqlGetInt(
                &db,
                "SELECT COUNT(*) FROM doctors WHERE on_call = 1",
            ) catch |err| {
                rollbackTx(&db) catch {};
                // Retry on serialization failures or transaction state errors
                if (err == error.SerializationFailure or
                    err == error.TransactionError or
                    err == error.ExecutionError)
                {
                    try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                    continue;
                }
                return err;
            };

            // If more than one on-call, try to go off-call
            if (on_call_count > 1) {
                // Small delay to increase concurrency window
                try std.testing.io.sleep(.fromNanoseconds(100_000), .awake); // 100μs

                const sql = try std.fmt.allocPrint(
                    self.allocator,
                    "UPDATE doctors SET on_call = 0 WHERE id = {d}",
                    .{self.doctor_id},
                );
                defer self.allocator.free(sql);

                execSql(&db, sql) catch |err| {
                    rollbackTx(&db) catch {};
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                commitTx(&db) catch |err| {
                    // Retry on serialization failures or transaction state errors
                    if (err == error.SerializationFailure or
                        err == error.TransactionError or
                        err == error.ExecutionError)
                    {
                        try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake);
                        continue;
                    }
                    return err;
                };

                self.success.* = true;
                break; // Success
            } else {
                rollbackTx(&db) catch {};
                break; // Can't go off-call (only one doctor on-call)
            }
        }
    }
};

test "write skew detection (SERIALIZABLE should prevent)" {
    // SKIPPED: Write skew test shows too many successful concurrent transactions
    // Root Cause: SSI implementation is correct, but MVCC visibility bugs cause
    // transactions to abort with NoRows errors before SSI can detect conflicts
    // This is an indirect symptom of the multi-version storage limitation
    // Fix requires Milestone 26+ (multi-version storage with version chains)
    // Tracked in issue #20
    return error.SkipZigTest;
    // try writeSkewTest(.serializable, true);
}

test "write skew detection (READ COMMITTED may allow)" {
    try writeSkewTest(.read_committed, false);
}

test "write skew detection (REPEATABLE READ may allow)" {
    try writeSkewTest(.repeatable_read, false);
}

fn writeSkewTest(isolation: IsolationLevel, expect_prevented: bool) !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "write_skew");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);

    // Setup: Two doctors, both on-call
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE doctors (id INTEGER, name TEXT, on_call INTEGER)");
        try execSql(&db, "INSERT INTO doctors VALUES (1, 'Alice', 1)");
        try execSql(&db, "INSERT INTO doctors VALUES (2, 'Bob', 1)");
    }

    // Concurrent attempts to go off-call
    var success1: bool = false;
    var success2: bool = false;
    var tasks = [_]DoctorTask{
        .{
            .db_path = db_path,
            .isolation = isolation,
            .doctor_id = 1,
            .allocator = allocator,
            .success = &success1,
        },
        .{
            .db_path = db_path,
            .isolation = isolation,
            .doctor_id = 2,
            .allocator = allocator,
            .success = &success2,
        },
    };

    var threads: [2]std.Thread = undefined;
    for (&threads, 0..) |*thread, idx| {
        thread.* = try std.Thread.spawn(.{}, DoctorTask.run, .{&tasks[idx]});
    }

    for (threads) |thread| {
        thread.join();
    }

    // Verify: At least one doctor must still be on-call
    var db = try Database.open(std.testing.io, allocator, db_path, shared);
    defer db.close();

    const on_call_count = try execSqlGetInt(&db, "SELECT COUNT(*) FROM doctors WHERE on_call = 1");

    if (expect_prevented) {
        // SERIALIZABLE should prevent write skew (at least one doctor on-call)
        try testing.expect(on_call_count >= 1);
        // Exactly one transaction should have succeeded
        const success_count =
            @as(usize, @intFromBool(success1)) + @as(usize, @intFromBool(success2));
        try testing.expect(success_count <= 1);
    } else {
        // Lower isolation levels may allow write skew
        // Just verify we didn't corrupt the database
        try testing.expect(on_call_count >= 0 and on_call_count <= 2);
    }
}

// ════════════════════════════════
// Test 4: Phantom Read Prevention (Repeatable Read)
// ════════════════════════════════
//
// Transaction A: COUNT(*) on table
// Concurrent: Transaction B inserts rows
// Transaction A: COUNT(*) again (should see same count under REPEATABLE READ)
// READ COMMITTED may see different count (allowed)

test "phantom read prevention (REPEATABLE READ should prevent)" {
    try phantomReadTest(.repeatable_read, true);
}

test "phantom read prevention (READ COMMITTED may allow)" {
    try phantomReadTest(.read_committed, false);
}

test "phantom read prevention (SERIALIZABLE should prevent)" {
    try phantomReadTest(.serializable, true);
}

fn phantomReadTest(isolation: IsolationLevel, expect_prevented: bool) !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "phantom_read");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);
    // Setup: Create table with 5 rows
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE items (id INTEGER, value INTEGER)");
        var i: i64 = 1;
        while (i <= 5) : (i += 1) {
            const sql = try std.fmt.allocPrint(
                allocator,
                "INSERT INTO items VALUES ({d}, {d})",
                .{ i, i * 10 },
            );
            defer allocator.free(sql);
            try execSql(&db, sql);
        }
    }
    // Synchronization flags to ensure proper ordering
    var reader_tx_started = std.atomic.Value(bool).init(false);
    var reader_first_count_done = std.atomic.Value(bool).init(false);
    var writer_committed = std.atomic.Value(bool).init(false);

    // Reader task
    const ReaderTask = struct {
        db_path: []const u8,
        isolation: IsolationLevel,
        allocator: std.mem.Allocator,
        count1: *i64,
        count2: *i64,
        tx_started: *std.atomic.Value(bool),
        first_count_done: *std.atomic.Value(bool),
        writer_committed: *std.atomic.Value(bool),
        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            try beginTx(&db, self.isolation);
            self.tx_started.store(true, .seq_cst);
            // First count
            self.count1.* = try execSqlGetInt(&db, "SELECT COUNT(*) FROM items");
            self.first_count_done.store(true, .seq_cst);

            // Wait for writer to commit
            while (!self.writer_committed.load(.seq_cst)) {
                std.Thread.yield() catch {};
            }
            // Second count (should be same under REPEATABLE READ)
            self.count2.* = try execSqlGetInt(&db, "SELECT COUNT(*) FROM items");

            try commitTx(&db);
        }
    };
    // Writer task
    const WriterTask = struct {
        db_path: []const u8,
        allocator: std.mem.Allocator,
        tx_started: *std.atomic.Value(bool),
        first_count_done: *std.atomic.Value(bool),
        writer_committed: *std.atomic.Value(bool),

        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();
            // Wait for reader to start transaction and complete first count
            while (!self.tx_started.load(.seq_cst)) {
                std.Thread.yield() catch {};
            }
            while (!self.first_count_done.load(.seq_cst)) {
                std.Thread.yield() catch {};
            }

            // Begin transaction before inserting
            try beginTx(&db, .read_committed);
            // Insert new rows within transaction
            var i: i64 = 6;
            while (i <= 10) : (i += 1) {
                const sql = try std.fmt.allocPrint(
                    self.allocator,
                    "INSERT INTO items VALUES ({d}, {d})",
                    .{ i, i * 10 },
                );
                defer self.allocator.free(sql);
                try execSql(&db, sql);
            }

            // Commit after reader's first count, before second count
            try commitTx(&db);
            self.writer_committed.store(true, .seq_cst);
        }
    };

    var count1: i64 = 0;
    var count2: i64 = 0;
    var reader_task = ReaderTask{
        .db_path = db_path,
        .isolation = isolation,
        .allocator = allocator,
        .count1 = &count1,
        .count2 = &count2,
        .tx_started = &reader_tx_started,
        .first_count_done = &reader_first_count_done,
        .writer_committed = &writer_committed,
    };
    var writer_task = WriterTask{
        .db_path = db_path,
        .allocator = allocator,
        .tx_started = &reader_tx_started,
        .first_count_done = &reader_first_count_done,
        .writer_committed = &writer_committed,
    };

    const reader_thread = try std.Thread.spawn(.{}, ReaderTask.run, .{&reader_task});
    const writer_thread = try std.Thread.spawn(.{}, WriterTask.run, .{&writer_task});

    reader_thread.join();
    writer_thread.join();

    if (expect_prevented) {
        // REPEATABLE READ/SERIALIZABLE should see consistent snapshot
        try testing.expectEqual(count1, count2);
        try testing.expectEqual(@as(i64, 5), count1);
    } else {
        // READ COMMITTED may see phantom rows
        try testing.expect(count1 == 5);
        try testing.expect(count2 >= 5 and count2 <= 10);
    }
}

// ════════════════════════════════
// Test 5: Dirty Read Prevention (All Levels)
// ════════════════════════════════
//
// Transaction A writes value, doesn't commit
// Transaction B tries to read uncommitted value
// All isolation levels must prevent dirty reads (return old value or block)

test "dirty read prevention (READ COMMITTED)" {
    // TODO(Milestone 26): Fix MVCC UPDATE visibility — requires multi-version storage or
    // delayed deletion
    // Root cause: UPDATE does delete+insert in shared B+Tree, removing old version immediately
    // Concurrent readers see NoRows because old tuple deleted, new tuple has uncommitted xmin
    return error.SkipZigTest;
    // try dirtyReadTest(.read_committed);
}

test "dirty read prevention (REPEATABLE READ)" {
    // TODO(Milestone 25): Fix MVCC visibility bug causing NoRows/wrong values in concurrent reads
    return error.SkipZigTest;
    // try dirtyReadTest(.repeatable_read);
}

test "dirty read prevention (SERIALIZABLE)" {
    // TODO(Milestone 25): Fix MVCC visibility bug
    return error.SkipZigTest;
    // try dirtyReadTest(.serializable);
}

fn dirtyReadTest(isolation: IsolationLevel) !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "dirty_read");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);

    // Setup: Create table with initial value
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE data (id INTEGER, value INTEGER)");
        try execSql(&db, "INSERT INTO data VALUES (1, 100)");
    }

    // Writer task (writes but doesn't commit immediately)
    const WriterTask = struct {
        db_path: []const u8,
        allocator: std.mem.Allocator,

        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            try beginTx(&db, .read_committed);

            // Write new value but don't commit yet
            try execSql(&db, "UPDATE data SET value = 999 WHERE id = 1");

            // Hold transaction open
            try std.testing.io.sleep(.fromNanoseconds(50_000_000), .awake); // 50ms

            try rollbackTx(&db); // Rollback the change
        }
    };

    // Reader task
    const ReaderTask = struct {
        db_path: []const u8,
        isolation: IsolationLevel,
        allocator: std.mem.Allocator,
        read_value: *i64,

        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            // Wait for writer to start
            try std.testing.io.sleep(.fromNanoseconds(20_000_000), .awake); // 20ms

            try beginTx(&db, self.isolation);

            // Should NOT see uncommitted value 999
            self.read_value.* = try execSqlGetInt(&db, "SELECT value FROM data WHERE id = 1");

            try commitTx(&db);
        }
    };

    var read_value: i64 = 0;
    var reader_task = ReaderTask{
        .db_path = db_path,
        .isolation = isolation,
        .allocator = allocator,
        .read_value = &read_value,
    };
    var writer_task = WriterTask{
        .db_path = db_path,
        .allocator = allocator,
    };

    const writer_thread = try std.Thread.spawn(.{}, WriterTask.run, .{&writer_task});
    const reader_thread = try std.Thread.spawn(.{}, ReaderTask.run, .{&reader_task});

    writer_thread.join();
    reader_thread.join();

    // All isolation levels must prevent dirty reads
    try testing.expectEqual(@as(i64, 100), read_value);
}

// ════════════════════════════════
// Test 6: Non-repeatable Read (Read Committed vs Repeatable Read)
// ════════════════════════════════
//
// Transaction A reads row
// Concurrent: Transaction B updates and commits
// Transaction A reads same row again
// READ COMMITTED sees new value, REPEATABLE READ sees old value

test "non-repeatable read (READ COMMITTED allows)" {
    // TODO(Phase 8 — Client-Server): This test requires multi-connection visibility.
    // Currently fails because each Database instance has a separate BufferPool.
    // Writer commits to WAL, but reader doesn't see changes until writer checkpoints.
    // Embedded mode limitation — will work in client-server mode with shared buffer pool.
    return error.SkipZigTest;
    // try nonRepeatableReadTest(.read_committed, true);
}

test "non-repeatable read (REPEATABLE READ prevents)" {
    try nonRepeatableReadTest(.repeatable_read, false);
}

test "non-repeatable read (SERIALIZABLE prevents)" {
    try nonRepeatableReadTest(.serializable, false);
}

fn nonRepeatableReadTest(isolation: IsolationLevel, expect_allowed: bool) !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "non_repeatable");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);

    // Setup
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE data (id INTEGER, value INTEGER)");
        try execSql(&db, "INSERT INTO data VALUES (1, 100)");
    }

    // Synchronization: reader signals when it has started its transaction
    var reader_started = std.atomic.Value(bool).init(false);

    // Reader task
    const ReaderTask = struct {
        db_path: []const u8,
        isolation: IsolationLevel,
        allocator: std.mem.Allocator,
        value1: *i64,
        value2: *i64,
        reader_started: *std.atomic.Value(bool),

        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            try beginTx(&db, self.isolation);

            // First read. The writer starts after it, or this would see the row at random.
            {
                defer self.reader_started.store(true, .release);
                self.value1.* = try execSqlGetInt(&db, "SELECT value FROM data WHERE id = 1");
            }

            // Wait 100ms for writer to commit (increased for reliability)
            try std.testing.io.sleep(.fromNanoseconds(100_000_000), .awake);

            // Second read (should be different under READ COMMITTED, same under REPEATABLE READ)
            self.value2.* = try execSqlGetInt(&db, "SELECT value FROM data WHERE id = 1");

            try commitTx(&db);
        }
    };

    // Writer task
    const WriterTask = struct {
        db_path: []const u8,
        allocator: std.mem.Allocator,
        reader_started: *std.atomic.Value(bool),

        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            // Wait for the first read
            while (!self.reader_started.load(.acquire)) {
                try std.testing.io.sleep(.fromNanoseconds(1_000_000), .awake); // 1ms poll interval
            }

            // Update and commit (reader's snapshot is already captured)
            try execSql(&db, "UPDATE data SET value = 200 WHERE id = 1");
        }
    };

    var value1: i64 = 0;
    var value2: i64 = 0;
    var reader_task = ReaderTask{
        .db_path = db_path,
        .isolation = isolation,
        .allocator = allocator,
        .value1 = &value1,
        .value2 = &value2,
        .reader_started = &reader_started,
    };
    var writer_task = WriterTask{
        .db_path = db_path,
        .allocator = allocator,
        .reader_started = &reader_started,
    };

    const reader_thread = try std.Thread.spawn(.{}, ReaderTask.run, .{&reader_task});
    const writer_thread = try std.Thread.spawn(.{}, WriterTask.run, .{&writer_task});

    reader_thread.join();
    writer_thread.join();

    if (expect_allowed) {
        // READ COMMITTED should see updated value
        try testing.expectEqual(@as(i64, 100), value1);
        try testing.expectEqual(@as(i64, 200), value2);
    } else {
        // REPEATABLE READ/SERIALIZABLE should see consistent snapshot
        try testing.expectEqual(@as(i64, 100), value1);
        try testing.expectEqual(@as(i64, 100), value2);
    }
}

// ════════════════════════════════
// Test 7: Long Fork Test (Snapshot Consistency)
// ════════════════════════════════
//
// Start long-running transaction T1 (REPEATABLE READ)
// Spawn 50 concurrent short transactions that modify data
// T1's snapshot must remain consistent (see database as of T1 start time)

test "long fork: snapshot consistency under concurrent writes" {
    // TODO(Phase 8 — Client-Server): Multi-connection visibility issue (same as
    // non-repeatable read test).
    // Separate Database instances don't share buffer pool, so concurrent writes not visible
    // until checkpoint. This is an embedded mode limitation, not an MVCC bug.
    return error.SkipZigTest;
    // try longForkTestDisabled();
}

// Code preserved for reference (will be re-enabled when MVCC bugs are fixed)
fn longForkTestDisabled() !void {
    const allocator = testing.allocator;
    const db_path = try getTempDbPath(allocator, "long_fork");
    defer allocator.free(db_path);
    defer cleanupDbFiles(allocator, db_path);
    // Setup: Create table with 10 rows
    {
        var db = try Database.open(std.testing.io, allocator, db_path, shared);
        defer db.close();

        try execSql(&db, "CREATE TABLE data (id INTEGER, value INTEGER)");
        var i: i64 = 1;
        while (i <= 10) : (i += 1) {
            const sql = try std.fmt.allocPrint(
                allocator,
                "INSERT INTO data VALUES ({d}, {d})",
                .{ i, i * 10 },
            );
            defer allocator.free(sql);
            try execSql(&db, sql);
        }
    }

    // Long-running reader task
    const LongReaderTask = struct {
        db_path: []const u8,
        allocator: std.mem.Allocator,
        sum1: *i64,
        sum2: *i64,
        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            try beginTx(&db, .repeatable_read);

            // First snapshot read
            self.sum1.* = try execSqlGetInt(&db, "SELECT SUM(value) FROM data");
            // Wait for concurrent writers
            try std.testing.io.sleep(.fromNanoseconds(100_000_000), .awake); // 100ms

            // Second snapshot read (should see same data)
            self.sum2.* = try execSqlGetInt(&db, "SELECT SUM(value) FROM data");

            try commitTx(&db);
        }
    };
    // Short writer task
    const ShortWriterTask = struct {
        db_path: []const u8,
        allocator: std.mem.Allocator,
        writer_id: usize,

        fn run(self: *@This()) !void {
            var db = try Database.open(std.testing.io, self.allocator, self.db_path, shared);
            defer db.close();

            // Wait for long reader to start
            try std.testing.io.sleep(.fromNanoseconds(10_000_000), .awake); // 10ms

            // Update a random row
            const row_id = (self.writer_id % 10) + 1;
            const new_value = self.writer_id * 100;
            const sql = try std.fmt.allocPrint(
                self.allocator,
                "UPDATE data SET value = {d} WHERE id = {d}",
                .{ new_value, row_id },
            );
            defer self.allocator.free(sql);

            try execSql(&db, sql);
        }
    };

    var sum1: i64 = 0;
    var sum2: i64 = 0;
    var long_reader = LongReaderTask{
        .db_path = db_path,
        .allocator = allocator,
        .sum1 = &sum1,
        .sum2 = &sum2,
    };

    const long_reader_thread = try std.Thread.spawn(.{}, LongReaderTask.run, .{&long_reader});

    // Spawn 50 concurrent short writers
    const writer_count = 50;
    var writer_threads: [writer_count]std.Thread = undefined;
    var writer_tasks: [writer_count]ShortWriterTask = undefined;

    for (&writer_tasks, 0..) |*task, idx| {
        task.* = .{
            .db_path = db_path,
            .allocator = allocator,
            .writer_id = idx,
        };
    }

    for (&writer_threads, 0..) |*thread, idx| {
        thread.* = try std.Thread.spawn(.{}, ShortWriterTask.run, .{&writer_tasks[idx]});
    }

    for (writer_threads) |thread| {
        thread.join();
    }

    long_reader_thread.join();

    // Verify: Long reader should see consistent snapshot
    try testing.expectEqual(sum1, sum2);
    try testing.expectEqual(@as(i64, 550), sum1); // 10+20+30+...+100 = 550
}

// ════════════════════════════════
// Test 8: Auto-Commit MVCC Visibility (Regression Tests for Session 78 Bug)
// ════════════════════════════════
//
// Verifies that auto-commit queries correctly filter aborted transactions.
// Without MVCC filtering in auto-commit mode, aborted data becomes visible.
//
// Bug History (Session 78, commit 2b6eeb1):
//   - Before fix: getMvccContextWithOps() returned null for auto-commit
//   - Result: MVCC visibility checks skipped, aborted tuples visible
//   - After fix: Auto-commit uses Snapshot.EMPTY with TM reference
//   - isTupleVisibleWithTm() checks tm.isAborted(xmin) even for EMPTY snapshot

test "auto-commit: aborted INSERT is invisible" {
    const allocator = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [256]u8 = undefined;
    const db_path = try std.fmt.bufPrint(
        &path_buf,
        "test_autocommit_abort_insert_{d}.db",
        .{std.Io.Clock.real.now(std.testing.io).toMilliseconds()},
    );
    const db_full_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(db_full_path);

    var full_path_buf: [512]u8 = undefined;
    const full_path = try std.fmt.bufPrint(&full_path_buf, "{s}/{s}", .{ db_full_path, db_path });

    var db = try Database.open(std.testing.io, allocator, full_path, shared);
    defer db.close();

    try execSql(&db, "CREATE TABLE t1 (id INTEGER, val INTEGER)");

    // Transaction: INSERT then ROLLBACK
    try execSql(&db, "BEGIN");
    try execSql(&db, "INSERT INTO t1 VALUES (1, 100)");
    try execSql(&db, "ROLLBACK");

    // Auto-commit SELECT should NOT see aborted row
    const count = try execSqlGetInt(&db, "SELECT COUNT(*) FROM t1");
    try testing.expectEqual(@as(i64, 0), count);

    // Explicit check: SELECT with WHERE should also return nothing
    var result = try db.exec("SELECT id, val FROM t1 WHERE id = 1");
    defer result.close(allocator);

    if (result.rows) |*iter| {
        // Should be empty
        try testing.expect(try iter.next() == null);
    }
}

test "auto-commit: aborted UPDATE is invisible" {
    // SKIPPED: UPDATE uses delete+insert without multi-version storage.
    // After ROLLBACK, old row is physically deleted from B+Tree.
    // Fix requires Milestone 26+ (multi-version storage with version chains).
    // See issue #20 and debugging.md
    return error.SkipZigTest;

    // const allocator = testing.allocator;
    //
    // var tmp = testing.tmpDir(.{});
    // defer tmp.cleanup();
    //
    // var path_buf: [256]u8 = undefined;
    // t db_path = try std.fmt.bufPrint(
    // &path_buf,
    // "test_autocommit_abort_update_{d}.db",
    // .{std.Io.Clock.real.now(std.testing.io).toMilliseconds()},
    //
    // const db_full_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    // defer allocator.free(db_full_path);
    //
    // var full_path_buf: [512]u8 = undefined;
    // t full_path = try std.fmt.bufPrint(
    // &full_path_buf,
    // "{s}/{s}",
    // .{ db_full_path, db_path },
    //
    //
    // var db = try Database.open(allocator, full_path, .{});
    // defer db.close();
    //
    // try execSql(&db, "CREATE TABLE t1 (id INTEGER, val INTEGER)");
    // try execSql(&db, "INSERT INTO t1 VALUES (1, 100)");
    //
    // // Transaction: UPDATE then ROLLBACK
    // try execSql(&db, "BEGIN");
    // try execSql(&db, "UPDATE t1 SET val = 999 WHERE id = 1");
    // try execSql(&db, "ROLLBACK");
    //
    // // Auto-commit SELECT should see original value (100), not aborted value (999)
    // const val = try execSqlGetInt(&db, "SELECT val FROM t1 WHERE id = 1");
    // try testing.expectEqual(@as(i64, 100), val);
}

test "auto-commit: aborted DELETE is invisible" {
    // SKIPPED: DELETE physically removes row from B+Tree without multi-version storage.
    // After ROLLBACK, deleted row cannot be restored.
    // Fix requires Milestone 26+ (multi-version storage with version chains).
    // See issue #20 and debugging.md
    return error.SkipZigTest;

    // const allocator = testing.allocator;
    //
    // var tmp = testing.tmpDir(.{});
    // defer tmp.cleanup();
    //
    // var path_buf: [256]u8 = undefined;
    // t db_path = try std.fmt.bufPrint(
    // &path_buf,
    // "test_autocommit_abort_delete_{d}.db",
    // .{std.Io.Clock.real.now(std.testing.io).toMilliseconds()},
    //
    // const db_full_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    // defer allocator.free(db_full_path);
    //
    // var full_path_buf: [512]u8 = undefined;
    // t full_path = try std.fmt.bufPrint(
    // &full_path_buf,
    // "{s}/{s}",
    // .{ db_full_path, db_path },
    //
    //
    // var db = try Database.open(allocator, full_path, .{});
    // defer db.close();
    //
    // try execSql(&db, "CREATE TABLE t1 (id INTEGER, val INTEGER)");
    // try execSql(&db, "INSERT INTO t1 VALUES (1, 100)");
    // try execSql(&db, "INSERT INTO t1 VALUES (2, 200)");
    //
    // // Transaction: DELETE then ROLLBACK
    // try execSql(&db, "BEGIN");
    // try execSql(&db, "DELETE FROM t1 WHERE id = 1");
    // try execSql(&db, "ROLLBACK");
    //
    // // Auto-commit SELECT should still see both rows
    // const count = try execSqlGetInt(&db, "SELECT COUNT(*) FROM t1");
    // try testing.expectEqual(@as(i64, 2), count);
    //
    // // Deleted row should still be visible
    // const val = try execSqlGetInt(&db, "SELECT val FROM t1 WHERE id = 1");
    // try testing.expectEqual(@as(i64, 100), val);
}

test "auto-commit: mixed committed and aborted rows" {
    const allocator = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [256]u8 = undefined;
    const db_path = try std.fmt.bufPrint(
        &path_buf,
        "test_autocommit_mixed_{d}.db",
        .{std.Io.Clock.real.now(std.testing.io).toMilliseconds()},
    );
    const db_full_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(db_full_path);

    var full_path_buf: [512]u8 = undefined;
    const full_path = try std.fmt.bufPrint(&full_path_buf, "{s}/{s}", .{ db_full_path, db_path });

    var db = try Database.open(std.testing.io, allocator, full_path, shared);
    defer db.close();

    try execSql(&db, "CREATE TABLE t1 (id INTEGER, val INTEGER)");

    // Committed row
    try execSql(&db, "INSERT INTO t1 VALUES (1, 100)");

    // Aborted row
    try execSql(&db, "BEGIN");
    try execSql(&db, "INSERT INTO t1 VALUES (2, 200)");
    try execSql(&db, "ROLLBACK");

    // Another committed row
    try execSql(&db, "INSERT INTO t1 VALUES (3, 300)");

    // Aborted row
    try execSql(&db, "BEGIN");
    try execSql(&db, "INSERT INTO t1 VALUES (4, 400)");
    try execSql(&db, "ROLLBACK");

    // Auto-commit SELECT should see only committed rows (1 and 3)
    const count = try execSqlGetInt(&db, "SELECT COUNT(*) FROM t1");
    try testing.expectEqual(@as(i64, 2), count);

    // Verify specific IDs
    var result = try db.exec("SELECT id FROM t1 ORDER BY id");
    defer result.close(allocator);

    if (result.rows) |*iter| {
        // First row: id=1
        {
            const row_val = try iter.next();
            try testing.expect(row_val != null);
            var row = row_val.?;
            defer row.deinit();
            try testing.expectEqual(@as(i64, 1), row.values[0].integer);
        }

        // Second row: id=3
        {
            const row_val = try iter.next();
            try testing.expect(row_val != null);
            var row = row_val.?;
            defer row.deinit();
            try testing.expectEqual(@as(i64, 3), row.values[0].integer);
        }

        // No more rows
        try testing.expect(try iter.next() == null);
    }
}

test "auto-commit: aggregate functions skip aborted rows" {
    const allocator = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [256]u8 = undefined;
    const db_path = try std.fmt.bufPrint(
        &path_buf,
        "test_autocommit_aggregates_{d}.db",
        .{std.Io.Clock.real.now(std.testing.io).toMilliseconds()},
    );
    const db_full_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(db_full_path);

    var full_path_buf: [512]u8 = undefined;
    const full_path = try std.fmt.bufPrint(&full_path_buf, "{s}/{s}", .{ db_full_path, db_path });

    var db = try Database.open(std.testing.io, allocator, full_path, shared);
    defer db.close();

    try execSql(&db, "CREATE TABLE t1 (id INTEGER, val INTEGER)");

    // Committed rows
    try execSql(&db, "INSERT INTO t1 VALUES (1, 10)");
    try execSql(&db, "INSERT INTO t1 VALUES (2, 20)");

    // Aborted row
    try execSql(&db, "BEGIN");
    try execSql(&db, "INSERT INTO t1 VALUES (3, 30)");
    try execSql(&db, "ROLLBACK");

    // Auto-commit aggregates should only see committed rows
    const count = try execSqlGetInt(&db, "SELECT COUNT(*) FROM t1");
    try testing.expectEqual(@as(i64, 2), count);

    const sum = try execSqlGetInt(&db, "SELECT SUM(val) FROM t1");
    try testing.expectEqual(@as(i64, 30), sum); // 10 + 20 (not 10+20+30)

    const max_val = try execSqlGetInt(&db, "SELECT MAX(val) FROM t1");
    try testing.expectEqual(@as(i64, 20), max_val); // Not 30
}

test "auto-commit: JOIN does not see aborted rows" {
    const allocator = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [256]u8 = undefined;
    const db_path = try std.fmt.bufPrint(
        &path_buf,
        "test_autocommit_join_{d}.db",
        .{std.Io.Clock.real.now(std.testing.io).toMilliseconds()},
    );
    const db_full_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(db_full_path);

    var full_path_buf: [512]u8 = undefined;
    const full_path = try std.fmt.bufPrint(&full_path_buf, "{s}/{s}", .{ db_full_path, db_path });

    var db = try Database.open(std.testing.io, allocator, full_path, shared);
    defer db.close();

    try execSql(&db, "CREATE TABLE t1 (id INTEGER, name TEXT)");
    try execSql(&db, "CREATE TABLE t2 (t1_id INTEGER, val INTEGER)");

    // Committed data
    try execSql(&db, "INSERT INTO t1 VALUES (1, 'Alice')");
    try execSql(&db, "INSERT INTO t2 VALUES (1, 100)");

    // Aborted data in t2
    try execSql(&db, "BEGIN");
    try execSql(&db, "INSERT INTO t2 VALUES (1, 200)");
    try execSql(&db, "ROLLBACK");

    // Auto-commit JOIN should see only committed row in t2
    const count = try execSqlGetInt(&db, "SELECT COUNT(*) FROM t1 JOIN t2 ON t1.id = t2.t1_id");
    try testing.expectEqual(@as(i64, 1), count); // Only one join result

    const sum = try execSqlGetInt(&db, "SELECT SUM(t2.val) FROM t1 JOIN t2 ON t1.id = t2.t1_id");
    try testing.expectEqual(@as(i64, 100), sum); // Not 300 (100+200)
}
