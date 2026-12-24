//! Replica Promotion for Silica
//!
//! Handles promotion of a standby replica to primary.
//! Used for failover and switchover scenarios.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const receiver = @import("receiver.zig");
const standby = @import("standby.zig");
const protocol = @import("protocol.zig");
const LSN = protocol.LSN;

/// Promotion errors
pub const Error = error{
    /// Not a standby (already primary)
    NotStandby,
    /// Promotion already in progress
    PromotionInProgress,
    /// Failed to stop WAL receiver
    ReceiverStopFailed,
    /// Failed to transition standby coordinator
    StandbyTransitionFailed,
} || Allocator.Error;

/// Promotion state
pub const PromotionState = enum(u8) {
    /// No promotion in progress
    idle = 0,
    /// Promotion started
    in_progress = 1,
    /// Promotion completed successfully
    completed = 2,
    /// Promotion failed
    failed = 3,
};

/// Replica promotion coordinator
pub const PromotionCoordinator = struct {
    /// Used for the wall clock. Must outlive this object.
    io: Io,
    /// Memory allocator
    allocator: Allocator,
    /// Current promotion state
    state: PromotionState,
    /// WAL receiver (to be stopped during promotion)
    wal_receiver: ?*receiver.WalReceiver,
    /// Standby coordinator (to be transitioned to read-write)
    standby_coordinator: ?*standby.StandbyCoordinator,
    /// New timeline ID after promotion
    new_timeline_id: u32,
    /// Promotion start timestamp
    start_time: i64,
    /// Promotion end timestamp
    end_time: i64,
    /// Last error message (if failed)
    error_message: ?[]const u8,

    /// Initialize promotion coordinator
    pub fn init(io: Io, allocator: Allocator) PromotionCoordinator {
        return .{
            .io = io,
            .allocator = allocator,
            .state = .idle,
            .wal_receiver = null,
            .standby_coordinator = null,
            .new_timeline_id = 0,
            .start_time = 0,
            .end_time = 0,
            .error_message = null,
        };
    }

    /// Deinitialize coordinator
    pub fn deinit(self: *PromotionCoordinator) void {
        if (self.error_message) |msg| {
            self.allocator.free(msg);
        }
    }

    /// Set WAL receiver reference
    pub fn setWalReceiver(self: *PromotionCoordinator, recv: *receiver.WalReceiver) void {
        self.wal_receiver = recv;
    }

    /// Set standby coordinator reference
    pub fn setStandbyCoordinator(
        self: *PromotionCoordinator,
        coord: *standby.StandbyCoordinator,
    ) void {
        self.standby_coordinator = coord;
    }

    /// Promote standby to primary
    pub fn promote(self: *PromotionCoordinator, new_timeline_id: u32) !void {
        if (self.state == .in_progress or self.state == .completed) {
            return Error.PromotionInProgress;
        }

        // Check if we're actually a standby
        if (self.standby_coordinator == null or self.wal_receiver == null) {
            return Error.NotStandby;
        }

        self.state = .in_progress;
        self.start_time = Io.Clock.real.now(self.io).toMicroseconds();
        self.new_timeline_id = new_timeline_id;

        errdefer {
            self.state = .failed;
            self.end_time = Io.Clock.real.now(self.io).toMicroseconds();
        }

        // Step 1: Stop WAL receiver
        if (self.wal_receiver) |recv| {
            recv.disconnect();
        }

        // Step 2: Transition standby coordinator to read-write (disabled mode)
        if (self.standby_coordinator) |coord| {
            try coord.transitionToReadWrite();
        }

        // Step 3: Mark promotion as completed
        self.state = .completed;
        self.end_time = Io.Clock.real.now(self.io).toMicroseconds();
    }

    /// Get current promotion state
    pub fn getState(self: *PromotionCoordinator) PromotionState {
        return self.state;
    }

    /// Get promotion duration in microseconds (if completed or failed)
    pub fn getDuration(self: *PromotionCoordinator) ?i64 {
        if (self.start_time == 0) return null;
        const end = if (self.end_time > 0) self.end_time else Io.Clock.real.now(
            self.io,
        ).toMicroseconds();
        return end - self.start_time;
    }

    /// Check if promotion is complete
    pub fn isComplete(self: *PromotionCoordinator) bool {
        return self.state == .completed;
    }

    /// Reset promotion state (for testing)
    pub fn reset(self: *PromotionCoordinator) void {
        self.state = .idle;
        self.start_time = 0;
        self.end_time = 0;
        self.new_timeline_id = 0;
        if (self.error_message) |msg| {
            self.allocator.free(msg);
            self.error_message = null;
        }
    }
};

// ============================================================================
// Tests
// ============================================================================

test "PromotionCoordinator: init and deinit" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    try std.testing.expectEqual(PromotionState.idle, coord.state);
    try std.testing.expect(coord.wal_receiver == null);
    try std.testing.expect(coord.standby_coordinator == null);
}

test "PromotionCoordinator: setWalReceiver and setStandbyCoordinator" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    try std.testing.expect(coord.wal_receiver != null);
    try std.testing.expect(coord.standby_coordinator != null);
}

test "PromotionCoordinator: promote from standby" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    // Promote to timeline 2
    try coord.promote(2);

    try std.testing.expect(coord.isComplete());
    try std.testing.expectEqual(PromotionState.completed, coord.state);
    try std.testing.expectEqual(@as(u32, 2), coord.new_timeline_id);
    try std.testing.expect(coord.getDuration() != null);
}

test "PromotionCoordinator: promote when not standby" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    // No WAL receiver or standby coordinator set
    const result = coord.promote(2);
    try std.testing.expectError(Error.NotStandby, result);
}

test "PromotionCoordinator: promotion already in progress" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    // Set state to in_progress manually
    coord.state = .in_progress;

    const result = coord.promote(2);
    try std.testing.expectError(Error.PromotionInProgress, result);
}

test "PromotionCoordinator: getDuration returns null before promotion" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    try std.testing.expect(coord.getDuration() == null);
}

test "PromotionCoordinator: reset clears state" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    try coord.promote(2);
    try std.testing.expect(coord.isComplete());

    coord.reset();
    try std.testing.expectEqual(PromotionState.idle, coord.state);
    try std.testing.expectEqual(@as(i64, 0), coord.start_time);
    try std.testing.expectEqual(@as(i64, 0), coord.end_time);
}

test "PromotionCoordinator: promotion stops WAL receiver" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    // Simulate connection
    recv.connected = true;

    try coord.promote(2);

    // WAL receiver should be disconnected
    try std.testing.expect(!recv.connected);
}

// ============================================================================
// Edge Case Tests
// ============================================================================

test "PromotionCoordinator: promote only WAL receiver set" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    // Set only WAL receiver, not standby coordinator
    coord.setWalReceiver(&recv);

    const result = coord.promote(2);
    try std.testing.expectError(Error.NotStandby, result);
}

test "PromotionCoordinator: promote only standby coordinator set" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    // Set only standby coordinator, not WAL receiver
    coord.setStandbyCoordinator(&standby_coord);

    const result = coord.promote(2);
    try std.testing.expectError(Error.NotStandby, result);
}

test "PromotionCoordinator: getDuration while in progress" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    // Manually set state to in_progress and start_time
    coord.state = .in_progress;
    coord.start_time = Io.Clock.real.now(std.testing.io).toMicroseconds();

    // getDuration should return elapsed time even if not complete
    const duration = coord.getDuration();
    try std.testing.expect(duration != null);
    try std.testing.expect(duration.? >= 0);
}

test "PromotionCoordinator: multiple promotions without reset" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    // First promotion succeeds
    try coord.promote(2);
    try std.testing.expectEqual(PromotionState.completed, coord.state);

    // Second promotion without reset should fail (already primary)
    const result = coord.promote(3);
    try std.testing.expectError(Error.PromotionInProgress, result);
}

test "PromotionCoordinator: reset while in progress" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    // Set state to in_progress manually
    coord.state = .in_progress;
    coord.start_time = Io.Clock.real.now(std.testing.io).toMicroseconds();
    coord.new_timeline_id = 5;

    coord.reset();

    try std.testing.expectEqual(PromotionState.idle, coord.state);
    try std.testing.expectEqual(@as(i64, 0), coord.start_time);
    try std.testing.expectEqual(@as(u32, 0), coord.new_timeline_id);
}

test "PromotionCoordinator: isComplete returns false for failed state" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    coord.state = .failed;
    try std.testing.expect(!coord.isComplete());
}

test "PromotionCoordinator: new_timeline_id persists after promotion" {
    const allocator = std.testing.allocator;
    var coord = PromotionCoordinator.init(std.testing.io, allocator);
    defer coord.deinit();

    const recv_config = receiver.Config{
        .primary_conninfo = "conninfo",
        .slot_name = "slot1",
    };
    var recv = try receiver.WalReceiver.init(std.testing.io, allocator, recv_config);
    defer recv.deinit();

    var standby_coord = try standby.StandbyCoordinator.init(std.testing.io, allocator, .hot);
    defer standby_coord.deinit();

    coord.setWalReceiver(&recv);
    coord.setStandbyCoordinator(&standby_coord);

    const expected_timeline: u32 = 42;
    try coord.promote(expected_timeline);

    try std.testing.expectEqual(expected_timeline, coord.new_timeline_id);
}
