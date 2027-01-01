//! Quorum — who decides about the commits of a database that several servers have.
//!
//! One of the servers leads and is the only one that changes data. What a transaction has changed
//! has to be on the disks of most of them before it counts. The server sees to that
//! (`src/server/group.zig`) and tells the storage with a `Quorum`. A database that this process has
//! alone needs none.
//!
//! Thread-safety: every session calls it from a thread of its own.

const std = @import("std");
const strata = @import("strata");

const Allocator = std.mem.Allocator;
const Transaction = strata.store.Transaction;

/// A server of the group, as the one that is asked sees it.
pub const Server = struct {
    id: u32,
    host: []const u8,
    port: u16,
    is_this: bool,
    is_leader: bool,
    membership: Membership,
    /// Whether it has said something lately. Only the leader hears from all.
    is_there: ?bool,
    /// How much of the log it has on its disk.
    log_index: ?u64,
};

pub const Membership = enum {
    /// It has a vote, and the group can go on with it in the place of another one.
    voter,
    /// It gets the data, and becomes a voter when it has caught up.
    joining,
    /// The others are about to do without it.
    leaving,
};

/// What this server knows of the group.
pub const State = struct {
    servers: []const Server,
    /// How much of the log it has, and how much of that is in its database.
    log_index: u64,
    applied_index: u64,
    /// When the last commit came into the database, in microseconds since 1970. Null if none has
    /// since this server was started.
    applied_at: ?i64,

    /// Null while there is none that this server knows of.
    pub fn leader(self: *const State) ?*const Server {
        return for (self.servers) |*server| {
            if (server.is_leader) break server;
        } else null;
    }

    /// Whether it is this server.
    pub fn leads(self: *const State) bool {
        const server = self.leader() orelse return false;
        return server.is_this;
    }
};

pub const Quorum = struct {
    context: *anyopaque,
    vtable: *const VTable,

    pub const Error = error{
        /// Another server decides about changes, or none does now. Nothing has changed.
        NotLeader,
        /// Another server has come to lead before most of them had the commit. Nothing has changed.
        CommitLost,
        /// Nobody here can say whether the commit counts.
        CommitUnknown,
        OutOfMemory,
        StorageFailed,
    };

    pub const Outcome = enum {
        committed,
        /// The transaction has changed nothing. What it has read is of a commit that counts, but
        /// may be old.
        unchanged,
    };

    pub const VTable = struct {
        leads: *const fn (*anyopaque) bool,
        awaitNewest: *const fn (*anyopaque) Error!void,
        begin: *const fn (*anyopaque) Error!u64,
        commit: *const fn (*anyopaque, *Transaction, u64) Error!Outcome,
        look: *const fn (*anyopaque, Allocator) Allocator.Error!State,
    };

    /// Whether this server may change data now. Costs next to nothing.
    pub fn leads(self: Quorum) bool {
        return self.vtable.leads(self.context);
    }

    /// For a session that is about to read the last commit. If this server leads, that has
    /// everything afterwards that any client was told of before the call. Otherwise it may not,
    /// and this returns `NotLeader`. Whoever has a transaction that can change data must not wait
    /// here.
    pub fn awaitNewest(self: Quorum) Error!void {
        return self.vtable.awaitNewest(self.context);
    }

    /// A transaction that can change data has just begun. Returns what `commit` wants to know.
    pub fn begin(self: Quorum) Error!u64 {
        return self.vtable.begin(self.context);
    }

    /// Commits the transaction when most of the servers have it. It is over when this returns, also
    /// with an error, and then nobody has seen what it has changed. Others may begin a transaction
    /// on top of it meanwhile, which is lost with it.
    pub fn commit(self: Quorum, transaction: *Transaction, token: u64) Error!Outcome {
        return self.vtable.commit(self.context, transaction, token);
    }

    /// For views and functions about the group.
    pub fn look(self: Quorum, arena: Allocator) Allocator.Error!State {
        return self.vtable.look(self.context, arena);
    }
};
