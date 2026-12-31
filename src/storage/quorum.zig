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

const Transaction = strata.store.Transaction;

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
};
