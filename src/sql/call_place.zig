//! Where an aggregate, a window function, a function that gives a set of rows or a subquery cannot
//! be, in the words of PostgreSQL.

const std = @import("std");
const Writer = std.Io.Writer;

pub const Call = enum {
    aggregate,
    window,
    /// A function that gives a set of rows.
    set,
};

pub const Place = enum {
    /// The arguments of an aggregate.
    aggregate,
    call,
    case,
    check,
    coalesce,
    copy,
    default,
    execute,
    filter,
    from,
    generated,
    group_by,
    having,
    index,
    index_condition,
    join,
    limit,
    merge_when,
    offset,
    partition_bound,
    partition_key,
    returning,
    /// Another statement.
    statement,
    /// USING of ALTER COLUMN ... TYPE.
    transform,
    update,
    values,
    where,
    /// How a window is made: its PARTITION BY, its ORDER BY and its frame.
    window,
    /// The arguments of a window function.
    window_function,

    /// The name behind "aggregate functions are not allowed in".
    fn name(self: Place) []const u8 {
        return switch (self) {
            .aggregate, .window_function => unreachable, // SAFETY: `write` has texts for them.
            .call => "CALL arguments",
            .case => "CASE",
            .check => "check constraints",
            .coalesce => "COALESCE",
            .copy => "COPY FROM WHERE conditions",
            .default => "DEFAULT expressions",
            .execute => "EXECUTE parameters",
            .filter => "FILTER",
            .from => "functions in FROM",
            .generated => "column generation expressions",
            .group_by => "GROUP BY",
            .having => "HAVING",
            .index => "index expressions",
            .index_condition => "index predicates",
            .join => "JOIN conditions",
            .limit => "LIMIT",
            .merge_when => "MERGE WHEN conditions",
            .offset => "OFFSET",
            .partition_bound => "partition bound",
            .partition_key => "partition key expressions",
            .returning => "RETURNING",
            .statement => "this statement",
            .transform => "transform expressions",
            .update => "UPDATE",
            .values => "VALUES",
            .where => "WHERE",
            .window => "window definitions",
        };
    }

    /// The name behind "cannot use subquery in", which only places for one row have.
    pub fn nameOfOne(self: Place) []const u8 {
        const text = self.name();
        return if (std.mem.endsWith(u8, text, "s")) text[0 .. text.len - 1] else text;
    }

    /// Whether the call is an error here. What is inside of a call that is allowed is not in this
    /// place any more, but in the one of its arguments.
    pub fn refuses(self: Place, kind: Call) bool {
        return switch (self) {
            // They stand wherever a value can be. The set of rows would have to be read first.
            .case, .coalesce, .statement => kind == .set,
            // Each of them reads the groups.
            .having, .window, .window_function => kind != .aggregate,
            else => true,
        };
    }
};

/// Why a call is an error in its place.
pub const Misplaced = struct {
    call: Call,
    place: Place,

    pub fn sqlstate(self: Misplaced) *const [5:0]u8 {
        return switch (self.call) {
            .aggregate => "42803",
            .window => if (self.place == .aggregate) "42803" else "42P20",
            .set => "0A000",
        };
    }

    /// Empty if there is nothing that the user can do.
    pub fn hint(self: Misplaced) []const u8 {
        if (self.call != .set) return "";
        return switch (self.place) {
            .aggregate, .case, .coalesce, .window_function => "You might be able to move the " ++
                "set-returning function into a LATERAL FROM item.",
            else => "",
        };
    }

    pub fn format(self: Misplaced, writer: *Writer) Writer.Error!void {
        const outer = switch (self.place) {
            .aggregate => "aggregate",
            .window_function => "window",
            else => {
                const calls = switch (self.call) {
                    .aggregate => "aggregate functions",
                    .window => "window functions",
                    .set => "set-returning functions",
                };
                return writer.print("{s} are not allowed in {s}", .{ calls, self.place.name() });
            },
        };
        const is_nested = switch (self.call) {
            .aggregate => self.place == .aggregate,
            .window => self.place == .window_function,
            .set => false,
        };
        if (is_nested) return writer.print("{s} function calls cannot be nested", .{outer});
        const inner = switch (self.call) {
            .aggregate => "aggregate",
            .window => "window",
            .set => "set-returning",
        };
        const text = "{s} function calls cannot contain {s} function calls";
        try writer.print(text, .{ outer, inner });
    }
};
