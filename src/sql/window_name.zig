//! What a window takes from another one: `OVER w`, `OVER (w ROWS 1 PRECEDING)` and
//! `WINDOW v AS (w ORDER BY id)`.

const std = @import("std");

const ast = @import("ast.zig");
const WindowDef = ast.WindowDef;

pub const Error = error{
    UnknownWindow,
    OverridesPartition,
    OverridesOrder,
    /// `OVER (w)`, where `w` has a frame.
    CopiesFrame,
    /// The same with something behind the name.
    ReplacesFrame,
};

pub const Result = struct {
    window: WindowDef = .{ .name = "" },
    /// The name that an error is about.
    name: []const u8 = "",
};

/// The window of a call with all that it takes from the windows of the WINDOW clause.
pub fn ofCall(definitions: []const WindowDef, call: *const ast.WindowFunctionExpr) struct {
    Result,
    ?Error,
} {
    var result: Result = .{ .window = .{
        .name = "",
        .base = call.base,
        .partition_by = call.partition_by,
        .order_by = call.order_by,
        .frame = call.frame,
    } };
    const outcome = if (call.window_name) |name|
        takeAll(definitions, name, &result)
    else
        complete(definitions, &result);
    return .{ result, if (outcome) |_| null else |err| err };
}

/// The same for one of the definitions, as far as that is right.
pub fn ofDefinition(definitions: []const WindowDef, place: usize) Result {
    var result: Result = .{ .window = definitions[place] };
    complete(definitions[0..place], &result) catch {}; // The planner says what is wrong.
    return result;
}

fn takeAll(definitions: []const WindowDef, name: []const u8, result: *Result) Error!void {
    result.name = name;
    const place = placeOf(definitions, name) orelse return error.UnknownWindow;
    result.window = definitions[place];
    try complete(definitions[0..place], result);
}

/// Adds what the window that `result` begins with has. As in PostgreSQL, that is one that stands
/// before it.
fn complete(definitions: []const WindowDef, result: *Result) Error!void {
    const own = result.window;
    const name = own.base orelse return;
    try takeAll(definitions, name, result);
    result.name = name;
    if (own.partition_by.len > 0) return error.OverridesPartition;
    if (own.order_by.len > 0) {
        if (result.window.order_by.len > 0) return error.OverridesOrder;
        result.window.order_by = own.order_by;
    }
    if (result.window.frame != null) {
        const is_bare = own.order_by.len == 0 and own.frame == null;
        return if (is_bare) error.CopiesFrame else error.ReplacesFrame;
    }
    result.window.frame = own.frame;
}

fn placeOf(definitions: []const WindowDef, name: []const u8) ?usize {
    return for (definitions, 0..) |definition, i| {
        if (std.ascii.eqlIgnoreCase(definition.name, name)) break i;
    } else null;
}
