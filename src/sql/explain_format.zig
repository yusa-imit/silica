//! The formats of EXPLAIN: TEXT, JSON, YAML and XML, with the spaces and line ends that PostgreSQL
//! has in them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Format = ast.ExplainStmt.Format;

pub const Error = Writer.Error;

const namespace = "http://www.postgresql.org/2009/explain";

/// Writes groups of properties, one in another.
pub const Report = struct {
    out: *Writer,
    format: Format,
    indent: usize = 0,
    /// Whether the groups that are open have something in them already.
    has_items: [depth_max]bool = @splat(false),
    depth: usize = 0,

    const depth_max = 1024;

    pub const Shape = enum { object, list };

    pub fn begin(self: *Report) Error!void {
        switch (self.format) {
            .text, .yaml => {},
            .json => {
                try self.out.writeAll("[");
                self.indent += 1;
            },
            .xml => {
                try self.out.print("<explain xmlns=\"{s}\">\n", .{namespace});
                self.indent += 1;
            },
        }
    }

    pub fn end(self: *Report) Error!void {
        assert(self.depth == 0);
        switch (self.format) {
            .text, .yaml => {},
            .json => try self.out.writeAll("\n]"),
            .xml => try self.out.writeAll("</explain>"),
        }
    }

    /// `kind` is the name of the group in XML. Without a label, it is one of a list.
    pub fn open(self: *Report, kind: []const u8, label: ?[]const u8, shape: Shape) Error!void {
        const out = self.out;
        switch (self.format) {
            .text => return,
            .json => {
                try self.endLine();
                if (label) |name| try out.print("{f}: ", .{std.json.fmt(name, .{})});
                try out.writeAll(if (shape == .object) "{" else "[");
            },
            .yaml => {
                try self.startLine();
                if (label) |name| try out.print("{s}: ", .{name}) else try out.writeAll("- ");
            },
            .xml => {
                try self.writeSpaces(0);
                try out.writeAll("<");
                try self.tag(kind);
                try out.writeAll(">\n");
            },
        }
        self.indent += 1;
        self.depth += 1;
        assert(self.depth < depth_max);
        // In YAML, the first property of an item is on the line of its hyphen.
        self.has_items[self.depth] = self.format == .yaml and label != null;
    }

    pub fn close(self: *Report, kind: []const u8, shape: Shape) Error!void {
        if (self.format == .text) return;
        self.indent -= 1;
        self.depth -= 1;
        switch (self.format) {
            .text => unreachable, // SAFETY: it returned above.
            .json => {
                try self.out.writeAll("\n");
                try self.writeSpaces(0);
                try self.out.writeAll(if (shape == .object) "}" else "]");
            },
            .yaml => {},
            .xml => {
                try self.writeSpaces(0);
                try self.out.writeAll("</");
                try self.tag(kind);
                try self.out.writeAll(">\n");
            },
        }
    }

    pub fn text(self: *Report, label: []const u8, value: []const u8) Error!void {
        return self.property(label, value, "", .text);
    }

    /// `unit` stands behind the value in TEXT.
    pub fn number(self: *Report, label: []const u8, value: u64, unit: []const u8) Error!void {
        var buffer: [32]u8 = undefined;
        // SAFETY: a u64 has at most 20 digits.
        const digits = std.fmt.bufPrint(&buffer, "{d}", .{value}) catch unreachable;
        return self.property(label, digits, unit, .literal);
    }

    /// With `decimals` places behind the point.
    pub fn decimal(
        self: *Report,
        label: []const u8,
        value: f64,
        comptime decimals: u8,
        unit: []const u8,
    ) Error!void {
        var buffer: [512]u8 = undefined;
        const format = comptime std.fmt.comptimePrint("{{d:.{d}}}", .{decimals});
        // SAFETY: a f64 has at most 309 digits before the point.
        const digits = std.fmt.bufPrint(&buffer, format, .{value}) catch unreachable;
        return self.property(label, digits, unit, .literal);
    }

    pub fn boolean(self: *Report, label: []const u8, value: bool) Error!void {
        return self.property(label, if (value) "true" else "false", "", .literal);
    }

    fn property(
        self: *Report,
        label: []const u8,
        value: []const u8,
        unit: []const u8,
        kind: enum { text, literal },
    ) Error!void {
        const out = self.out;
        switch (self.format) {
            .text => {
                try self.writeSpaces(0);
                const space = if (unit.len > 0) " " else "";
                try out.print("{s}: {s}{s}{s}\n", .{ label, value, space, unit });
            },
            .json, .yaml => {
                if (self.format == .json) {
                    try self.endLine();
                    try out.print("{f}: ", .{std.json.fmt(label, .{})});
                } else {
                    try self.startLine();
                    try out.print("{s}: ", .{label});
                }
                if (kind == .literal) return out.writeAll(value);
                try out.print("{f}", .{std.json.fmt(value, .{})});
            },
            .xml => {
                try self.writeSpaces(0);
                try out.writeAll("<");
                try self.tag(label);
                try out.writeAll(">");
                try self.escaped(value);
                try out.writeAll("</");
                try self.tag(label);
                try out.writeAll(">\n");
            },
        }
    }

    pub fn list(self: *Report, label: []const u8, items: []const []const u8) Error!void {
        const out = self.out;
        switch (self.format) {
            .text => {
                try self.writeSpaces(0);
                try out.print("{s}: ", .{label});
                for (items, 0..) |item, i| {
                    try out.print("{s}{s}", .{ if (i > 0) ", " else "", item });
                }
                try out.writeAll("\n");
            },
            .json => {
                try self.endLine();
                try out.print("{f}: [", .{std.json.fmt(label, .{})});
                for (items, 0..) |item, i| {
                    const comma = if (i > 0) ", " else "";
                    try out.print("{s}{f}", .{ comma, std.json.fmt(item, .{}) });
                }
                try out.writeAll("]");
            },
            .yaml => {
                try self.startLine();
                try out.print("{s}: ", .{label});
                for (items) |item| {
                    try out.writeAll("\n");
                    try self.writeSpaces(1);
                    try out.print("- {f}", .{std.json.fmt(item, .{})});
                }
            },
            .xml => {
                try self.open(label, null, .list);
                for (items) |item| try self.text("Item", item);
                try self.close(label, .list);
            },
        }
    }

    /// Before the next item of a group in JSON.
    fn endLine(self: *Report) Error!void {
        try self.out.writeAll(if (self.has_items[self.depth]) ",\n" else "\n");
        self.has_items[self.depth] = true;
        try self.writeSpaces(0);
    }

    fn startLine(self: *Report) Error!void {
        if (self.has_items[self.depth]) {
            try self.out.writeAll("\n");
            try self.writeSpaces(0);
        }
        self.has_items[self.depth] = true;
    }

    pub fn writeSpaces(self: *Report, more: usize) Error!void {
        for (0..self.indent + more) |_| try self.out.writeAll("  ");
    }

    fn tag(self: *Report, name: []const u8) Error!void {
        for (name) |byte| {
            const is_kept = std.ascii.isAlphanumeric(byte) or byte == '_' or byte == '.';
            try self.out.writeByte(if (is_kept) byte else '-');
        }
    }

    fn escaped(self: *Report, value: []const u8) Error!void {
        for (value) |byte| switch (byte) {
            '&' => try self.out.writeAll("&amp;"),
            '<' => try self.out.writeAll("&lt;"),
            '>' => try self.out.writeAll("&gt;"),
            '\r' => try self.out.writeAll("&#x0d;"),
            else => try self.out.writeByte(byte),
        };
    }
};

// ── Tests ──

const testing = std.testing;

fn expectReport(format: Format, wanted: []const u8) !void {
    var out: Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var report: Report = .{ .out = &out.writer, .format = format };
    try report.begin();
    try report.open("Query", null, .object);
    try report.open("Plan", "Plan", .object);
    try report.text("Node Type", "a \"b\" < c");
    try report.decimal("Total Cost", 1.5, 2, "");
    try report.list("Sort Key", &.{ "a", "b DESC" });
    try report.open("Plans", "Plans", .list);
    for ([_]bool{ true, false }) |value| {
        try report.open("Plan", null, .object);
        try report.boolean("Parallel Aware", value);
        try report.number("Plan Rows", 3, "");
        try report.close("Plan", .object);
    }
    try report.close("Plans", .list);
    try report.close("Plan", .object);
    try report.close("Query", .object);
    try report.end();
    try testing.expectEqualStrings(wanted, out.written());
}

test "the formats of EXPLAIN" {
    try expectReport(.json,
        \\[
        \\  {
        \\    "Plan": {
        \\      "Node Type": "a \"b\" < c",
        \\      "Total Cost": 1.50,
        \\      "Sort Key": ["a", "b DESC"],
        \\      "Plans": [
        \\        {
        \\          "Parallel Aware": true,
        \\          "Plan Rows": 3
        \\        },
        \\        {
        \\          "Parallel Aware": false,
        \\          "Plan Rows": 3
        \\        }
        \\      ]
        \\    }
        \\  }
        \\]
    );
    const yaml = [_][]const u8{
        "- Plan: ",             "    Node Type: \"a \\\"b\\\" < c\"",
        "    Total Cost: 1.50", "    Sort Key: ",
        "      - \"a\"",        "      - \"b DESC\"",
        "    Plans: ",          "      - Parallel Aware: true",
        "        Plan Rows: 3", "      - Parallel Aware: false",
        "        Plan Rows: 3",
    };
    const joined = try std.mem.join(testing.allocator, "\n", &yaml);
    defer testing.allocator.free(joined);
    try expectReport(.yaml, joined);
    try expectReport(.xml,
        \\<explain xmlns="http://www.postgresql.org/2009/explain">
        \\  <Query>
        \\    <Plan>
        \\      <Node-Type>a "b" &lt; c</Node-Type>
        \\      <Total-Cost>1.50</Total-Cost>
        \\      <Sort-Key>
        \\        <Item>a</Item>
        \\        <Item>b DESC</Item>
        \\      </Sort-Key>
        \\      <Plans>
        \\        <Plan>
        \\          <Parallel-Aware>true</Parallel-Aware>
        \\          <Plan-Rows>3</Plan-Rows>
        \\        </Plan>
        \\        <Plan>
        \\          <Parallel-Aware>false</Parallel-Aware>
        \\          <Plan-Rows>3</Plan-Rows>
        \\        </Plan>
        \\      </Plans>
        \\    </Plan>
        \\  </Query>
        \\</explain>
    );
}
