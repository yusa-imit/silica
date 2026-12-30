//! What CREATE TABLE and ALTER TABLE say about partitions.

const std = @import("std");

const ast = @import("ast.zig");
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const storage_option = @import("storage_option.zig");
const temporary = @import("temporary.zig");

const syntax_error = "42601";
const wrong_definition = "42P16";
const wrong_object = "42809";
const not_supported = "0A000";

/// `PARTITION BY RANGE (day)` behind the columns of CREATE TABLE.
pub fn parseBy(parser: *Parser) Error!?ast.PartitionBy {
    if (!parser.match(.kw_partition)) return null;
    _ = try parser.expect(.kw_by);
    const token = parser.peek();
    const name = try parser.expectIdentifier();
    const strategy = std.meta.stringToEnum(ast.PartitionStrategy, name) orelse {
        const text = "unrecognized partitioning strategy \"{s}\"";
        return parser.refuse(token, syntax_error, text, .{name});
    };
    const start = try parser.expect(.left_paren);
    const items = try parser.parseIndexItems();
    for (items) |*item| if (item.direction != .asc or item.nulls != null) {
        try parser.addError(start, "the columns of a partition key have no order");
        return error.ParseFailed;
    };
    if (strategy == .list and items.len > 1) {
        const text = "cannot use \"list\" partition strategy with more than one column";
        return parser.refuse(token, wrong_definition, text, .{});
    }
    if (parser.check(.kw_using)) {
        const text = "specifying a table access method is not supported on a partitioned table";
        return parser.refuse(parser.peek(), not_supported, text, .{});
    }
    if (parser.checkWord("tablespace")) {
        const text = "cannot specify default tablespace for partitioned relations";
        return parser.refuse(parser.peek(), not_supported, text, .{});
    }
    if (parser.check(.kw_with) and parser.checkAhead(.left_paren, 1)) {
        const text = "cannot specify storage parameters for a partitioned table";
        return parser.refuse(parser.peek(), wrong_object, text, .{});
    }
    return .{ .strategy = strategy, .items = items };
}

/// `OF parent (options) FOR VALUES ...` behind PARTITION. The name of the table is missing.
pub fn parseOf(parser: *Parser) Error!ast.CreateTableStmt {
    try parser.expectWord("of");
    const parent = try parser.expectRelation();
    var columns: std.ArrayList(ast.ColumnDef) = .empty;
    var constraints: std.ArrayList(ast.TableConstraint) = .empty;
    if (parser.match(.left_paren)) {
        while (true) {
            if (parser.peekIsTableConstraint()) {
                var constraint = try parser.parseTableConstraint();
                constraint.flags.is_not_valid = false; // No row is older.
                try constraints.append(parser.alloc(), constraint);
            } else {
                const name = try parser.expectIdentifier();
                if (parser.match(.kw_with)) try parser.expectWord("options");
                try columns.append(parser.alloc(), try parser.parseColumnRest(name, null));
            }
            if (!try parser.matchComma()) break;
        }
        _ = try parser.expect(.right_paren);
    }
    const bound = try parseBound(parser);
    const by = try parseBy(parser);
    try storage_option.parseOfTable(parser);
    const on_commit = try temporary.parseOnCommit(parser);
    try storage_option.parseTablespace(parser);
    return .{
        .name = "",
        .columns = columns.items,
        .table_constraints = constraints.items,
        .on_commit = on_commit,
        .partition_by = by,
        .partition_of = .{ .parent = parent, .bound = bound },
    };
}

/// ATTACH PARTITION and DETACH PARTITION behind the name of the table. Null for something else.
pub fn parseAction(parser: *Parser) Error!?ast.AlterTableAction {
    if (parser.matchWords(&.{ "attach", "partition" })) {
        const name = try parser.expectRelation();
        return .{ .attach_partition = .{ .name = name, .bound = try parseBound(parser) } };
    }
    if (!parser.matchWords(&.{ "detach", "partition" })) return null;
    const name = try parser.expectRelation();
    return .{ .detach_partition = .{
        .name = name,
        .mode = if (parser.matchWord("concurrently"))
            .concurrently
        else if (parser.matchWord("finalize"))
            .finalize
        else
            .at_once,
    } };
}

/// `DEFAULT` or `FOR VALUES ...` behind the name of a partition.
pub fn parseBound(parser: *Parser) Error!ast.PartitionBound {
    if (parser.match(.kw_default)) return .default;
    _ = try parser.expect(.kw_for);
    _ = try parser.expect(.kw_values);
    if (parser.match(.kw_in)) {
        _ = try parser.expect(.left_paren);
        var values: std.ArrayList(*const ast.Expr) = .empty;
        while (true) {
            try values.append(parser.alloc(), try parser.parseExpr(0));
            if (!parser.match(.comma)) break;
        }
        _ = try parser.expect(.right_paren);
        return .{ .list = values.items };
    }
    if (parser.match(.kw_from)) {
        const from = try parseEdges(parser);
        _ = try parser.expect(.kw_to);
        return .{ .range = .{ .from = from, .to = try parseEdges(parser) } };
    }
    _ = try parser.expect(.kw_with);
    return parseHash(parser);
}

/// The values behind FROM or TO.
fn parseEdges(parser: *Parser) Error![]const ast.PartitionBound.Edge {
    _ = try parser.expect(.left_paren);
    var edges: std.ArrayList(ast.PartitionBound.Edge) = .empty;
    while (true) {
        const is_word = parser.checkAhead(.comma, 1) or parser.checkAhead(.right_paren, 1);
        const edge: ast.PartitionBound.Edge = if (is_word and parser.matchWord("minvalue"))
            .min
        else if (is_word and parser.matchWord("maxvalue"))
            .max
        else
            .{ .value = try parser.parseExpr(0) };
        try edges.append(parser.alloc(), edge);
        if (!parser.match(.comma)) break;
    }
    _ = try parser.expect(.right_paren);
    return edges.items;
}

/// `(MODULUS 4, REMAINDER 0)`, in any order.
fn parseHash(parser: *Parser) Error!ast.PartitionBound {
    const start = try parser.expect(.left_paren);
    var modulus: ?i64 = null;
    var remainder: ?i64 = null;
    while (true) {
        const token = parser.peek();
        const name = try parser.expectIdentifier();
        const place = if (std.mem.eql(u8, name, "modulus"))
            &modulus
        else if (std.mem.eql(u8, name, "remainder"))
            &remainder
        else {
            const text = "unrecognized hash partition bound specification \"{s}\"";
            return parser.refuse(token, syntax_error, text, .{name});
        };
        if (place.* != null) {
            const text = "{s} for hash partition provided more than once";
            return parser.refuse(token, "42710", text, .{name});
        }
        const number = try parser.expect(.integer_literal);
        place.* = std.fmt.parseInt(i64, parser.lexeme(number), 10) catch {
            const text = "value \"{s}\" is out of range for type integer";
            return parser.refuse(number, "22003", text, .{parser.lexeme(number)});
        };
        if (!parser.match(.comma)) break;
    }
    _ = try parser.expect(.right_paren);
    return .{ .hash = .{
        .modulus = modulus orelse {
            const text = "modulus for hash partition must be specified";
            return parser.refuse(start, syntax_error, text, .{});
        },
        .remainder = remainder orelse {
            const text = "remainder for hash partition must be specified";
            return parser.refuse(start, syntax_error, text, .{});
        },
    } };
}
