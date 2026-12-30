//! The body of a function in PL/pgSQL, as `plpgsql_parser.zig` reads it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Token = @import("tokenizer.zig").Token;

const Conflict = @import("typing.zig").Variables.Conflict;

pub const Body = struct {
    /// All variables, in the order in which the text declares them. Those of the caller come first.
    variables: []const Variable,
    main: Statement,
    /// The text of the body with the names as they are in the catalog, for the tokens.
    source: []const u8,
    sql_count: u32,
    /// What a name is that a variable and a column have.
    conflict: Conflict = .refused,
};

pub const Variable = struct {
    name: []const u8,
    type: VariableType,
    is_constant: bool = false,
    is_not_null: bool = false,
    initial: ?*Sql = null,
    /// For `name CURSOR FOR query`.
    cursor: ?*const Cursor = null,
};

/// The query of a cursor that has one already where it is declared.
pub const Cursor = struct {
    /// Places in `Body.variables`. The query can name them.
    parameters: []const u32,
    query: *Sql,
    is_scroll: ?bool,
};

pub const VariableType = union(enum) {
    plain: cast.Target,
    /// `users.email%TYPE`
    column: struct { table: []const u8, name: []const u8 },
    /// `users%ROWTYPE`
    row: []const u8,
    /// RECORD, which has the columns of what it gets.
    record,
};

/// The variables that a place in the body can name.
pub const Scope = struct {
    /// The last one of a name counts.
    names: std.ArrayList(Name) = .empty,
    /// Of the block. Empty if it has none.
    label: []const u8,
    kind: Kind,
    outer: ?*const Scope,

    /// `variable` is a place in `Body.variables`.
    pub const Name = struct { name: []const u8, variable: u32 };

    pub const Kind = enum { function, block, loop };

    pub fn add(self: *Scope, arena: Allocator, name: []const u8, variable: u32) !void {
        try self.names.append(arena, .{ .name = name, .variable = variable });
    }

    /// `label` is what stands before the name, or empty.
    pub fn find(self: *const Scope, label: []const u8, name: []const u8) ?u32 {
        var next: ?*const Scope = self;
        while (next) |scope| : (next = scope.outer) {
            if (label.len > 0 and !std.ascii.eqlIgnoreCase(label, scope.label)) continue;
            var i = scope.names.items.len;
            while (i > 0) {
                i -= 1;
                const own = &scope.names.items[i];
                if (std.ascii.eqlIgnoreCase(own.name, name)) return own.variable;
            }
        }
        return null;
    }
};

/// SQL in the body. It is parsed again when it runs, because the statements before it can make the
/// types that it names.
pub const Sql = struct {
    scope: *const Scope,
    kind: Kind,
    /// Without the part behind INTO.
    tokens: []const Token,
    /// As the body has it.
    text: []const u8,
    /// Its place among all SQL of the body.
    number: u32,

    /// A query gives one value, and its SELECT is left out: `RETURN count(*) FROM users;`.
    pub const Kind = enum { expression, query, statement };
};

/// What gets a value.
pub const Place = struct {
    variable: u32,
    /// What leads to a part of the variable: `home.city` or `list[1]`.
    steps: []const Step = &.{},
};

pub const Step = union(enum) {
    /// One of the columns of a record.
    field: []const u8,
    subscripts: []const Subscript,
};

/// One of the subscripts in `a[1][2] := 5` or `a[2:3] := '{5,6}'`.
pub const Subscript = struct {
    first: ?*Sql = null,
    last: ?*Sql,
    is_slice: bool,
};

pub const Into = struct {
    places: []const Place,
    /// Exactly one row has to come.
    is_strict: bool = false,
};

pub const Block = struct {
    /// That of BEGIN.
    line: u32,
    /// Places in `Body.variables`. They get their first values when the block begins.
    variables: []const u32 = &.{},
    statements: []const Statement,
    handlers: ?Handlers = null,
};

/// What stands behind EXCEPTION.
pub const Handlers = struct {
    /// The places of SQLSTATE and SQLERRM.
    state: u32,
    message: u32,
    items: []const Handler,
};

pub const Handler = struct {
    /// Codes of errors. One that ends with 000 stands for its whole class. Null for OTHERS.
    codes: []const ?[5]u8,
    statements: []const Statement,
};

pub const Statement = struct {
    line: u32,
    label: []const u8 = "",
    action: Action,
};

pub const Action = union(enum) {
    block: Block,
    assign: struct { place: Place, value: *Sql },
    /// IF and CASE.
    choose: struct {
        is_case: bool,
        branches: []const Branch,
        /// Null for a CASE without ELSE, where one branch has to fit.
        otherwise: ?[]const Statement,
    },
    loop: Loop,
    leave: struct {
        /// CONTINUE, and not EXIT.
        is_continue: bool,
        label: []const u8,
        condition: ?*Sql,
    },
    give: ?*Sql,
    /// RETURN NEXT, null for the columns of the result.
    give_next: ?*Sql,
    /// RETURN QUERY
    give_query: Query,
    raise: Raise,
    run: struct { sql: *Sql, into: ?Into },
    /// PERFORM
    perform: *Sql,
    /// CALL
    call: *Sql,
    /// COMMIT and ROLLBACK
    finish: struct {
        is_commit: bool,
        /// AND CHAIN: the next transaction has the isolation level of this one.
        is_chained: bool,
    },
    execute: struct { query: Dynamic, into: ?Into },
    open: Open,
    fetch: Fetch,
    /// CLOSE, with the variable.
    close: u32,
    diagnose: struct { items: []const Diagnosis, is_stacked: bool },
    assert: struct { condition: *Sql, message: ?*Sql },
    nothing,

    /// What PostgreSQL calls it where it says that an error came from it.
    pub fn title(self: *const Action) []const u8 {
        return switch (self.*) {
            .block => "statement block",
            .assign => "assignment",
            .choose => |choice| if (choice.is_case) "CASE" else "IF",
            .loop => |loop| switch (loop.kind) {
                .endless => "LOOP",
                .@"while" => "WHILE",
                .numbers => "FOR with integer loop variable",
                .rows => |rows| if (rows.query == .plain)
                    "FOR over SELECT rows"
                else
                    "FOR over EXECUTE statement",
                .cursor => "FOR over cursor",
                .elements => "FOREACH over array",
            },
            .leave => |leave| if (leave.is_continue) "CONTINUE" else "EXIT",
            .give => "RETURN",
            .give_next => "RETURN NEXT",
            .give_query => "RETURN QUERY",
            .raise => "RAISE",
            .run => "SQL statement",
            .perform => "PERFORM",
            .call => "CALL",
            .finish => |own| if (own.is_commit) "COMMIT" else "ROLLBACK",
            .execute => "EXECUTE",
            .open => "OPEN",
            .fetch => |own| if (own.is_move) "MOVE" else "FETCH",
            .close => "CLOSE",
            .diagnose => |own| if (own.is_stacked)
                "GET STACKED DIAGNOSTICS"
            else
                "GET DIAGNOSTICS",
            .assert => "ASSERT",
            .nothing => "NULL",
        };
    }
};

pub const Branch = struct { condition: *Sql, statements: []const Statement };

/// EXECUTE text USING values
pub const Dynamic = struct { text: *Sql, arguments: []const *Sql };

pub const Query = union(enum) { plain: *Sql, dynamic: Dynamic };

pub const Open = struct {
    variable: u32,
    query: union(enum) {
        /// That of the declaration, with a value for each of its parameters.
        declared: []const *Sql,
        given: struct { query: Query, is_scroll: ?bool },
    },
};

/// FETCH and MOVE
pub const Fetch = struct {
    variable: u32,
    step: ast.CursorStep,
    /// The number of the step is multiplied by it.
    count: ?*Sql = null,
    is_move: bool,
    /// What gets the row. Empty for MOVE.
    places: []const Place = &.{},
};

pub const Loop = struct {
    kind: Kind,
    statements: []const Statement,

    pub const Kind = union(enum) {
        endless,
        @"while": *Sql,
        numbers: struct {
            variable: u32,
            from: *Sql,
            to: *Sql,
            step: ?*Sql,
            is_reverse: bool,
        },
        rows: struct { places: []const Place, query: Query },
        /// `FOR record IN cursor(values)`
        cursor: struct { variable: u32, arguments: []const *Sql, record: u32 },
        elements: struct {
            /// More than one get the fields of each element, which is a row then.
            places: []const Place,
            array: *Sql,
            /// How many dimensions the parts have that the place gets. 0 is for the elements.
            slice: u32,
        },
    };
};

pub const Raise = struct {
    level: Level,
    /// `%` stands for one of `arguments`.
    format: ?[]const u8 = null,
    arguments: []const *Sql = &.{},
    code: ?[5]u8 = null,
    /// The message if there is only the name of a condition.
    condition: []const u8 = "",
    options: []const Option = &.{},
    /// RAISE alone, in a handler.
    is_again: bool = false,

    pub const Level = enum { debug, log, info, notice, warning, exception };
    pub const Option = struct { kind: Kind, value: *Sql };
    pub const Kind = enum {
        message,
        detail,
        hint,
        errcode,
        column,
        constraint,
        datatype,
        table,
        schema,
    };
};

pub const Diagnosis = struct {
    place: Place,
    item: Item,

    pub const Item = enum {
        row_count,
        // Of GET STACKED DIAGNOSTICS.
        returned_sqlstate,
        message_text,
        pg_exception_detail,
        pg_exception_hint,
        pg_exception_context,
        column_name,
        constraint_name,
        table_name,
        schema_name,
        pg_datatype_name,
    };
};
